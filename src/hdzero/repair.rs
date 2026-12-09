use std::f32::consts::PI;

use super::fields::{CHROMA_LAYOUT_BITS, Fields, LUMA_LAYOUT_BITS, chroma_fields, luma_fields};
use super::picture::Bits;
use super::quality::CellQuality;
use super::tables::ZIGZAG;
use super::{Layout, color};

const LUMA_SCALE: f32 = 128.0 / 24576.0;
const CHROMA_SCALE: f32 = 127.0 / 1920.0;
const AGE_CAP: u8 = 12;
const HEADER_RISK: f32 = 0.9;
const AGE_WEIGHT: f32 = 0.5;
const CLEAN_RISK: f32 = 0.01;
const LEARN_SAMPLES: usize = 256;
const LEARN_RATE: f32 = 0.1;
const ERASED_RISK: f32 = 1e4;
const SAMPLES: usize = 512;
const COARSE_RANGE: i32 = 8;
const FINE_RANGE: i32 = 3;
const LOCAL_SAMPLES: usize = 64;
const LOCAL_RANGE: i32 = 3;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Trusted,
    Partial,
    Erased,
}

#[derive(Default, Debug, Clone, Copy)]
pub struct Motion {
    pub x: f32,
    pub y: f32,
    pub zoom: f32,
    pub turn: f32,
}

impl Motion {
    fn at(&self, u: f32, v: f32) -> (f32, f32) {
        (
            self.x + self.zoom * u - self.turn * v,
            self.y + self.turn * u + self.zoom * v,
        )
    }
}

#[derive(Default, Debug, Clone, Copy)]
pub struct RepairStats {
    pub trusted: usize,
    pub partial: usize,
    pub erased: usize,
    pub capped: usize,
    pub motion: (i32, i32),
    pub model: Motion,
}

struct Planes {
    y: Vec<u8>,
    cb: Vec<u8>,
    cr: Vec<u8>,
}

impl Planes {
    fn new(width: usize, height: usize) -> Self {
        Self {
            y: vec![128; width * height],
            cb: vec![128; width / 2 * height],
            cr: vec![128; width / 2 * height],
        }
    }
}

struct Block {
    coefficients: [f32; 32],
    expected: [f32; 32],
    units: [f32; 32],
    header: f32,
    age: u8,
    reliable: u32,
    kind: Kind,
}

impl Block {
    fn risk(&self, index: usize, learned: &Learned) -> f32 {
        let value = self.coefficients[index];
        self.expected[index] + self.header * (value * value + learned.power[index])
    }
}

struct Learned {
    error: [f32; 32],
    power: [f32; 32],
    sum: [f32; 32],
    counts: [u32; 32],
}

impl Learned {
    fn new() -> Self {
        Self {
            error: [f32::INFINITY; 32],
            power: [0.0; 32],
            sum: [0.0; 32],
            counts: [0; 32],
        }
    }

    fn finish(&mut self) {
        for ((error, sum), count) in self
            .error
            .iter_mut()
            .zip(&mut self.sum)
            .zip(&mut self.counts)
        {
            if *count >= 8 {
                let mean = *sum / *count as f32;
                *error = if error.is_finite() {
                    *error + LEARN_RATE * (mean - *error)
                } else {
                    mean
                };
            }
            *sum = 0.0;
            *count = 0;
        }
    }
}

pub struct Repair {
    layout: Layout,
    basis: [[f32; 8]; 8],
    previous: Planes,
    next: Planes,
    ready: bool,
    ages: Vec<u8>,
    coarse: Vec<f32>,
    means: Vec<(usize, usize, f32)>,
    motion: (i32, i32),
    model: Motion,
    final_kinds: Vec<Kind>,
    learned: [Learned; 2],
    ratios: Vec<f32>,
    pub stats: RepairStats,
    pub kinds: Vec<u8>,
}

impl Repair {
    pub fn new(layout: Layout) -> Self {
        let basis = std::array::from_fn(|k| {
            let scale = if k == 0 { 0.125_f32.sqrt() } else { 0.5 };
            std::array::from_fn(|n| scale * (PI * (n as f32 + 0.5) * k as f32 / 8.0).cos())
        });
        let (width, height) = (layout.width, layout.height);
        Self {
            layout,
            basis,
            previous: Planes::new(width, height),
            next: Planes::new(width, height),
            ready: false,
            ages: vec![0; layout.picture_rows() * width / 8 * 2],
            coarse: vec![0.0; width.div_ceil(4) * height.div_ceil(4)],
            means: Vec::with_capacity(layout.picture_rows() * width / 8),
            motion: (0, 0),
            model: Motion::default(),
            final_kinds: Vec::with_capacity(layout.picture_rows() * width / 4),
            learned: [Learned::new(), Learned::new()],
            ratios: Vec::with_capacity(layout.picture_rows() * width / 4),
            stats: RepairStats::default(),
            kinds: vec![0; layout.picture_rows() * width / 8],
        }
    }

    pub fn reset(&mut self) {
        self.ready = false;
        self.motion = (0, 0);
        self.ages.fill(0);
    }

    pub fn process(&mut self, cells: &[u8], uncertainty: &[CellQuality], rgbx: &mut [u8]) {
        let Layout {
            width,
            luma_cells,
            chroma_cells,
            ..
        } = self.layout;
        let unit_size = 2 * (luma_cells + chroma_cells);
        let units = width / 16;
        let rows = self.layout.picture_rows();
        let picture_cells = self.layout.picture_cells();
        let mut stats = RepairStats::default();
        let mut blocks = Vec::with_capacity(rows * units * 4);
        self.means.clear();
        for unit in 0..rows * units {
            let at = unit * unit_size;
            let parts = [
                (at, luma_cells, true),
                (at + luma_cells, luma_cells, true),
                (at + 2 * luma_cells, chroma_cells, false),
                (at + 2 * luma_cells + chroma_cells, chroma_cells, false),
            ];
            for (side, (start, size, luma)) in parts.into_iter().enumerate() {
                let mut block = read_block(cells, uncertainty, picture_cells, start, size, luma);
                let age = self.ages[2 * unit + usize::from(side == 1)];
                block.age = age;
                self.decide(&mut block, luma, age);
                if side < 2 && block.kind == Kind::Trusted {
                    let x = (unit % units) * 16 + side * 8;
                    let y = unit / units * 8;
                    self.means
                        .push((x, y, block.coefficients[0] * LUMA_SCALE / 8.0 + 128.0));
                }
                blocks.push(block);
            }
        }
        if self.ready {
            self.motion = self.estimate_motion();
        }
        stats.motion = self.motion;
        self.final_kinds.clear();
        for (unit, parts) in blocks.chunks_exact(4).enumerate() {
            for (side, block) in parts.iter().enumerate() {
                let age_index = 2 * unit + side.min(1) * usize::from(side < 2);
                let mut kind = if self.ready {
                    block.kind
                } else {
                    Kind::Trusted
                };
                if side < 2 {
                    let fresh =
                        kind == Kind::Trusted || (kind == Kind::Partial && block.reliable & 1 != 0);
                    let age = &mut self.ages[age_index];
                    *age = if fresh { 0 } else { age.saturating_add(1) };
                    if *age > AGE_CAP && kind != Kind::Trusted {
                        kind = Kind::Trusted;
                        stats.capped += 1;
                    }
                    let (x, y) = ((unit % units) * 16 + side * 8, unit / units * 8);
                    self.kinds[(y / 8) * (width / 8) + x / 8] = kind as u8;
                    match kind {
                        Kind::Trusted => stats.trusted += 1,
                        Kind::Partial => stats.partial += 1,
                        Kind::Erased => stats.erased += 1,
                    }
                } else if kind != Kind::Trusted && self.ages[age_index] > AGE_CAP {
                    kind = Kind::Trusted;
                }
                self.final_kinds.push(kind);
            }
        }
        for pass in [true, false] {
            if !pass && self.ready {
                self.model = self.fit_motion();
                self.ratios.clear();
                for (index, block) in blocks.iter().enumerate() {
                    let learned = &self.learned[usize::from(index % 4 >= 2)];
                    let count = if index % 4 < 2 { 32 } else { 16 };
                    let risk: f32 = (0..count).map(|i| block.risk(i, learned)).sum();
                    let energy: f32 = block.coefficients[..count].iter().map(|v| v * v).sum();
                    self.ratios
                        .push(if block.kind == Kind::Erased || block.header >= 0.1 {
                            f32::INFINITY
                        } else {
                            risk / energy.max(1.0)
                        });
                }
                let mut sorted = self.ratios.clone();
                let cut = sorted.len() / 5;
                let threshold = sorted
                    .select_nth_unstable_by(cut, f32::total_cmp)
                    .1
                    .max(CLEAN_RISK);
                let candidates = self
                    .ratios
                    .iter()
                    .filter(|&&ratio| ratio <= threshold)
                    .count();
                let stride = (candidates / LEARN_SAMPLES).max(1);
                let mut seen = 0;
                for (unit, parts) in blocks.chunks_exact(4).enumerate() {
                    for (side, block) in parts.iter().enumerate() {
                        if self.ratios[4 * unit + side] > threshold {
                            continue;
                        }
                        seen += 1;
                        if seen % stride == 0 {
                            let (x, y) = ((unit % units) * 16, unit / units * 8);
                            let (plane, bx) = match side {
                                0 | 1 => (0, x + side * 8),
                                _ => (side - 1, x / 2),
                            };
                            self.learn(plane, bx, y, block);
                        }
                    }
                }
                for learned in &mut self.learned {
                    learned.finish();
                }
            }
            for (unit, parts) in blocks.chunks_exact(4).enumerate() {
                let x = (unit % units) * 16;
                let y = unit / units * 8;
                for (side, block) in parts.iter().enumerate() {
                    let kind = self.final_kinds[4 * unit + side];
                    if (kind == Kind::Trusted) != pass {
                        continue;
                    }
                    let (plane, bx) = match side {
                        0 | 1 => (0, x + side * 8),
                        _ => (side - 1, x / 2),
                    };
                    self.write_block(plane, bx, y, block, kind);
                }
            }
        }
        stats.model = self.model;
        std::mem::swap(&mut self.previous, &mut self.next);
        self.ready = true;
        self.stats = stats;
        self.to_rgbx(rgbx);
    }

    fn decide(&mut self, block: &mut Block, luma: bool, age: u8) {
        if block.kind == Kind::Erased {
            return;
        }
        if block.header >= HEADER_RISK {
            block.kind = Kind::Erased;
            block.reliable = 0;
            return;
        }
        let learned = &mut self.learned[usize::from(!luma)];
        let count = if luma { 32 } else { 16 };
        let mut reliable = 0u32;
        let mut total = 0.0;
        for index in 0..count {
            let expected = block.risk(index, learned);
            total += expected;
            if expected <= learned.error[index] * (1.0 + AGE_WEIGHT * f32::from(age)) {
                reliable |= 1 << index;
            }
        }
        let used = if luma { u32::MAX } else { 0xffff };
        block.reliable = reliable | !used;
        block.kind = if block.reliable == u32::MAX {
            Kind::Trusted
        } else {
            Kind::Partial
        };
        let energy: f32 = block.coefficients[..count].iter().map(|v| v * v).sum();
        if block.header < CLEAN_RISK && total < CLEAN_RISK * energy.max(1.0) {
            for (power, &value) in learned.power.iter_mut().zip(&block.coefficients[..count]) {
                *power += 0.001 * (value * value - *power);
            }
        }
    }

    fn geometry(&self, plane: usize) -> (usize, f32, f32, usize) {
        if plane == 0 {
            (self.layout.width, 1.0, LUMA_SCALE, 32)
        } else {
            (self.layout.width / 2, 2.0, CHROMA_SCALE, 16)
        }
    }

    fn predict(&self, plane: usize, x: usize, y: usize) -> [[f32; 8]; 8] {
        let Layout { width, height, .. } = self.layout;
        let (stride, horizontal, _, _) = self.geometry(plane);
        let (dx, dy) = self.model.at(
            (x as f32 + 4.0) * horizontal - width as f32 / 2.0,
            y as f32 + 4.0 - height as f32 / 2.0,
        );
        let dx = dx / horizontal;
        let source = match plane {
            0 => &self.previous.y,
            1 => &self.previous.cb,
            _ => &self.previous.cr,
        };
        let (fx, fy) = (dx.floor(), dy.floor());
        let (ax, ay) = (dx - fx, dy - fy);
        let (ox, oy) = (x as i32 + fx as i32, y as i32 + fy as i32);
        if ox >= 0 && oy >= 0 && ox + 9 <= stride as i32 && oy + 9 <= height as i32 {
            let (ox, oy) = (ox as usize, oy as usize);
            let weights = [
                (1.0 - ax) * (1.0 - ay),
                ax * (1.0 - ay),
                (1.0 - ax) * ay,
                ax * ay,
            ];
            return std::array::from_fn(|row| {
                let top = &source[(oy + row) * stride + ox..][..9];
                let bottom = &source[(oy + row + 1) * stride + ox..][..9];
                std::array::from_fn(|column| {
                    weights[0] * f32::from(top[column])
                        + weights[1] * f32::from(top[column + 1])
                        + weights[2] * f32::from(bottom[column])
                        + weights[3] * f32::from(bottom[column + 1])
                        - 128.0
                })
            });
        }
        let pick = |column: i32, row: i32| {
            let column = column.clamp(0, stride as i32 - 1) as usize;
            let row = row.clamp(0, height as i32 - 1) as usize;
            f32::from(source[row * stride + column])
        };
        std::array::from_fn(|row| {
            let sy = oy + row as i32;
            std::array::from_fn(|column| {
                let sx = ox + column as i32;
                let top = pick(sx, sy) * (1.0 - ax) + pick(sx + 1, sy) * ax;
                let bottom = pick(sx, sy + 1) * (1.0 - ax) + pick(sx + 1, sy + 1) * ax;
                top * (1.0 - ay) + bottom * ay - 128.0
            })
        })
    }

    fn learn(&mut self, plane: usize, x: usize, y: usize, block: &Block) {
        let (_, _, scale, count) = self.geometry(plane);
        let guess = fdct(&self.basis, &self.predict(plane, x, y), count, scale);
        let learned = &mut self.learned[usize::from(plane != 0)];
        for (((sum, counted), &g), &value) in learned
            .sum
            .iter_mut()
            .zip(&mut learned.counts)
            .zip(&guess)
            .zip(&block.coefficients[..count])
        {
            *sum += (g - value) * (g - value);
            *counted += 1;
        }
    }

    fn write_block(&mut self, plane: usize, x: usize, y: usize, block: &Block, kind: Kind) {
        let (stride, _, scale, count) = self.geometry(plane);
        let lines = (self.layout.height - y).min(8);
        let pixels = match kind {
            Kind::Trusted => idct(&self.basis, &block.coefficients[..count], scale),
            Kind::Erased => self.predict(plane, x, y),
            Kind::Partial => {
                let mut merged = fdct(&self.basis, &self.predict(plane, x, y), count, scale);
                let learned = &self.learned[usize::from(plane != 0)];
                let (mut ratio, mut used) = (0.0, 0);
                for (index, &guess) in merged[..count].iter().enumerate() {
                    let error = learned.error[index];
                    if error.is_finite()
                        && error > 0.0
                        && block.risk(index, learned) <= clean_bound(block, index)
                    {
                        let difference = guess - block.coefficients[index];
                        ratio += difference * difference / error;
                        used += 1;
                    }
                }
                let ratio = if used >= 3 {
                    (ratio / used as f32).clamp(0.25, 4.0)
                } else {
                    1.0
                };
                let age = 1.0 + AGE_WEIGHT * f32::from(block.age);
                for (index, value) in merged[..count].iter_mut().enumerate() {
                    if block.risk(index, learned) <= learned.error[index] * ratio * age {
                        *value = block.coefficients[index];
                    }
                }
                idct(&self.basis, &merged[..count], scale)
            }
        };
        let target = match plane {
            0 => &mut self.next.y,
            1 => &mut self.next.cb,
            _ => &mut self.next.cr,
        };
        for (row, line) in pixels.iter().take(lines).enumerate() {
            let at = (y + row) * stride + x;
            for (out, &value) in target[at..at + 8].iter_mut().zip(line) {
                *out = (value + 128.5).clamp(0.0, 255.0) as u8;
            }
        }
    }

    fn fit_motion(&self) -> Motion {
        let Layout { width, height, .. } = self.layout;
        let global = Motion {
            x: self.motion.0 as f32,
            y: self.motion.1 as f32,
            ..Motion::default()
        };
        let columns = width / 8;
        let trusted: Vec<usize> = self
            .kinds
            .iter()
            .enumerate()
            .filter(|&(_, &kind)| kind == Kind::Trusted as u8)
            .map(|(index, _)| index)
            .collect();
        if trusted.len() < LOCAL_SAMPLES {
            return global;
        }
        let step = trusted.len() / LOCAL_SAMPLES;
        let mut points = Vec::with_capacity(LOCAL_SAMPLES);
        for &index in trusted.iter().step_by(step) {
            let (x, y) = (index % columns * 8, index / columns * 8);
            if y + 8 > height {
                continue;
            }
            let mut best = (0, 0, u32::MAX);
            let mut flat = true;
            for oy in -LOCAL_RANGE..=LOCAL_RANGE {
                for ox in -LOCAL_RANGE..=LOCAL_RANGE {
                    let sx = x as i32 + self.motion.0 + ox;
                    let sy = y as i32 + self.motion.1 + oy;
                    if sx < 0 || sy < 0 || sx + 8 > width as i32 || sy + 8 > height as i32 {
                        continue;
                    }
                    let mut sad = 0u32;
                    for row in 0..8 {
                        let a = &self.next.y[(y + row) * width + x..][..8];
                        let b = &self.previous.y[(sy as usize + row) * width + sx as usize..][..8];
                        sad += a
                            .iter()
                            .zip(b)
                            .map(|(&a, &b)| u32::from(a.abs_diff(b)))
                            .sum::<u32>();
                    }
                    if best.2 != u32::MAX && sad.abs_diff(best.2) > 64 {
                        flat = false;
                    }
                    if sad < best.2 {
                        best = (ox, oy, sad);
                    }
                }
            }
            if best.2 == u32::MAX || flat {
                continue;
            }
            points.push((
                x as f32 + 4.0 - width as f32 / 2.0,
                y as f32 + 4.0 - height as f32 / 2.0,
                (self.motion.0 + best.0) as f32,
                (self.motion.1 + best.1) as f32,
            ));
        }
        let mut model = global;
        for _ in 0..2 {
            let mut kept = Vec::with_capacity(points.len());
            for &point in &points {
                let (px, py) = model.at(point.0, point.1);
                if (px - point.2).abs() <= 2.0 && (py - point.3).abs() <= 2.0 {
                    kept.push(point);
                }
            }
            if kept.len() < 8 {
                return model;
            }
            let n = kept.len() as f32;
            let mean = |f: fn(&(f32, f32, f32, f32)) -> f32| kept.iter().map(f).sum::<f32>() / n;
            let (mu, mv, mx, my) = (mean(|p| p.0), mean(|p| p.1), mean(|p| p.2), mean(|p| p.3));
            let (mut zoom, mut turn, mut norm) = (0.0, 0.0, 0.0);
            for &(u, v, dx, dy) in &kept {
                let (u, v, dx, dy) = (u - mu, v - mv, dx - mx, dy - my);
                zoom += u * dx + v * dy;
                turn += u * dy - v * dx;
                norm += u * u + v * v;
            }
            let (zoom, turn) = (zoom / norm.max(1.0), turn / norm.max(1.0));
            model = Motion {
                x: mx - zoom * mu + turn * mv,
                y: my - turn * mu - zoom * mv,
                zoom,
                turn,
            };
        }
        model
    }

    fn estimate_motion(&mut self) -> (i32, i32) {
        let Layout { width, height, .. } = self.layout;
        let coarse_width = width.div_ceil(4);
        for (index, value) in self.coarse.iter_mut().enumerate() {
            let (cx, cy) = (index % coarse_width * 4, index / coarse_width * 4);
            let mut sum = 0u32;
            for row in cy..(cy + 4).min(height) {
                for column in cx..(cx + 4).min(width) {
                    sum += u32::from(self.previous.y[row * width + column]);
                }
            }
            *value = sum as f32 / 16.0;
        }
        if self.means.len() < 16 {
            return self.motion;
        }
        let step = (self.means.len() / SAMPLES).max(1);
        let samples: Vec<(usize, usize, f32)> = self.means.iter().step_by(step).copied().collect();
        let coarse = &self.coarse;
        let coarse_height = height.div_ceil(4);
        let coarse_cost = |dx: i32, dy: i32| {
            let mut total = 0.0;
            let mut used = 0;
            for &(x, y, mean) in &samples {
                let cx = (x as i32 + dx) / 4;
                let cy = (y as i32 + dy) / 4;
                if cx < 0
                    || cy < 0
                    || cx + 1 >= coarse_width as i32
                    || cy + 1 >= coarse_height as i32
                {
                    continue;
                }
                let at = cy as usize * coarse_width + cx as usize;
                let window = 0.25
                    * (coarse[at]
                        + coarse[at + 1]
                        + coarse[at + coarse_width]
                        + coarse[at + coarse_width + 1]);
                total += (window - mean).abs();
                used += 1;
            }
            if used * 2 < samples.len() {
                f32::INFINITY
            } else {
                total / used as f32
            }
        };
        let base = (self.motion.0 / 4 * 4, self.motion.1 / 4 * 4);
        let mut best = (base, f32::INFINITY);
        for gy in -COARSE_RANGE..=COARSE_RANGE {
            for gx in -COARSE_RANGE..=COARSE_RANGE {
                let candidate = (base.0 + 4 * gx, base.1 + 4 * gy);
                let penalty = 0.02 * ((gx.abs() + gy.abs()) as f32);
                let cost = coarse_cost(candidate.0, candidate.1) + penalty;
                if cost < best.1 {
                    best = (candidate, cost);
                }
            }
        }
        let previous = &self.previous.y;
        let fine_cost = |dx: i32, dy: i32| {
            let mut total = 0.0;
            let mut used = 0;
            for &(x, y, mean) in &samples {
                let (sx, sy) = (x as i32 + dx, y as i32 + dy);
                if sx < 0 || sy < 0 || sx + 8 > width as i32 || sy + 8 > height as i32 {
                    continue;
                }
                let mut sum = 0u32;
                for row in 0..8 {
                    let at = (sy as usize + row) * width + sx as usize;
                    sum += previous[at..at + 8]
                        .iter()
                        .map(|&v| u32::from(v))
                        .sum::<u32>();
                }
                total += (sum as f32 / 64.0 - mean).abs();
                used += 1;
            }
            if used * 2 < samples.len() {
                f32::INFINITY
            } else {
                total / used as f32
            }
        };
        let centre = best.0;
        let mut fine = (centre, f32::INFINITY);
        for dy in -FINE_RANGE..=FINE_RANGE {
            for dx in -FINE_RANGE..=FINE_RANGE {
                let candidate = (centre.0 + dx, centre.1 + dy);
                let cost = fine_cost(candidate.0, candidate.1);
                if cost < fine.1 {
                    fine = (candidate, cost);
                }
            }
        }
        if fine.1.is_finite() {
            fine.0
        } else {
            self.motion
        }
    }

    fn to_rgbx(&self, rgbx: &mut [u8]) {
        let Layout { width, height, .. } = self.layout;
        let half = width / 2;
        let planes = &self.previous;
        for row in 0..height {
            for column in (0..width).step_by(8) {
                let y: [f32; 8] =
                    std::array::from_fn(|i| f32::from(planes.y[row * width + column + i]) - 128.0);
                let c = row * half + column / 2;
                let cb: [f32; 4] = std::array::from_fn(|i| f32::from(planes.cb[c + i]) - 128.0);
                let cr: [f32; 4] = std::array::from_fn(|i| f32::from(planes.cr[c + i]) - 128.0);
                let at = (row * width + column) * 4;
                color::convert(&y, &cb, &cr, (&mut rgbx[at..at + 32]).try_into().unwrap());
            }
        }
    }
}

fn clean_bound(block: &Block, index: usize) -> f32 {
    let unit = block.units[index].max(64.0);
    CLEAN_RISK * unit * unit
}

pub fn risk_map(layout: Layout, cells: &[u8], uncertainty: &[CellQuality], out: &mut Vec<f32>) {
    let Layout {
        width,
        luma_cells,
        chroma_cells,
        ..
    } = layout;
    let unit_size = 2 * (luma_cells + chroma_cells);
    let units = width / 16;
    let rows = layout.picture_rows();
    let picture_cells = layout.picture_cells();
    out.clear();
    out.resize(rows * units * 8, 0.0);
    for unit in 0..rows * units {
        let at = unit * unit_size;
        let parts = [
            (at, luma_cells, true),
            (at + luma_cells, luma_cells, true),
            (at + 2 * luma_cells, chroma_cells, false),
            (at + 2 * luma_cells + chroma_cells, chroma_cells, false),
        ];
        let mut values = [0.0f32; 4];
        let mut header = 0.0f32;
        for (value, (start, size, luma)) in values.iter_mut().zip(parts) {
            let block = read_block(cells, uncertainty, picture_cells, start, size, luma);
            if block.kind == Kind::Erased {
                *value = ERASED_RISK;
                header = 1.0;
            } else {
                let scale = if luma { LUMA_SCALE } else { CHROMA_SCALE };
                *value = block.expected.iter().sum::<f32>() * scale * scale / 64.0;
                header = header.max(block.header);
            }
        }
        for side in 0..2 {
            let at = 8 * unit + 4 * side;
            out[at..at + 4].copy_from_slice(&[values[side], values[2], values[3], header]);
        }
    }
}

fn read_block(
    cells: &[u8],
    uncertainty: &[CellQuality],
    picture_cells: usize,
    start: usize,
    size: usize,
    luma: bool,
) -> Block {
    let mut padded = [0u8; 32];
    let available = cells
        .len()
        .min(picture_cells)
        .saturating_sub(start)
        .min(size);
    if available > 0 {
        padded[..available].copy_from_slice(&cells[start..start + available]);
    }
    let bits = Bits::new(&padded[..size]);
    let fields: Fields = if luma {
        luma_fields(&bits)
    } else {
        chroma_fields(&bits)
    };
    let values = fields.decode(&bits);
    let mut block = Block {
        coefficients: values.map(|value| value as f32),
        expected: [0.0; 32],
        units: [0.0; 32],
        header: 0.0,
        age: 0,
        reliable: u32::MAX,
        kind: Kind::Trusted,
    };
    if start >= picture_cells {
        return block;
    }
    if available < size.min(picture_cells - start) || uncertainty.len() < start + available {
        block.kind = Kind::Erased;
        block.reliable = 0;
        return block;
    }
    let qualities = &uncertainty[start..start + available];
    if qualities
        .iter()
        .all(|quality| quality.bits().iter().all(|&p| p < 1e-6))
    {
        return block;
    }
    let mut risks = [0.0f32; 128];
    for (c, quality) in qualities.iter().enumerate() {
        let [sign_re, sign_im, magnitude_re, magnitude_im] = quality.bits();
        risks[2 * c] = sign_re;
        risks[2 * c + 1] = sign_im;
        risks[2 * size + 2 * c] = magnitude_re;
        risks[2 * size + 2 * c + 1] = magnitude_im;
    }
    let layout_bits = if luma {
        LUMA_LAYOUT_BITS
    } else {
        CHROMA_LAYOUT_BITS
    };
    block.header = 1.0
        - risks[..layout_bits]
            .iter()
            .map(|p| 1.0 - p)
            .product::<f32>();
    for field in &fields.fields[..fields.count] {
        let index = usize::from(field.index);
        let value = block.coefficients[index];
        let sign = risks.get(usize::from(field.sign)).copied().unwrap_or(0.0);
        let mut expected = sign * 4.0 * value * value;
        let width = usize::from(field.width);
        let unit = field.step as f32 * if field.odd { 2.0 } else { 1.0 };
        for bit in 0..width {
            let p = risks
                .get(usize::from(field.start) + bit)
                .copied()
                .unwrap_or(0.0);
            let change = unit * (1u32 << (width - 1 - bit)) as f32;
            expected += p * change * change;
        }
        block.expected[index] = expected;
        block.units[index] = unit;
    }
    block
}

fn idct(basis: &[[f32; 8]; 8], coefficients: &[f32], scale: f32) -> [[f32; 8]; 8] {
    let mut matrix = [[0.0f32; 8]; 8];
    for (&(v, u), &value) in ZIGZAG.iter().zip(coefficients) {
        matrix[v][u] = value * scale;
    }
    let mut horizontal = [[0.0f32; 8]; 8];
    for (row, out) in matrix.iter().zip(&mut horizontal) {
        for (u, &value) in row.iter().enumerate() {
            if value != 0.0 {
                for (o, &b) in out.iter_mut().zip(&basis[u]) {
                    *o += value * b;
                }
            }
        }
    }
    let mut result = [[0.0f32; 8]; 8];
    for (v, line) in horizontal.iter().enumerate() {
        for (y, out) in result.iter_mut().enumerate() {
            let weight = basis[v][y];
            for (o, &value) in out.iter_mut().zip(line) {
                *o += weight * value;
            }
        }
    }
    result
}

fn fdct(basis: &[[f32; 8]; 8], pixels: &[[f32; 8]; 8], count: usize, scale: f32) -> [f32; 32] {
    let mut horizontal = [[0.0f32; 8]; 8];
    for (line, out) in pixels.iter().zip(&mut horizontal) {
        for (u, o) in out.iter_mut().enumerate() {
            *o = line.iter().zip(&basis[u]).map(|(a, b)| a * b).sum();
        }
    }
    let mut coefficients = [0.0f32; 32];
    for (index, &(v, u)) in ZIGZAG[..count].iter().enumerate() {
        let value: f32 = (0..8).map(|y| basis[v][y] * horizontal[y][u]).sum();
        coefficients[index] = value / scale;
    }
    coefficients
}
