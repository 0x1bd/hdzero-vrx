use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};
use std::f64::consts::TAU;
use std::io::{self, Read, Write};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel, sync_channel};
use std::thread;

use rustfft::num_complex::Complex32;

use crate::cli::Config;
use crate::{Block, QUEUE, read_blocks, recorders, window};

pub use crate::picture::{HEIGHT, WIDTH};
use crate::picture::{Picture, Planes, planes};
const RATE: f64 = 20e6;
const SEARCH_WIDTH: (f64, f64) = (3.5, 6.5);
const LOCK_WINDOW: f64 = 30.0;
const MAX_MISSES: u32 = 60;
const LEVEL_RATE: f32 = 0.05;
const LEVEL_OUTLIER: f32 = 0.25;
const PORCH_US: f64 = 1.4;
const REFINE: usize = 12;
const MAX_OUTLIERS: u32 = 30;
const PHASE_GAIN: f64 = 0.15;
const FREQUENCY_GAIN: f64 = 0.002;
const PULSE_US: f64 = 4.5;
const MATCH: f64 = 0.5;
const BACK_PORCH_US: (f64, f64) = (5.0, 7.5);
const REFERENCE_DB: f32 = 3.0;
const ALIGN_RATE: f32 = 0.25;
const ALIGN_CHUNK: usize = 64;
const CLICK: f32 = 0.1;
const POWER_RATE: f32 = 1.0 / 2048.0;
const MAX_STEP: f32 = 1.0;
const VIDEO_TAPS: usize = 63;
const CHROMA_CYCLES: f64 = 4.0;
const FIELD_SLACK: usize = 12;
const LEVEL_WINDOW: usize = 80_000;
const LANES: usize = 8;

struct Fir {
    taps: Vec<f32>,
    buffer: Vec<f32>,
}

impl Fir {
    fn new(cutoff_hz: f64, rate: f64, count: usize) -> Self {
        Self {
            taps: lowpass(cutoff_hz, rate, count),
            buffer: vec![0.0; count - 1],
        }
    }

    fn run(&mut self, input: impl Iterator<Item = f32>, output: &mut Vec<f32>) {
        self.buffer.extend(input);
        let count = self.buffer.len() + 1 - self.taps.len();
        let start = output.len();
        output.resize(start + count, 0.0);
        for (tile, out) in output[start..].chunks_mut(1024).enumerate() {
            let from = tile * 1024;
            let last = self.taps.len() - 1;
            let half = last / 2;
            for (k, &tap) in self.taps[..half].iter().enumerate() {
                let early = &self.buffer[from + k..];
                let late = &self.buffer[from + last - k..];
                for ((y, &a), &b) in out.iter_mut().zip(early).zip(late) {
                    *y += tap * (a + b);
                }
            }
            let tap = self.taps[half];
            for (y, &x) in out.iter_mut().zip(&self.buffer[from + half..]) {
                *y += tap * x;
            }
        }
        self.buffer.drain(..count);
    }
}

fn lowpass(cutoff_hz: f64, rate: f64, count: usize) -> Vec<f32> {
    let centre = (count - 1) as f64 / 2.0;
    let fc = cutoff_hz / rate;
    let taps: Vec<f64> = (0..count)
        .map(|n| {
            let x = n as f64 - centre;
            let sinc = if x == 0.0 {
                2.0 * fc
            } else {
                (TAU * fc * x).sin() / (std::f64::consts::PI * x)
            };
            let phase = TAU * n as f64 / (count - 1) as f64;
            sinc * (0.42 - 0.5 * phase.cos() + 0.08 * (2.0 * phase).cos())
        })
        .collect();
    let sum: f64 = taps.iter().sum();
    taps.iter().map(|tap| (tap / sum) as f32).collect()
}

pub struct Standard {
    pub name: &'static str,
    line_us: f64,
    sync_ire: f32,
    burst_ire: f32,
    subcarrier_hz: f64,
    active_start_us: f64,
    active_us: f64,
    active_lines: usize,
    first_active: usize,
    pal: bool,
    video_hz: f64,
    field_lines: usize,
}

pub const NTSC: Standard = Standard {
    name: "NTSC",
    line_us: 63.556,
    sync_ire: 40.0,
    burst_ire: 20.0,
    subcarrier_hz: 3_579_545.45,
    active_start_us: 9.0,
    active_us: 53.2,
    active_lines: 240,
    first_active: 15,
    pal: false,
    video_hz: 4.4e6,
    field_lines: 262,
};

pub const PAL: Standard = Standard {
    name: "PAL",
    line_us: 64.0,
    sync_ire: 43.0,
    burst_ire: 21.5,
    subcarrier_hz: 4_433_618.75,
    active_start_us: 10.2,
    active_us: 52.6,
    active_lines: 288,
    first_active: 21,
    pal: true,
    video_hz: 5.2e6,
    field_lines: 312,
};

fn samples(us: f64) -> f64 {
    us * RATE / 1e6
}

struct Front {
    decimate: bool,
    held: Option<f32>,
    step: Complex32,
    last: Complex32,
    previous: f32,
    power: f32,
    lowpass: Fir,
    lowpass_hz: f64,
    raw: Vec<f32>,
    strength: Vec<f32>,
}

pub struct Decoder {
    video: Vec<f32>,
    base: u64,
    cursor: u64,
    standard: &'static Standard,
    levels: Option<(f32, f32)>,
    period: f64,
    next: Option<f64>,
    edges: Vec<f64>,
    misses: u32,
    other: u32,
    vertical: usize,
    field_line: usize,
    field_synced: bool,
    drawn: bool,
    burst: Complex32,
    chroma: Vec<Complex32>,
    smooth: Vec<Complex32>,
    carrier: Vec<Complex32>,
    colour_line: Option<usize>,
    colour: Vec<(f32, f32)>,
    sums: Vec<f64>,
    outliers: u32,
    surveyed: u64,
    field: Planes,
    bottom: bool,
    pub fields: u64,
}

impl Front {
    fn new(msps: u32, offset_hz: f64) -> Self {
        let input_rate = f64::from(msps) * 1e6;
        let step = -TAU * offset_hz / input_rate;
        Self {
            decimate: msps == 40,
            held: None,
            step: Complex32::from_polar(1.0, step as f32),
            last: Complex32::ONE,
            previous: 0.0,
            power: 0.0,
            lowpass: Fir::new(NTSC.video_hz, RATE, VIDEO_TAPS),
            lowpass_hz: NTSC.video_hz,
            raw: Vec::new(),
            strength: Vec::new(),
        }
    }

    fn push(&mut self, iq: &[Complex32], video_hz: f64, video: &mut Vec<f32>) {
        if self.lowpass_hz != video_hz {
            self.lowpass_hz = video_hz;
            self.lowpass.taps = lowpass(self.lowpass_hz, RATE, VIDEO_TAPS);
        }
        let Some(&newest) = iq.last() else {
            return;
        };
        self.raw.resize(iq.len(), 0.0);
        self.strength.resize(iq.len(), 0.0);
        self.raw[0] = discriminate(iq[0], self.last, self.step);
        for ((raw, pair), step) in self.raw[1..]
            .iter_mut()
            .zip(iq.windows(2))
            .zip(std::iter::repeat(self.step))
        {
            *raw = discriminate(pair[1], pair[0], step);
        }
        for (strength, z) in self.strength.iter_mut().zip(iq) {
            *strength = z.norm_sqr();
        }
        self.last = newest;
        if !self.decimate {
            let mut previous = self.previous;
            let mut power = self.power;
            for (raw, &strength) in self.raw.iter_mut().zip(&self.strength) {
                power += POWER_RATE * (strength - power);
                if strength < CLICK * power {
                    *raw = previous;
                }
                previous = *raw;
            }
            self.previous = previous;
            self.power = power;
            self.lowpass.run(self.raw.iter().copied(), video);
            return;
        }
        let mut kept = 0;
        for index in 0..self.raw.len() {
            let strength = self.strength[index];
            self.power += POWER_RATE * (strength - self.power);
            let mut value = if strength < CLICK * self.power {
                self.previous
            } else {
                self.raw[index]
            };
            if self.decimate {
                match self.held.take() {
                    None => {
                        self.held = Some(value);
                        continue;
                    }
                    Some(first) => value = 0.5 * (first + value),
                }
            }
            self.previous = value;
            self.raw[kept] = value;
            kept += 1;
        }
        self.raw.truncate(kept);
        self.lowpass.run(self.raw.iter().copied(), video);
    }
}

impl Decoder {
    pub fn new() -> Self {
        Self {
            video: Vec::new(),
            base: 0,
            cursor: 0,
            standard: &NTSC,
            levels: None,
            period: samples(NTSC.line_us),
            next: None,
            edges: Vec::new(),
            misses: 0,
            other: 0,
            vertical: 0,
            field_line: 0,
            field_synced: false,
            drawn: false,
            burst: Complex32::ZERO,
            chroma: Vec::new(),
            smooth: Vec::new(),
            carrier: Vec::new(),
            colour_line: None,
            colour: vec![(0.0, 0.0); WIDTH],
            sums: Vec::new(),
            outliers: 0,
            surveyed: 0,
            field: planes(WIDTH * PAL.active_lines),
            bottom: false,
            fields: 0,
        }
    }

    pub fn status(&self) -> String {
        match self.next {
            Some(_) => format!("analog {} locked", self.standard.name),
            None => "analog searching".into(),
        }
    }

    fn push(&mut self, video: &[f32], mut emit: impl FnMut(&Planes, usize, bool) -> bool) -> bool {
        self.video.extend_from_slice(video);
        let open = self.run(&mut emit);
        let keep = self
            .cursor
            .saturating_sub(self.base)
            .saturating_sub(LEVEL_WINDOW as u64) as usize;
        if keep > 1 << 16 {
            self.video.drain(..keep);
            self.base += keep as u64;
        }
        open
    }

    fn end(&self) -> u64 {
        self.base + self.video.len() as u64
    }

    fn at(&self, t: f64) -> f32 {
        let place = t - self.base as f64;
        let index = place as usize;
        let fraction = (place - index as f64) as f32;
        let a = self.video[index];
        a + fraction * (self.video[index + 1] - a)
    }

    fn mean(&self, from: f64, to: f64) -> f32 {
        let a = (from.round() as u64 - self.base) as usize;
        let b = (to.round() as u64 - self.base) as usize;
        self.video[a..b].iter().sum::<f32>() / (b - a).max(1) as f32
    }

    fn threshold(&self) -> f32 {
        let (sync, blank) = self.levels.unwrap();
        0.5 * (sync + blank)
    }

    fn run(&mut self, emit: &mut impl FnMut(&Planes, usize, bool) -> bool) -> bool {
        if self.next.is_none()
            && self.end() >= self.surveyed + LEVEL_WINDOW as u64
            && self.video.len() >= LEVEL_WINDOW
        {
            self.surveyed = self.end();
            let mut sample: Vec<f32> = self.video[self.video.len() - LEVEL_WINDOW..]
                .iter()
                .step_by(4)
                .copied()
                .collect();
            let (low_at, high_at) = (sample.len() / 100, sample.len() * 99 / 100);
            let (_, &mut low, above) = sample.select_nth_unstable_by(low_at, f32::total_cmp);
            let (_, &mut high, _) =
                above.select_nth_unstable_by(high_at - low_at - 1, f32::total_cmp);
            self.levels = Some((low, low + 0.29 * (high - low)));
            self.cursor = self.cursor.max(self.base + 1);
        }
        if self.levels.is_none() {
            return true;
        }
        loop {
            let Some(next) = self.next else {
                if !self.search() {
                    return true;
                }
                continue;
            };
            let margin = samples(3.0) + LOCK_WINDOW;
            if (next + self.period + margin) as u64 >= self.end() {
                return true;
            }
            let start = match self.find_edge(next) {
                Some(edge) => {
                    let error = edge - next;
                    self.misses = 0;
                    let nominal = samples(self.standard.line_us);
                    self.period = (self.period + FREQUENCY_GAIN * error)
                        .clamp(0.99 * nominal, 1.01 * nominal);
                    next + PHASE_GAIN * error
                }
                None => {
                    self.misses += 1;
                    if self.misses > MAX_MISSES {
                        self.next = None;
                        self.edges.clear();
                        self.cursor = next as u64;
                        continue;
                    }
                    next
                }
            };
            self.check_standard();
            if !self.line(start, emit) {
                return false;
            }
            self.next = self.next.map(|_| start + self.period);
            self.cursor = start as u64;
        }
    }

    fn check_standard(&mut self) {
        let other = if self.standard.pal { &NTSC } else { &PAL };
        let closer = (self.period - samples(other.line_us)).abs()
            < (self.period - samples(self.standard.line_us)).abs();
        self.other = if closer { self.other + 1 } else { 0 };
        if self.other > 200 {
            self.standard = other;
            self.other = 0;
            self.period = samples(other.line_us);
        }
    }

    fn search(&mut self) -> bool {
        let threshold = self.threshold();
        let end = self.end().saturating_sub(200);
        while self.cursor < end {
            let i = (self.cursor - self.base) as usize;
            self.cursor += 1;
            if !(self.video[i - 1] >= threshold && self.video[i] < threshold) {
                continue;
            }
            let edge = self.cursor as f64 - 2.0
                + f64::from((self.video[i - 1] - threshold) / (self.video[i - 1] - self.video[i]));
            let width = self.video[i..i + 200]
                .iter()
                .take_while(|&&value| value < threshold)
                .count() as f64;
            if !(samples(SEARCH_WIDTH.0)..samples(SEARCH_WIDTH.1)).contains(&width) {
                continue;
            }
            self.edges.push(edge);
            if self.edges.len() > 5 {
                self.edges.remove(0);
            }
            if self.edges.len() < 5 {
                continue;
            }
            let intervals: Vec<f64> = self.edges.windows(2).map(|w| w[1] - w[0]).collect();
            let mean = intervals.iter().sum::<f64>() / intervals.len() as f64;
            for standard in [&NTSC, &PAL] {
                let nominal = samples(standard.line_us);
                if intervals
                    .iter()
                    .all(|&gap| (gap - nominal).abs() < 0.01 * nominal)
                {
                    self.standard = standard;
                    self.period = mean;
                    self.next = Some(edge + mean);
                    self.misses = 0;
                    self.other = 0;
                    return true;
                }
            }
        }
        false
    }

    fn find_edge(&mut self, expected: f64) -> Option<f64> {
        let coarse = self.matched(expected)?;
        Some(self.crossing(expected, coarse).unwrap_or(coarse))
    }

    fn crossing(&self, expected: f64, coarse: f64) -> Option<f64> {
        let threshold = self.threshold();
        let from = (coarse - REFINE as f64).max(self.base as f64 + 1.0) as u64;
        let to = (coarse + REFINE as f64) as u64;
        let mut best: Option<f64> = None;
        for n in from..to {
            let i = (n - self.base) as usize;
            if !(self.video[i - 1] >= threshold && self.video[i] < threshold) {
                continue;
            }
            let edge = n as f64 - 1.0
                + f64::from((self.video[i - 1] - threshold) / (self.video[i - 1] - self.video[i]));
            if self.mean(edge + samples(0.5), edge + samples(2.0)) >= threshold {
                continue;
            }
            if best.is_none_or(|best| (edge - expected).abs() < (best - expected).abs()) {
                best = Some(edge);
            }
        }
        best
    }

    fn matched(&mut self, expected: f64) -> Option<f64> {
        let (sync, blank) = self.levels?;
        let porch = samples(PORCH_US) as usize;
        let pulse = samples(PULSE_US) as usize;
        let from = (expected - LOCK_WINDOW).round() as u64;
        let to = (expected + LOCK_WINDOW).round() as u64;
        if from < self.base + porch as u64 {
            return None;
        }
        let first = (from - self.base) as usize - porch;
        let back = (
            samples(BACK_PORCH_US.0) as usize,
            samples(BACK_PORCH_US.1) as usize,
        );
        let last = (to - self.base) as usize + back.1;
        self.sums.clear();
        self.sums.push(0.0);
        let mut total = 0.0f64;
        for &value in &self.video[first..last] {
            total += f64::from(value);
            self.sums.push(total);
        }
        let mean = |a: usize, b: usize| (self.sums[b] - self.sums[a]) / (b - a) as f64;
        let score = |k: usize| -mean(k + porch, k + porch + pulse);
        let count = (to - from) as usize;
        let best = (0..count).max_by(|&a, &b| score(a).total_cmp(&score(b)))?;
        let bottom = -score(best);
        let edge = best + porch;
        let dip = mean(best, edge).min(mean(edge + back.0, edge + back.1)) - bottom;
        if dip < MATCH * f64::from(blank - sync) {
            return None;
        }
        Some((from + best as u64) as f64)
    }

    fn line(&mut self, start: f64, emit: &mut impl FnMut(&Planes, usize, bool) -> bool) -> bool {
        let sync = self.mean(start + samples(1.0), start + samples(4.0));
        let blank = self.mean(start + samples(8.1), start + samples(9.0));
        if let Some((old_sync, old_blank)) = &mut self.levels {
            let limit = LEVEL_OUTLIER * (*old_blank - *old_sync);
            if (sync - *old_sync).abs() < limit && (blank - *old_blank).abs() < limit {
                *old_sync += LEVEL_RATE * (sync - *old_sync);
                *old_blank += LEVEL_RATE * (blank - *old_blank);
                self.outliers = 0;
            } else if blank - sync > 0.5 * (*old_blank - *old_sync) {
                self.outliers += 1;
                if self.outliers > MAX_OUTLIERS {
                    (*old_sync, *old_blank) = (sync, blank);
                    self.outliers = 0;
                }
            }
        }
        let threshold = self.threshold();
        let a = (start.round() as u64 - self.base) as usize;
        let low = self.video[a..a + self.period as usize]
            .iter()
            .filter(|&&value| value < threshold)
            .count() as f64;
        if low > samples(18.0) {
            self.vertical += 1;
            return true;
        }
        let length = self.field_line + self.vertical;
        if self.field_synced && length > self.standard.field_lines + FIELD_SLACK {
            self.field_synced = false;
        }
        if self.vertical >= 2
            && self.field_synced
            && length + FIELD_SLACK < self.standard.field_lines
        {
            self.field_line += self.vertical;
        } else if self.vertical >= 2 {
            let count = self.vertical;
            self.field_synced = true;
            self.vertical = 0;
            self.field_line = 0;
            if self.drawn {
                self.drawn = false;
                self.fields += 1;
                let lines = self.standard.active_lines;
                if !emit(&self.field, lines, self.bottom) {
                    return false;
                }
            }
            self.bottom = count.is_multiple_of(2);
        }
        self.vertical = 0;
        self.field_line += 1;
        let standard = self.standard;
        let line = self.field_line.wrapping_sub(standard.first_active);
        if line < standard.active_lines {
            self.draw(start, line);
        } else {
            self.burst = self.measure_burst(start);
        }
        true
    }

    fn measure_burst(&self, start: f64) -> Complex32 {
        let (_, blank) = self.levels.unwrap();
        let omega = TAU * self.standard.subcarrier_hz / RATE;
        let from = (start + samples(5.6)).round() as u64;
        let to = (start + samples(7.6)).round() as u64;
        let mut sum = Complex32::ZERO;
        let mut phasor = Complex32::from_polar(1.0, -((omega * from as f64) % TAU) as f32);
        let step = Complex32::from_polar(1.0, -omega as f32);
        for n in from..to {
            let value = self.video[(n - self.base) as usize] - blank;
            sum += phasor * (2.0 * value);
            phasor *= step;
        }
        sum / (to - from) as f32
    }

    fn draw(&mut self, start: f64, line: usize) {
        let standard = self.standard;
        let (sync, blank) = self.levels.unwrap();
        let scale = (blank - sync) / standard.sync_ire;
        if scale <= 0.0 {
            return;
        }
        let burst = self.measure_burst(start);
        let previous = std::mem::replace(&mut self.burst, burst);
        let colour = burst.norm() / scale > 4.0;
        let (rotation, switch) = if standard.pal {
            let delta = (burst * previous.conj()).arg();
            if delta > 0.0 {
                (burst.arg() - FRAC_PI_4, -1.0)
            } else {
                (burst.arg() + FRAC_PI_4, 1.0)
            }
        } else {
            (burst.arg(), 1.0)
        };
        let rotation = Complex32::from_polar(
            standard.burst_ire / burst.norm().max(1e-12),
            FRAC_PI_2 - rotation,
        );
        let omega = TAU * standard.subcarrier_hz / RATE;
        let first = (start + samples(standard.active_start_us - 1.0)).round() as u64;
        let last =
            (start + samples(standard.active_start_us + standard.active_us + 1.0)).round() as u64;
        let count = (last - first) as usize;
        self.chroma.resize(count, Complex32::ZERO);
        self.carrier.resize(count, Complex32::ZERO);
        let start_phasor = Complex32::from_polar(1.0, -((omega * first as f64) % TAU) as f32);
        let step = Complex32::from_polar(1.0, -omega as f32);
        let mut advance = Complex32::ONE;
        let mut lanes = [start_phasor; LANES];
        for lane in &mut lanes {
            *lane = start_phasor * advance;
            advance *= step;
        }
        let video = &self.video[(first - self.base) as usize..][..count];
        for ((chroma, carrier), video) in self
            .chroma
            .chunks_mut(LANES)
            .zip(self.carrier.chunks_mut(LANES))
            .zip(video.chunks(LANES))
        {
            for (((chroma, carrier), &value), phasor) in chroma
                .iter_mut()
                .zip(carrier.iter_mut())
                .zip(video)
                .zip(&mut lanes)
            {
                *chroma = *phasor * (2.0 * (value - blank));
                *carrier = phasor.conj();
                *phasor *= advance;
            }
        }
        let length = (CHROMA_CYCLES * RATE / standard.subcarrier_hz).round() as usize;
        let blend = self.colour_line == Some(line.wrapping_sub(1));
        self.colour_line = Some(line);
        box_filter(&self.chroma, &mut self.smooth, length);
        box_filter(&self.smooth, &mut self.chroma, length);
        let pixel_step = samples(standard.active_us) / WIDTH as f64;
        let origin = start + samples(standard.active_start_us);
        for x in 0..WIDTH {
            let t = origin + (x as f64 + 0.5) * pixel_step;
            let n = (t + 0.5) as u64;
            let c = self.chroma[(n - first) as usize];
            let carrier = self.carrier[(n - first) as usize];
            let luma = (self.at(t) - blank - (c * carrier).re) / scale;
            let current = if colour {
                let c = c * rotation;
                (-c.im, c.re * switch)
            } else {
                (0.0, 0.0)
            };
            let previous = std::mem::replace(&mut self.colour[x], current);
            let (u, v) = if blend {
                (
                    0.5 * (current.0 + previous.0),
                    0.5 * (current.1 + previous.1),
                )
            } else {
                current
            };
            let index = line * WIDTH + x;
            self.field[0][index] = luma;
            self.field[1][index] = u;
            self.field[2][index] = v;
        }
        self.drawn = true;
    }
}

fn box_filter(input: &[Complex32], output: &mut Vec<Complex32>, length: usize) {
    output.clear();
    output.resize(input.len(), Complex32::ZERO);
    let half = length / 2;
    let mut sum = Complex32::ZERO;
    let mut count = 0.0;
    for i in 0..input.len() + half {
        if i < input.len() {
            sum += input[i];
            count += 1.0;
        }
        if i >= length {
            sum -= input[i - length];
            count -= 1.0;
        }
        if i >= half {
            output[i - half] = sum / count;
        }
    }
}

#[inline(always)]
fn discriminate(z: Complex32, before: Complex32, step: Complex32) -> f32 {
    let product = z * before.conj() * step;
    angle(product.im, product.re).clamp(-MAX_STEP, MAX_STEP)
}

#[inline(always)]
fn angle(y: f32, x: f32) -> f32 {
    let (ax, ay) = (x.abs(), y.abs());
    let swap = ay > ax;
    let a = if swap { ax / ay } else { ay / ax.max(1e-30) };
    let s = a * a;
    let mut r = ((-0.046_496_47 * s + 0.159_314_22) * s - 0.327_622_76) * s * a + a;
    if swap {
        r = FRAC_PI_2 - r;
    }
    if x < 0.0 {
        r = PI - r;
    }
    if y < 0.0 { -r } else { r }
}

fn envelope(iq: &[Complex32]) -> (f32, f32) {
    const LANES: usize = 4;
    let (mut m2, mut m4) = ([0.0f64; LANES], [0.0f64; LANES]);
    let chunks = iq.chunks_exact(LANES);
    let tail = chunks.remainder();
    for chunk in chunks {
        for ((m2, m4), z) in m2.iter_mut().zip(&mut m4).zip(chunk) {
            let p = f64::from(z.norm_sqr());
            *m2 += p;
            *m4 += p * p;
        }
    }
    for (z, (m2, m4)) in tail.iter().zip(m2.iter_mut().zip(&mut m4)) {
        let p = f64::from(z.norm_sqr());
        *m2 += p;
        *m4 += p * p;
    }
    let (m2, m4): (f64, f64) = (m2.iter().sum(), m4.iter().sum());
    let n = iq.len().max(1) as f64;
    let (m2, m4) = (m2 / n, m4 / n);
    let signal = (2.0 * m2 * m2 - m4).max(0.0).sqrt();
    (
        signal as f32,
        (m2 - signal).max(1e-3 * m2).max(1e-12) as f32,
    )
}

struct Antenna {
    dc: Complex32,
    iq: Vec<Complex32>,
    signal: f32,
    noise: f32,
    align: Complex32,
}

impl Antenna {
    fn snr_db(&self) -> f32 {
        10.0 * (self.signal / self.noise).max(1e-6).log10()
    }
}

fn combine(antennas: &mut [Antenna], reference: usize, output: &mut Vec<Complex32>) {
    let gains: Vec<f32> = antennas
        .iter()
        .map(|antenna| antenna.signal.sqrt() / antenna.noise)
        .collect();
    let total: f32 = gains
        .iter()
        .zip(antennas.iter())
        .map(|(gain, antenna)| gain * antenna.signal.sqrt())
        .sum();
    let weights: Vec<f32> = gains.iter().map(|gain| gain / total.max(1e-20)).collect();
    let length = antennas[reference].iq.len();
    output.clear();
    output.resize(length, Complex32::ZERO);
    for start in (0..length).step_by(ALIGN_CHUNK) {
        let end = (start + ALIGN_CHUNK).min(length);
        for index in 0..antennas.len() {
            let correlation: Complex32 = antennas[index].iq[start..end]
                .iter()
                .zip(&antennas[reference].iq[start..end])
                .map(|(sample, base)| sample * base.conj())
                .sum();
            let antenna = &mut antennas[index];
            antenna.align += ALIGN_RATE * (correlation / (end - start) as f32 - antenna.align);
            let factor = antenna.align.conj() * (weights[index] / antenna.align.norm().max(1e-20));
            for (out, sample) in output[start..end].iter_mut().zip(&antenna.iq[start..end]) {
                *out += sample * factor;
            }
        }
    }
}

impl Antenna {
    fn convert(&mut self, bytes: &[u8]) {
        self.iq.resize(bytes.len() / 4, Complex32::ZERO);
        let mut sums = [Complex32::ZERO; 8];
        for (index, (z, pair)) in self.iq.iter_mut().zip(bytes.chunks_exact(4)).enumerate() {
            *z = Complex32::new(
                f32::from(i16::from_le_bytes([pair[0], pair[1]])),
                f32::from(i16::from_le_bytes([pair[2], pair[3]])),
            );
            sums[index % 8] += *z;
        }
        let mean = sums.iter().sum::<Complex32>() / self.iq.len().max(1) as f32;
        self.dc += 0.1 * (mean - self.dc);
        for z in &mut self.iq {
            *z -= self.dc;
        }
    }
}

fn decode(
    config: &Config,
    streams: Vec<Receiver<Block<u8>>>,
    spares: Vec<Sender<Vec<u8>>>,
    mut output: Option<impl Write + Send>,
    mut preview: Option<window::Preview>,
    status: &Mutex<String>,
) -> io::Result<()> {
    let mut front = Front::new(config.input_msps, config.offset_hz);
    let mut antennas: Vec<Antenna> = streams
        .iter()
        .map(|_| Antenna {
            dc: Complex32::ZERO,
            iq: Vec::new(),
            signal: 0.0,
            noise: 1.0,
            align: Complex32::ONE,
        })
        .collect();
    let mut reference = 0;
    let mut combined = Vec::new();
    let pal = AtomicBool::new(false);
    let (video_sender, video_receiver) = sync_channel::<(Vec<f32>, String)>(QUEUE);
    let (video_spare_sender, video_spares) = channel::<Vec<f32>>();
    let (field_sender, field_receiver) = sync_channel::<(Planes, usize, bool)>(2);
    let (field_spare_sender, field_spares) = channel::<Planes>();
    thread::scope(|scope| {
        let pal = &pal;
        let lines = scope.spawn(move || {
            let mut decoder = Decoder::new();
            for (video, snrs) in video_receiver {
                let open = decoder.push(&video, |field, lines, bottom| {
                    let mut copy = field_spares
                        .try_recv()
                        .unwrap_or_else(|_| planes(WIDTH * PAL.active_lines));
                    for (to, from) in copy.iter_mut().zip(field) {
                        to.copy_from_slice(from);
                    }
                    field_sender.send((copy, lines, bottom)).is_ok()
                });
                pal.store(decoder.standard.pal, Ordering::Relaxed);
                *status.lock().unwrap() =
                    format!("{} | {snrs} | {} fields", decoder.status(), decoder.fields);
                let _ = video_spare_sender.send(video);
                if !open {
                    break;
                }
            }
            decoder.fields
        });
        let pictures = scope.spawn(move || -> io::Result<()> {
            let mut picture = Picture::new();
            for (field, lines, bottom) in field_receiver {
                let frame = picture.process(&field, lines, bottom);
                if let Some(output) = &mut output {
                    output.write_all(frame)?;
                }
                if let Some(preview) = &mut preview {
                    preview.draw(0, frame);
                    if !preview.show() {
                        break;
                    }
                }
                let _ = field_spare_sender.send(field);
            }
            if let Some(output) = &mut output {
                output.flush()?;
            }
            Ok(())
        });
        loop {
            let mut blocks = Vec::with_capacity(streams.len());
            for stream in &streams {
                match stream.recv() {
                    Ok(block) => blocks.push(block),
                    Err(_) => break,
                }
            }
            if blocks.len() < streams.len() {
                break;
            }
            for (antenna, block) in antennas.iter_mut().zip(&blocks) {
                antenna.convert(&block.data);
                let (signal, noise) = envelope(&antenna.iq);
                if antenna.signal == 0.0 {
                    (antenna.signal, antenna.noise) = (signal, noise);
                }
                antenna.signal += 0.3 * (signal - antenna.signal);
                antenna.noise += 0.3 * (noise - antenna.noise);
            }
            let best = (0..antennas.len())
                .max_by(|&a, &b| antennas[a].snr_db().total_cmp(&antennas[b].snr_db()))
                .unwrap();
            if antennas[best].snr_db() > antennas[reference].snr_db() + REFERENCE_DB {
                reference = best;
            }
            combine(&mut antennas, reference, &mut combined);
            let video_hz = if pal.load(Ordering::Relaxed) {
                PAL.video_hz
            } else {
                NTSC.video_hz
            };
            let mut video = video_spares.try_recv().unwrap_or_default();
            video.clear();
            front.push(&combined, video_hz, &mut video);
            let snrs: Vec<String> = antennas
                .iter()
                .zip(["A", "B"])
                .map(|(antenna, name)| format!("{name} {:.1} dB", antenna.snr_db()))
                .collect();
            for (block, spare) in blocks.into_iter().zip(&spares) {
                let _ = spare.send(block.data);
            }
            if video_sender.send((video, snrs.join(" "))).is_err() {
                break;
            }
        }
        drop(video_sender);
        let fields = lines.join().expect("analog line thread panicked");
        let shown = pictures.join().expect("analog picture thread panicked");
        eprintln!("{}", status.lock().unwrap());
        shown?;
        if fields == 0 {
            return Err(io::Error::other("no analog fields decoded"));
        }
        Ok(())
    })
}

pub fn receive(
    config: &Config,
    mut input: impl Read,
    mut antenna_b: Option<impl Read>,
    output: Option<impl Write + Send>,
) -> io::Result<()> {
    let antennas = 1 + usize::from(antenna_b.is_some());
    eprintln!(
        "analog, {} MS/s, offset {:.0} Hz, {antennas} antenna(s)",
        config.input_msps, config.offset_hz
    );
    let status = Mutex::new(String::from("analog searching"));
    thread::scope(|scope| {
        let status = &status;
        let (preview, shown) = if config.window {
            let (preview, display) = window::open(WIDTH, HEIGHT, 1);
            let shown = scope.spawn(move || display.run(|| status.lock().unwrap().clone()));
            (Some(preview), Some(shown))
        } else {
            (None, None)
        };
        let mut senders = Vec::new();
        let mut receivers = Vec::new();
        let mut spare_senders = Vec::new();
        let mut spares = Vec::new();
        for _ in 0..antennas {
            let (sender, receiver) = sync_channel::<Block<u8>>(QUEUE);
            let (spare_sender, spare) = channel::<Vec<u8>>();
            senders.push(sender);
            receivers.push(receiver);
            spare_senders.push(spare_sender);
            spares.push(spare);
        }
        let decoded =
            scope.spawn(move || decode(config, receivers, spare_senders, output, preview, status));
        let (recorder_senders, recorders) = recorders(scope, config, antennas)?;
        let read = read_blocks(
            config,
            &mut input,
            antenna_b.as_mut(),
            &senders,
            &spares,
            recorder_senders,
        );
        drop(senders);
        let recorded = recorders
            .into_iter()
            .try_for_each(|recorder| recorder.join().expect("recording thread panicked"));
        let decoded = decoded.join().expect("analog thread panicked");
        let shown = shown.map_or(Ok(()), |shown| {
            shown.join().expect("window thread panicked")
        });
        read.and(recorded).and(decoded).and(shown)
    })
}
