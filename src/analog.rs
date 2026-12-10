use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};
use std::f64::consts::TAU;
use std::io::{self, Read, Write};
use std::sync::Mutex;
use std::sync::mpsc::{Receiver, Sender, channel, sync_channel};
use std::thread;

use rustfft::num_complex::Complex32;

use crate::cli::Config;
use crate::{Block, QUEUE, read_blocks, recorders, window};

pub const WIDTH: usize = 720;
pub const HEIGHT: usize = 576;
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
            for (k, &tap) in self.taps.iter().enumerate() {
                for (y, &x) in out.iter_mut().zip(&self.buffer[from + k..]) {
                    *y += tap * x;
                }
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

pub struct Decoder {
    decimate: bool,
    held: Option<f32>,
    mixer: Complex32,
    step: Complex32,
    last: Complex32,
    previous: f32,
    power: f32,
    lowpass: Fir,
    lowpass_hz: f64,
    raw: Vec<f32>,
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
    frame: Vec<u8>,
    pub fields: u64,
}

impl Decoder {
    pub fn new(msps: u32, offset_hz: f64) -> Self {
        let input_rate = f64::from(msps) * 1e6;
        let step = -TAU * offset_hz / input_rate;
        Self {
            decimate: msps == 40,
            held: None,
            mixer: Complex32::ONE,
            step: Complex32::from_polar(1.0, step as f32),
            last: Complex32::ONE,
            previous: 0.0,
            power: 0.0,
            lowpass: Fir::new(NTSC.video_hz, RATE, VIDEO_TAPS),
            lowpass_hz: NTSC.video_hz,
            raw: Vec::new(),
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
            frame: vec![0; WIDTH * HEIGHT * 4],
            fields: 0,
        }
    }

    pub fn status(&self) -> String {
        match self.next {
            Some(_) => format!("analog {} locked", self.standard.name),
            None => "analog searching".into(),
        }
    }

    pub fn push(&mut self, iq: &[Complex32], mut emit: impl FnMut(&[u8]) -> bool) -> bool {
        if self.lowpass_hz != self.standard.video_hz {
            self.lowpass_hz = self.standard.video_hz;
            self.lowpass.taps = lowpass(self.lowpass_hz, RATE, VIDEO_TAPS);
        }
        self.raw.clear();
        for &sample in iq {
            let z = sample * self.mixer;
            self.mixer *= self.step;
            let product = z * self.last.conj();
            self.last = z;
            let strength = z.norm_sqr();
            self.power += POWER_RATE * (strength - self.power);
            let mut value = if strength < CLICK * self.power {
                self.previous
            } else {
                angle(product.im, product.re).clamp(-MAX_STEP, MAX_STEP)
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
            self.raw.push(value);
        }
        self.mixer /= self.mixer.norm();
        self.lowpass.run(self.raw.iter().copied(), &mut self.video);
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
        let index = place.floor() as usize;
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

    fn run(&mut self, emit: &mut impl FnMut(&[u8]) -> bool) -> bool {
        if self.next.is_none()
            && self.end() >= self.surveyed + LEVEL_WINDOW as u64
            && self.video.len() >= LEVEL_WINDOW
        {
            self.surveyed = self.end();
            let mut sorted: Vec<f32> = self.video[self.video.len() - LEVEL_WINDOW..]
                .iter()
                .step_by(4)
                .copied()
                .collect();
            sorted.sort_unstable_by(f32::total_cmp);
            let low = sorted[sorted.len() / 100];
            let high = sorted[sorted.len() * 99 / 100];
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

    fn line(&mut self, start: f64, emit: &mut impl FnMut(&[u8]) -> bool) -> bool {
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
            self.field_synced = true;
            self.vertical = 0;
            self.field_line = 0;
            if self.drawn {
                self.drawn = false;
                self.fields += 1;
                if !emit(&self.frame) {
                    return false;
                }
            }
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
        self.chroma.clear();
        self.carrier.clear();
        let mut phasor = Complex32::from_polar(1.0, -((omega * first as f64) % TAU) as f32);
        let step = Complex32::from_polar(1.0, -omega as f32);
        for n in first..last {
            let value = self.video[(n - self.base) as usize] - blank;
            self.chroma.push(phasor * (2.0 * value));
            self.carrier.push(phasor.conj());
            phasor *= step;
        }
        let length = (CHROMA_CYCLES * RATE / standard.subcarrier_hz).round() as usize;
        let blend = self.colour_line == Some(line.wrapping_sub(1));
        self.colour_line = Some(line);
        box_filter(&self.chroma, &mut self.smooth, length);
        box_filter(&self.smooth, &mut self.chroma, length);
        let row = line * HEIGHT / standard.active_lines;
        let rows = (line + 1) * HEIGHT / standard.active_lines - row;
        let pixel_step = samples(standard.active_us) / WIDTH as f64;
        let origin = start + samples(standard.active_start_us);
        for x in 0..WIDTH {
            let t = origin + (x as f64 + 0.5) * pixel_step;
            let n = t.round() as u64;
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
            let pixel = [
                luma + 1.140 * v,
                luma - 0.395 * u - 0.581 * v,
                luma + 2.032 * u,
            ];
            let offset = (row * WIDTH + x) * 4;
            for (out, value) in self.frame[offset..offset + 3].iter_mut().zip(pixel) {
                *out = (value * 2.55).clamp(0.0, 255.0) as u8;
            }
        }
        let (top, rest) = self.frame.split_at_mut((row + 1) * WIDTH * 4);
        let source = &top[row * WIDTH * 4..];
        for copy in rest.chunks_exact_mut(WIDTH * 4).take(rows - 1) {
            copy.copy_from_slice(source);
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
    let (mut m2, mut m4) = (0.0f64, 0.0f64);
    for z in iq {
        let p = f64::from(z.norm_sqr());
        m2 += p;
        m4 += p * p;
    }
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
        self.iq.clear();
        self.iq.extend(bytes.chunks_exact(4).map(|pair| {
            Complex32::new(
                f32::from(i16::from_le_bytes([pair[0], pair[1]])),
                f32::from(i16::from_le_bytes([pair[2], pair[3]])),
            )
        }));
        let mean = self.iq.iter().sum::<Complex32>() / self.iq.len().max(1) as f32;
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
    mut output: Option<impl Write>,
    mut preview: Option<window::Preview>,
    status: &Mutex<String>,
) -> io::Result<()> {
    let mut decoder = Decoder::new(config.input_msps, config.offset_hz);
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
    let mut failure = None;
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
        let open = decoder.push(&combined, |frame| {
            if let Some(output) = &mut output
                && let Err(error) = output.write_all(frame)
            {
                failure = Some(error);
                return false;
            }
            match &mut preview {
                Some(preview) => {
                    preview.draw(0, frame);
                    preview.show()
                }
                None => true,
            }
        });
        let snrs: Vec<String> = antennas
            .iter()
            .zip(["A", "B"])
            .map(|(antenna, name)| format!("{name} {:.1} dB", antenna.snr_db()))
            .collect();
        *status.lock().unwrap() = format!(
            "{} | {} | {} fields",
            decoder.status(),
            snrs.join(" "),
            decoder.fields
        );
        for (block, spare) in blocks.into_iter().zip(&spares) {
            let _ = spare.send(block.data);
        }
        if let Some(error) = failure {
            return Err(error);
        }
        if !open {
            break;
        }
    }
    eprintln!("{}", status.lock().unwrap());
    if let Some(output) = &mut output {
        output.flush()?;
    }
    if decoder.fields == 0 {
        return Err(io::Error::other("no analog fields decoded"));
    }
    Ok(())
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
