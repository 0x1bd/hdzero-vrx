use std::f64::consts::{PI, TAU};
use std::io;
use std::sync::Arc;

use rustfft::{Fft, FftPlanner, num_complex::Complex32};

use super::Layout;
pub use super::encoder::{Picture, encode};
use super::tables::{DATA_CARRIERS, DATA_MASKS, PILOT_SIGNS, PILOTS};

pub const OUTPUT_HZ: f64 = 40e6;
const OFDM_HZ: f64 = 27e6;
const N: usize = 1024;
const CP: usize = 32;
const FRAME: usize = 426;
const LONG_EVERY: u64 = 7;
const HEADER_END: usize = 19;
const TAIL_SYMBOL: usize = 2;
const ODD_SYMBOL: usize = 23;
const PHASES: usize = 512;
const TAPS: usize = 32;
const SCATTERED: f32 = 4.0 / 3.0;
const LONGEST_ECHO: usize = 16;
const FLUTTER_PATHS: usize = 16;
const FLUTTER_K: f64 = 1.0;
const SATURATION: f64 = 0.73 * 2048.0;
const NOTCH_DEPTH: f64 = 0.645;
const NOTCH_HZ: f64 = 36e3;

#[derive(Clone, Copy)]
pub struct Fade {
    pub start_s: f64,
    pub duration_s: f64,
    pub depth: f64,
}

pub struct Options {
    pub snr_db: f64,
    pub offset_hz: f64,
    pub clock_ppm: f64,
    pub level: f64,
    pub fades: Vec<Fade>,
    pub first_frame: u64,
    pub seed: u64,
    pub antennas: Vec<Antenna>,
    pub leak_hz: Option<f64>,
}

#[derive(Clone)]
pub struct Echo {
    pub delay: usize,
    pub gain: f64,
    pub doppler_hz: f64,
    pub phase: f64,
}

#[derive(Clone)]
pub struct Antenna {
    pub snr_db: f64,
    pub swing_db: f64,
    pub flutter_hz: f64,
    pub fades: Vec<Fade>,
    pub echoes: Vec<Echo>,
    pub seed: u64,
}

struct Channel {
    antenna: Antenna,
    rng: Rng,
    sigma: f64,
    scale: f64,
    fade: usize,
    gain: f64,
    swing: [f64; 3],
    paths: Vec<(f64, f64)>,
    turns: Vec<(f64, f64)>,
    history: [(f64, f64); LONGEST_ECHO + 1],
    notch: Option<Notch>,
}

struct Notch {
    step: (f64, f64),
    turn: (f64, f64),
    mean: (f64, f64),
    count: u32,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            snr_db: 30.0,
            offset_hz: -1.98e6,
            clock_ppm: 0.0,
            level: 150.0,
            fades: Vec::new(),
            first_frame: 0,
            seed: 1,
            antennas: Vec::new(),
            leak_hz: None,
        }
    }
}

pub fn random_antennas(
    seed: u64,
    count: usize,
    snr_db: f64,
    fade_rate: f64,
    seconds: f64,
    echoes: usize,
) -> Vec<Antenna> {
    let mut rng = Rng::new(seed ^ 0xa27e_77a5);
    (0..count as u64)
        .map(|antenna| Antenna {
            snr_db,
            swing_db: 0.0,
            flutter_hz: 0.0,
            fades: random_fades(
                seed.wrapping_add(7919 * antenna),
                seconds,
                fade_rate,
                3e-3,
                20.0,
            ),
            echoes: (0..echoes)
                .map(|_| Echo {
                    delay: 2 + (rng.next() % 9) as usize,
                    gain: 0.3 + 0.6 * rng.uniform(),
                    doppler_hz: (30.0 + 270.0 * rng.uniform())
                        * if rng.next() & 1 == 0 { 1.0 } else { -1.0 },
                    phase: TAU * rng.uniform(),
                })
                .collect(),
            seed: seed.wrapping_add(104_729 * (antenna + 1)),
        })
        .collect()
}

pub fn random_fades(
    seed: u64,
    seconds: f64,
    rate: f64,
    duration_s: f64,
    depth_db: f64,
) -> Vec<Fade> {
    let mut rng = Rng::new(seed ^ 0x5eed_fade);
    let mut fades = Vec::new();
    if rate <= 0.0 {
        return fades;
    }
    let mut at = 0.0;
    loop {
        at += -(1.0 - rng.uniform()).ln() / rate;
        if at >= seconds {
            return fades;
        }
        fades.push(Fade {
            start_s: at,
            duration_s,
            depth: 10f64.powf(-depth_db / 20.0),
        });
        at += duration_s;
    }
}

pub fn random_surges(seed: u64, seconds: f64, rate: f64) -> Vec<Fade> {
    let mut rng = Rng::new(seed ^ 0x5096_e5ee);
    let mut surges = Vec::new();
    if rate <= 0.0 {
        return surges;
    }
    let mut at = 0.0;
    loop {
        at += -(1.0 - rng.uniform()).ln() / rate;
        if at >= seconds {
            return surges;
        }
        let duration_s = 0.05 + 0.2 * rng.uniform();
        surges.push(Fade {
            start_s: at,
            duration_s,
            depth: 10f64.powf((10.0 + 7.0 * rng.uniform()) / 20.0),
        });
        at += duration_s;
    }
}

pub fn merge_fades(mut fades: Vec<Fade>, extra: &[Fade]) -> Vec<Fade> {
    fades.extend_from_slice(extra);
    fades.sort_by(|a, b| a.start_s.total_cmp(&b.start_s));
    fades
}

pub struct Transmitter<S> {
    layout: Layout,
    options: Options,
    source: S,
    rng: Rng,
    ifft: Arc<dyn Fft<f32>>,
    taps: Vec<f32>,
    channels: Vec<Channel>,
    step: f64,
    input: Vec<Complex32>,
    input_base: i64,
    produced: u64,
    oscillator: (f64, f64),
    symbol: u64,
    frame: u64,
    frame_symbol: usize,
    picture: Picture,
    cells: Vec<u8>,
    sent: usize,
}

impl<S: FnMut(u64, &mut Picture) -> io::Result<()>> Transmitter<S> {
    pub fn new(layout: Layout, options: Options, source: S) -> Self {
        assert!(
            layout.ofdm_msps == 27 && layout.luma_cells == 22 && layout.width == 960,
            "the synthetic VTX sends 720p60 only"
        );
        let mut taps = vec![0.0f32; (PHASES + 1) * TAPS];
        let (beta, half) = (5.65, TAPS as f64 / 2.0);
        for (phase, taps) in taps.chunks_exact_mut(TAPS).enumerate() {
            let mut sum = 0.0;
            for (tap, value) in taps.iter_mut().enumerate() {
                let u = (tap as f64 - (half - 1.0)) - phase as f64 / PHASES as f64;
                let sinc = if u.abs() < 1e-12 {
                    1.0
                } else {
                    (PI * u).sin() / (PI * u)
                };
                let r = u / half;
                let window = if r.abs() >= 1.0 {
                    0.0
                } else {
                    bessel(beta * (1.0 - r * r).sqrt()) / bessel(beta)
                };
                *value = (sinc * window) as f32;
                sum += f64::from(*value);
            }
            taps.iter_mut().for_each(|value| *value /= sum as f32);
        }
        let band = 889.0 * OFDM_HZ / N as f64;
        let antennas = if options.antennas.is_empty() {
            vec![Antenna {
                snr_db: options.snr_db,
                swing_db: 0.0,
                flutter_hz: 0.0,
                fades: options.fades.clone(),
                echoes: Vec::new(),
                seed: options.seed,
            }]
        } else {
            options.antennas.clone()
        };
        let channels = antennas
            .into_iter()
            .map(|antenna| Channel {
                rng: Rng::new(antenna.seed ^ 0x0c4a_77e1),
                sigma: options.level
                    * (OUTPUT_HZ / band / 10f64.powf(antenna.snr_db / 10.0) / 2.0).sqrt(),
                scale: (1.0 + antenna.echoes.iter().map(|e| e.gain * e.gain).sum::<f64>())
                    .sqrt()
                    .recip(),
                fade: 0,
                gain: 1.0,
                swing: {
                    let mut rng = Rng::new(antenna.seed ^ 0x5714_6e3d);
                    std::array::from_fn(|_| TAU * rng.uniform())
                },
                paths: {
                    let mut rng = Rng::new(antenna.seed ^ 0xf1a7_7e55);
                    (0..FLUTTER_PATHS)
                        .map(|_| {
                            let angle = TAU * rng.uniform();
                            (antenna.flutter_hz * angle.cos(), TAU * rng.uniform())
                        })
                        .collect()
                },
                turns: vec![(0.0, 0.0); antenna.echoes.len()],
                history: [(0.0, 0.0); LONGEST_ECHO + 1],
                notch: options.leak_hz.map(|hz| {
                    let w = TAU * hz / OUTPUT_HZ;
                    Notch {
                        step: (w.cos(), w.sin()),
                        turn: (1.0, 0.0),
                        mean: (0.0, 0.0),
                        count: 0,
                    }
                }),
                antenna,
            })
            .collect();
        let step = OFDM_HZ / OUTPUT_HZ * (1.0 - options.clock_ppm * 1e-6);
        Self {
            layout,
            rng: Rng::new(options.seed),
            frame: options.first_frame,
            options,
            source,
            ifft: FftPlanner::new().plan_fft_inverse(N),
            taps,
            channels,
            step,
            input: vec![Complex32::ZERO; TAPS / 2 - 1],
            input_base: -(TAPS as i64 / 2 - 1),
            produced: 0,
            oscillator: (1.0, 0.0),
            symbol: 0,
            frame_symbol: 0,
            picture: Picture::new(layout),
            cells: Vec::new(),
            sent: 0,
        }
    }

    pub fn fill(&mut self, out: &mut [i16]) -> io::Result<()> {
        self.fill_antennas(&mut [out])
    }

    pub fn fill_antennas(&mut self, outs: &mut [&mut [i16]]) -> io::Result<()> {
        assert_eq!(outs.len(), self.channels.len(), "one output per antenna");
        let pairs = outs.iter().map(|out| out.len() / 2).min().unwrap_or(0);
        let w = TAU * self.options.offset_hz / OUTPUT_HZ;
        let (step_re, step_im) = (w.cos(), w.sin());
        let quantize = |value: f64| ((value.round().clamp(-2047.0, 2047.0)) as i16) * 16;
        for index in 0..pairs {
            let k = self.produced;
            if k.is_multiple_of(4096) {
                let phase = (w * k as f64).rem_euclid(TAU);
                self.oscillator = (phase.cos(), phase.sin());
            }
            if k.is_multiple_of(256) {
                let t = k as f64 / OUTPUT_HZ;
                for channel in &mut self.channels {
                    channel.update(t);
                }
            }
            let clean = self.clean_sample()?;
            let (re, im) = (f64::from(clean.re), f64::from(clean.im));
            let (c, s) = self.oscillator;
            let sample = (re * c - im * s, re * s + im * c);
            for (channel, out) in self.channels.iter_mut().zip(outs.iter_mut()) {
                let (re, im) = channel.receive(sample);
                out[2 * index] = quantize(re);
                out[2 * index + 1] = quantize(im);
            }
            self.oscillator = (c * step_re - s * step_im, c * step_im + s * step_re);
            self.produced += 1;
        }
        Ok(())
    }

    pub fn position(&self) -> (u64, usize) {
        (self.frame, self.frame_symbol)
    }

    fn clean_sample(&mut self) -> io::Result<Complex32> {
        let place = self.produced as f64 * self.step;
        let base = place.floor();
        let phase = ((place - base) * PHASES as f64).round() as usize;
        let first = base as i64 - (TAPS as i64 / 2 - 1);
        while self.input_base + (self.input.len() as i64) < first + TAPS as i64 {
            self.add_symbol()?;
        }
        if first - self.input_base > 1 << 16 {
            self.input.drain(..(first - self.input_base) as usize);
            self.input_base = first;
        }
        let at = (first - self.input_base) as usize;
        let taps = &self.taps[phase * TAPS..][..TAPS];
        Ok(self.input[at..at + TAPS]
            .iter()
            .zip(taps)
            .map(|(&sample, &tap)| sample * tap)
            .sum())
    }

    fn carries_cells(&self) -> bool {
        match self.frame_symbol {
            symbol if symbol <= TAIL_SYMBOL => symbol == TAIL_SYMBOL,
            symbol => (HEADER_END..FRAME).contains(&symbol) && symbol != ODD_SYMBOL,
        }
    }

    fn add_symbol(&mut self) -> io::Result<()> {
        if self.frame_symbol == HEADER_END {
            (self.source)(self.frame, &mut self.picture)?;
            encode(self.layout, &self.picture, &mut self.cells);
            self.sent = 0;
        }
        let cells = self.carries_cells();
        let phase = ((4 - self.symbol % 4) % 4) as usize;
        let mut spectrum = [Complex32::ZERO; N];
        let mut used = 0;
        for k in -444i16..=444 {
            if (-8..=3).contains(&k) {
                continue;
            }
            let value = if let Ok(pilot) = PILOTS.binary_search(&k) {
                Complex32::new(f32::from(PILOT_SIGNS[pilot]) * SCATTERED, 0.0)
            } else if k.rem_euclid(8) == 4 && ((k + 444) / 8) as usize % 4 == phase {
                Complex32::new(
                    if self.rng.next() & 1 == 0 {
                        SCATTERED
                    } else {
                        -SCATTERED
                    },
                    0.0,
                )
            } else {
                let random = (self.rng.next() & 15) as u8;
                if !cells && k.abs() >= 12 {
                    axis(random)
                } else {
                    qam(random)
                }
            };
            spectrum[bin(k)] = value;
            used += 1;
        }
        if cells {
            for (&k, &mask) in DATA_CARRIERS[phase].iter().zip(DATA_MASKS[phase]) {
                let cell = match self.cells.get(self.sent) {
                    Some(&cell) => {
                        self.sent += 1;
                        cell
                    }
                    None => (self.rng.next() & 15) as u8,
                };
                spectrum[bin(k)] = qam(cell ^ mask);
            }
        }
        self.ifft.process(&mut spectrum);
        let scattered = 28.0 * (SCATTERED * SCATTERED - 1.0);
        let gain = (self.options.level / (f64::from(used) + f64::from(scattered)).sqrt()) as f32;
        self.input.extend(
            spectrum[N - CP..]
                .iter()
                .chain(&spectrum)
                .map(|&x| x * gain),
        );
        self.symbol += 1;
        self.frame_symbol += 1;
        let length = FRAME + usize::from(self.frame % LONG_EVERY == LONG_EVERY - 1);
        if self.frame_symbol == length {
            self.frame_symbol = 0;
            self.frame += 1;
        }
        Ok(())
    }
}

impl Channel {
    fn update(&mut self, t: f64) {
        const EDGE_S: f64 = 50e-6;
        let fades = &self.antenna.fades;
        while self.fade < fades.len()
            && fades[self.fade].start_s + fades[self.fade].duration_s + EDGE_S < t
        {
            self.fade += 1;
        }
        self.gain = match fades.get(self.fade) {
            None => 1.0,
            Some(fade) => {
                let into = t - fade.start_s;
                let shape = if into <= -EDGE_S || into >= fade.duration_s + EDGE_S {
                    0.0
                } else if into < 0.0 {
                    0.5 + 0.5 * (PI * into / EDGE_S).cos()
                } else if into > fade.duration_s {
                    0.5 + 0.5 * (PI * (into - fade.duration_s) / EDGE_S).cos()
                } else {
                    1.0
                };
                1.0 - (1.0 - fade.depth) * shape
            }
        } * self.scale;
        if self.antenna.swing_db != 0.0 {
            let level = [(0.5, 7.0), (0.3, 2.9), (0.2, 1.3)]
                .iter()
                .zip(self.swing)
                .map(|(&(weight, period), phase)| weight * (TAU * t / period + phase).sin())
                .sum::<f64>();
            self.gain *= 10f64.powf(level * self.antenna.swing_db / 20.0);
        }
        if self.antenna.flutter_hz != 0.0 {
            let (re, im) = self.paths.iter().fold((0.0, 0.0), |(re, im), &(hz, phase)| {
                let angle = TAU * hz * t + phase;
                (re + angle.cos(), im + angle.sin())
            });
            let spread = (FLUTTER_PATHS as f64 * (FLUTTER_K + 1.0)).sqrt().recip();
            let direct = (FLUTTER_K / (FLUTTER_K + 1.0)).sqrt();
            self.gain *= (direct + re * spread).hypot(im * spread);
        }
        for (turn, echo) in self.turns.iter_mut().zip(&self.antenna.echoes) {
            let angle = echo.phase + TAU * echo.doppler_hz * t;
            *turn = (
                self.gain * echo.gain * angle.cos(),
                self.gain * echo.gain * angle.sin(),
            );
        }
    }

    fn receive(&mut self, sample: (f64, f64)) -> (f64, f64) {
        self.history.copy_within(..LONGEST_ECHO, 1);
        self.history[0] = sample;
        let (mut re, mut im) = (self.gain * sample.0, self.gain * sample.1);
        for (&(c, s), echo) in self.turns.iter().zip(&self.antenna.echoes) {
            let (a, b) = self.history[echo.delay.min(LONGEST_ECHO)];
            re += a * c - b * s;
            im += a * s + b * c;
        }
        let amplitude = (re * re + im * im).sqrt() / SATURATION;
        let squeeze = (1.0 + amplitude.powi(4)).powf(-0.25);
        (re, im) = (re * squeeze, im * squeeze);
        if let Some(notch) = &mut self.notch {
            (re, im) = notch.apply(re, im);
        }
        let (noise_re, noise_im) = self.rng.gaussian_pair();
        (re + noise_re * self.sigma, im + noise_im * self.sigma)
    }
}

impl Notch {
    fn apply(&mut self, re: f64, im: f64) -> (f64, f64) {
        let rate = TAU * NOTCH_HZ / OUTPUT_HZ;
        let (c, s) = self.turn;
        let (base_re, base_im) = (re * c + im * s, im * c - re * s);
        self.mean.0 += rate * (base_re - self.mean.0);
        self.mean.1 += rate * (base_im - self.mean.1);
        let (m_re, m_im) = self.mean;
        let out = (
            re - NOTCH_DEPTH * (m_re * c - m_im * s),
            im - NOTCH_DEPTH * (m_re * s + m_im * c),
        );
        let (step_re, step_im) = self.step;
        self.turn = (c * step_re - s * step_im, c * step_im + s * step_re);
        self.count += 1;
        if self.count == 4096 {
            self.count = 0;
            let length = (self.turn.0 * self.turn.0 + self.turn.1 * self.turn.1).sqrt();
            self.turn = (self.turn.0 / length, self.turn.1 / length);
        }
        out
    }
}

fn qam(bits: u8) -> Complex32 {
    let re = if bits & 4 != 0 { 0.894 } else { 0.447 };
    let im = if bits & 8 != 0 { 0.894 } else { 0.447 };
    Complex32::new(
        if bits & 1 != 0 { re } else { -re },
        if bits & 2 != 0 { im } else { -im },
    )
}

fn axis(bits: u8) -> Complex32 {
    let magnitude = 0.894 * std::f32::consts::SQRT_2;
    match bits & 3 {
        0 => Complex32::new(magnitude, 0.0),
        1 => Complex32::new(0.0, magnitude),
        2 => Complex32::new(-magnitude, 0.0),
        _ => Complex32::new(0.0, -magnitude),
    }
}

fn bin(k: i16) -> usize {
    ((k + 1) as usize) & (N - 1)
}

fn bessel(x: f64) -> f64 {
    let (mut sum, mut term) = (1.0, 1.0);
    for k in 1..30 {
        term *= (x / (2 * k) as f64).powi(2);
        sum += term;
    }
    sum
}

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn gaussian_pair(&mut self) -> (f64, f64) {
        let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        let angle = TAU * self.uniform();
        (radius * angle.cos(), radius * angle.sin())
    }
}

#[cfg(test)]
mod tests;
