use std::f32::consts::TAU;
use std::ops::Range;
use std::sync::Arc;

use rustfft::{Fft, FftPlanner, num_complex::Complex32};

use super::Layout;
use super::tables::{DATA_CARRIERS, DATA_MASKS, PILOT_SIGNS, PILOTS};

const N: usize = 1024;
const CP: usize = 32;
const T: usize = N + CP;
const ACQUIRE_SYMBOLS: usize = 96;
const ACQUIRE_SAMPLES: usize = ACQUIRE_SYMBOLS * T + N + CP;
const BACK: usize = 6;
const FIRST_CARRIER: i16 = -444;
const CARRIERS: usize = 889;

struct DataCarrier {
    bin: usize,
    pilot: usize,
    fraction: f32,
    window: Complex32,
}

pub struct PictureUpdate {
    pub rows: Range<usize>,
    pub completed: Option<(u64, u64)>,
}

struct PictureAssembly {
    symbol: u64,
    first_sample: u64,
    rows: usize,
}

pub struct Demodulator {
    fft: Arc<dyn Fft<f32>>,
    fft_scratch: Vec<Complex32>,
    bins: [Complex32; N],
    pilot_windows: [Complex32; PILOTS.len()],
    carriers: [Vec<DataCarrier>; 4],
    equalized: Vec<Complex32>,
    samples: Vec<Complex32>,
    sample_base: u64,
    cursor: usize,
    timing: Option<Timing>,
    layout: Layout,
    cells: Vec<u8>,
    frame: Option<PictureAssembly>,
    special_run: u8,
    power: f32,
    evm: f32,
    dropped: u64,
}

struct Timing {
    cfo: f32,
    symbol: u64,
    phase: Option<usize>,
    phase_votes: [u8; 4],
    invalid: usize,
}

impl Demodulator {
    pub fn new(layout: Layout) -> Self {
        let fft = FftPlanner::new().plan_fft_forward(N);
        Self {
            fft_scratch: vec![Complex32::ZERO; fft.get_inplace_scratch_len()],
            fft,
            bins: [Complex32::ZERO; N],
            pilot_windows: PILOTS.map(window),
            carriers: std::array::from_fn(|phase| {
                DATA_CARRIERS[phase]
                    .iter()
                    .map(|&k| {
                        let right = PILOTS
                            .partition_point(|&pilot| pilot < k)
                            .clamp(1, PILOTS.len() - 1);
                        let pilot = right - 1;
                        DataCarrier {
                            bin: bin(k),
                            pilot,
                            fraction: (k - PILOTS[pilot]) as f32
                                / (PILOTS[right] - PILOTS[pilot]) as f32,
                            window: window(k),
                        }
                    })
                    .collect()
            }),
            equalized: vec![
                Complex32::ZERO;
                DATA_CARRIERS
                    .iter()
                    .map(|carriers| carriers.len())
                    .max()
                    .unwrap()
            ],
            samples: Vec::with_capacity(2 * ACQUIRE_SAMPLES),
            sample_base: 0,
            cursor: 0,
            timing: None,
            layout,
            cells: Vec::with_capacity(layout.symbol_count * DATA_CARRIERS[0].len()),
            frame: None,
            special_run: 0,
            power: 0.0,
            evm: 0.0,
            dropped: 0,
        }
    }

    pub fn process(
        &mut self,
        samples: &[Complex32],
        mut on_picture: impl FnMut(&[u8], PictureUpdate) -> bool,
    ) {
        self.samples.extend_from_slice(samples);
        loop {
            let ready = self.samples.len() - self.cursor;
            if self.timing.is_none() {
                if ready < ACQUIRE_SAMPLES {
                    break;
                }
                if !self.acquire() {
                    self.cursor += ACQUIRE_SYMBOLS / 2 * T;
                    continue;
                }
            }
            if self.samples.len() - self.cursor < T + 3 {
                break;
            }
            if !self.symbol(&mut on_picture) {
                break;
            }
        }

        if self.cursor >= ACQUIRE_SAMPLES {
            let consumed = self.cursor - 3;
            self.samples.copy_within(consumed.., 0);
            self.samples.truncate(self.samples.len() - consumed);
            self.cursor -= consumed;
            self.sample_base += consumed as u64;
        }
    }

    pub fn status(&self) -> (bool, f32, u64) {
        (
            self.timing
                .as_ref()
                .is_some_and(|timing| timing.phase.is_some()),
            10.0 * self.evm.log10(),
            self.dropped,
        )
    }

    fn transform(&mut self, start: usize, cfo: f32) {
        let increment = Complex32::from_polar(1.0, -cfo);
        let mut oscillator = [Complex32::ONE; 8];
        for i in 1..8 {
            oscillator[i] = oscillator[i - 1] * increment;
        }
        let advance = oscillator[7] * increment;
        for (out, samples) in self
            .bins
            .chunks_exact_mut(8)
            .zip(self.samples[start..start + N].chunks_exact(8))
        {
            for ((out, sample), phase) in out.iter_mut().zip(samples).zip(&mut oscillator) {
                *out = *sample * *phase;
                *phase *= advance;
            }
        }
        self.fft
            .process_with_scratch(&mut self.bins, &mut self.fft_scratch);
    }

    fn acquire(&mut self) -> bool {
        let mut sums = [Complex32::ZERO; T];
        let mut energy = 0.0;
        for i in 0..ACQUIRE_SYMBOLS {
            let at = self.cursor + i * T;
            for (offset, sum) in sums.iter_mut().enumerate() {
                let a = self.samples[at + offset];
                let b = self.samples[at + offset + N];
                *sum += a.conj() * b;
                energy += a.norm_sqr();
            }
        }
        let mut total: Complex32 = sums[..CP].iter().sum();
        let mut best = Complex32::ZERO;
        let mut boundary = 0;
        for i in 0..T {
            if total.norm_sqr() > best.norm_sqr() {
                best = total;
                boundary = i;
            }
            total += sums[(i + CP) % T] - sums[i];
        }
        if best.norm() <= 0.40 * energy * CP as f32 / T as f32 {
            return false;
        }
        let fine = best.arg() / N as f32;
        let start = self.cursor + boundary;
        let mut powers = [0.0; N];
        for i in 0..16 {
            self.transform(start + i * T + CP - BACK, fine);
            for (power, bin) in powers.iter_mut().zip(self.bins) {
                *power += bin.norm_sqr();
            }
        }
        let mut best_score = 0.0;
        let mut coarse = 0;
        for shift in -6..=6 {
            let hole = (-8..=3).map(|k| powers[bin(k + shift)]).sum::<f32>() / 12.0;
            let band = (FIRST_CARRIER..=-9)
                .chain(4..=444)
                .map(|k| powers[bin(k + shift)])
                .sum::<f32>()
                / (CARRIERS - 12) as f32;
            let score = band - hole;
            if hole < band * 0.32 && score > best_score {
                best_score = score;
                coarse = shift;
            }
        }
        if best_score == 0.0 {
            return false;
        }
        self.cursor = start;
        self.timing = Some(Timing {
            cfo: fine + coarse as f32 * TAU / N as f32,
            symbol: 0,
            phase: None,
            phase_votes: [0; 4],
            invalid: 0,
        });
        self.special_run = 0;
        self.power = 0.0;
        true
    }

    fn align_prefix(&self, center: usize) -> (usize, Complex32, f32) {
        let start = center.saturating_sub(2);
        let end = center + 2;
        let window = &self.samples[start..end + CP + N];
        let correlation = |a: Complex32, b: Complex32| (a.conj() * b, a.norm_sqr() + b.norm_sqr());
        let mut sum = Complex32::ZERO;
        let mut energy = 0.0;
        for (&a, &b) in window[..CP].iter().zip(&window[N..N + CP]) {
            let (product, power) = correlation(a, b);
            sum += product;
            energy += power;
        }
        let quality = |sum: Complex32, energy| 2.0 * sum.norm() / (energy + 1e-20);
        let mut choices = [(Complex32::ZERO, 0.0); 5];
        for (index, choice) in choices[..=end - start].iter_mut().enumerate() {
            *choice = (sum, quality(sum, energy));
            if index < end - start {
                let (removed, old) = correlation(window[index], window[index + N]);
                let (added, new) = correlation(window[index + CP], window[index + CP + N]);
                sum += added - removed;
                energy += new - old;
            }
        }
        let (prefix, score) = choices[center - start];
        let mut best = (center, prefix, score);
        for (index, (prefix, score)) in choices[..=end - start].iter().copied().enumerate() {
            if score > best.2 + 0.008 {
                best = (start + index, prefix, score);
            }
        }
        best
    }

    fn symbol(&mut self, on_picture: &mut impl FnMut(&[u8], PictureUpdate) -> bool) -> bool {
        let mut timing = self.timing.take().unwrap();
        let (at, prefix, score) = self.align_prefix(self.cursor);
        self.cursor = at + T;
        if score < 0.42 {
            timing.invalid += 1;
            if timing.invalid >= 12 {
                self.dropped += u64::from(self.frame.take().is_some());
                return true;
            }
        } else {
            timing.invalid = 0;
            let error = prefix.arg() - timing.cfo * N as f32;
            timing.cfo += 0.04 * ((error + TAU / 2.0).rem_euclid(TAU) - TAU / 2.0) / N as f32;
        }
        self.transform(at + CP - BACK, timing.cfo);
        let symbol = timing.symbol;
        timing.symbol += 1;
        let phase = if let Some(offset) = timing.phase {
            (offset + 4 - symbol as usize % 4) % 4
        } else {
            let observed = (0..4)
                .map(|phase| {
                    let mut powers = [0.0; 28];
                    for (value, k) in powers
                        .iter_mut()
                        .zip((-444 + 8 * phase as i16..=444).step_by(32))
                    {
                        *value = self.bins[bin(k)].norm_sqr();
                    }
                    (phase, *powers.select_nth_unstable_by(14, f32::total_cmp).1)
                })
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .unwrap()
                .0;
            timing.phase_votes[(observed + symbol as usize) % 4] += 1;
            if symbol == 63 {
                timing.phase = timing
                    .phase_votes
                    .iter()
                    .enumerate()
                    .max_by_key(|(_, count)| *count)
                    .map(|(index, _)| index);
            }
            self.timing = Some(timing);
            return true;
        };
        let pilots: [Complex32; PILOTS.len()] = std::array::from_fn(|i| {
            self.bins[bin(PILOTS[i])] * self.pilot_windows[i] * f32::from(PILOT_SIGNS[i])
        });
        let edges: [Complex32; PILOTS.len() - 1] =
            std::array::from_fn(|i| pilots[i + 1] - pilots[i]);
        self.timing = Some(timing);

        let carriers = &self.carriers[phase];
        let equalized = &mut self.equalized[..carriers.len()];
        let mut power = 0.0;
        let mut inner = 0;
        let threshold = 0.67 * self.power.sqrt();
        for (point, carrier) in equalized.iter_mut().zip(carriers) {
            let gain = pilots[carrier.pilot] + carrier.fraction * edges[carrier.pilot];
            let inverse = gain.norm_sqr().max(1e-12).recip();
            *point = (self.bins[carrier.bin] * carrier.window) * gain.conj() * inverse;
            power += point.norm_sqr();
            inner += usize::from((point.re.abs() < threshold) & (point.im.abs() < threshold));
        }
        power /= carriers.len() as f32;
        if self.power == 0.0 {
            self.power = power.max(1e-12);
            let threshold = 0.67 * self.power.sqrt();
            inner = equalized
                .iter()
                .filter(|point| point.re.abs() < threshold && point.im.abs() < threshold)
                .count();
        }
        let scale = self.power.sqrt().recip();
        let picture = inner * 100 >= 14 * DATA_CARRIERS[phase].len();
        if picture {
            self.power = 0.99 * self.power + 0.01 * power;
        }
        self.special_run = if picture {
            0
        } else {
            self.special_run.saturating_add(1)
        };
        let end = self.sample_base + (at + T) as u64;
        if self.special_run == 13 && symbol >= 15 {
            self.dropped += u64::from(self.frame.is_some());
            self.frame = Some(PictureAssembly {
                symbol: symbol - 15,
                first_sample: end.saturating_sub((16 * T) as u64),
                rows: 0,
            });
            self.cells.clear();
        }
        let Some(frame) = &mut self.frame else {
            return true;
        };
        let offset = (symbol - frame.symbol) as usize;
        if offset < 17 {
            return true;
        }
        if picture {
            let mut error = 0.0;
            for (&point, &mask) in equalized.iter().zip(DATA_MASKS[phase]) {
                let point = point * scale;
                let re = point.re.abs() >= 0.67;
                let im = point.im.abs() >= 0.67;
                let bits = u8::from(point.re > 0.0)
                    | (u8::from(point.im > 0.0) << 1)
                    | (u8::from(re) << 2)
                    | (u8::from(im) << 3);
                self.cells.push(bits ^ mask);
                let d_re = point.re.abs() - if re { 0.894 } else { 0.447 };
                let d_im = point.im.abs() - if im { 0.894 } else { 0.447 };
                error += d_re * d_re + d_im * d_im;
            }
            self.evm = 0.98 * self.evm + 0.02 * error / DATA_CARRIERS[phase].len() as f32;
        }
        let row_count = self.layout.picture_rows();
        if offset + 1 < self.layout.symbol_count {
            let ready = (self.cells.len() / self.layout.cells_per_row()).min(row_count);
            if ready - frame.rows >= 4 {
                let rows = frame.rows..ready;
                frame.rows = ready;
                return on_picture(
                    &self.cells,
                    PictureUpdate {
                        rows,
                        completed: None,
                    },
                );
            }
            return true;
        }

        let rows = frame.rows..row_count;
        let completed = Some((frame.first_sample, end));
        self.frame = None;
        if self.cells.len() < (self.layout.symbol_count - 17) * DATA_CARRIERS[phase].len() / 2 {
            self.dropped += 1;
            return true;
        }
        on_picture(&self.cells, PictureUpdate { rows, completed })
    }
}

fn window(k: i16) -> Complex32 {
    Complex32::from_polar(1.0, TAU * BACK as f32 * f32::from(k + 1) / N as f32)
}

fn bin(k: i16) -> usize {
    ((k + 1) as usize) & (N - 1)
}
