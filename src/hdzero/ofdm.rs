use std::f32::consts::TAU;
use std::ops::Range;
use std::sync::Arc;

use rustfft::{Fft, FftPlanner, num_complex::Complex32};

use super::tables::{DATA_CARRIERS, DATA_MASKS, PILOT_SIGNS, PILOTS};
use super::{Layout, quality::CellQuality};

const N: usize = 1024;
const CP: usize = 32;
const T: usize = N + CP;
const ACQUIRE_SYMBOLS: usize = 96;
const ACQUIRE_SAMPLES: usize = ACQUIRE_SYMBOLS * T + N + CP;
const BACK: usize = 6;
const FIRST_CARRIER: i16 = -444;
const CARRIERS: usize = 889;
const INNER_WINDOW: usize = 64;
const INNER_EVERY: u64 = 8;
const INNER_CLEAN: f32 = 0.258;
const INNER_NOISE: f32 = 0.42;
const INNER_MIN: f32 = 0.1;
const LOUD: f32 = 1.08;
const LONG_EVERY: u64 = 7;
const PILOT_RATE: f32 = 0.15;
const HOLD: usize = 512;
const MAX_ANTENNAS: usize = 8;
const FRAME_SYMBOLS: usize = 426;
const FIRST_PICTURE_SYMBOL: usize = 19;
const ODD_SYMBOL: usize = 23;
const FLY_MAX: usize = 30;
const STALE_RUN: u8 = 32;

struct DataCarrier {
    bin: usize,
    pilot: usize,
    fraction: f32,
    window: Complex32,
}

pub struct PictureUpdate<'a> {
    pub frame: u64,
    pub rows: Range<usize>,
    pub completed: Option<(u64, u64)>,
    pub uncertainty: Option<&'a [CellQuality]>,
}

struct PictureAssembly {
    symbol: u64,
    first_sample: u64,
    rows: usize,
    symbols: usize,
    noise: usize,
    strip_symbols: usize,
    strip_noise: usize,
}

struct Antenna {
    samples: Vec<Complex32>,
    bins: [Complex32; N],
    tracked: Option<[Complex32; PILOTS.len()]>,
    pilots: [Complex32; PILOTS.len()],
    noise: f32,
}

pub struct Demodulator {
    fft: Arc<dyn Fft<f32>>,
    fft_scratch: Vec<Complex32>,
    antennas: Vec<Antenna>,
    pilot_windows: [Complex32; PILOTS.len()],
    carriers: [Vec<DataCarrier>; 4],
    equalized: Vec<Complex32>,
    carrier_bands: [Vec<usize>; 4],
    noise_variance: Vec<f32>,
    sample_base: u64,
    cursor: usize,
    timing: Option<Timing>,
    layout: Layout,
    cells: Vec<u8>,
    uncertainty: Vec<CellQuality>,
    measure_uncertainty: bool,
    frame: Option<PictureAssembly>,
    special_run: u8,
    inner_shares: [f32; INNER_WINDOW],
    inner_middle: f32,
    picture_power: f32,
    last_start: Option<u64>,
    cycle: Option<u8>,
    fly: usize,
    odd_start: Option<u64>,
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
    #[cfg(test)]
    pub fn new(layout: Layout, measure_uncertainty: bool) -> Self {
        Self::with_antennas(layout, measure_uncertainty, 1)
    }

    pub fn with_antennas(layout: Layout, measure_uncertainty: bool, count: usize) -> Self {
        assert!(
            (1..=MAX_ANTENNAS).contains(&count),
            "1 to {MAX_ANTENNAS} antennas"
        );
        let fft = FftPlanner::new().plan_fft_forward(N);
        let most = DATA_CARRIERS
            .iter()
            .map(|carriers| carriers.len())
            .max()
            .unwrap();
        Self {
            fft_scratch: vec![Complex32::ZERO; fft.get_inplace_scratch_len()],
            fft,
            antennas: (0..count.max(1))
                .map(|_| Antenna {
                    samples: Vec::with_capacity(2 * ACQUIRE_SAMPLES),
                    bins: [Complex32::ZERO; N],
                    tracked: None,
                    pilots: [Complex32::ZERO; PILOTS.len()],
                    noise: 0.0,
                })
                .collect(),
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
            equalized: vec![Complex32::ZERO; most],
            carrier_bands: DATA_CARRIERS.map(|carriers| {
                let mut bands = Vec::new();
                let mut start = 0;
                for (i, pair) in carriers.windows(2).enumerate() {
                    if pair[0].div_euclid(24) != pair[1].div_euclid(24) {
                        bands.push(i + 1 - start);
                        start = i + 1;
                    }
                }
                bands.push(carriers.len() - start);
                bands
            }),
            noise_variance: vec![0.0; most],
            sample_base: 0,
            cursor: 0,
            timing: None,
            layout,
            cells: Vec::with_capacity(layout.symbol_count * DATA_CARRIERS[0].len()),
            uncertainty: Vec::with_capacity(if measure_uncertainty {
                layout.symbol_count * DATA_CARRIERS[0].len()
            } else {
                0
            }),
            measure_uncertainty,
            frame: None,
            special_run: 0,
            inner_shares: [INNER_CLEAN; INNER_WINDOW],
            inner_middle: INNER_CLEAN,
            picture_power: 0.0,
            last_start: None,
            cycle: None,
            fly: 0,
            odd_start: None,
            power: 0.0,
            evm: 0.0,
            dropped: 0,
        }
    }

    #[cfg(test)]
    pub fn process(
        &mut self,
        samples: &[Complex32],
        on_picture: impl FnMut(&[u8], PictureUpdate<'_>) -> bool,
    ) {
        self.process_antennas(&[samples], on_picture);
    }

    pub fn process_antennas(
        &mut self,
        streams: &[&[Complex32]],
        mut on_picture: impl FnMut(&[u8], PictureUpdate<'_>) -> bool,
    ) {
        assert_eq!(streams.len(), self.antennas.len(), "one stream per antenna");
        for (antenna, samples) in self.antennas.iter_mut().zip(streams) {
            antenna.samples.extend_from_slice(samples);
        }
        loop {
            let length = self.length();
            let ready = length - self.cursor;
            if self.timing.is_none() {
                if ready < ACQUIRE_SAMPLES {
                    break;
                }
                if !self.acquire() {
                    self.cursor += ACQUIRE_SYMBOLS / 2 * T;
                    continue;
                }
            }
            if length - self.cursor < T + 3 {
                break;
            }
            if !self.symbol(&mut on_picture) {
                break;
            }
        }

        if self.cursor >= ACQUIRE_SAMPLES {
            let consumed = self.cursor - 3;
            for antenna in &mut self.antennas {
                antenna.samples.copy_within(consumed.., 0);
                antenna.samples.truncate(antenna.samples.len() - consumed);
            }
            self.cursor -= consumed;
            self.sample_base += consumed as u64;
        }
    }

    fn length(&self) -> usize {
        self.antennas
            .iter()
            .map(|antenna| antenna.samples.len())
            .min()
            .unwrap_or(0)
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
        for antenna in &mut self.antennas {
            let mut phases = oscillator;
            for (out, samples) in antenna
                .bins
                .chunks_exact_mut(8)
                .zip(antenna.samples[start..start + N].chunks_exact(8))
            {
                for ((out, sample), phase) in out.iter_mut().zip(samples).zip(&mut phases) {
                    *out = *sample * *phase;
                    *phase *= advance;
                }
            }
            self.fft
                .process_with_scratch(&mut antenna.bins, &mut self.fft_scratch);
        }
    }

    fn acquire(&mut self) -> bool {
        let mut sums = [Complex32::ZERO; T];
        let mut energy = 0.0;
        for i in 0..ACQUIRE_SYMBOLS {
            let at = self.cursor + i * T;
            for antenna in &self.antennas {
                for (offset, sum) in sums.iter_mut().enumerate() {
                    let a = antenna.samples[at + offset];
                    let b = antenna.samples[at + offset + N];
                    *sum += a.conj() * b;
                    energy += a.norm_sqr();
                }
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
            for antenna in &self.antennas {
                for (power, bin) in powers.iter_mut().zip(antenna.bins) {
                    *power += bin.norm_sqr();
                }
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
        self.inner_shares = [INNER_CLEAN; INNER_WINDOW];
        self.inner_middle = INNER_CLEAN;
        self.picture_power = 0.0;
        self.last_start = None;
        self.cycle = None;
        self.fly = 0;
        self.odd_start = None;
        self.power = 0.0;
        for antenna in &mut self.antennas {
            antenna.noise = 0.0;
            antenna.tracked = None;
        }
        true
    }

    fn measure_noise(&mut self) {
        for antenna in &mut self.antennas {
            let sample = (-8i16..=3)
                .map(|k| antenna.bins[bin(k)].norm_sqr())
                .sum::<f32>()
                / 12.0;
            antenna.noise = if antenna.noise == 0.0 {
                sample
            } else {
                0.98 * antenna.noise + 0.02 * sample
            };
        }
    }

    fn align_prefix(&self, center: usize) -> (usize, Complex32, f32) {
        let start = center.saturating_sub(2);
        let end = center + 2;
        let count = end - start;
        let correlation = |a: Complex32, b: Complex32| (a.conj() * b, a.norm_sqr() + b.norm_sqr());
        let mut totals = [(Complex32::ZERO, 0.0f32); 5];
        for antenna in &self.antennas {
            let window = &antenna.samples[start..end + CP + N];
            let mut sum = Complex32::ZERO;
            let mut energy = 0.0;
            for (&a, &b) in window[..CP].iter().zip(&window[N..N + CP]) {
                let (product, power) = correlation(a, b);
                sum += product;
                energy += power;
            }
            for (index, total) in totals[..=count].iter_mut().enumerate() {
                total.0 += sum;
                total.1 += energy;
                if index < count {
                    let (removed, old) = correlation(window[index], window[index + N]);
                    let (added, new) = correlation(window[index + CP], window[index + CP + N]);
                    sum += added - removed;
                    energy += new - old;
                }
            }
        }
        let choices = totals.map(|(sum, energy)| (sum, 2.0 * sum.norm() / (energy + 1e-20)));
        let (prefix, score) = choices[center - start];
        let mut best = (center, prefix, score);
        for (index, (prefix, score)) in choices[..=count].iter().copied().enumerate() {
            if score > best.2 + 0.008 {
                best = (start + index, prefix, score);
            }
        }
        best
    }

    fn symbol(&mut self, on_picture: &mut impl FnMut(&[u8], PictureUpdate<'_>) -> bool) -> bool {
        let mut timing = self.timing.take().unwrap();
        let expected = self.cursor;
        let (mut at, prefix, score) = self.align_prefix(self.cursor);
        if score < 0.42 {
            at = expected;
        }
        self.cursor = at + T;
        if score < 0.42 {
            timing.invalid += 1;
            if timing.invalid >= HOLD {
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
                        *value = self
                            .antennas
                            .iter()
                            .map(|antenna| antenna.bins[bin(k)].norm_sqr())
                            .sum();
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
        let windows = self.pilot_windows;
        for antenna in &mut self.antennas {
            let observed: [Complex32; PILOTS.len()] = std::array::from_fn(|i| {
                antenna.bins[bin(PILOTS[i])] * windows[i] * f32::from(PILOT_SIGNS[i])
            });
            antenna.pilots =
                track_pilots(&mut antenna.tracked, &observed, at as f32 - expected as f32);
        }
        self.timing = Some(timing);
        self.measure_noise();

        let carriers = &self.carriers[phase];
        let equalized = &mut self.equalized[..carriers.len()];
        let noise_variance = &mut self.noise_variance[..carriers.len()];
        let mut power = 0.0;
        let mut raw = 0.0;
        let mut inner = 0;
        let threshold = 0.67 * self.power.sqrt();
        let mut inverse_noise = [0.0f32; MAX_ANTENNAS];
        for (inverse, antenna) in inverse_noise.iter_mut().zip(&self.antennas) {
            *inverse = (0.5 * antenna.noise).max(1e-12).recip();
        }
        for ((point, variance), carrier) in equalized
            .iter_mut()
            .zip(noise_variance.iter_mut())
            .zip(carriers)
        {
            let mut sum = Complex32::ZERO;
            let mut weight = 0.0;
            for (antenna, &inverse_noise) in self.antennas.iter().zip(&inverse_noise) {
                let low = antenna.pilots[carrier.pilot];
                let gain = low + carrier.fraction * (antenna.pilots[carrier.pilot + 1] - low);
                let received = antenna.bins[carrier.bin];
                raw += received.norm_sqr();
                sum += received * carrier.window * gain.conj() * inverse_noise;
                weight += gain.norm_sqr() * inverse_noise;
            }
            let inverse = weight.max(1e-12).recip();
            *point = sum * inverse;
            *variance = inverse;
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
        let share = inner as f32 / carriers.len() as f32;
        self.inner_shares[symbol as usize % INNER_WINDOW] = share;
        if symbol.is_multiple_of(INNER_EVERY) {
            let mut shares = self.inner_shares;
            self.inner_middle = *shares
                .select_nth_unstable_by(INNER_WINDOW / 2, f32::total_cmp)
                .1;
        }
        let loud = self.picture_power > 0.0 && raw >= LOUD * self.picture_power;
        let picture = (share >= (1.5 * self.inner_middle - INNER_CLEAN).clamp(INNER_MIN, 0.3)
            || (share >= INNER_MIN && !loud))
            && !(loud && self.special_run >= 3);
        if picture {
            self.power += 0.01 * (power.clamp(0.8 * self.power, 1.25 * self.power) - self.power);
            self.picture_power = if self.picture_power == 0.0 {
                raw
            } else {
                0.75 * self.picture_power + 0.25 * raw
            };
        }
        self.special_run = if picture {
            0
        } else {
            self.special_run.saturating_add(1)
        };
        if self.special_run > STALE_RUN {
            self.picture_power = 0.0;
        }
        let end = self.sample_base + (at + T) as u64;
        let start = (self.special_run == 13 && symbol >= 15)
            .then(|| {
                header_start(
                    self.layout,
                    self.last_start,
                    &mut self.odd_start,
                    symbol - 15,
                )
            })
            .flatten();
        let scheduled = self
            .last_start
            .zip(self.cycle)
            .map(|(last, cycle)| last + frame_length(cycle))
            .filter(|&due| {
                start.is_none()
                    && self.layout.symbol_count == FRAME_SYMBOLS
                    && self.fly < FLY_MAX
                    && symbol == due + 15
            });
        if scheduled.is_some() {
            self.cycle = self.cycle.map(|cycle| (cycle + 1) % LONG_EVERY as u8);
            self.fly += 1;
        } else if let Some(start) = start {
            self.cycle = self
                .last_start
                .and_then(|last| next_cycle(self.cycle, start - last));
            self.fly = 0;
        }
        if let Some(start) = start.or(scheduled) {
            self.dropped += u64::from(self.frame.is_some());
            self.last_start = Some(start);
            self.odd_start = None;
            self.frame = Some(PictureAssembly {
                symbol: start,
                first_sample: end.saturating_sub((symbol - start + 1) * T as u64),
                rows: 0,
                symbols: 0,
                noise: 0,
                strip_symbols: 0,
                strip_noise: 0,
            });
            self.cells.clear();
            self.uncertainty.clear();
        }
        let Some(frame) = &mut self.frame else {
            return true;
        };
        let offset = (symbol - frame.symbol) as usize;
        if offset < 17 {
            return true;
        }
        let noise = usize::from(share > INNER_NOISE);
        frame.symbols += 1;
        frame.noise += noise;
        frame.strip_symbols += 1;
        frame.strip_noise += noise;
        let carries = if self.layout.symbol_count == FRAME_SYMBOLS {
            offset >= FIRST_PICTURE_SYMBOL && offset != ODD_SYMBOL
        } else {
            picture
        };
        if carries {
            let masks = DATA_MASKS[phase];
            let mut error = 0.0;
            for (&point, &mask) in equalized.iter().zip(masks) {
                let (bits, squared) = decide(point * scale);
                self.cells.push(bits ^ mask);
                error += squared;
            }
            self.evm = 0.98 * self.evm + 0.02 * error / masks.len() as f32;
            if self.measure_uncertainty {
                if score < 0.42 {
                    let erased = self.cells.len();
                    self.uncertainty.resize(erased, CellQuality::ERASED);
                } else {
                    soft_cells(
                        equalized,
                        noise_variance,
                        scale,
                        &self.carrier_bands[phase],
                        &mut self.uncertainty,
                    );
                }
            }
        }
        let row_count = self.layout.picture_rows();
        if offset + 1 < self.layout.symbol_count {
            let ready = (self.cells.len() / self.layout.cells_per_row()).min(row_count);
            if ready - frame.rows >= 4 {
                let rows = frame.rows..ready;
                frame.rows = ready;
                let noise = 2 * frame.strip_noise > frame.strip_symbols;
                frame.strip_symbols = 0;
                frame.strip_noise = 0;
                if noise {
                    return true;
                }
                return on_picture(
                    &self.cells,
                    PictureUpdate {
                        frame: frame.symbol,
                        rows,
                        completed: None,
                        uncertainty: None,
                    },
                );
            }
            return true;
        }

        let rows = frame.rows..row_count;
        let id = frame.symbol;
        let completed = Some((frame.first_sample, end));
        let noise = 2 * frame.noise > frame.symbols;
        self.frame = None;
        if noise
            || self.cells.len() < (self.layout.symbol_count - 17) * DATA_CARRIERS[phase].len() / 2
        {
            self.dropped += 1;
            return true;
        }
        on_picture(
            &self.cells,
            PictureUpdate {
                frame: id,
                rows,
                completed,
                uncertainty: self.measure_uncertainty.then_some(&self.uncertainty),
            },
        )
    }
}

fn soft_cells(
    points: &[Complex32],
    noise: &[f32],
    scale: f32,
    bands: &[usize],
    uncertainty: &mut Vec<CellQuality>,
) {
    let scale2 = scale * scale;
    let mut start = 0;
    for &width in bands {
        let band = &points[start..start + width];
        let band_noise = &noise[start..start + width];
        start += width;
        let band_error: f32 = band
            .iter()
            .map(|&point| {
                let distance = |value: f32| {
                    let value = (value * scale).abs();
                    value - if value >= 0.67 { 0.894 } else { 0.447 }
                };
                let (re, im) = (distance(point.re), distance(point.im));
                re * re + im * im
            })
            .sum();
        let band_variance = band_error / (2 * width.max(1)) as f32;
        uncertainty.extend(band.iter().zip(band_noise).map(|(&point, &cell_noise)| {
            let gain = 2.0 / (cell_noise * scale2).max(band_variance).max(1e-4);
            let (re, im) = ((point.re * scale).abs(), (point.im * scale).abs());
            CellQuality::from_bits([
                posterior(gain * 0.447 * re),
                posterior(gain * 0.447 * im),
                posterior(gain * 0.2235 * (re - 0.67).abs()),
                posterior(gain * 0.2235 * (im - 0.67).abs()),
            ])
        }));
    }
}

fn header_start(
    layout: Layout,
    last: Option<u64>,
    odd_start: &mut Option<u64>,
    start: u64,
) -> Option<u64> {
    let Some(last) = last else {
        return Some(start);
    };
    let frames = layout.symbol_count as u64;
    let cycle = LONG_EVERY * frames + 1;
    let whole = |gap: u64| {
        if frames == 426 {
            let n = (gap * LONG_EVERY + cycle / 2) / cycle;
            let longs = gap as i64 - (n * frames) as i64;
            n >= 1 && longs >= 0 && longs <= (n / LONG_EVERY + 1) as i64
        } else {
            let period = f64::from(layout.ofdm_msps) * 1e6 / (T * layout.fps) as f64;
            let n = (gap as f64 / period).round();
            n >= 1.0 && (gap as f64 - n * period).abs() < 2.5
        }
    };
    let gap = start - last;
    if gap >= 64 * cycle {
        return Some(start);
    }
    if let Some(late) = (0..=3).find(|&late| gap > late && whole(gap - late)) {
        return Some(start - late);
    }
    let moved = odd_start.is_some_and(|odd| whole(start - odd));
    *odd_start = Some(start);
    moved.then_some(start)
}

fn frame_length(cycle: u8) -> u64 {
    FRAME_SYMBOLS as u64 + u64::from(u64::from(cycle) == LONG_EVERY - 1)
}

fn next_cycle(cycle: Option<u8>, gap: u64) -> Option<u8> {
    if let Some(mut cycle) = cycle {
        let mut total = 0;
        while total < gap && total < 64 * (LONG_EVERY * FRAME_SYMBOLS as u64 + 1) {
            total += frame_length(cycle);
            cycle = (cycle + 1) % LONG_EVERY as u8;
        }
        if total == gap {
            return Some(cycle);
        }
    }
    (gap == FRAME_SYMBOLS as u64 + 1).then_some(0)
}

fn track_pilots(
    tracked: &mut Option<[Complex32; PILOTS.len()]>,
    observed: &[Complex32; PILOTS.len()],
    shift: f32,
) -> [Complex32; PILOTS.len()] {
    let Some(pilots) = tracked else {
        *tracked = Some(*observed);
        return *observed;
    };
    if shift != 0.0 {
        for (pilot, &k) in pilots.iter_mut().zip(&PILOTS) {
            *pilot *= Complex32::from_polar(1.0, TAU * shift * f32::from(k + 1) / N as f32);
        }
    }
    let mut sum = Complex32::ZERO;
    let mut energy = 0.0;
    let mut power = 0.0;
    for (&pilot, &seen) in pilots.iter().zip(observed) {
        sum += seen * pilot.conj();
        energy += pilot.norm_sqr();
        power += seen.norm_sqr();
    }
    if energy <= 1e-20 || sum.norm_sqr() < 0.25 * energy * power {
        *tracked = Some(*observed);
        return *observed;
    }
    let common = sum / energy;
    let mut weight = 0.0;
    let mut mean = 0.0;
    let mut angles = [(0.0f32, 0.0f32, 0.0f32); PILOTS.len()];
    for ((angle, pilot), (&seen, &k)) in angles
        .iter_mut()
        .zip(pilots.iter_mut())
        .zip(observed.iter().zip(&PILOTS))
    {
        *pilot *= common;
        let w = pilot.norm_sqr();
        *angle = (f32::from(k), (seen * pilot.conj()).arg(), w);
        weight += w;
        mean += w * f32::from(k);
    }
    mean /= weight.max(1e-20);
    let (mut numerator, mut denominator) = (0.0, 0.0);
    for &(k, angle, w) in &angles {
        numerator += w * (k - mean) * angle;
        denominator += w * (k - mean) * (k - mean);
    }
    let slope = (numerator / denominator.max(1e-20)).clamp(-0.002, 0.002);
    for ((pilot, &seen), &k) in pilots.iter_mut().zip(observed).zip(&PILOTS) {
        *pilot *= Complex32::from_polar(1.0, slope * (f32::from(k) - mean));
        *pilot += PILOT_RATE * (seen - *pilot);
    }
    *pilots
}

#[inline]
fn decide(point: Complex32) -> (u8, f32) {
    let abs_re = point.re.abs();
    let abs_im = point.im.abs();
    let re = abs_re >= 0.67;
    let im = abs_im >= 0.67;
    let bits = u8::from(point.re > 0.0)
        | (u8::from(point.im > 0.0) << 1)
        | (u8::from(re) << 2)
        | (u8::from(im) << 3);
    let d_re = abs_re - if re { 0.894 } else { 0.447 };
    let d_im = abs_im - if im { 0.894 } else { 0.447 };
    (bits, d_re * d_re + d_im * d_im)
}

#[inline]
fn posterior(log_ratio: f32) -> f32 {
    let t = log_ratio.clamp(0.0, 30.0) * std::f32::consts::LOG2_E;
    let whole = t as i32;
    let f = t - whole as f32;
    let fraction = 1.0 + f * (std::f32::consts::LN_2 + f * (0.240_226_5 + f * 0.055_504_1));
    let power = f32::from_bits(((whole + 127) << 23) as u32);
    1.0 / (1.0 + power * fraction)
}

fn window(k: i16) -> Complex32 {
    Complex32::from_polar(1.0, TAU * BACK as f32 * f32::from(k + 1) / N as f32)
}

fn bin(k: i16) -> usize {
    ((k + 1) as usize) & (N - 1)
}

#[cfg(test)]
mod tests;
