use std::f32::consts::TAU;
use std::ops::Range;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread;

use rustfft::num_complex::{Complex32, Complex64};
use rustfft::{Fft, FftPlanner};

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
const ON_AXES: f32 = 0.4;
const EARLY_PICTURE: f32 = 0.8;
const EARLY_SYMBOLS: usize = 2;
const PICTURE_SYMBOLS: usize = 406;
const FLY_MAX: usize = 30;
const STALE_RUN: u8 = 32;
const GRID: usize = 112;
const GRID_RATE: f32 = 0.7;
const TREND_RATE: f32 = 0.2;
const PRECISE_SNR: f32 = 10.0;
const QUALITY_RATE: f32 = 0.01;
const MOMENT_RATE: f32 = 1.0 / 64.0;
const KURTOSIS: f32 = 1.18;
const SCATTERED_SCALE: f32 = 0.75;
const FIRST_TAP: i32 = -8;
const TAPS: usize = 37;
const PADDED_TAPS: usize = TAPS.next_multiple_of(8);
const POINTS: usize = (GRID / 4).next_multiple_of(8);

#[derive(Clone)]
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
    estimates: [Estimate; GRID],
    estimated: bool,
    taps: [Complex32; TAPS],
    response: [Complex32; N],
    quality: f32,
    precise: bool,
    noise: f32,
    rotation: Vec<Complex32>,
    fft_scratch: Vec<Complex32>,
    received_re: Vec<f32>,
    received_im: Vec<f32>,
    gain_re: Vec<f32>,
    gain_im: Vec<f32>,
    partials: Vec<Partial>,
}

#[derive(Clone, Copy, Default)]
struct Estimate {
    value: Complex32,
    trend: Complex32,
    age: f32,
}

impl Estimate {
    fn now(&self) -> Complex32 {
        self.value + self.age * self.trend
    }

    fn turn(&mut self, by: Complex32) {
        self.value *= by;
        self.trend *= by;
    }
}

#[derive(Default)]
struct Partial {
    sum_re: Vec<f32>,
    sum_im: Vec<f32>,
    weight: Vec<f32>,
    raw: f32,
}

#[derive(Default)]
struct Combiner {
    sum_re: Vec<f32>,
    sum_im: Vec<f32>,
    weight: Vec<f32>,
}

#[derive(Clone)]
struct Job {
    end: u64,
    at: usize,
    expected: usize,
    cfo: f32,
    symbol: u64,
    score: f32,
    phase: Option<usize>,
}

type Work = (Box<Antenna>, Vec<Option<Job>>);

struct Helper {
    work: SyncSender<Work>,
    done: Receiver<Work>,
    jobs: Vec<Option<Job>>,
    spare: Option<Box<Antenna>>,
}

struct Shared<'a> {
    fft: &'a dyn Fft<f32>,
    carriers: &'a [Vec<DataCarrier>; 4],
    scattered: &'a [Option<DataCarrier>],
    fit: &'a [f32],
    basis: &'a [f32],
    windows: [Complex32; PILOTS.len()],
}

pub struct Demodulator {
    fft: Arc<dyn Fft<f32>>,
    combiner: Combiner,
    jobs: Vec<Option<Job>>,
    helpers: Vec<Helper>,
    flying: bool,
    flying_jobs: Vec<Option<Job>>,
    ready: Vec<Option<Job>>,
    ready_partials: Vec<Vec<Partial>>,
    antennas: Vec<Box<Antenna>>,
    pilot_windows: [Complex32; PILOTS.len()],
    carriers: [Vec<DataCarrier>; 4],
    scattered: Vec<Option<DataCarrier>>,
    fit: Vec<f32>,
    basis: Vec<f32>,
    equalized: Vec<Complex32>,
    carrier_bands: [Vec<usize>; 4],
    noise_variance: Vec<f32>,
    moments: [Vec<[f32; 2]>; 4],
    sample_base: u64,
    cursor: usize,
    timing: Option<Timing>,
    layout: Layout,
    cells: Vec<u8>,
    uncertainty: Vec<CellQuality>,
    all_cells: Vec<u8>,
    all_uncertainty: Vec<CellQuality>,
    symbols: Vec<SymbolCells>,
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
        let pilot_windows = PILOTS.map(window);
        let carriers: [Vec<DataCarrier>; 4] =
            std::array::from_fn(|phase| DATA_CARRIERS[phase].iter().map(|&k| carrier(k)).collect());
        let scattered: Vec<Option<DataCarrier>> = (0..GRID)
            .map(|m| {
                let k = grid_carrier(m);
                (!(-8..=3).contains(&k) && PILOTS.binary_search(&k).is_err()).then(|| carrier(k))
            })
            .collect();
        let fit = fit_matrix(&scattered);
        let mut basis = vec![0.0; 4 * TAPS * 2 * POINTS];
        for (index, column) in basis.chunks_exact_mut(2 * POINTS).enumerate() {
            let (phase, tap) = (index / TAPS, index % TAPS);
            let (column_re, column_im) = column.split_at_mut(POINTS);
            for (j, m) in (phase..GRID).step_by(4).enumerate() {
                let value = model(grid_carrier(m), tap);
                column_re[j] = value.re;
                column_im[j] = value.im;
            }
        }
        Self {
            antennas: (0..count)
                .map(|_| {
                    Box::new(Antenna::new(
                        2 * ACQUIRE_SAMPLES,
                        fft.get_inplace_scratch_len(),
                        most,
                    ))
                })
                .collect(),
            helpers: (0..if count > 1 { count } else { 0 })
                .map(|_| {
                    Helper::spawn(
                        fft.clone(),
                        carriers.clone(),
                        scattered.clone(),
                        fit.clone(),
                        basis.clone(),
                        pilot_windows,
                    )
                })
                .collect(),
            fft,
            combiner: Combiner::default(),
            jobs: Vec::new(),
            flying: false,
            flying_jobs: Vec::new(),
            ready: Vec::new(),
            ready_partials: (0..count).map(|_| Vec::new()).collect(),
            pilot_windows,
            carriers,
            scattered,
            fit,
            basis,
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
            moments: DATA_CARRIERS.map(|carriers| vec![[1.0, KURTOSIS]; carriers.len()]),
            sample_base: 0,
            cursor: 0,
            timing: None,
            layout,
            all_cells: Vec::with_capacity(layout.symbol_count * DATA_CARRIERS[0].len()),
            all_uncertainty: Vec::new(),
            symbols: Vec::with_capacity(layout.symbol_count),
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
        self.collect();
        if self.cursor >= ACQUIRE_SAMPLES {
            let consumed = self.cursor - 3;
            for antenna in &mut self.antennas {
                antenna.samples.copy_within(consumed.., 0);
                antenna.samples.truncate(antenna.samples.len() - consumed);
            }
            self.cursor -= consumed;
            self.sample_base += consumed as u64;
        }
        for (antenna, samples) in self.antennas.iter_mut().zip(streams) {
            antenna.samples.extend_from_slice(samples);
        }
        let mut jobs = std::mem::take(&mut self.jobs);
        let mut open = true;
        loop {
            let length = self.length();
            if self.timing.is_none() {
                open = self.drain(&mut jobs, &mut on_picture);
                if !open || length - self.cursor < ACQUIRE_SAMPLES {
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
            match self.step() {
                Some(job) if job.phase.is_none() => {
                    open = self.drain(&mut jobs, &mut on_picture);
                    if !open {
                        break;
                    }
                    self.detect(&job);
                }
                step => jobs.push(step),
            }
        }
        if open {
            if self.helpers.is_empty() {
                self.drain(&mut jobs, &mut on_picture);
            } else {
                self.dispatch(&mut jobs);
                self.finish_ready(&mut on_picture);
            }
        }
        jobs.clear();
        self.jobs = jobs;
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
        for antenna in &mut self.antennas {
            antenna.transform(start, cfo, &*self.fft);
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

    fn step(&mut self) -> Option<Job> {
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
                return None;
            }
        } else {
            timing.invalid = 0;
            let error = prefix.arg() - timing.cfo * N as f32;
            timing.cfo += 0.04 * ((error + TAU / 2.0).rem_euclid(TAU) - TAU / 2.0) / N as f32;
        }
        let symbol = timing.symbol;
        timing.symbol += 1;
        let job = Job {
            end: self.sample_base + (at + T) as u64,
            at,
            expected,
            cfo: timing.cfo,
            symbol,
            score,
            phase: timing
                .phase
                .map(|offset| (offset + 4 - symbol as usize % 4) % 4),
        };
        self.timing = Some(timing);
        Some(job)
    }

    fn detect(&mut self, job: &Job) {
        self.transform(job.at + CP - BACK, job.cfo);
        let symbol = job.symbol;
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
        let timing = self.timing.as_mut().unwrap();
        timing.phase_votes[(observed + symbol as usize) % 4] += 1;
        if symbol == 63 {
            timing.phase = timing
                .phase_votes
                .iter()
                .enumerate()
                .max_by_key(|(_, count)| *count)
                .map(|(index, _)| index);
        }
    }

    fn drain(
        &mut self,
        jobs: &mut Vec<Option<Job>>,
        on_picture: &mut impl FnMut(&[u8], PictureUpdate<'_>) -> bool,
    ) -> bool {
        let open = self.finish_ready(on_picture);
        if !open || jobs.is_empty() {
            jobs.clear();
            return open;
        }
        if self.helpers.is_empty() {
            let shared = Shared {
                fft: &*self.fft,
                carriers: &self.carriers,
                scattered: &self.scattered,
                fit: &self.fit,
                basis: &self.basis,
                windows: self.pilot_windows,
            };
            self.antennas[0].run(jobs, &shared);
            std::mem::swap(&mut self.antennas[0].partials, &mut self.ready_partials[0]);
            std::mem::swap(&mut self.ready, jobs);
        } else {
            self.dispatch(jobs);
            self.collect();
        }
        self.finish_ready(on_picture)
    }

    fn dispatch(&mut self, jobs: &mut Vec<Option<Job>>) {
        if jobs.is_empty() {
            return;
        }
        for (helper, slot) in self.helpers.iter_mut().zip(&mut self.antennas) {
            let mut copy = std::mem::take(&mut helper.jobs);
            copy.clone_from(jobs);
            let antenna = std::mem::replace(slot, helper.spare.take().unwrap());
            helper
                .work
                .send((antenna, copy))
                .expect("antenna helper stopped");
        }
        std::mem::swap(&mut self.flying_jobs, jobs);
        jobs.clear();
        self.flying = true;
    }

    fn collect(&mut self) {
        if !self.flying {
            return;
        }
        self.flying = false;
        for ((helper, slot), partials) in self
            .helpers
            .iter_mut()
            .zip(&mut self.antennas)
            .zip(&mut self.ready_partials)
        {
            let (mut antenna, copy) = helper.done.recv().expect("antenna helper stopped");
            std::mem::swap(&mut antenna.partials, partials);
            helper.spare = Some(std::mem::replace(slot, antenna));
            helper.jobs = copy;
        }
        std::mem::swap(&mut self.ready, &mut self.flying_jobs);
        self.flying_jobs.clear();
    }

    fn finish_ready(
        &mut self,
        on_picture: &mut impl FnMut(&[u8], PictureUpdate<'_>) -> bool,
    ) -> bool {
        let mut ready = std::mem::take(&mut self.ready);
        let mut open = true;
        for (index, job) in ready.drain(..).enumerate() {
            match job {
                None => self.dropped += u64::from(self.frame.take().is_some()),
                Some(job) if open => open = self.finish(index, &job, on_picture),
                Some(_) => {}
            }
        }
        self.ready = ready;
        open
    }

    fn finish(
        &mut self,
        index: usize,
        job: &Job,
        on_picture: &mut impl FnMut(&[u8], PictureUpdate<'_>) -> bool,
    ) -> bool {
        let (score, symbol) = (job.score, job.symbol);
        let phase = job.phase.unwrap();
        let raw = self.combiner.total(&self.ready_partials, index);
        let carriers = &self.carriers[phase];
        let equalized = &mut self.equalized[..carriers.len()];
        let noise_variance = &mut self.noise_variance[..carriers.len()];
        let threshold = 0.67 * self.power.sqrt();
        let mut power = 0.0;
        let mut axial = 0.0;
        let mut inner = 0;
        for (((point, variance), (&sum_re, &sum_im)), &weight) in equalized
            .iter_mut()
            .zip(noise_variance.iter_mut())
            .zip(self.combiner.sum_re.iter().zip(&self.combiner.sum_im))
            .zip(&self.combiner.weight)
        {
            let inverse = weight.max(1e-12).recip();
            *point = Complex32::new(sum_re * inverse, sum_im * inverse);
            *variance = inverse;
            power += point.norm_sqr();
            axial += (2.0 * point.re * point.im).abs();
            inner += usize::from((point.re.abs() < threshold) & (point.im.abs() < threshold));
        }
        let ratio = axial / power.max(1e-12);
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
        let end = job.end;
        let start = (self.special_run == 13 && symbol >= 15)
            .then(|| {
                header_start(
                    self.layout,
                    self.last_start,
                    self.cycle,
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
                    && (self.measure_uncertainty || self.fly < FLY_MAX)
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
            self.all_cells.clear();
            self.all_uncertainty.clear();
            self.symbols.clear();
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
        let frame_layout = self.layout.symbol_count == FRAME_SYMBOLS;
        let carries = if frame_layout {
            offset >= FIRST_PICTURE_SYMBOL - EARLY_SYMBOLS
        } else {
            picture
        };
        if carries {
            let masks = DATA_MASKS[phase];
            let first = self.all_cells.len();
            self.all_cells.resize(first + masks.len(), 0);
            let mut errors = [0.0f32; 8];
            for (index, ((cell, &point), &mask)) in self.all_cells[first..]
                .iter_mut()
                .zip(equalized.iter())
                .zip(masks)
                .enumerate()
            {
                let (bits, squared) = decide(point * scale);
                *cell = bits ^ mask;
                errors[index % 8] += squared;
            }
            let error: f32 = errors.iter().sum();
            self.evm = 0.98 * self.evm + 0.02 * error / masks.len() as f32;
            let erased = score < 0.42;
            if self.measure_uncertainty {
                if erased {
                    self.all_uncertainty
                        .resize(first + masks.len(), CellQuality::ERASED);
                } else {
                    let moments = &mut self.moments[phase];
                    if ratio >= ON_AXES {
                        for (moment, &point) in moments.iter_mut().zip(equalized.iter()) {
                            let power = (point * scale).norm_sqr();
                            moment[0] += MOMENT_RATE * (power - moment[0]);
                            moment[1] += MOMENT_RATE * (power * power - moment[1]);
                        }
                    }
                    soft_cells(
                        equalized,
                        noise_variance,
                        moments,
                        scale,
                        &self.carrier_bands[phase],
                        &mut self.all_uncertainty,
                    );
                }
            }
            let spare = if offset < FIRST_PICTURE_SYMBOL {
                erased || ratio < EARLY_PICTURE
            } else {
                frame_layout && !erased && power > 0.25 * self.power && ratio < ON_AXES
            };
            self.symbols.push(SymbolCells {
                ratio,
                start: first,
                len: masks.len(),
                erased,
                kept: !spare,
            });
            if !spare {
                self.cells.extend_from_slice(&self.all_cells[first..]);
                if self.measure_uncertainty {
                    self.uncertainty
                        .extend_from_slice(&self.all_uncertainty[first..]);
                }
            }
        }
        let row_count = self.layout.picture_rows();
        if offset + 1 < self.layout.symbol_count {
            let ready = (self.cells.len() / self.layout.cells_per_row()).min(row_count);
            if ready - frame.rows >= 4 {
                let rows = frame.rows..ready;
                frame.rows = ready;
                let noise =
                    !self.measure_uncertainty && 2 * frame.strip_noise > frame.strip_symbols;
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

        let mut first_row = frame.rows;
        if self.layout.symbol_count == FRAME_SYMBOLS
            && let Some(changed) = settle(&mut self.symbols)
        {
            self.cells.clear();
            self.uncertainty.clear();
            let cells_per_row = self.layout.cells_per_row();
            for symbol in &self.symbols {
                if symbol.start == changed {
                    first_row = first_row.min(self.cells.len() / cells_per_row);
                }
                if !symbol.kept {
                    continue;
                }
                let range = symbol.start..symbol.start + symbol.len;
                self.cells.extend_from_slice(&self.all_cells[range.clone()]);
                if self.measure_uncertainty {
                    self.uncertainty
                        .extend_from_slice(&self.all_uncertainty[range]);
                }
            }
        }
        let rows = first_row..row_count;
        let id = frame.symbol;
        let completed = Some((frame.first_sample, end));
        let noise = !self.measure_uncertainty && 2 * frame.noise > frame.symbols;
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

struct SymbolCells {
    ratio: f32,
    start: usize,
    len: usize,
    erased: bool,
    kept: bool,
}

fn settle(symbols: &mut [SymbolCells]) -> Option<usize> {
    let mut excess = symbols
        .iter()
        .filter(|symbol| symbol.kept)
        .count()
        .saturating_sub(PICTURE_SYMBOLS);
    let mut changed = None;
    while excess > 0 {
        let Some(spare) = symbols
            .iter_mut()
            .filter(|symbol| symbol.kept)
            .min_by(|a, b| a.erased.cmp(&b.erased).then(a.ratio.total_cmp(&b.ratio)))
        else {
            break;
        };
        spare.kept = false;
        changed = Some(changed.map_or(spare.start, |start: usize| start.min(spare.start)));
        excess -= 1;
    }
    changed
}

fn soft_cells(
    points: &[Complex32],
    noise: &[f32],
    moments: &[[f32; 2]],
    scale: f32,
    bands: &[usize],
    uncertainty: &mut Vec<CellQuality>,
) {
    let scale2 = scale * scale;
    let mut start = 0;
    for &width in bands {
        let band = &points[start..start + width];
        let band_noise = &noise[start..start + width];
        let band_moments = &moments[start..start + width];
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
        uncertainty.extend(band.iter().zip(band_noise).zip(band_moments).map(
            |((&point, &cell_noise), &[second, fourth])| {
                let signal = ((2.0 * second * second - fourth).max(0.0) / (2.0 - KURTOSIS)).sqrt();
                let carrier_variance = 0.5 * (second - signal).max(0.0);
                let gain = 2.0
                    / (cell_noise * scale2)
                        .max(band_variance)
                        .max(carrier_variance)
                        .max(1e-4);
                let (re, im) = ((point.re * scale).abs(), (point.im * scale).abs());
                CellQuality::from_bits([
                    posterior(gain * 0.447 * re),
                    posterior(gain * 0.447 * im),
                    posterior(gain * 0.2235 * (re - 0.67).abs()),
                    posterior(gain * 0.2235 * (im - 0.67).abs()),
                ])
            },
        ));
    }
}

fn header_start(
    layout: Layout,
    last: Option<u64>,
    cycle_phase: Option<u8>,
    odd_start: &mut Option<u64>,
    start: u64,
) -> Option<u64> {
    let Some(last) = last else {
        return Some(start);
    };
    if layout.symbol_count == FRAME_SYMBOLS
        && let Some(phase) = cycle_phase
    {
        let due = last + frame_length(phase);
        if (due..=due + 3).contains(&start) {
            return Some(due);
        }
    }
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

impl Combiner {
    fn total(&mut self, partials: &[Vec<Partial>], index: usize) -> f32 {
        let first = &partials[0][index];
        self.sum_re.clone_from(&first.sum_re);
        self.sum_im.clone_from(&first.sum_im);
        self.weight.clone_from(&first.weight);
        let mut raw = first.raw;
        for partials in &partials[1..] {
            let partial = &partials[index];
            for (total, value) in self.sum_re.iter_mut().zip(&partial.sum_re) {
                *total += value;
            }
            for (total, value) in self.sum_im.iter_mut().zip(&partial.sum_im) {
                *total += value;
            }
            for (total, value) in self.weight.iter_mut().zip(&partial.weight) {
                *total += value;
            }
            raw += partial.raw;
        }
        raw
    }
}

impl Helper {
    fn spawn(
        fft: Arc<dyn Fft<f32>>,
        carriers: [Vec<DataCarrier>; 4],
        scattered: Vec<Option<DataCarrier>>,
        fit: Vec<f32>,
        basis: Vec<f32>,
        windows: [Complex32; PILOTS.len()],
    ) -> Self {
        let (work, inbox) = sync_channel::<Work>(1);
        let (outbox, done) = sync_channel::<Work>(1);
        thread::spawn(move || {
            let shared = Shared {
                fft: &*fft,
                carriers: &carriers,
                scattered: &scattered,
                fit: &fit,
                basis: &basis,
                windows,
            };
            for (mut antenna, jobs) in inbox {
                antenna.run(&jobs, &shared);
                if outbox.send((antenna, jobs)).is_err() {
                    break;
                }
            }
        });
        Self {
            work,
            done,
            jobs: Vec::new(),
            spare: Some(Box::new(Antenna::new(0, 0, 0))),
        }
    }
}

impl Antenna {
    fn new(samples: usize, scratch: usize, carriers: usize) -> Self {
        Self {
            samples: Vec::with_capacity(samples),
            bins: [Complex32::ZERO; N],
            tracked: None,
            pilots: [Complex32::ZERO; PILOTS.len()],
            estimates: [Estimate::default(); GRID],
            estimated: false,
            taps: [Complex32::ZERO; TAPS],
            response: [Complex32::ZERO; N],
            quality: 0.0,
            precise: false,
            noise: 0.0,
            rotation: Vec::new(),
            fft_scratch: vec![Complex32::ZERO; scratch],
            received_re: Vec::with_capacity(carriers),
            received_im: Vec::with_capacity(carriers),
            gain_re: Vec::with_capacity(carriers),
            gain_im: Vec::with_capacity(carriers),
            partials: Vec::new(),
        }
    }

    fn transform(&mut self, start: usize, cfo: f32, fft: &dyn Fft<f32>) {
        let increment = Complex32::from_polar(1.0, -cfo);
        let mut oscillator = [Complex32::ONE; 8];
        for i in 1..8 {
            oscillator[i] = oscillator[i - 1] * increment;
        }
        let advance = oscillator[7] * increment;
        let mut phases = oscillator;
        self.rotation.resize(N, Complex32::ZERO);
        for rotation in self.rotation.chunks_exact_mut(8) {
            for (rotation, phase) in rotation.iter_mut().zip(&mut phases) {
                *rotation = *phase;
                *phase *= advance;
            }
        }
        for ((out, sample), rotation) in self
            .bins
            .iter_mut()
            .zip(&self.samples[start..start + N])
            .zip(&self.rotation)
        {
            *out = *sample * *rotation;
        }
        fft.process_with_scratch(&mut self.bins, &mut self.fft_scratch);
    }

    fn run(&mut self, jobs: &[Option<Job>], shared: &Shared<'_>) {
        let mut partials = std::mem::take(&mut self.partials);
        partials.resize_with(jobs.len(), Partial::default);
        for (job, partial) in jobs.iter().zip(&mut partials) {
            let Some(job) = job else {
                continue;
            };
            self.transform(job.at + CP - BACK, job.cfo, shared.fft);
            let observed: [Complex32; PILOTS.len()] = std::array::from_fn(|i| {
                self.bins[bin(PILOTS[i])] * shared.windows[i] * f32::from(PILOT_SIGNS[i])
            });
            let (pilots, reset) = track_pilots(
                &mut self.tracked,
                &mut self.estimates,
                &observed,
                job.at as f32 - job.expected as f32,
            );
            self.pilots = pilots;
            self.estimated &= !reset;
            self.estimate(job.phase.unwrap(), shared, &observed);
            let sample = (-8i16..=3)
                .map(|k| self.bins[bin(k)].norm_sqr())
                .sum::<f32>()
                / 12.0;
            self.noise = if self.noise == 0.0 {
                sample
            } else {
                0.98 * self.noise + 0.02 * sample
            };
            let power = self.pilots.iter().map(|p| p.norm_sqr()).sum::<f32>() / PILOTS.len() as f32;
            self.quality +=
                QUALITY_RATE * (10.0 * (power / self.noise.max(1e-20)).log10() - self.quality);
            self.precise = self.quality > PRECISE_SNR + if self.precise { -0.5 } else { 0.5 };
            self.combine(&shared.carriers[job.phase.unwrap()], partial);
        }
        self.partials = partials;
    }

    fn estimate(
        &mut self,
        phase: usize,
        shared: &Shared<'_>,
        observed: &[Complex32; PILOTS.len()],
    ) {
        if self.estimated {
            for estimate in &mut self.estimates {
                estimate.age += 1.0;
            }
            self.fit(shared, observed);
            let mut references_re = [0.0f32; POINTS];
            let mut references_im = [0.0f32; POINTS];
            let columns = shared.basis[phase * TAPS * 2 * POINTS..].chunks_exact(2 * POINTS);
            for (tap, column) in self.taps.iter().zip(columns) {
                let (column_re, column_im) = column.split_at(POINTS);
                for (((re, im), &a_re), &a_im) in references_re
                    .iter_mut()
                    .zip(&mut references_im)
                    .zip(column_re)
                    .zip(column_im)
                {
                    *re += a_re * tap.re - a_im * tap.im;
                    *im += a_re * tap.im + a_im * tap.re;
                }
            }
            for (j, m) in (phase..GRID).step_by(4).enumerate() {
                let Some(point) = &shared.scattered[m] else {
                    continue;
                };
                let reference = Complex32::new(references_re[j], references_im[j]);
                let seen = self.bins[point.bin] * point.window * SCATTERED_SCALE;
                let seen = if (seen * reference.conj()).re < 0.0 {
                    -seen
                } else {
                    seen
                };
                let estimate = &mut self.estimates[m];
                let age = estimate.age.max(1.0);
                let predicted = estimate.now();
                estimate.value = predicted + GRID_RATE * (seen - predicted);
                estimate.trend += TREND_RATE / age * (seen - predicted);
                estimate.age = 0.0;
            }
        } else {
            for (estimate, point) in self.estimates.iter_mut().zip(shared.scattered) {
                if let Some(point) = point {
                    let low = self.pilots[point.pilot];
                    *estimate = Estimate {
                        value: low + point.fraction * (self.pilots[point.pilot + 1] - low),
                        ..Estimate::default()
                    };
                }
            }
            self.estimated = true;
        }
        self.fit(shared, observed);
        self.response.fill(Complex32::ZERO);
        for (tap, &value) in self.taps.iter().enumerate() {
            self.response[(FIRST_TAP + tap as i32).rem_euclid(N as i32) as usize] = value;
        }
        shared
            .fft
            .process_with_scratch(&mut self.response, &mut self.fft_scratch);
    }

    fn fit(&mut self, shared: &Shared<'_>, observed: &[Complex32; PILOTS.len()]) {
        let mut re = [0.0f32; PADDED_TAPS];
        let mut im = [0.0f32; PADDED_TAPS];
        let observations = self
            .estimates
            .iter()
            .zip(shared.scattered)
            .filter(|(_, point)| point.is_some())
            .map(|(estimate, _)| estimate.now())
            .chain(observed.iter().copied());
        for (value, column) in observations.zip(shared.fit.chunks_exact(2 * PADDED_TAPS)) {
            let (column_re, column_im) = column.split_at(PADDED_TAPS);
            for (((re, im), &a_re), &a_im) in
                re.iter_mut().zip(&mut im).zip(column_re).zip(column_im)
            {
                *re += a_re * value.re - a_im * value.im;
                *im += a_re * value.im + a_im * value.re;
            }
        }
        for ((tap, re), im) in self.taps.iter_mut().zip(re).zip(im) {
            *tap = Complex32::new(re, im);
        }
    }

    fn combine(&mut self, carriers: &[DataCarrier], partial: &mut Partial) {
        let count = carriers.len();
        self.received_re.resize(count, 0.0);
        self.received_im.resize(count, 0.0);
        self.gain_re.resize(count, 0.0);
        self.gain_im.resize(count, 0.0);
        for buffer in [
            &mut partial.sum_re,
            &mut partial.sum_im,
            &mut partial.weight,
        ] {
            buffer.resize(count, 0.0);
        }
        let inverse_noise = (0.5 * self.noise).max(1e-12).recip();
        let mut raw = 0.0;
        for ((((received_re, received_im), gain_re), gain_im), carrier) in self
            .received_re
            .iter_mut()
            .zip(&mut self.received_im)
            .zip(&mut self.gain_re)
            .zip(&mut self.gain_im)
            .zip(carriers)
        {
            let gain = if self.precise {
                self.response[carrier.bin]
            } else {
                let low = self.pilots[carrier.pilot];
                low + carrier.fraction * (self.pilots[carrier.pilot + 1] - low)
            };
            let received = self.bins[carrier.bin];
            raw += received.norm_sqr();
            let received = received * carrier.window;
            *received_re = received.re;
            *received_im = received.im;
            *gain_re = gain.re;
            *gain_im = gain.im;
        }
        for ((((((sum_re, sum_im), weight), &received_re), &received_im), &gain_re), &gain_im) in
            partial
                .sum_re
                .iter_mut()
                .zip(&mut partial.sum_im)
                .zip(&mut partial.weight)
                .zip(&self.received_re)
                .zip(&self.received_im)
                .zip(&self.gain_re)
                .zip(&self.gain_im)
        {
            *sum_re = (received_re * gain_re + received_im * gain_im) * inverse_noise;
            *sum_im = (received_im * gain_re - received_re * gain_im) * inverse_noise;
            *weight = (gain_re * gain_re + gain_im * gain_im) * inverse_noise;
        }
        partial.raw = raw;
    }
}

fn track_pilots(
    tracked: &mut Option<[Complex32; PILOTS.len()]>,
    estimates: &mut [Estimate; GRID],
    observed: &[Complex32; PILOTS.len()],
    shift: f32,
) -> ([Complex32; PILOTS.len()], bool) {
    let Some(pilots) = tracked else {
        *tracked = Some(*observed);
        return (*observed, true);
    };
    if shift != 0.0 {
        for (pilot, &k) in pilots.iter_mut().zip(&PILOTS) {
            *pilot *= Complex32::from_polar(1.0, TAU * shift * f32::from(k + 1) / N as f32);
        }
        for (m, estimate) in estimates.iter_mut().enumerate() {
            let k = grid_carrier(m);
            estimate.turn(Complex32::from_polar(
                1.0,
                TAU * shift * f32::from(k + 1) / N as f32,
            ));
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
        return (*observed, true);
    }
    let common = sum / energy;
    for estimate in estimates.iter_mut() {
        estimate.turn(common);
    }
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
    for (m, estimate) in estimates.iter_mut().enumerate() {
        estimate.turn(Complex32::from_polar(
            1.0,
            slope * (f32::from(grid_carrier(m)) - mean),
        ));
    }
    (*pilots, false)
}

fn fit_matrix(scattered: &[Option<DataCarrier>]) -> Vec<f32> {
    let places: Vec<i16> = scattered
        .iter()
        .enumerate()
        .filter(|(_, point)| point.is_some())
        .map(|(m, _)| grid_carrier(m))
        .chain(PILOTS)
        .collect();
    let model = |row: usize, tap: usize| {
        let delay = f64::from(FIRST_TAP) + tap as f64;
        Complex64::from_polar(
            1.0,
            -std::f64::consts::TAU * bin(places[row]) as f64 * delay / N as f64,
        )
    };
    let width = TAPS + places.len();
    let mut system = vec![Complex64::ZERO; TAPS * width];
    for a in 0..TAPS {
        for b in 0..TAPS {
            system[a * width + b] = (0..places.len())
                .map(|r| model(r, a).conj() * model(r, b))
                .sum();
        }
        for r in 0..places.len() {
            system[a * width + TAPS + r] = model(r, a).conj();
        }
    }
    for column in 0..TAPS {
        let pivot = (column..TAPS)
            .max_by(|&a, &b| {
                system[a * width + column]
                    .norm()
                    .total_cmp(&system[b * width + column].norm())
            })
            .unwrap();
        for i in 0..width {
            system.swap(column * width + i, pivot * width + i);
        }
        let scale = system[column * width + column].inv();
        for i in 0..width {
            system[column * width + i] *= scale;
        }
        for row in 0..TAPS {
            if row != column {
                let factor = system[row * width + column];
                for i in 0..width {
                    let value = system[column * width + i];
                    system[row * width + i] -= factor * value;
                }
            }
        }
    }
    let mut fit = vec![0.0; 2 * PADDED_TAPS * places.len()];
    for (r, column) in fit.chunks_exact_mut(2 * PADDED_TAPS).enumerate() {
        let (column_re, column_im) = column.split_at_mut(PADDED_TAPS);
        for tap in 0..TAPS {
            let value = system[tap * width + TAPS + r];
            column_re[tap] = value.re as f32;
            column_im[tap] = value.im as f32;
        }
    }
    fit
}

fn model(k: i16, tap: usize) -> Complex32 {
    let delay = (FIRST_TAP + tap as i32) as f32;
    Complex32::from_polar(1.0, -TAU * bin(k) as f32 * delay / N as f32)
}

fn grid_carrier(m: usize) -> i16 {
    FIRST_CARRIER + 8 * m as i16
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

fn carrier(k: i16) -> DataCarrier {
    let right = PILOTS
        .partition_point(|&pilot| pilot < k)
        .clamp(1, PILOTS.len() - 1);
    let pilot = right - 1;
    DataCarrier {
        bin: bin(k),
        pilot,
        fraction: (k - PILOTS[pilot]) as f32 / (PILOTS[right] - PILOTS[pilot]) as f32,
        window: window(k),
    }
}

fn window(k: i16) -> Complex32 {
    Complex32::from_polar(1.0, TAU * BACK as f32 * f32::from(k + 1) / N as f32)
}

fn bin(k: i16) -> usize {
    ((k + 1) as usize) & (N - 1)
}

#[cfg(test)]
mod tests;
