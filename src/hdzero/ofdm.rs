use std::collections::VecDeque;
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
const MOMENT_RATE: f32 = 1.0 / 64.0;
const KURTOSIS: f32 = 1.18;
const SCATTERED_SCALE: f32 = 0.75;
const WINDOW_SYMBOLS: usize = 32;
const LOOK: usize = WINDOW_SYMBOLS / 2 - 1;
const GAIN_EVERY: usize = 4;
const REFERENCE_RATE: f32 = 1.0 / 64.0;
const NOISE_RATE: f32 = 1.0 / 64.0;
const COHERENT: f32 = 0.5;
const LOST_PILOTS: usize = 8;
const COMB: usize = GRID / 4;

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
    rotation: Vec<Complex32>,
    fft_scratch: Vec<Complex32>,
    last_symbol: Option<u64>,
    seen: usize,
    reference: Option<[Complex32; PILOTS.len()]>,
    bad: usize,
    noise: f32,
    bands: Vec<Complex32>,
    raws: [f32; LOOK + 1],
    squares: Vec<Complex32>,
    window_phases: [u8; WINDOW_SYMBOLS],
    sums: [Complex64; GRID],
    counts: [u32; GRID],
    amplitude: [f32; GRID + 1],
    gain: Vec<Complex32>,
    gain_power: Vec<f32>,
    partials: Vec<Partial>,
}

#[derive(Default)]
struct Partial {
    sum_re: Vec<f32>,
    sum_im: Vec<f32>,
    weight: Vec<f32>,
    pilots: [Complex32; PILOTS.len()],
    raw: f32,
    present: bool,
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
    cfo: f32,
    symbol: u64,
    score: f32,
    phase: Option<usize>,
    dc: Option<f32>,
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
    carriers: &'a [Vec<usize>; 4],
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
    delayed: VecDeque<Job>,
    carriers: [Vec<usize>; 4],
    halves: [usize; 4],
    dc: Option<f32>,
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
        let carriers: [Vec<usize>; 4] = DATA_CARRIERS.map(|carriers| {
            carriers
                .iter()
                .map(|&k| (k - FIRST_CARRIER) as usize)
                .collect()
        });
        let halves = DATA_CARRIERS.map(|carriers| carriers.partition_point(|&k| k > 0));
        Self {
            antennas: (0..count)
                .map(|_| {
                    Box::new(Antenna::new(
                        2 * ACQUIRE_SAMPLES,
                        fft.get_inplace_scratch_len(),
                    ))
                })
                .collect(),
            helpers: (0..if count > 1 { count } else { 0 })
                .map(|_| Helper::spawn(fft.clone(), carriers.clone()))
                .collect(),
            fft,
            combiner: Combiner::default(),
            jobs: Vec::new(),
            flying: false,
            flying_jobs: Vec::new(),
            ready: Vec::new(),
            ready_partials: (0..count).map(|_| Vec::new()).collect(),
            delayed: VecDeque::new(),
            carriers,
            halves,
            dc: None,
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

    pub fn set_leak(&mut self, carrier: Option<f32>) {
        self.dc = carrier;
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
        let (mut at, prefix, score) = self.align_prefix(self.cursor);
        if score < 0.42 {
            at = self.cursor;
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
            cfo: timing.cfo,
            symbol,
            score,
            dc: self.dc,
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
            let Some(job) = job else {
                self.dropped += u64::from(self.frame.take().is_some());
                self.delayed.clear();
                continue;
            };
            if self
                .delayed
                .back()
                .is_some_and(|last| last.symbol + 1 != job.symbol)
            {
                self.delayed.clear();
            }
            self.delayed.push_back(job);
            if !self.ready_partials[0][index].present {
                continue;
            }
            let job = self.delayed.pop_front().unwrap();
            if open {
                open = self.finish(index, &job, on_picture);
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
        let raw = self
            .combiner
            .total(&self.ready_partials, index, self.halves[phase]);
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
    fn total(&mut self, partials: &[Vec<Partial>], index: usize, half: usize) -> f32 {
        let first = &partials[0][index];
        self.sum_re.clone_from(&first.sum_re);
        self.sum_im.clone_from(&first.sum_im);
        self.weight.clone_from(&first.weight);
        let mut pilots = first.pilots;
        let mut raw = first.raw;
        for partials in &partials[1..] {
            let partial = &partials[index];
            let agree = |range: Range<usize>| {
                let product: f32 = range
                    .map(|i| {
                        first.sum_re[i] * partial.sum_re[i] + first.sum_im[i] * partial.sum_im[i]
                    })
                    .sum();
                if product < 0.0 { -1.0 } else { 1.0 }
            };
            let count = first.sum_re.len();
            let signs = [agree(0..half), agree(half..count)];
            for (i, total) in self.sum_re.iter_mut().enumerate() {
                *total += signs[usize::from(i >= half)] * partial.sum_re[i];
            }
            for (i, total) in self.sum_im.iter_mut().enumerate() {
                *total += signs[usize::from(i >= half)] * partial.sum_im[i];
            }
            for (total, value) in self.weight.iter_mut().zip(&partial.weight) {
                *total += value;
            }
            for (i, (total, value)) in pilots.iter_mut().zip(&partial.pilots).enumerate() {
                *total += signs[usize::from(i < PILOTS.len() / 2)] * value;
            }
            raw += partial.raw;
        }
        let vote = |range: Range<usize>| {
            let votes: i32 = range
                .map(|i| i32::from(PILOT_SIGNS[i]) * if pilots[i].re > 0.0 { 1 } else { -1 })
                .sum();
            if votes < 0 { -1.0 } else { 1.0 }
        };
        let signs = [
            vote(PILOTS.len() / 2..PILOTS.len()),
            vote(0..PILOTS.len() / 2),
        ];
        for (i, (re, im)) in self.sum_re.iter_mut().zip(&mut self.sum_im).enumerate() {
            let sign = signs[usize::from(i >= half)];
            *re *= sign;
            *im *= sign;
        }
        raw
    }
}

impl Helper {
    fn spawn(fft: Arc<dyn Fft<f32>>, carriers: [Vec<usize>; 4]) -> Self {
        let (work, inbox) = sync_channel::<Work>(1);
        let (outbox, done) = sync_channel::<Work>(1);
        thread::spawn(move || {
            let shared = Shared {
                fft: &*fft,
                carriers: &carriers,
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
            spare: Some(Box::new(Antenna::new(0, 0))),
        }
    }
}

impl Antenna {
    fn new(samples: usize, scratch: usize) -> Self {
        Self {
            samples: Vec::with_capacity(samples),
            bins: [Complex32::ZERO; N],
            rotation: Vec::new(),
            fft_scratch: vec![Complex32::ZERO; scratch],
            last_symbol: None,
            seen: 0,
            reference: None,
            bad: 0,
            noise: 0.0,
            bands: vec![Complex32::ZERO; (LOOK + 1) * CARRIERS],
            raws: [0.0; LOOK + 1],
            squares: vec![Complex32::ZERO; WINDOW_SYMBOLS * COMB],
            window_phases: [0; WINDOW_SYMBOLS],
            sums: [Complex64::ZERO; GRID],
            counts: [0; GRID],
            amplitude: [0.0; GRID + 1],
            gain: vec![Complex32::ZERO; GRID * 8],
            gain_power: vec![0.0; GRID * 8],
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
            partial.present = false;
            let Some(job) = job else {
                self.last_symbol = None;
                continue;
            };
            self.transform(job.at + CP - BACK, job.cfo, shared.fft);
            if self.last_symbol.is_none_or(|last| last + 1 != job.symbol) {
                self.seen = 0;
                self.reference = None;
                self.bad = 0;
                self.sums = [Complex64::ZERO; GRID];
                self.counts = [0; GRID];
            }
            self.last_symbol = Some(job.symbol);
            self.take_symbol(job.phase.unwrap());
            if self.seen > LOOK {
                let dc = job.dc.map(|dc| dc - job.cfo * N as f32 / TAU);
                self.equalize(shared, dc, partial);
            }
        }
        self.partials = partials;
    }

    fn take_symbol(&mut self, phase: usize) {
        let slot = self.seen % WINDOW_SYMBOLS;
        if self.seen >= WINDOW_SYMBOLS {
            let leaving = self.window_phases[slot] as usize;
            for n in (leaving..GRID).step_by(4) {
                let square = self.squares[slot * COMB + n / 4];
                self.sums[n] -= Complex64::new(square.re.into(), square.im.into());
                self.counts[n] -= 1;
            }
        }
        let reference = *self
            .reference
            .get_or_insert(PILOTS.map(|k| self.bins[bin(k)]));
        let mut magnitudes = [0.0f32; PILOTS.len()];
        let mut angles = [0.0f32; PILOTS.len()];
        for (i, &k) in PILOTS.iter().enumerate() {
            let product = self.bins[bin(k)] * reference[i].conj();
            magnitudes[i] = product.norm() / (reference[i].norm_sqr() + 1e-30);
            angles[i] = product.arg();
        }
        let span = f32::from(PILOTS[PILOTS.len() - 1] - PILOTS[0]);
        let first_slope = angles
            .windows(2)
            .map(|pair| wrap(pair[1] - pair[0]))
            .sum::<f32>()
            / span;
        let mut sum = Complex32::ZERO;
        let mut magnitude = 0.0;
        for (i, angle) in angles.iter_mut().enumerate() {
            *angle = wrap(*angle - first_slope * f32::from(PILOTS[i]));
            sum += Complex32::from_polar(magnitudes[i], *angle);
            magnitude += magnitudes[i];
        }
        let common = sum.arg();
        let coherence = sum.norm() / (magnitude + 1e-30);
        let (mut sk, mut sa, mut skk, mut ska) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for (i, &angle) in angles.iter().enumerate() {
            let k = f32::from(PILOTS[i]);
            let angle = wrap(angle - common);
            sk += k;
            sa += angle;
            skk += k * k;
            ska += k * angle;
        }
        let count = PILOTS.len() as f32;
        let second_slope = (count * ska - sk * sa) / (count * skk - sk * sk);
        let phase_offset = common + (sa - second_slope * sk) / count;
        let slope = first_slope + second_slope;
        let good = coherence >= COHERENT;
        self.bad = if good { 0 } else { self.bad + 1 };
        let band_slot = self.seen % (LOOK + 1);
        let band = &mut self.bands[band_slot * CARRIERS..(band_slot + 1) * CARRIERS];
        let step = Complex32::from_polar(1.0, -slope);
        let mut turn =
            Complex32::from_polar(1.0, -(phase_offset + slope * f32::from(FIRST_CARRIER)));
        let mut raw = 0.0;
        for (j, value) in band.iter_mut().enumerate() {
            if j % 64 == 0 {
                turn = Complex32::from_polar(
                    1.0,
                    -(phase_offset + slope * f32::from(FIRST_CARRIER + j as i16)),
                );
            }
            let seen = self.bins[bin(FIRST_CARRIER + j as i16)];
            raw += seen.norm_sqr();
            *value = seen * turn;
            turn *= step;
        }
        self.raws[band_slot] = raw;
        if good && let Some(reference) = &mut self.reference {
            for (value, &k) in reference.iter_mut().zip(&PILOTS) {
                *value += REFERENCE_RATE * (band[(k - FIRST_CARRIER) as usize] - *value);
            }
        }
        if self.bad >= LOST_PILOTS && self.bad % 64 == LOST_PILOTS {
            self.reference = None;
        }
        let hole = (-8i16..=3)
            .filter(|&k| k != 0)
            .map(|k| band[(k - FIRST_CARRIER) as usize].norm_sqr())
            .sum::<f32>()
            / 11.0;
        self.noise = if self.noise <= 0.0 {
            hole
        } else {
            self.noise + NOISE_RATE * (hole - self.noise)
        };
        self.window_phases[slot] = phase as u8;
        for n in (phase..GRID).step_by(4) {
            let pilot = band[8 * n] * SCATTERED_SCALE;
            let square = pilot * pilot;
            self.squares[slot * COMB + n / 4] = square;
            self.sums[n] += Complex64::new(square.re.into(), square.im.into());
            self.counts[n] += 1;
        }
        self.seen += 1;
    }

    fn equalize(&mut self, shared: &Shared<'_>, dc: Option<f32>, partial: &mut Partial) {
        let out = self.seen - 1 - LOOK;
        if out.is_multiple_of(GAIN_EVERY) || out == 0 {
            channel_gain(
                &self.sums,
                &self.counts,
                dc,
                &mut self.amplitude,
                &mut self.gain,
                &mut self.gain_power,
            );
        }
        let phase = self.window_phases[out % WINDOW_SYMBOLS] as usize;
        let slot = out % (LOOK + 1);
        let band = &self.bands[slot * CARRIERS..(slot + 1) * CARRIERS];
        let carriers = &shared.carriers[phase];
        for buffer in [
            &mut partial.sum_re,
            &mut partial.sum_im,
            &mut partial.weight,
        ] {
            buffer.resize(carriers.len(), 0.0);
        }
        let inverse_noise = (0.5 * self.noise).max(1e-12).recip();
        for (((sum_re, sum_im), weight), &j) in partial
            .sum_re
            .iter_mut()
            .zip(&mut partial.sum_im)
            .zip(&mut partial.weight)
            .zip(carriers)
        {
            let q = self.gain_power[j] * inverse_noise;
            let z = band[j] * self.gain[j] * q;
            *sum_re = z.re;
            *sum_im = z.im;
            *weight = q;
        }
        for (pilot, &k) in partial.pilots.iter_mut().zip(&PILOTS) {
            let j = (k - FIRST_CARRIER) as usize;
            *pilot = band[j] * self.gain[j] * self.gain_power[j] * inverse_noise;
        }
        partial.raw = self.raws[slot];
        partial.present = true;
    }
}

fn wrap(angle: f32) -> f32 {
    angle - TAU * (angle / TAU).round()
}

fn half_angle(cosine: f32, sine: f32) -> Complex32 {
    Complex32::new(
        (0.5 * (1.0 + cosine)).max(0.0).sqrt(),
        (0.5 * (1.0 - cosine)).max(0.0).sqrt().copysign(sine),
    )
}

fn dc_comb(dc: f32) -> Option<usize> {
    let n = ((dc + 444.0) / 8.0).round();
    (n > 0.0 && n < (GRID - 1) as f32 && (8.0 * n - 444.0 - dc).abs() <= 1.5).then_some(n as usize)
}

fn channel_gain(
    sums: &[Complex64; GRID],
    counts: &[u32; GRID],
    dc: Option<f32>,
    amplitude: &mut [f32; GRID + 1],
    gain: &mut [Complex32],
    gain_power: &mut [f32],
) {
    let mut unit = [Complex32::ONE; GRID];
    for n in 0..GRID {
        let mean = if counts[n] > 0 {
            sums[n] / f64::from(counts[n])
        } else {
            Complex64::ONE
        };
        let mean = Complex32::new(mean.re as f32, mean.im as f32);
        let magnitude = mean.norm();
        amplitude[n] = magnitude.sqrt();
        let cosine = if magnitude > 0.0 {
            mean.re / magnitude
        } else {
            1.0
        };
        unit[n] = half_angle(cosine, mean.im);
    }
    if let Some(n) = dc.and_then(dc_comb) {
        let doubled: Complex32 = unit
            .windows(2)
            .map(|pair| {
                let step = pair[1] * pair[0].conj();
                step * step
            })
            .sum();
        let magnitude = doubled.norm();
        let turn = half_angle(
            if magnitude > 0.0 {
                doubled.re / magnitude
            } else {
                1.0
            },
            doubled.im,
        );
        let (a, b) = (unit[n - 1], unit[n + 1]);
        let sign = if (b * (a * turn * turn).conj()).re < 0.0 {
            -1.0
        } else {
            1.0
        };
        let filled = a * turn + sign * b * turn.conj();
        if filled.norm() > 0.0 {
            unit[n] = filled / filled.norm();
        }
        amplitude[n] = 0.5 * (amplitude[n - 1] + amplitude[n + 1]);
    }
    amplitude[GRID] = amplitude[GRID - 1];
    let mut previous = unit[0];
    let mut sign = 1.0;
    for value in &mut unit[1..] {
        if (*value * previous.conj()).re < 0.0 {
            sign = -sign;
        }
        previous = *value;
        *value *= sign;
    }
    for n in 0..GRID {
        let mut step = if n + 1 < GRID {
            unit[n + 1] * unit[n].conj()
        } else {
            Complex32::ONE
        };
        for _ in 0..3 {
            step = half_angle(step.re, step.im);
        }
        let step = step.conj();
        let change = (amplitude[n + 1] - amplitude[n]) / 8.0;
        let mut turn = unit[n].conj();
        for i in 0..8 {
            let level = amplitude[n] + change * i as f32;
            gain[8 * n + i] = turn / (level + 1e-30);
            gain_power[8 * n + i] = level * level;
            turn *= step;
        }
    }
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

fn bin(k: i16) -> usize {
    ((k + 1) as usize) & (N - 1)
}

#[cfg(test)]
mod tests;
