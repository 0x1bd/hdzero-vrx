use std::io;
use std::sync::mpsc::{SyncSender, sync_channel};
use std::thread;

use rustfft::num_complex::Complex;
use soapysdr::{Device, Direction, ErrorCode};

use crate::recording::{self, Prefetch};

const SAMPLES: usize = 1 << 14;
const QUEUE: usize = 256;
const TIMEOUT_US: i64 = 1_000_000;
const FULL_SCALE: f32 = 32768.0;
const ROUND: f32 = 12_582_912.0;
const ROUND_OFFSET: u32 = 1 << 22;
const AUTO_START_DB: f64 = 18.0;
const AUTO_MIN_DB: f64 = 6.0;
const AUTO_MAX_DB: f64 = 30.0;
const STEP_DB: f64 = 6.0;
const HIGH_DBFS: f64 = -14.0;
const LOW_DBFS: f64 = -28.0;
const WINDOW_SECONDS: f64 = 0.05;
const RAISE_HOLD_SECONDS: f64 = 1.0;
const SETTLE_SECONDS: f64 = 0.1;

pub struct Tuning {
    pub centre_hz: f64,
    pub rate: f64,
    pub gain_db: Option<f64>,
    pub antennas: usize,
}

pub fn open(tuning: Tuning) -> io::Result<Vec<Prefetch>> {
    let (started, ready) = sync_channel(1);
    let mut senders = Vec::new();
    let mut readers = Vec::new();
    for _ in 0..tuning.antennas {
        let (sender, chunks) = sync_channel(QUEUE);
        senders.push(sender);
        readers.push(recording::chunks(chunks));
    }
    thread::spawn(move || {
        let mut started = Some(started);
        if let Err(error) = run(&tuning, &senders, &mut started) {
            let error = || io::Error::other(format!("SoapySDR: {error}"));
            match started {
                Some(started) => {
                    let _ = started.send(Err(error()));
                }
                None => {
                    for sender in &senders {
                        let _ = sender.send(Err(error()));
                    }
                }
            }
        }
    });
    ready
        .recv()
        .map_err(|_| io::Error::other("radio thread ended"))??;
    Ok(readers)
}

fn run(
    tuning: &Tuning,
    senders: &[SyncSender<io::Result<Vec<u8>>>],
    started: &mut Option<SyncSender<io::Result<()>>>,
) -> Result<(), soapysdr::Error> {
    let device = Device::new("driver=wsdr")?;
    let channels: Vec<usize> = (0..senders.len()).collect();
    let mut agc = tuning.gain_db.is_none().then(|| Agc::new(tuning.rate));
    let gain_db = tuning.gain_db.unwrap_or(AUTO_START_DB);
    for &channel in &channels {
        device.set_sample_rate(Direction::Rx, channel, tuning.rate)?;
        device.set_frequency(Direction::Rx, channel, tuning.centre_hz, ())?;
        device.set_gain_mode(Direction::Rx, channel, false)?;
        device.set_gain(Direction::Rx, channel, gain_db)?;
    }
    let mut stream = device.rx_stream::<Complex<f32>>(&channels)?;
    stream.activate(None)?;
    if let Some(started) = started.take() {
        let _ = started.send(Ok(()));
    }
    let mut overflows = 0u64;
    let mut buffers = vec![vec![Complex::new(0.0f32, 0.0); SAMPLES]; senders.len()];
    loop {
        let mut slices: Vec<&mut [Complex<f32>]> = buffers
            .iter_mut()
            .map(|buffer| buffer.as_mut_slice())
            .collect();
        let count = match stream.read(&mut slices, TIMEOUT_US) {
            Ok(count) => count,
            Err(error) if error.code == ErrorCode::Overflow => {
                overflows += 1;
                eprintln!("radio: samples lost ({overflows} times)");
                continue;
            }
            Err(error) if error.code == ErrorCode::Timeout => continue,
            Err(error) => return Err(error),
        };
        if let Some(agc) = &mut agc {
            let level = buffers
                .iter()
                .map(|buffer| power(&buffer[..count]))
                .fold(0.0, f64::max);
            if let Some(gain_db) = agc.update(level, count) {
                for &channel in &channels {
                    device.set_gain(Direction::Rx, channel, gain_db)?;
                }
                eprintln!("radio: gain {gain_db} dB");
            }
        }
        for (buffer, sender) in buffers.iter().zip(senders) {
            let mut bytes = vec![0; 4 * count];
            for (out, z) in bytes.chunks_exact_mut(4).zip(&buffer[..count]) {
                let pair = sample(z.re) | sample(z.im) << 16;
                out.copy_from_slice(&pair.to_le_bytes());
            }
            if sender.send(Ok(bytes)).is_err() {
                return Ok(());
            }
        }
    }
}

struct Agc {
    gain_db: f64,
    window: usize,
    hold: usize,
    settle: usize,
    power: f64,
    samples: usize,
    since_change: usize,
}

impl Agc {
    fn new(rate: f64) -> Self {
        Self {
            gain_db: AUTO_START_DB,
            window: (rate * WINDOW_SECONDS) as usize,
            hold: (rate * RAISE_HOLD_SECONDS) as usize,
            settle: (rate * SETTLE_SECONDS) as usize,
            power: 0.0,
            samples: 0,
            since_change: 0,
        }
    }

    fn update(&mut self, power: f64, count: usize) -> Option<f64> {
        self.power += power;
        self.samples += count;
        self.since_change += count;
        if self.samples < self.window {
            return None;
        }
        let level = 10.0 * (self.power / self.samples as f64).max(1e-12).log10();
        self.power = 0.0;
        self.samples = 0;
        if self.since_change < self.settle {
            return None;
        }
        let wanted = if level > HIGH_DBFS {
            (self.gain_db - STEP_DB).max(AUTO_MIN_DB)
        } else if level < LOW_DBFS && self.since_change >= self.hold {
            (self.gain_db + STEP_DB).min(AUTO_MAX_DB)
        } else {
            self.gain_db
        };
        if wanted == self.gain_db {
            return None;
        }
        self.gain_db = wanted;
        self.since_change = 0;
        Some(wanted)
    }
}

fn power(samples: &[Complex<f32>]) -> f64 {
    let mut lanes = [0.0f32; 8];
    for chunk in samples.chunks_exact(8) {
        for (lane, z) in lanes.iter_mut().zip(chunk) {
            *lane += z.norm_sqr();
        }
    }
    lanes.iter().map(|&lane| f64::from(lane)).sum()
}

fn sample(value: f32) -> u32 {
    let scaled = (value * FULL_SCALE).clamp(-FULL_SCALE, FULL_SCALE - 1.0);
    ((scaled + ROUND).to_bits() & 0x7f_ffff).wrapping_sub(ROUND_OFFSET) & 0xffff
}
