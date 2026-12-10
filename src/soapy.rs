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

pub struct Tuning {
    pub centre_hz: f64,
    pub rate: f64,
    pub gain_db: f64,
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
    for &channel in &channels {
        device.set_sample_rate(Direction::Rx, channel, tuning.rate)?;
        device.set_frequency(Direction::Rx, channel, tuning.centre_hz, ())?;
        device.set_gain_mode(Direction::Rx, channel, false)?;
        device.set_gain(Direction::Rx, channel, tuning.gain_db)?;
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

fn sample(value: f32) -> u32 {
    let scaled = (value * FULL_SCALE).clamp(-FULL_SCALE, FULL_SCALE - 1.0);
    ((scaled + ROUND).to_bits() & 0x7f_ffff).wrapping_sub(ROUND_OFFSET) & 0xffff
}
