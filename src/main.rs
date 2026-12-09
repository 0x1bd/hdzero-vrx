mod cli;
mod hdzero;
mod latency;
mod video;

use std::fs::File;
use std::io::{self, IsTerminal, Read, Write};
use std::os::fd::AsFd;
use std::process::ExitCode;
use std::thread;
use std::time::{Duration, Instant};

use cli::Config;
use hdzero::{Demodulator, PictureDecoder, Resampler};
use latency::{IngressClock, Latencies};
use video::{Frame, ImageProcessor, Passthrough};

const BLOCK_BYTES: usize = 8192 * 4;

fn receive(
    config: &Config,
    mut input: impl Read,
    mut output: impl Write,
    mut processor: impl ImageProcessor,
) -> io::Result<()> {
    let layout = config.format.layout();
    let mut resampler = Resampler::new(config.input_msps, layout.ofdm_msps, config.offset_hz);
    let mut demodulator = Demodulator::new(layout);
    let picture_decoder = PictureDecoder::new(layout);
    let mut bytes = vec![0; BLOCK_BYTES];
    let mut iq = Vec::with_capacity(BLOCK_BYTES / 4);
    let mut pixels = vec![0; layout.frame_bytes()];
    let mut ingress = IngressClock::new(config.input_msps, layout.ofdm_msps);
    let mut latencies = Latencies::new();
    let mut pairs = 0u64;
    let mut retained = 0;
    let started = Instant::now();
    let mut report_at = started + Duration::from_secs(1);
    let mut error = None;
    eprintln!(
        "{}x{} at {} fps, {} MS/s, offset {:.0} Hz",
        layout.width, layout.height, layout.fps, config.input_msps, config.offset_hz,
    );

    loop {
        let count = match input.read(&mut bytes[retained..]) {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        if count == 0 {
            if retained != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "CS16 input ends with an incomplete I/Q pair",
                ));
            }
            break;
        }
        let available = retained + count;
        let complete = available / 4 * 4;
        pairs += (complete / 4) as u64;
        if config.realtime {
            let deadline =
                started + Duration::from_nanos(pairs * 1000 / u64::from(config.input_msps));
            let wait = deadline.saturating_duration_since(Instant::now());
            if !wait.is_zero() {
                thread::sleep(wait);
            }
        }
        if complete > 0 {
            ingress.record(pairs, Instant::now());
            resampler.process(&bytes[..complete], &mut iq);
            demodulator.process(&iq, |cells, update| {
                picture_decoder.decode_rows(cells, &mut pixels, update.rows);
                let Some((first, last)) = update.completed else {
                    return true;
                };
                let decoded = Instant::now();
                let mut frame = Frame {
                    pixels: &mut pixels,
                    layout,
                    first_input: ingress.arrival(first),
                    last_input: ingress.arrival(last),
                };
                processor.process(&mut frame);
                let processed = Instant::now();
                if let Err(failure) = output.write_all(&frame.pixels[..frame.layout.frame_bytes()])
                {
                    error = Some(failure);
                    return false;
                }
                let done = Instant::now();
                latencies.record([
                    done - frame.first_input,
                    decoded - frame.last_input,
                    processed - decoded,
                    done - processed,
                    done - frame.last_input,
                ]);
                true
            });
            if let Some(error) = error.take() {
                return Err(error);
            }
        }
        retained = available - complete;
        bytes.copy_within(complete..available, 0);
        let now = Instant::now();
        if now >= report_at {
            let (locked, evm, drops) = demodulator.status();
            latencies.report(locked, evm, drops);
            report_at = now + Duration::from_secs(1);
        }
    }
    output.flush()?;
    let (locked, evm, drops) = demodulator.status();
    latencies.report(locked, evm, drops);
    if latencies.frames == 0 {
        return Err(io::Error::other("no HDZero frames decoded"));
    }
    Ok(())
}

fn run(config: Config) -> io::Result<()> {
    let stdout = io::stdout();
    if stdout.is_terminal() {
        return Err(io::Error::other(
            "pipe or redirect stdout for raw RGBX output",
        ));
    }
    let output = File::from(stdout.as_fd().try_clone_to_owned()?);
    match &config.source {
        Some(path) => receive(&config, File::open(path)?, output, Passthrough),
        None => receive(&config, io::stdin().lock(), output, Passthrough),
    }
}

fn main() -> ExitCode {
    let config = match cli::parse(std::env::args_os().skip(1)) {
        Ok(Some(config)) => config,
        Ok(None) => {
            println!("{}", cli::USAGE);
            return ExitCode::SUCCESS;
        }
        Err(error) => {
            eprintln!("{error}\n{}", cli::USAGE);
            return ExitCode::from(2);
        }
    };
    match run(config) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) if error.kind() == io::ErrorKind::BrokenPipe => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("hdzero-vrx: {error}");
            ExitCode::FAILURE
        }
    }
}
