mod cli;
mod dataset;
#[cfg(test)]
mod eval;
mod hdzero;
mod latency;
mod score;
mod synth;
mod video;

use std::fs::File;
use std::io::{self, IsTerminal, Read, Write};
use std::os::fd::AsFd;
use std::process::ExitCode;
use std::thread;
use std::time::{Duration, Instant};

use cli::{Command, Config};
use hdzero::{Demodulator, PictureDecoder, Repair, Resampler};
use latency::{IngressClock, Latencies};
use video::{Frame, ImageProcessor, Passthrough};

const BLOCK_BYTES: usize = 8192 * 4;

fn receive(
    config: &Config,
    mut input: impl Read,
    mut antenna_b: Option<impl Read>,
    mut output: impl Write,
    mut processor: impl ImageProcessor,
) -> io::Result<()> {
    let layout = config.format.layout();
    let mut resampler = Resampler::new(config.input_msps, layout.ofdm_msps, config.offset_hz);
    let mut resampler_b = Resampler::new(config.input_msps, layout.ofdm_msps, config.offset_hz);
    let antennas = 1 + usize::from(antenna_b.is_some());
    let mut demodulator = Demodulator::with_antennas(layout, config.repair, antennas);
    let picture_decoder = PictureDecoder::new(layout);
    let mut repair = config.repair.then(|| Repair::new(layout));
    let gap = 4 * u64::from(layout.ofdm_msps) * 1_000_000 / layout.fps as u64;
    let mut previous_frame = None;
    let mut bytes = vec![0; BLOCK_BYTES];
    let mut iq = Vec::with_capacity(BLOCK_BYTES / 4);
    let mut bytes_b = vec![0; BLOCK_BYTES];
    let mut iq_b = Vec::with_capacity(BLOCK_BYTES / 4);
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
        if let Some(antenna_b) = &mut antenna_b {
            match antenna_b.read_exact(&mut bytes_b[..complete]) {
                Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => break,
                result => result?,
            }
        }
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
            let streams: &[&[_]] = if antenna_b.is_some() {
                resampler_b.process(&bytes_b[..complete], &mut iq_b);
                &[&iq, &iq_b]
            } else {
                &[&iq]
            };
            demodulator.process_antennas(streams, |cells, update| {
                if repair.is_none() {
                    picture_decoder.decode_rows(cells, &mut pixels, update.rows);
                }
                let Some((first, last)) = update.completed else {
                    return true;
                };
                if let (Some(repair), Some(uncertainty)) = (&mut repair, update.uncertainty) {
                    if previous_frame
                        .is_some_and(|previous: u64| first.saturating_sub(previous) > gap)
                    {
                        repair.reset();
                    }
                    previous_frame = Some(first);
                    repair.process(cells, uncertainty, &mut pixels);
                }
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
            if let Some(repair) = &repair {
                let stats = repair.stats;
                eprintln!(
                    "repair trusted={} partial={} erased={} capped={} motion={:.1},{:.1} zoom={:.4}",
                    stats.trusted,
                    stats.partial,
                    stats.erased,
                    stats.capped,
                    stats.model.x,
                    stats.model.y,
                    stats.model.zoom
                );
            }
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

fn run(command: Command) -> io::Result<()> {
    if let Command::Score {
        truth,
        decoded,
        width,
        height,
        aligned,
    } = &command
    {
        return score::run(truth, decoded, *width, *height, aligned.as_deref());
    }
    if let Command::Dataset(config) = &command {
        return dataset::run(config);
    }
    let stdout = io::stdout();
    if stdout.is_terminal() {
        return Err(io::Error::other(
            "pipe or redirect stdout for raw RGBX or CS16 output",
        ));
    }
    let output = File::from(stdout.as_fd().try_clone_to_owned()?);
    match command {
        Command::Iq(config) => match &config.source {
            Some(path) => {
                let antenna_b = config.antenna_b.as_ref().map(File::open).transpose()?;
                receive(&config, File::open(path)?, antenna_b, output, Passthrough)
            }
            None => receive(
                &config,
                io::stdin().lock(),
                None::<File>,
                output,
                Passthrough,
            ),
        },
        Command::Synth(config) => synth::run(&config, output),
        Command::Score { .. } | Command::Dataset(_) => unreachable!(),
    }
}

fn main() -> ExitCode {
    let command = match cli::parse(std::env::args_os().skip(1)) {
        Ok(Some(command)) => command,
        Ok(None) => {
            println!("{}", cli::USAGE);
            return ExitCode::SUCCESS;
        }
        Err(error) => {
            eprintln!("{error}\n{}", cli::USAGE);
            return ExitCode::from(2);
        }
    };
    match run(command) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) if error.kind() == io::ErrorKind::BrokenPipe => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("hdzero-vrx: {error}");
            ExitCode::FAILURE
        }
    }
}
