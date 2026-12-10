mod cli;
mod dataset;
#[cfg(test)]
mod eval;
mod hdzero;
mod latency;
#[cfg(feature = "network")]
mod network;
mod score;
mod synth;
mod video;
mod window;

use std::fs::File;
use std::io::{self, BufWriter, IsTerminal, Read, Write};
use std::ops::Range;
use std::os::fd::AsFd;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Mutex;
use std::sync::mpsc::{Receiver, Sender, SyncSender, channel, sync_channel};
use std::thread;
use std::time::{Duration, Instant};

use cli::{Command, Config};
use hdzero::{CellQuality, Demodulator, PictureDecoder, Repair, Resampler, risk_map};
use latency::{IngressClock, Latencies};
use rustfft::num_complex::Complex32;
use video::{Frame, ImageProcessor, Passthrough};

const BLOCK_BYTES: usize = 8192 * 4;
const QUEUE: usize = 16;

struct Block<T> {
    data: Vec<T>,
    pairs: u64,
    arrived: Instant,
}

struct Update {
    frame: u64,
    offset: usize,
    cells: Vec<u8>,
    rows: Range<usize>,
    completed: Option<Completed>,
}

struct Completed {
    first_sample: u64,
    first_input: Instant,
    last_input: Instant,
    uncertainty: Option<Vec<CellQuality>>,
}

type Status = Mutex<(bool, f32, u64)>;

fn recycled<T>(spares: &Receiver<Vec<T>>, capacity: usize) -> Vec<T> {
    spares
        .try_recv()
        .unwrap_or_else(|_| Vec::with_capacity(capacity))
}

fn receive(
    config: &Config,
    mut input: impl Read,
    mut antenna_b: Option<impl Read>,
    output: Option<impl Write + Send>,
    processor: impl ImageProcessor + Send,
) -> io::Result<()> {
    let layout = config.format.layout();
    let antennas = 1 + usize::from(antenna_b.is_some());
    let status: Status = Mutex::new((false, 0.0, 0));
    eprintln!(
        "{}x{} at {} fps, {} MS/s, offset {:.0} Hz",
        layout.width, layout.height, layout.fps, config.input_msps, config.offset_hz,
    );

    thread::scope(|scope| {
        let (update_sender, updates) = sync_channel::<Update>(QUEUE);
        let (cell_spares_sender, cell_spares) = channel::<Vec<u8>>();
        let status = &status;
        let (preview, shown) = if config.window {
            let columns = 1 + usize::from(config.network.is_some());
            let (preview, display) = window::open(layout.width, layout.height, columns);
            let shown = scope.spawn(move || display.run(|| *status.lock().unwrap()));
            (Some(preview), Some(shown))
        } else {
            (None, None)
        };
        let writer = scope.spawn(move || {
            write_frames(
                config,
                updates,
                cell_spares_sender,
                output,
                preview,
                processor,
                status,
            )
        });

        let mut iq_receivers = Vec::new();
        let mut iq_spare_senders = Vec::new();
        let mut byte_senders = Vec::new();
        let mut byte_spares = Vec::new();
        for _ in 0..antennas {
            let (byte_sender, blocks) = sync_channel::<Block<u8>>(QUEUE);
            let (byte_spare_sender, byte_spare) = channel::<Vec<u8>>();
            let (iq_sender, iq_receiver) = sync_channel::<Block<Complex32>>(QUEUE);
            let (iq_spare_sender, iq_spare) = channel::<Vec<Complex32>>();
            let mut resampler =
                Resampler::new(config.input_msps, layout.ofdm_msps, config.offset_hz);
            scope.spawn(move || {
                for block in blocks {
                    let mut iq = recycled(&iq_spare, BLOCK_BYTES / 4);
                    resampler.process(&block.data, &mut iq);
                    let next = Block {
                        data: iq,
                        pairs: block.pairs,
                        arrived: block.arrived,
                    };
                    let _ = byte_spare_sender.send(block.data);
                    if iq_sender.send(next).is_err() {
                        break;
                    }
                }
            });
            byte_senders.push(byte_sender);
            byte_spares.push(byte_spare);
            iq_receivers.push(iq_receiver);
            iq_spare_senders.push(iq_spare_sender);
        }

        scope.spawn(move || {
            demodulate(
                config,
                iq_receivers,
                iq_spare_senders,
                update_sender,
                cell_spares,
                status,
            )
        });

        let recorder = match &config.record {
            Some(path) => {
                let mut files = vec![File::create(path)?];
                if antenna_b.is_some() {
                    files.push(File::create(antenna_b_path(path))?);
                }
                let (sender, blocks) = sync_channel::<Vec<Vec<u8>>>(4 * QUEUE);
                Some((sender, scope.spawn(move || record(files, blocks))))
            }
            None => None,
        };
        let read = read_blocks(
            config,
            &mut input,
            antenna_b.as_mut(),
            &byte_senders,
            &byte_spares,
            recorder.as_ref().map(|(sender, _)| sender),
        );
        drop(byte_senders);
        let recorded = recorder.map_or(Ok(()), |(sender, recorder)| {
            drop(sender);
            recorder.join().expect("recording thread panicked")
        });
        let written = writer.join().expect("output thread panicked");
        let shown = shown.map_or(Ok(()), |shown| {
            shown.join().expect("window thread panicked")
        });
        read.and(recorded).and(written).and(shown)
    })
}

fn antenna_b_path(path: &Path) -> PathBuf {
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    path.with_file_name(format!("{stem}-b.cs16"))
}

fn record(files: Vec<File>, blocks: Receiver<Vec<Vec<u8>>>) -> io::Result<()> {
    let mut files: Vec<_> = files
        .into_iter()
        .map(|file| BufWriter::with_capacity(1 << 20, file))
        .collect();
    for block in blocks {
        for (file, data) in files.iter_mut().zip(&block) {
            file.write_all(data)?;
        }
    }
    for file in &mut files {
        file.flush()?;
    }
    Ok(())
}

fn read_blocks(
    config: &Config,
    input: &mut impl Read,
    mut antenna_b: Option<&mut impl Read>,
    senders: &[SyncSender<Block<u8>>],
    spares: &[Receiver<Vec<u8>>],
    recorder: Option<&SyncSender<Vec<Vec<u8>>>>,
) -> io::Result<()> {
    let mut bytes = vec![0; BLOCK_BYTES];
    let mut pairs = 0u64;
    let mut retained = 0;
    let started = Instant::now();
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
            return Ok(());
        }
        let available = retained + count;
        let complete = available / 4 * 4;
        let mut block_b = None;
        if let Some(antenna_b) = &mut antenna_b {
            let mut data = recycled(&spares[1], BLOCK_BYTES);
            data.resize(complete, 0);
            match antenna_b.read_exact(&mut data) {
                Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
                result => result?,
            }
            block_b = Some(data);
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
        if let Some(recorder) = recorder.filter(|_| complete > 0) {
            let block = std::iter::once(bytes[..complete].to_vec())
                .chain(block_b.clone())
                .collect();
            if recorder.send(block).is_err() {
                return Err(io::Error::other("recording stopped"));
            }
        }
        if complete > 0 {
            let arrived = Instant::now();
            let mut data = recycled(&spares[0], BLOCK_BYTES);
            data.clear();
            data.extend_from_slice(&bytes[..complete]);
            let blocks = std::iter::once(data).chain(block_b);
            for (sender, data) in senders.iter().zip(blocks) {
                let block = Block {
                    data,
                    pairs,
                    arrived,
                };
                if sender.send(block).is_err() {
                    return Ok(());
                }
            }
        }
        retained = available - complete;
        bytes.copy_within(complete..available, 0);
    }
}

fn demodulate(
    config: &Config,
    streams: Vec<Receiver<Block<Complex32>>>,
    spares: Vec<Sender<Vec<Complex32>>>,
    updates: SyncSender<Update>,
    cell_spares: Receiver<Vec<u8>>,
    status: &Status,
) {
    let layout = config.format.layout();
    let mut demodulator = Demodulator::with_antennas(
        layout,
        config.repair || config.network.is_some(),
        streams.len(),
    );
    let mut ingress = IngressClock::new(config.input_msps, layout.ofdm_msps);
    let mut blocks = Vec::with_capacity(streams.len());
    let mut sent = (u64::MAX, 0);
    loop {
        blocks.clear();
        let ended = !streams.iter().all(|stream| match stream.recv() {
            Ok(block) => {
                blocks.push(block);
                true
            }
            Err(_) => false,
        });
        let samples: Vec<&[Complex32]> = if ended {
            vec![&[]; streams.len()]
        } else {
            ingress.record(blocks[0].pairs, blocks[0].arrived);
            blocks.iter().map(|block| &block.data[..]).collect()
        };
        let mut open = true;
        demodulator.process_antennas(&samples, |cells, update| {
            if sent.0 != update.frame {
                sent = (update.frame, 0);
            }
            let mut delta = recycled(&cell_spares, cells.len());
            delta.clear();
            delta.extend_from_slice(&cells[sent.1..]);
            let offset = sent.1;
            sent.1 = cells.len();
            let completed = update.completed.map(|(first, last)| Completed {
                first_sample: first,
                first_input: ingress.arrival(first),
                last_input: ingress.arrival(last),
                uncertainty: update.uncertainty.map(<[CellQuality]>::to_vec),
            });
            open = updates
                .send(Update {
                    frame: update.frame,
                    offset,
                    cells: delta,
                    rows: update.rows,
                    completed,
                })
                .is_ok();
            open
        });
        *status.lock().unwrap() = demodulator.status();
        for (block, spare) in blocks.drain(..).zip(&spares) {
            let _ = spare.send(block.data);
        }
        if !open || ended {
            return;
        }
    }
}

fn write_frames(
    config: &Config,
    updates: Receiver<Update>,
    spares: Sender<Vec<u8>>,
    mut output: Option<impl Write>,
    mut preview: Option<window::Preview>,
    mut processor: impl ImageProcessor,
    status: &Status,
) -> io::Result<()> {
    let layout = config.format.layout();
    let picture_decoder = PictureDecoder::new(layout);
    let mut repair = config.repair.then(|| Repair::new(layout));
    let gap = 4 * u64::from(layout.ofdm_msps) * 1_000_000 / layout.fps as u64;
    let mut previous_frame = None;
    let mut pixels = vec![0; layout.frame_bytes()];
    let mut risk = Vec::new();
    let mut cells = Vec::with_capacity(layout.picture_cells());
    let mut frame_id = u64::MAX;
    let mut latencies = Latencies::new();
    let mut report_at = Instant::now() + Duration::from_secs(1);
    let report = |latencies: &mut Latencies, repair: &Option<Repair>| {
        let (locked, evm, drops) = *status.lock().unwrap();
        latencies.report(locked, evm, drops);
        if let Some(repair) = repair {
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
    };
    for update in updates {
        if update.frame != frame_id {
            frame_id = update.frame;
            cells.clear();
        }
        cells.truncate(update.offset);
        cells.extend_from_slice(&update.cells);
        let _ = spares.send(update.cells);
        if repair.is_none() {
            picture_decoder.decode_rows(&cells, &mut pixels, update.rows);
        }
        if let Some(completed) = update.completed {
            let first = completed.first_sample;
            let fresh =
                previous_frame.is_none_or(|previous: u64| first.saturating_sub(previous) > gap);
            previous_frame = Some(first);
            risk.clear();
            if let Some(uncertainty) = &completed.uncertainty {
                match &mut repair {
                    Some(repair) => {
                        if fresh {
                            repair.reset();
                        }
                        repair.process(&cells, uncertainty, &mut pixels);
                    }
                    None => risk_map(layout, &cells, uncertainty, &mut risk),
                }
            }
            let decoded = Instant::now();
            if let Some(preview) = &mut preview {
                preview.draw(0, &pixels);
            }
            let mut frame = Frame {
                pixels: &mut pixels,
                layout,
                risk: &risk,
                fresh,
                first_input: completed.first_input,
                last_input: completed.last_input,
            };
            processor.process(&mut frame);
            let processed = Instant::now();
            if let Some(output) = &mut output {
                output.write_all(&frame.pixels[..frame.layout.frame_bytes()])?;
            }
            if let Some(preview) = &mut preview {
                if config.network.is_some() {
                    preview.draw(1, frame.pixels);
                }
                if !preview.show() {
                    break;
                }
            }
            let done = Instant::now();
            latencies.record([
                done - frame.first_input,
                decoded - frame.last_input,
                processed - decoded,
                done - processed,
                done - frame.last_input,
            ]);
        }
        let now = Instant::now();
        if now >= report_at {
            report(&mut latencies, &repair);
            report_at = now + Duration::from_secs(1);
        }
    }
    if let Some(output) = &mut output {
        output.flush()?;
    }
    report(&mut latencies, &repair);
    if latencies.frames == 0 {
        return Err(io::Error::other("no HDZero frames decoded"));
    }
    Ok(())
}

#[cfg(feature = "network")]
fn processor(config: &Config) -> io::Result<Box<dyn ImageProcessor + Send>> {
    Ok(match &config.network {
        Some(path) => Box::new(
            network::Restorer::load(path, &config.widths, config.format.layout())
                .map_err(io::Error::other)?,
        ),
        None => Box::new(Passthrough),
    })
}

#[cfg(not(feature = "network"))]
fn processor(config: &Config) -> io::Result<Box<dyn ImageProcessor + Send>> {
    match config.network {
        Some(_) => Err(io::Error::other(
            "built without the network feature (cargo build --features network)",
        )),
        None => Ok(Box::new(Passthrough)),
    }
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
    let windowed = matches!(&command, Command::Iq(config) if config.window);
    if !windowed && stdout.is_terminal() {
        return Err(io::Error::other(
            "pipe or redirect stdout for raw RGBX or CS16 output",
        ));
    }
    let output = File::from(stdout.as_fd().try_clone_to_owned()?);
    match command {
        Command::Iq(config) => {
            let processor = processor(&config)?;
            let output = (!config.window).then_some(output);
            match &config.source {
                Some(path) => {
                    let antenna_b = config.antenna_b.as_ref().map(File::open).transpose()?;
                    receive(&config, File::open(path)?, antenna_b, output, processor)
                }
                None => receive(&config, io::stdin().lock(), None::<File>, output, processor),
            }
        }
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
