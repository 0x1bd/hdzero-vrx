use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::path::PathBuf;

use crate::hdzero::tx::{self, Options, Picture, Transmitter};
use crate::hdzero::{Demodulator, Format, PictureDecoder, Resampler, risk_map};

pub struct DatasetConfig {
    pub source: PathBuf,
    pub output: PathBuf,
    pub snr_db: f64,
    pub fade_rate: f64,
    pub seed: u64,
    pub antennas: usize,
    pub echoes: usize,
    pub swing_db: f64,
    pub flutter_hz: f64,
    pub leak_mhz: Option<f64>,
    pub overload_rate: f64,
}

pub fn run(config: &DatasetConfig) -> io::Result<()> {
    let layout = Format::Standard720p60.layout();
    let size = layout.frame_bytes();
    let mut source = Vec::new();
    File::open(&config.source)?.read_to_end(&mut source)?;
    let frames: Vec<&[u8]> = source.chunks_exact(size).collect();
    let count = frames.len() as u64;
    if count == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "source has no whole 960x720 RGBX frames",
        ));
    }
    let seconds = (count + 2) as f64 / 60.0;
    let surges = tx::random_surges(config.seed, seconds, config.overload_rate);
    let offset_hz = Options::default().offset_hz;
    let options = Options {
        snr_db: config.snr_db,
        fades: tx::merge_fades(
            tx::random_fades(config.seed, seconds, config.fade_rate, 3e-3, 20.0),
            &surges,
        ),
        seed: config.seed,
        antennas: tx::random_antennas(
            config.seed,
            config.antennas,
            config.snr_db,
            config.fade_rate,
            seconds,
            config.echoes,
        )
        .into_iter()
        .map(|antenna| tx::Antenna {
            swing_db: config.swing_db,
            flutter_hz: config.flutter_hz,
            fades: tx::merge_fades(antenna.fades, &surges),
            ..antenna
        })
        .collect(),
        leak_hz: config.leak_mhz.map(|mhz| offset_hz + mhz * 1e6),
        ..Options::default()
    };
    let antennas = config.antennas.max(1);
    let mut tx = Transmitter::new(layout, options, |frame, blocks: &mut Picture| {
        blocks.set_rgbx(layout, frames[(frame % count) as usize]);
        Ok(())
    });
    fs::create_dir_all(&config.output)?;
    let create = |name: &str| File::create(config.output.join(name)).map(BufWriter::new);
    let (mut received, mut truth, mut risks, mut index) = (
        create("received.rgb")?,
        create("truth.rgb")?,
        create("risk.f32")?,
        create("index.u32")?,
    );
    let decoder = PictureDecoder::new(layout);
    let frame_start = |frame: u64| 1056 * (426 * frame + frame / 7);
    let mut resamplers: Vec<Resampler> = (0..antennas)
        .map(|_| Resampler::new(40, 27, offset_hz))
        .collect();
    let mut demodulator = Demodulator::with_antennas(layout, true, antennas);
    let spacing = f64::from(layout.ofdm_msps) * 1e6 / 1024.0;
    demodulator.set_leak(
        config
            .leak_mhz
            .map(|mhz| (mhz * 1e6 / spacing) as f32 - 1.0),
    );
    let mut pixels = vec![0u8; size];
    let mut clean = vec![0u8; size];
    let mut blocks = Picture::new(layout);
    let mut sent_cells = Vec::new();
    let mut map = Vec::new();
    let mut samples = vec![vec![0i16; 2 * 65_536]; antennas];
    let mut bytes = Vec::new();
    let mut iq = vec![Vec::new(); antennas];
    let mut written = 0;
    while tx.position().0 < count + 2 {
        let mut outputs: Vec<&mut [i16]> = samples.iter_mut().map(Vec::as_mut_slice).collect();
        tx.fill_antennas(&mut outputs)?;
        for ((resampler, samples), iq) in resamplers.iter_mut().zip(&samples).zip(&mut iq) {
            bytes.clear();
            bytes.extend(samples.iter().flat_map(|sample| sample.to_le_bytes()));
            resampler.process(&bytes, iq);
        }
        let streams: Vec<&[_]> = iq.iter().map(Vec::as_slice).collect();
        let mut decoded = Vec::new();
        demodulator.process_antennas(&streams, |cells, update| {
            decoder.decode_rows(cells, &mut pixels, update.rows);
            if let (Some((first, _)), Some(uncertainty)) = (update.completed, update.uncertainty) {
                risk_map(layout, cells, uncertainty, &mut map);
                decoded.push((first, pixels.clone(), map.clone()));
            }
            true
        });
        for (first, picture, map) in decoded {
            let sent = (0..count + 2)
                .min_by_key(|&frame| frame_start(frame).abs_diff(first))
                .unwrap_or(0);
            if sent >= count {
                continue;
            }
            blocks.set_rgbx(layout, frames[sent as usize]);
            tx::encode(layout, &blocks, &mut sent_cells);
            decoder.decode_rows(&sent_cells, &mut clean, 0..layout.picture_rows());
            for (file, rgbx) in [(&mut received, &picture), (&mut truth, &clean)] {
                let rgb: Vec<u8> = rgbx
                    .chunks_exact(4)
                    .flat_map(|pixel| [pixel[0], pixel[1], pixel[2]])
                    .collect();
                file.write_all(&rgb)?;
            }
            let raw: Vec<u8> = map.iter().flat_map(|value| value.to_le_bytes()).collect();
            risks.write_all(&raw)?;
            index.write_all(&(sent as u32).to_le_bytes())?;
            written += 1;
        }
    }
    for file in [&mut received, &mut truth, &mut risks, &mut index] {
        file.flush()?;
    }
    eprintln!("dataset: {written}/{count} frames delivered");
    Ok(())
}
