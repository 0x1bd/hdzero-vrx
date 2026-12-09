use std::time::{Duration, Instant};

use crate::hdzero::tx::{self, Options, Picture, Transmitter};
use crate::hdzero::{Demodulator, Format, PictureDecoder, Repair, Resampler};
use crate::synth::render_flight;

const BROKEN: u32 = 12 * 64 * 3;
const BIT_EDGES: [f32; 5] = [1e-3, 1e-2, 0.05, 0.2, 0.4];

#[derive(Default)]
pub struct Report {
    pub sent: u64,
    pub delivered: usize,
    pub dropped: u64,
    pub blocks: usize,
    pub broken: usize,
    pub repaired_broken: usize,
    pub smudged: usize,
    pub repaired_smudged: usize,
    pub repair: Duration,
    pub worst_repair: Duration,
    pub repair_counts: [usize; 4],
    pub by_kind: [(usize, usize, usize); 3],
    pub frames_with_breakup: usize,
    pub radio: Duration,
    pub bits: [[(usize, usize, f64); 6]; 4],
}

impl Report {
    pub fn print(&self, name: &str) {
        let percent = |a: usize, b: usize| 100.0 * a as f64 / b.max(1) as f64;
        println!(
            "{name}: delivered {}/{} dropped {} broken {:.2}% -> {:.2}% coarse {:.2}% -> {:.2}% frames_with_breakup={} radio {:.2} ms/frame repair {:.2} ms/frame worst {:.2}",
            self.delivered,
            self.sent,
            self.dropped,
            percent(self.broken, self.blocks),
            percent(self.repaired_broken, self.blocks),
            percent(self.smudged, self.blocks),
            percent(self.repaired_smudged, self.blocks),
            self.frames_with_breakup,
            self.radio.as_secs_f64() * 1e3 / self.sent.max(1) as f64,
            self.repair.as_secs_f64() * 1e3 / self.delivered.max(1) as f64,
            self.worst_repair.as_secs_f64() * 1e3,
        );
        let [trusted, partial, erased, capped] = self.repair_counts;
        let luma = (trusted + partial + erased).max(1);
        println!(
            "    luma blocks trusted {:.1}% partial {:.1}% erased {:.1}% capped {:.2}%",
            percent(trusted, luma),
            percent(partial, luma),
            percent(erased, luma),
            percent(capped, luma)
        );
        for (name, (count, was, is)) in ["trusted", "partial", "erased"].iter().zip(self.by_kind) {
            println!(
                "    {name}: {count} broken before {:.1}% after {:.1}%",
                percent(was, count),
                percent(is, count)
            );
        }
        if std::env::var_os("EVAL_DETAIL").is_none() {
            return;
        }
        for (bit, bins) in self.bits.iter().enumerate() {
            let line: Vec<String> = bins
                .iter()
                .map(|&(count, wrong, predicted)| {
                    format!(
                        "{count}:{:.4}/{:.4}",
                        wrong as f64 / count.max(1) as f64,
                        predicted / count.max(1) as f64
                    )
                })
                .collect();
            println!("    bit{bit} actual/predicted {}", line.join(" "));
        }
    }
}

pub fn run(options: Options, frames: u64) -> Report {
    let layout = Format::Standard720p60.layout();
    let options_antennas = options.antennas.len().max(1);
    let mut scratch = vec![0u8; layout.frame_bytes()];
    let mut tx = Transmitter::new(layout, options, |frame, blocks: &mut Picture| {
        render_flight(frame, layout.width, layout.height, &mut scratch);
        blocks.set_rgbx(layout, &scratch);
        Ok(())
    });
    let decoder = PictureDecoder::new(layout);
    let truth_of = |frame: u64| {
        let mut rgbx = vec![0u8; layout.frame_bytes()];
        let mut blocks = Picture::new(layout);
        render_flight(frame, layout.width, layout.height, &mut rgbx);
        blocks.set_rgbx(layout, &rgbx);
        let mut cells = Vec::new();
        tx::encode(layout, &blocks, &mut cells);
        decoder.decode_rows(&cells, &mut rgbx, 0..layout.picture_rows());
        (rgbx, cells)
    };
    let frame_start = |frame: u64| 1056 * (426 * frame + frame / 7);
    let antennas = options_antennas;
    let mut resamplers: Vec<Resampler> = (0..antennas)
        .map(|_| Resampler::new(40, 27, -1.98e6))
        .collect();
    let mut demodulator = Demodulator::with_antennas(layout, true, antennas);
    let mut repair = Repair::new(layout);
    let mut repaired = vec![0u8; layout.frame_bytes()];
    let mut pixels = vec![0u8; layout.frame_bytes()];
    let mut samples = vec![vec![0i16; 2 * 65_536]; antennas];
    let mut bytes = Vec::new();
    let mut iq = vec![Vec::new(); antennas];
    let mut report = Report {
        sent: frames,
        ..Report::default()
    };
    let mut errors = vec![0u32; layout.width / 8 * layout.picture_rows()];
    while tx.position().0 < frames {
        let mut outputs: Vec<&mut [i16]> = samples.iter_mut().map(Vec::as_mut_slice).collect();
        tx.fill_antennas(&mut outputs).unwrap();
        let started = Instant::now();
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
                decoded.push((first, cells.to_vec(), uncertainty.to_vec(), pixels.clone()));
            }
            true
        });
        report.radio += started.elapsed();
        for (first, cells, uncertainty, picture) in decoded {
            let sent = (0..frames + 1)
                .min_by_key(|&frame| frame_start(frame).abs_diff(first))
                .unwrap();
            let (truth, sent_cells) = truth_of(sent);
            for ((&got, &want), quality) in cells.iter().zip(&sent_cells).zip(&uncertainty) {
                for (bit, &p) in quality.bits().iter().enumerate() {
                    let bin = BIT_EDGES.iter().position(|&edge| p < edge).unwrap_or(5);
                    let entry = &mut report.bits[bit][bin];
                    entry.0 += 1;
                    entry.1 += usize::from((got ^ want) >> bit & 1 == 1);
                    entry.2 += f64::from(p);
                }
            }
            let started = Instant::now();
            repair.process(&cells, &uncertainty, &mut repaired);
            let elapsed = started.elapsed();
            report.repair += elapsed;
            report.worst_repair = report.worst_repair.max(elapsed);
            let stats = repair.stats;
            for (total, count) in report.repair_counts.iter_mut().zip([
                stats.trusted,
                stats.partial,
                stats.erased,
                stats.capped,
            ]) {
                *total += count;
            }
            let mut after = vec![0u32; errors.len()];
            block_errors(&truth, &repaired, layout.width, &mut after);
            report.repaired_broken += after.iter().filter(|&&error| error > BROKEN).count();
            block_errors(&truth, &picture, layout.width, &mut errors);
            for ((&kind, &was), &is) in repair.kinds.iter().zip(&errors).zip(&after) {
                let entry = &mut report.by_kind[usize::from(kind)];
                entry.0 += 1;
                entry.1 += usize::from(was > BROKEN);
                entry.2 += usize::from(is > BROKEN);
            }
            report.smudged += coarse_broken(&truth, &picture, layout.width);
            report.repaired_smudged += coarse_broken(&truth, &repaired, layout.width);
            report.delivered += 1;
            let broken = errors.iter().filter(|&&error| error > BROKEN).count();
            report.blocks += errors.len();
            report.broken += broken;
            report.frames_with_breakup += usize::from(broken > 0);
        }
    }
    report.dropped = demodulator.status().2;
    report
}

fn coarse_broken(a: &[u8], b: &[u8], width: usize) -> usize {
    let height = a.len() / 4 / width;
    let mut count = 0;
    for by in (0..height / 8 * 8).step_by(8) {
        for bx in (0..width).step_by(8) {
            let mut error = 0;
            for (sy, sx) in [(0, 0), (0, 4), (4, 0), (4, 4)] {
                for channel in 0..3 {
                    let (mut ta, mut tb) = (0i32, 0i32);
                    for y in by + sy..by + sy + 4 {
                        for x in bx + sx..bx + sx + 4 {
                            ta += i32::from(a[(y * width + x) * 4 + channel]);
                            tb += i32::from(b[(y * width + x) * 4 + channel]);
                        }
                    }
                    error += (ta - tb).abs();
                }
            }
            count += usize::from(error > 12 * 16 * 12);
        }
    }
    count
}

pub fn block_errors(a: &[u8], b: &[u8], width: usize, errors: &mut [u32]) {
    errors.fill(0);
    let columns = width / 8;
    for (index, (a, b)) in a.chunks_exact(4).zip(b.chunks_exact(4)).enumerate() {
        let (y, x) = (index / width, index % width);
        if let Some(block) = errors.get_mut(y / 8 * columns + x / 8) {
            *block += (0..3).map(|c| u32::from(a[c].abs_diff(b[c]))).sum::<u32>();
        }
    }
}

fn cases() -> Vec<(String, Options)> {
    let snrs: Vec<f64> = std::env::var("EVAL_SNRS")
        .ok()
        .map(|list| {
            list.split(',')
                .filter_map(|value| value.trim().parse().ok())
                .collect()
        })
        .unwrap_or_else(|| vec![16.0, 14.0, 12.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0]);
    let fades = std::env::var("EVAL_FADES")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(0.0);
    let setting = |name: &str| {
        std::env::var(name)
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(0)
    };
    let (antennas, echoes) = (setting("EVAL_ANTENNAS"), setting("EVAL_ECHOES"));
    snrs.into_iter()
        .map(|snr| {
            let mut name = if fades > 0.0 {
                format!("snr{snr} fades{fades}/s")
            } else {
                format!("snr{snr}")
            };
            if antennas > 0 {
                name += &format!(" antennas{antennas} echoes{echoes}");
            }
            let options = Options {
                snr_db: snr,
                fades: tx::random_fades(3, 10.0, fades, 3e-3, 20.0),
                seed: 3,
                antennas: if antennas > 0 {
                    tx::random_antennas(3, antennas, snr, fades, 10.0, echoes)
                } else {
                    Vec::new()
                },
                ..Options::default()
            };
            (name, options)
        })
        .collect()
}

fn frames() -> u64 {
    std::env::var("EVAL_FRAMES")
        .ok()
        .and_then(|frames| frames.parse().ok())
        .unwrap_or(60)
}

#[test]
#[ignore]
fn radio_report() {
    for (name, options) in cases() {
        run(options, frames()).print(&name);
    }
}

#[test]
#[ignore]
fn stage_timing() {
    let layout = Format::Standard720p60.layout();
    let frames = frames();
    let mut scratch = vec![0u8; layout.frame_bytes()];
    let options = Options {
        snr_db: 12.0,
        ..Options::default()
    };
    let mut tx = Transmitter::new(layout, options, |frame, blocks: &mut Picture| {
        render_flight(frame, layout.width, layout.height, &mut scratch);
        blocks.set_rgbx(layout, &scratch);
        Ok(())
    });
    let mut chunks = Vec::new();
    let mut samples = vec![0i16; 2 * 65_536];
    while tx.position().0 < frames {
        tx.fill(&mut samples).unwrap();
        chunks.push(
            samples
                .iter()
                .flat_map(|sample| sample.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
    }
    let decoder = PictureDecoder::new(layout);
    let mut pixels = vec![0u8; layout.frame_bytes()];
    for measure in [false, true] {
        let mut resampler = Resampler::new(40, 27, -1.98e6);
        let mut demodulator = Demodulator::new(layout, measure);
        let mut iq = Vec::new();
        let (mut resampling, mut demodulating, mut decoding) =
            (Duration::ZERO, Duration::ZERO, Duration::ZERO);
        let mut delivered = 0;
        for bytes in &chunks {
            let started = Instant::now();
            resampler.process(bytes, &mut iq);
            resampling += started.elapsed();
            let started = Instant::now();
            let mut spent = Duration::ZERO;
            demodulator.process(&iq, |cells, update| {
                let at = Instant::now();
                decoder.decode_rows(cells, &mut pixels, update.rows);
                spent += at.elapsed();
                delivered += usize::from(update.completed.is_some());
                true
            });
            demodulating += started.elapsed() - spent;
            decoding += spent;
        }
        let per = |time: Duration| time.as_secs_f64() * 1e3 / frames as f64;
        println!(
            "uncertainty={measure} frames={delivered}/{frames} ms/frame: resample {:.2} demodulate {:.2} picture {:.2}",
            per(resampling),
            per(demodulating),
            per(decoding)
        );
    }
}
