use super::*;
use crate::hdzero::encoder::render_test_card;
use crate::hdzero::{Demodulator, Format, PictureDecoder, Resampler};

fn test_card(layout: Layout, frame: u64) -> Picture {
    let mut blocks = Picture::new(layout);
    blocks.test_card(layout, frame);
    blocks
}

fn round_trip_psnr(render: impl Fn(&mut [u8])) -> f64 {
    let layout = Format::Standard720p60.layout();
    let mut source = vec![0u8; layout.frame_bytes()];
    render(&mut source);
    let mut picture = Picture::new(layout);
    picture.set_rgbx(layout, &source);
    let mut cells = Vec::new();
    encode(layout, &picture, &mut cells);
    assert_eq!(cells.len(), layout.picture_cells());
    let mut decoded = vec![0u8; layout.frame_bytes()];
    PictureDecoder::new(layout).decode_rows(&cells, &mut decoded, 0..layout.picture_rows());
    let shown = (layout.height - 8) * layout.width * 4;
    let squared: f64 = source[..shown]
        .chunks_exact(4)
        .zip(decoded.chunks_exact(4))
        .map(|(a, b)| {
            (0..3)
                .map(|c| f64::from(i32::from(a[c]) - i32::from(b[c])).powi(2))
                .sum::<f64>()
        })
        .sum();
    10.0 * (255.0f64.powi(2) * (shown / 4 * 3) as f64 / squared).log10()
}

#[test]
fn encoder_reproduces_pictures_through_the_receivers_block_decoder() {
    let layout = Format::Standard720p60.layout();
    let card = round_trip_psnr(|rgbx| render_test_card(3, layout.width, layout.height, rgbx));
    let flight =
        round_trip_psnr(|rgbx| crate::synth::render_flight(90, layout.width, layout.height, rgbx));
    println!("card {card:.2} dB, flight {flight:.2} dB");
    assert!(card > 33.0, "card {card:.2} dB");
    assert!(flight > 31.0, "flight {flight:.2} dB");
}

fn receive(options: Options, frames: u64) -> Vec<(u64, bool)> {
    let layout = Format::Standard720p60.layout();
    let first = options.first_frame;
    let mut tx = Transmitter::new(layout, options, |frame, blocks: &mut Picture| {
        blocks.test_card(layout, frame);
        Ok(())
    });
    let sent: Vec<Vec<u8>> = (0..first + frames)
        .map(|frame| {
            let mut cells = Vec::new();
            encode(layout, &test_card(layout, frame), &mut cells);
            cells
        })
        .collect();
    let mut resampler = Resampler::new(40, 27, -1.98e6);
    let mut demodulator = Demodulator::new(layout, false);
    let mut samples = vec![0i16; 2 * 65_536];
    let mut bytes = Vec::new();
    let mut iq = Vec::new();
    let mut received = Vec::new();
    while tx.position().0 < first + frames {
        tx.fill(&mut samples).unwrap();
        bytes.clear();
        bytes.extend(samples.iter().flat_map(|sample| sample.to_le_bytes()));
        resampler.process(&bytes, &mut iq);
        demodulator.process(&iq, |cells, update| {
            if update.completed.is_some() {
                let cells = &cells[..cells.len().min(layout.picture_cells())];
                let best = (0..sent.len())
                    .max_by_key(|&frame| {
                        cells
                            .iter()
                            .zip(&sent[frame])
                            .filter(|(a, b)| a == b)
                            .count()
                    })
                    .unwrap();
                received.push((best as u64, cells == sent[best].as_slice()));
            }
            true
        });
    }
    received
}

#[test]
fn clean_signal_decodes_every_frame_exactly_across_a_long_frame() {
    let received = receive(
        Options {
            snr_db: 32.0,
            clock_ppm: 15.0,
            first_frame: 4,
            ..Options::default()
        },
        5,
    );
    let frames: Vec<u64> = received.iter().map(|&(frame, _)| frame).collect();
    assert!(
        frames.windows(2).all(|pair| pair[1] == pair[0] + 1),
        "frames out of order or skipped: {frames:?}"
    );
    assert!(
        frames.contains(&6) && frames.contains(&7),
        "long frame 6 and its successor: {frames:?}"
    );
    assert!(received.iter().all(|&(_, exact)| exact), "{received:?}");
}
