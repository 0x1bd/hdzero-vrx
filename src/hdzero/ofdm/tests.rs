use super::*;
use crate::hdzero::Format;

fn iq_fixture(layout: Layout) -> Vec<Complex32> {
    let count = layout.symbol_count * 3;
    let mut samples = Vec::with_capacity(count * T);
    let inverse = FftPlanner::new().plan_fft_inverse(N);
    for symbol in 0..count {
        let phase = (4 - symbol % 4) % 4;
        let within_frame = symbol % layout.symbol_count;
        let header = (3..=18).contains(&within_frame) || within_frame == 23;
        let mut spectrum = [Complex32::ZERO; N];
        for k in (FIRST_CARRIER..=-9).chain(4..=444) {
            let code = (i32::from(k) * 913 + symbol as i32 * 531).rem_euclid(16) as u8;
            spectrum[bin(k)] = point(code, header);
        }
        for (&carrier, &mask) in DATA_CARRIERS[phase].iter().zip(DATA_MASKS[phase]) {
            spectrum[bin(carrier)] = point(mask ^ (within_frame % 4) as u8, header);
        }
        for k in (-444 + 8 * phase as i16..=444).step_by(32) {
            if !(-8..=3).contains(&k) {
                spectrum[bin(k)] = Complex32::new(1.65, 0.0);
            }
        }
        for (&k, &sign) in PILOTS.iter().zip(&PILOT_SIGNS) {
            spectrum[bin(k)] = Complex32::new(f32::from(sign) * 1.65, 0.0);
        }
        inverse.process(&mut spectrum);
        samples.extend_from_slice(&spectrum[N - CP..]);
        samples.extend_from_slice(&spectrum);
    }
    samples
}

fn point(bits: u8, header: bool) -> Complex32 {
    if header {
        let magnitude = 0.894 * std::f32::consts::SQRT_2;
        return match bits & 3 {
            0 => Complex32::new(magnitude, 0.0),
            1 => Complex32::new(0.0, magnitude),
            2 => Complex32::new(-magnitude, 0.0),
            _ => Complex32::new(0.0, -magnitude),
        };
    }
    let axis = |sign, amplitude| {
        let scale = if bits & amplitude != 0 { 0.894 } else { 0.447 };
        if bits & sign != 0 { scale } else { -scale }
    };
    Complex32::new(axis(1, 4), axis(2, 8))
}

fn first_picture(layout: Layout, samples: &[Complex32]) -> (Vec<u8>, Vec<CellQuality>) {
    let mut demodulator = Demodulator::new(layout, true);
    for chunk in samples.chunks(4096) {
        let mut picture = None;
        demodulator.process(chunk, |cells, update| {
            if let Some(quality) = update.uncertainty {
                picture = Some((cells.to_vec(), quality.to_vec()));
                false
            } else {
                true
            }
        });
        if let Some(picture) = picture {
            return picture;
        }
    }
    panic!("no complete picture");
}

#[test]
fn erased_ofdm_symbol_preserves_following_cell_positions() {
    let layout = Format::Standard720p60.layout();
    let mut samples = iq_fixture(layout);
    let (clean, _) = first_picture(layout, &samples);
    let erased_symbol = 123;
    let start = (layout.symbol_count + erased_symbol) * T;
    samples[start..start + T].fill(Complex32::ZERO);

    let (damaged, quality) = first_picture(layout, &samples);
    assert_eq!(damaged.len(), clean.len());
    assert_eq!(quality.len(), clean.len());
    let first = quality.iter().position(|&cell| cell.is_erased()).unwrap();
    let last = quality.iter().rposition(|&cell| cell.is_erased()).unwrap();
    assert!(last - first + 1 >= DATA_CARRIERS[0].len());
    assert_eq!(&damaged[..first], &clean[..first]);
    assert_eq!(&damaged[last + 1..], &clean[last + 1..]);
}
