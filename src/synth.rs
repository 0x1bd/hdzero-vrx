use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, Write};
use std::path::PathBuf;

use crate::hdzero::tx::{self, OUTPUT_HZ, Options, Picture, Transmitter};
use crate::hdzero::{Format, PictureDecoder};

pub struct SynthConfig {
    pub seconds: f64,
    pub snr_db: f64,
    pub offset_hz: f64,
    pub clock_ppm: f64,
    pub fade_rate: f64,
    pub fade_ms: f64,
    pub fade_db: f64,
    pub seed: u64,
    pub picture: Option<PathBuf>,
    pub flight: bool,
    pub truth: Option<PathBuf>,
}

pub fn run(config: &SynthConfig, output: impl Write) -> io::Result<()> {
    let layout = Format::Standard720p60.layout();
    let fades = tx::random_fades(
        config.seed,
        config.seconds,
        config.fade_rate,
        config.fade_ms * 1e-3,
        config.fade_db,
    );
    eprintln!(
        "synthetic 720p60 VTX: {:.2} s, SNR {} dB, offset {:.0} Hz, clock {} ppm, {} fades",
        config.seconds,
        config.snr_db,
        config.offset_hz,
        config.clock_ppm,
        fades.len()
    );
    let options = Options {
        snr_db: config.snr_db,
        offset_hz: config.offset_hz,
        clock_ppm: config.clock_ppm,
        fades,
        seed: config.seed,
        ..Options::default()
    };
    let mut pictures = config.picture.as_ref().map(File::open).transpose()?;
    let mut truth = config
        .truth
        .as_ref()
        .map(|path| File::create(path).map(BufWriter::new))
        .transpose()?;
    let decoder = PictureDecoder::new(layout);
    let mut rgbx = vec![0u8; layout.frame_bytes()];
    let mut cells = Vec::new();
    let source = |frame: u64, blocks: &mut Picture| {
        match &mut pictures {
            Some(file) => {
                read_frame(file, &mut rgbx)?;
                blocks.set_rgbx(layout, &rgbx);
            }
            None if config.flight => {
                render_flight(frame, layout.width, layout.height, &mut rgbx);
                blocks.set_rgbx(layout, &rgbx);
            }
            None => blocks.test_card(layout, frame),
        }
        if let Some(truth) = &mut truth {
            tx::encode(layout, blocks, &mut cells);
            decoder.decode_rows(&cells, &mut rgbx, 0..layout.picture_rows());
            truth.write_all(&rgbx)?;
        }
        Ok(())
    };
    let mut transmitter = Transmitter::new(layout, options, source);
    let mut output = BufWriter::with_capacity(1 << 20, output);
    let mut samples = vec![0i16; 2 * 65_536];
    let mut bytes = Vec::with_capacity(4 * 65_536);
    let mut remaining = (config.seconds * OUTPUT_HZ).round() as u64;
    while remaining > 0 {
        let pairs = remaining.min(65_536) as usize;
        transmitter.fill(&mut samples[..2 * pairs])?;
        bytes.clear();
        bytes.extend(
            samples[..2 * pairs]
                .iter()
                .flat_map(|sample| sample.to_le_bytes()),
        );
        output.write_all(&bytes)?;
        remaining -= pairs as u64;
    }
    output.flush()
}

fn read_frame(file: &mut File, frame: &mut [u8]) -> io::Result<()> {
    let mut filled = 0;
    let mut rewound = false;
    while filled < frame.len() {
        match file.read(&mut frame[filled..])? {
            0 if filled == 0 && !rewound => {
                file.rewind()?;
                rewound = true;
            }
            0 => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "picture file is not whole 960x720 RGBX frames",
                ));
            }
            count => filled += count,
        }
    }
    Ok(())
}

pub fn render_flight(frame: u64, width: usize, height: usize, rgbx: &mut [u8]) {
    let t = frame as f64 / 60.0;
    let zoom = 1.0 + 0.35 * (0.9 * t).sin();
    let angle = 0.12 * (0.5 * t).sin();
    let (sin, cos) = angle.sin_cos();
    let centre_x = 650.0 * t + 180.0 * (0.8 * t).sin();
    let centre_y = 220.0 * t + 90.0 * (1.3 * t).cos();
    let (half_w, half_h) = (width as f64 / 2.0, height as f64 / 2.0);
    for (index, pixel) in rgbx.chunks_exact_mut(4).enumerate() {
        let (x, y) = (
            (index % width) as f64 - half_w,
            (index / width) as f64 - half_h,
        );
        let (u, v) = (x / zoom, y / zoom);
        let world_x = centre_x + cos * u - sin * v;
        let world_y = centre_y + sin * u + cos * v;
        let [r, g, b] = terrain(world_x, world_y);
        pixel.copy_from_slice(&[r, g, b, 255]);
    }
}

fn terrain(x: f64, y: f64) -> [u8; 3] {
    let fields = noise(x / 180.0, y / 180.0);
    let detail = noise(x / 23.0 + 91.0, y / 23.0 - 17.0);
    let shade = 0.7 + 0.5 * detail;
    let (mut r, mut g, mut b) = if fields < 0.45 {
        (70.0, 140.0, 55.0)
    } else if fields < 0.6 {
        (150.0, 120.0, 70.0)
    } else {
        (190.0, 170.0, 90.0)
    };
    (r, g, b) = (r * shade, g * shade, b * shade);
    let cell = ((x / 40.0).floor(), (y / 40.0).floor());
    let tree = hash(cell.0 as i64 + 7_000, cell.1 as i64 - 3_000);
    let (dx, dy) = (x - (cell.0 + 0.5) * 40.0, y - (cell.1 + 0.5) * 40.0);
    if tree > 0.82 && dx * dx + dy * dy < 15.0 * 15.0 {
        (r, g, b) = (25.0, 70.0, 30.0);
    }
    let road = |position: f64, period: f64| {
        let phase = position.rem_euclid(period);
        phase < 14.0
    };
    if road(x + 40.0 * (y / 300.0).sin(), 520.0) || road(y, 610.0) {
        (r, g, b) = (95.0, 95.0, 100.0);
    }
    let roof = ((x / 260.0).floor(), (y / 260.0).floor());
    if hash(roof.0 as i64, roof.1 as i64) > 0.7 {
        let (rx, ry) = (x.rem_euclid(260.0), y.rem_euclid(260.0));
        if (60.0..140.0).contains(&rx) && (80.0..150.0).contains(&ry) {
            (r, g, b) = if rx < 100.0 {
                (170.0, 60.0, 50.0)
            } else {
                (130.0, 45.0, 40.0)
            };
        }
    }
    [r as u8, g as u8, b as u8]
}

fn noise(x: f64, y: f64) -> f64 {
    let (ix, iy) = (x.floor(), y.floor());
    let (fx, fy) = (x - ix, y - iy);
    let smooth = |t: f64| t * t * (3.0 - 2.0 * t);
    let (sx, sy) = (smooth(fx), smooth(fy));
    let (ix, iy) = (ix as i64, iy as i64);
    let top = hash(ix, iy) * (1.0 - sx) + hash(ix + 1, iy) * sx;
    let bottom = hash(ix, iy + 1) * (1.0 - sx) + hash(ix + 1, iy + 1) * sx;
    top * (1.0 - sy) + bottom * sy
}

fn hash(x: i64, y: i64) -> f64 {
    let mut z = (x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (y as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
    z = (z ^ (z >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z ^= z >> 32;
    (z >> 11) as f64 / (1u64 << 53) as f64
}
