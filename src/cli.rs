use std::ffi::OsString;
use std::path::PathBuf;

use crate::dataset::DatasetConfig;
use crate::hdzero::Format;
use crate::synth::SynthConfig;

pub const USAGE: &str = "Usage:
  hdzero-vrx replay FILE.cs16 [--b FILE-b.cs16] [--realtime] [--format 720p60-standard|720p60-nano|540p90|540p60]
  hdzero-vrx stream [--format 720p60-standard|720p60-nano|540p90|540p60]
  hdzero-vrx live MHZ [--gain auto|DB] [--antennas 1|2] [--format ...]
  hdzero-vrx synth [--seconds S] [--snr DB] [--offset-hz HZ] [--ppm PPM] [--seed N]
                   [--fades PER_SECOND] [--fade-ms MS] [--fade-db DB]
                   [--scene card|flight] [--picture FRAMES.rgbx] [--truth SENT.rgbx]
  hdzero-vrx score SENT.rgbx DECODED.rgbx [WIDTHxHEIGHT] [--aligned MATCHED.rgbx]
  hdzero-vrx dataset FRAMES.rgbx OUTPUT_DIR [--snr DB] [--fades PER_SECOND] [--seed N]
                     [--antennas N] [--echoes N] [--swing DB] [--flutter HZ] [--leak MHZ] [--overload PER_SECOND]

Live receives from an RTL8812BU through SoapySDR (driver=wsdr); --gain auto (default) steps the gain between 0 and 30 dB
from the received level, a number fixes it.
Replay, live and stream also accept --analog (FM PAL/NTSC instead of HDZero, 20 MS/s by default), --msps 20|40, --offset-hz HZ, --network MODEL.pt [--widths 24,32,64,128],
--window and --record NAME (writes NAME.cs16.zst and, with two antennas, NAME-b.cs16.zst;
replay reads these directly).
Replay and stream write raw RGBX to stdout, or show the pictures with --window.
Synth writes a synthetic 720p60 VTX as 40 MS/s CS16 to stdout, from a test card or 960x720
RGBX frames (looped), and with --truth the pictures it sent; score compares those with what
a receiver decoded (--aligned writes the sent picture matched to each decoded one).";

pub enum Command {
    Iq(Config),
    Synth(SynthConfig),
    Dataset(DatasetConfig),
    Score {
        truth: PathBuf,
        decoded: PathBuf,
        width: usize,
        height: usize,
        aligned: Option<PathBuf>,
    },
}

pub struct Live {
    pub mhz: f64,
    pub gain_db: Option<f64>,
    pub antennas: usize,
}

pub struct Config {
    pub source: Option<PathBuf>,
    pub live: Option<Live>,
    pub antenna_b: Option<PathBuf>,
    pub realtime: bool,
    pub window: bool,
    pub record: Option<PathBuf>,
    pub network: Option<PathBuf>,
    #[cfg_attr(not(feature = "network"), allow(dead_code))]
    pub widths: Vec<usize>,
    pub format: Format,
    pub analog: bool,
    pub input_msps: u32,
    pub offset_hz: f64,
}

pub fn parse(mut args: impl Iterator<Item = OsString>) -> Result<Option<Command>, String> {
    let Some(mode) = args.next() else {
        return Ok(None);
    };
    let source = match mode.to_str() {
        Some("-h" | "--help") => return Ok(None),
        Some("replay") => {
            let path = args.next().ok_or("missing CS16 recording")?;
            if path == "--help" || path == "-h" {
                return Ok(None);
            }
            Some(path.into())
        }
        Some("synth") => return parse_synth(args).map(|config| config.map(Command::Synth)),
        Some("score") => {
            let truth = args.next().ok_or("missing sent pictures")?;
            if truth == "--help" || truth == "-h" {
                return Ok(None);
            }
            let decoded = args.next().ok_or("missing decoded pictures")?;
            let (mut width, mut height) = (960, 720);
            let mut aligned = None;
            while let Some(arg) = args.next() {
                if arg == "--aligned" {
                    aligned = Some(args.next().ok_or("missing value for --aligned")?.into());
                } else {
                    (width, height) = dimensions(&arg)?;
                }
            }
            return Ok(Some(Command::Score {
                truth: truth.into(),
                decoded: decoded.into(),
                width,
                height,
                aligned,
            }));
        }
        Some("dataset") => {
            let source = args.next().ok_or("missing source frames")?;
            if source == "--help" || source == "-h" {
                return Ok(None);
            }
            let output = args.next().ok_or("missing output directory")?;
            let mut config = DatasetConfig {
                source: source.into(),
                output: output.into(),
                snr_db: 10.0,
                fade_rate: 0.0,
                seed: 1,
                antennas: 0,
                echoes: 0,
                swing_db: 0.0,
                flutter_hz: 0.0,
                leak_mhz: None,
                overload_rate: 0.0,
            };
            while let Some(name) = args.next() {
                let value = args
                    .next()
                    .and_then(|value| value.into_string().ok())
                    .ok_or_else(|| format!("missing value for {}", name.to_string_lossy()))?;
                let invalid = || format!("invalid value for {}", name.to_string_lossy());
                match name.to_str() {
                    Some("--snr") => config.snr_db = value.parse().map_err(|_| invalid())?,
                    Some("--fades") => config.fade_rate = value.parse().map_err(|_| invalid())?,
                    Some("--seed") => config.seed = value.parse().map_err(|_| invalid())?,
                    Some("--antennas") => {
                        config.antennas = value.parse().map_err(|_| invalid())?;
                    }
                    Some("--echoes") => config.echoes = value.parse().map_err(|_| invalid())?,
                    Some("--swing") => config.swing_db = value.parse().map_err(|_| invalid())?,
                    Some("--flutter") => config.flutter_hz = value.parse().map_err(|_| invalid())?,
                    Some("--leak") => config.leak_mhz = Some(value.parse().map_err(|_| invalid())?),
                    Some("--overload") => {
                        config.overload_rate = value.parse().map_err(|_| invalid())?;
                    }
                    _ => return Err(format!("unknown option {}", name.to_string_lossy())),
                }
            }
            return Ok(Some(Command::Dataset(config)));
        }
        Some("stream" | "live") => None,
        _ => return Err(format!("unknown mode {}", mode.to_string_lossy())),
    };

    let mut format = Format::Standard720p60;
    let mut realtime = false;
    let mut window = false;
    let mut analog = false;
    let mut input_msps = None;
    let mut offset_hz = None;
    let mut antenna_b = None;
    let mut network = None;
    let mut record = None;
    let mut widths = vec![24, 32, 64, 128];
    let mut live = None;
    if mode == "live" {
        let mhz = args
            .next()
            .and_then(|value| value.into_string().ok())
            .ok_or("missing frequency in MHz")?;
        if mhz == "--help" || mhz == "-h" {
            return Ok(None);
        }
        let mhz: f64 = mhz.parse().map_err(|_| "invalid frequency")?;
        if !(2300.0..=6200.0).contains(&mhz) {
            return Err("frequency must be between 2300 and 6200 MHz".into());
        }
        live = Some(Live {
            mhz,
            gain_db: None,
            antennas: 2,
        });
    }
    while let Some(option) = args.next() {
        match option.to_str() {
            Some("-h" | "--help") => return Ok(None),
            Some("--realtime") if source.is_some() => {
                realtime = true;
                continue;
            }
            Some("--window") => {
                window = true;
                continue;
            }
            Some("--analog") => {
                analog = true;
                continue;
            }
            Some("--b") if source.is_some() => {
                antenna_b = Some(args.next().ok_or("missing antenna B recording")?.into());
                continue;
            }
            Some("--record") => {
                record = Some(args.next().ok_or("missing recording name")?.into());
                continue;
            }
            Some("--network") => {
                network = Some(args.next().ok_or("missing network model")?.into());
                continue;
            }
            Some("--format" | "--msps" | "--offset-hz" | "--widths") => {}
            Some("--gain" | "--antennas") if live.is_some() => {}
            _ => return Err(format!("unknown option {}", option.to_string_lossy())),
        }
        let value = args
            .next()
            .and_then(|value| value.into_string().ok())
            .ok_or_else(|| format!("missing or invalid value for {}", option.to_string_lossy()))?;
        match option.to_str() {
            Some("--format") => {
                format = match value.as_str() {
                    "720p60-standard" | "legacy" => Format::Standard720p60,
                    "720p60-nano" | "720p60" => Format::Nano720p60,
                    "540p90" => Format::Wide90,
                    "540p60" => Format::Narrow60,
                    _ => return Err(format!("unknown HDZero format {value}")),
                };
            }
            Some("--msps") => {
                input_msps = Some(match value.as_str() {
                    "20" => 20,
                    "40" => 40,
                    _ => return Err("sample rate must be 20 or 40 MS/s".into()),
                });
            }
            Some("--offset-hz") => {
                offset_hz = Some(value.parse().map_err(|_| "invalid carrier offset")?);
            }
            Some("--gain") => {
                let gain = match value.as_str() {
                    "auto" => None,
                    value => {
                        let gain: f64 = value.parse().map_err(|_| "invalid gain")?;
                        if !(0.0..=49.0).contains(&gain) {
                            return Err("gain must be auto or between 0 and 49 dB".into());
                        }
                        Some(gain)
                    }
                };
                if let Some(live) = &mut live {
                    live.gain_db = gain;
                }
            }
            Some("--antennas") => {
                let antennas = match value.as_str() {
                    "1" => 1,
                    "2" => 2,
                    _ => return Err("antennas must be 1 or 2".into()),
                };
                if let Some(live) = &mut live {
                    live.antennas = antennas;
                }
            }
            Some("--widths") => {
                widths = value
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<_, _>>()
                    .map_err(|_| "invalid network widths")?;
            }
            _ => unreachable!(),
        }
    }

    let default_msps = if analog {
        20
    } else {
        format.layout().input_msps
    };
    let input_msps = input_msps.unwrap_or(default_msps);
    if input_msps < default_msps {
        return Err("the selected HDZero format requires 40 MS/s".into());
    }
    if analog && network.is_some() {
        return Err("--network applies to HDZero only".into());
    }
    let offset_hz: f64 = offset_hz.unwrap_or(if analog { -2e6 } else { -1.98e6 });
    if !offset_hz.is_finite() || offset_hz.abs() >= f64::from(input_msps) * 0.5e6 {
        return Err("carrier offset is outside the input bandwidth".into());
    }
    Ok(Some(Command::Iq(Config {
        source,
        live,
        antenna_b,
        realtime,
        window,
        record,
        network,
        widths,
        format,
        analog,
        input_msps,
        offset_hz,
    })))
}

fn dimensions(size: &OsString) -> Result<(usize, usize), String> {
    let (width, height) = size
        .to_str()
        .and_then(|size| size.split_once('x'))
        .ok_or("frame dimensions must be WIDTHxHEIGHT")?;
    let width = width.parse::<usize>().map_err(|_| "invalid frame width")?;
    let height = height
        .parse::<usize>()
        .map_err(|_| "invalid frame height")?;
    if !(16..=4096).contains(&width) || !(16..=4096).contains(&height) {
        return Err("width and height must each be between 16 and 4096".into());
    }
    Ok((width, height))
}

fn parse_synth(mut args: impl Iterator<Item = OsString>) -> Result<Option<SynthConfig>, String> {
    let mut config = SynthConfig {
        seconds: 2.0,
        snr_db: 30.0,
        offset_hz: -1.98e6,
        clock_ppm: 0.0,
        fade_rate: 0.0,
        fade_ms: 2.0,
        fade_db: 25.0,
        seed: 1,
        picture: None,
        flight: false,
        truth: None,
    };
    while let Some(option) = args.next() {
        let name = option.to_string_lossy().into_owned();
        if name == "-h" || name == "--help" {
            return Ok(None);
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {name}"))?;
        let number = || {
            value
                .to_str()
                .and_then(|value| value.parse::<f64>().ok())
                .filter(|value| value.is_finite())
                .ok_or_else(|| format!("invalid value for {name}"))
        };
        match name.as_str() {
            "--seconds" => config.seconds = number()?,
            "--snr" => config.snr_db = number()?,
            "--offset-hz" => config.offset_hz = number()?,
            "--ppm" => config.clock_ppm = number()?,
            "--fades" => config.fade_rate = number()?,
            "--fade-ms" => config.fade_ms = number()?,
            "--fade-db" => config.fade_db = number()?,
            "--seed" => {
                config.seed = value
                    .to_str()
                    .and_then(|value| value.parse().ok())
                    .ok_or("invalid seed")?;
            }
            "--picture" => config.picture = Some(value.into()),
            "--scene" => {
                config.flight = match value.to_str() {
                    Some("card") => false,
                    Some("flight") => true,
                    _ => return Err("scene must be card or flight".into()),
                };
            }
            "--truth" => config.truth = Some(value.into()),
            _ => return Err(format!("unknown option {name}")),
        }
    }
    if !(config.seconds > 0.0 && config.seconds <= 3600.0) {
        return Err("seconds must be between 0 and 3600".into());
    }
    if config.offset_hz.abs() >= 20e6 - 13.5e6 {
        return Err("carrier offset puts the signal outside 40 MS/s".into());
    }
    if config.fade_rate < 0.0 || config.fade_ms <= 0.0 || config.fade_db < 0.0 {
        return Err("fades must be non-negative, and last longer than 0 ms".into());
    }
    Ok(Some(config))
}
