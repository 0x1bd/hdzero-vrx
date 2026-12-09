use std::ffi::OsString;
use std::path::PathBuf;

use crate::hdzero::Format;

pub const USAGE: &str = "Usage:
  hdzero-vrx replay FILE.cs16 [--realtime] [--format 720p60-standard|720p60-nano|540p90|540p60]
  hdzero-vrx stream [--format 720p60-standard|720p60-nano|540p90|540p60]

Both modes accept --msps 20|40 and --offset-hz HZ.";

pub struct Config {
    pub source: Option<PathBuf>,
    pub realtime: bool,
    pub format: Format,
    pub input_msps: u32,
    pub offset_hz: f64,
}

pub fn parse(mut args: impl Iterator<Item = OsString>) -> Result<Option<Config>, String> {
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
        Some("stream") => None,
        _ => return Err(format!("unknown mode {}", mode.to_string_lossy())),
    };

    let mut format = Format::Standard720p60;
    let mut realtime = false;
    let mut input_msps = None;
    let mut offset_hz: f64 = -1.98e6;
    while let Some(option) = args.next() {
        match option.to_str() {
            Some("-h" | "--help") => return Ok(None),
            Some("--realtime") if source.is_some() => {
                realtime = true;
                continue;
            }
            Some("--format" | "--msps" | "--offset-hz") => {}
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
                offset_hz = value.parse().map_err(|_| "invalid carrier offset")?;
            }
            _ => unreachable!(),
        }
    }

    let default_msps = format.layout().input_msps;
    let input_msps = input_msps.unwrap_or(default_msps);
    if input_msps < default_msps {
        return Err("the selected HDZero format requires 40 MS/s".into());
    }
    if !offset_hz.is_finite() || offset_hz.abs() >= f64::from(input_msps) * 0.5e6 {
        return Err("carrier offset is outside the input bandwidth".into());
    }
    Ok(Some(Config {
        source,
        realtime,
        format,
        input_msps,
        offset_hz,
    }))
}
