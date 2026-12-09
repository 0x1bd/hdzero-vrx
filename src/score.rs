use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

const SEARCH: usize = 12;
const FIRST_SEARCH: usize = 60;
const BROKEN: u32 = 12;

pub fn run(
    truth: &Path,
    decoded: &Path,
    width: usize,
    height: usize,
    aligned: Option<&Path>,
) -> io::Result<()> {
    let mut aligned = aligned
        .map(|path| File::create(path).map(BufWriter::new))
        .transpose()?;
    let bytes = width * height * 4;
    let mut truth = Frames::new(BufReader::new(File::open(truth)?), bytes);
    let mut decoded = Frames::new(BufReader::new(File::open(decoded)?), bytes);
    let blocks_x = width / 8;
    let blocks = blocks_x * (height / 8);
    let mut cursor = 0;
    let mut first = true;
    let mut totals = Totals::default();
    let mut errors = vec![0u32; blocks];
    while let Some(picture) = decoded.next()? {
        let picture = picture.to_vec();
        let search = if first { FIRST_SEARCH } else { SEARCH };
        let mut expected: Option<(usize, u64)> = None;
        let mut best: Option<(usize, u64)> = None;
        for index in cursor..cursor + search {
            let Some(sent) = truth.get(index)? else {
                break;
            };
            let error = squared_error(sent, &picture);
            if best.is_none_or(|(_, least)| error < least) {
                best = Some((index, error));
            }
            expected.get_or_insert((index, error));
        }
        let (Some(expected), Some(best)) = (expected, best) else {
            break;
        };
        let (index, error) = if first || best.1 * 2 < expected.1 {
            best
        } else {
            expected
        };
        if !first {
            totals.skipped += index - cursor;
        }
        first = false;
        cursor = index + 1;
        let sent = truth.get(index)?.unwrap();
        if let Some(aligned) = &mut aligned {
            aligned.write_all(sent)?;
        }
        block_errors(sent, &picture, width, &mut errors);
        let broken = errors
            .iter()
            .filter(|&&error| error > BROKEN * 64 * 3)
            .count();
        let mse = error as f64 / (width * height * 3) as f64;
        totals.add(mse, broken);
        truth.release(cursor);
    }
    totals.report(blocks);
    if let Some(aligned) = &mut aligned {
        aligned.flush()?;
    }
    Ok(())
}

fn squared_error(a: &[u8], b: &[u8]) -> u64 {
    a.chunks_exact(4)
        .zip(b.chunks_exact(4))
        .map(|(a, b)| {
            (0..3)
                .map(|channel| {
                    let d = i32::from(a[channel]) - i32::from(b[channel]);
                    (d * d) as u64
                })
                .sum::<u64>()
        })
        .sum()
}

fn block_errors(a: &[u8], b: &[u8], width: usize, errors: &mut [u32]) {
    errors.fill(0);
    let blocks_x = width / 8;
    for (index, (a, b)) in a.chunks_exact(4).zip(b.chunks_exact(4)).enumerate() {
        let (y, x) = (index / width, index % width);
        let Some(block) = errors.get_mut((y / 8) * blocks_x + x / 8) else {
            continue;
        };
        *block += (0..3)
            .map(|channel| a[channel].abs_diff(b[channel]) as u32)
            .sum::<u32>();
    }
}

#[derive(Default)]
struct Totals {
    pictures: usize,
    skipped: usize,
    psnr_sum: f64,
    worst_psnr: f64,
    broken_blocks: usize,
    broken_pictures: usize,
    worst_broken: usize,
}

impl Totals {
    fn add(&mut self, mse: f64, broken: usize) {
        let psnr = if mse == 0.0 {
            99.0
        } else {
            10.0 * (255.0f64 * 255.0 / mse).log10()
        };
        self.worst_psnr = if self.pictures == 0 {
            psnr
        } else {
            self.worst_psnr.min(psnr)
        };
        self.pictures += 1;
        self.psnr_sum += psnr;
        self.broken_blocks += broken;
        self.broken_pictures += usize::from(broken > 0);
        self.worst_broken = self.worst_broken.max(broken);
    }

    fn report(&self, blocks: usize) {
        if self.pictures == 0 {
            eprintln!("no decoded pictures matched");
            return;
        }
        println!(
            "pictures={} skipped={} psnr_db mean={:.2} worst={:.2} broken_blocks={:.4}% pictures_with_breakup={} worst_picture_blocks={}",
            self.pictures,
            self.skipped,
            self.psnr_sum / self.pictures as f64,
            self.worst_psnr,
            100.0 * self.broken_blocks as f64 / (self.pictures * blocks) as f64,
            self.broken_pictures,
            self.worst_broken,
        );
    }
}

struct Frames<R> {
    input: R,
    bytes: usize,
    first: usize,
    kept: VecDeque<Vec<u8>>,
    current: Vec<u8>,
    ended: bool,
}

impl<R: Read> Frames<R> {
    fn new(input: R, bytes: usize) -> Self {
        Self {
            input,
            bytes,
            first: 0,
            kept: VecDeque::new(),
            current: vec![0; bytes],
            ended: false,
        }
    }

    fn read(&mut self, into: &mut [u8]) -> io::Result<bool> {
        if self.ended {
            return Ok(false);
        }
        match self.input.read_exact(into) {
            Ok(()) => Ok(true),
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
                self.ended = true;
                Ok(false)
            }
            Err(error) => Err(error),
        }
    }

    fn next(&mut self) -> io::Result<Option<&[u8]>> {
        let mut current = std::mem::take(&mut self.current);
        let found = self.read(&mut current)?;
        self.current = current;
        Ok(found.then_some(self.current.as_slice()))
    }

    fn get(&mut self, index: usize) -> io::Result<Option<&[u8]>> {
        while self.first + self.kept.len() <= index {
            let mut frame = vec![0; self.bytes];
            if !self.read(&mut frame)? {
                return Ok(None);
            }
            self.kept.push_back(frame);
        }
        Ok(self.kept.get(index - self.first).map(Vec::as_slice))
    }

    fn release(&mut self, index: usize) {
        while self.first < index && !self.kept.is_empty() {
            self.kept.pop_front();
            self.first += 1;
        }
    }
}
