use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

const CHUNK: usize = 1 << 20;
const MAGIC: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];

pub fn paths(name: &Path) -> [PathBuf; 2] {
    let name = name.to_string_lossy();
    [
        PathBuf::from(format!("{name}.cs16.zst")),
        PathBuf::from(format!("{name}-b.cs16.zst")),
    ]
}

pub struct Writer {
    encoder: zstd::Encoder<'static, BufWriter<File>>,
    pending: Vec<u8>,
    planes: Vec<u8>,
}

impl Writer {
    pub fn create(path: &Path) -> io::Result<Self> {
        let encoder = zstd::Encoder::new(BufWriter::new(File::create(path)?), 1)?;
        Ok(Self {
            encoder,
            pending: Vec::with_capacity(CHUNK),
            planes: vec![0; CHUNK],
        })
    }

    pub fn write(&mut self, mut data: &[u8]) -> io::Result<()> {
        while !data.is_empty() {
            let take = (CHUNK - self.pending.len()).min(data.len());
            self.pending.extend_from_slice(&data[..take]);
            data = &data[take..];
            if self.pending.len() == CHUNK {
                self.flush_chunk()?;
            }
        }
        Ok(())
    }

    fn flush_chunk(&mut self) -> io::Result<()> {
        let half = self.pending.len() / 2;
        let (low, high) = self.planes[..2 * half].split_at_mut(half);
        for ((pair, low), high) in self.pending.chunks_exact(2).zip(low).zip(high) {
            *low = pair[0];
            *high = pair[1];
        }
        self.encoder.write_all(&self.planes[..2 * half])?;
        self.pending.clear();
        Ok(())
    }

    pub fn finish(mut self) -> io::Result<()> {
        if !self.pending.is_empty() {
            self.flush_chunk()?;
        }
        self.encoder.finish()?.flush()
    }
}

struct Planes<R> {
    decoder: R,
    planes: Vec<u8>,
    chunk: Vec<u8>,
    at: usize,
}

impl<R: Read> Read for Planes<R> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        if self.at == self.chunk.len() {
            let mut filled = 0;
            while filled < CHUNK {
                match self.decoder.read(&mut self.planes[filled..]) {
                    Ok(0) => break,
                    Ok(count) => filled += count,
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                    Err(error) => return Err(error),
                }
            }
            let half = filled / 2;
            let (low, high) = self.planes[..2 * half].split_at(half);
            self.chunk.clear();
            self.chunk
                .extend(low.iter().zip(high).flat_map(|(&low, &high)| [low, high]));
            self.at = 0;
        }
        let count = buffer.len().min(self.chunk.len() - self.at);
        buffer[..count].copy_from_slice(&self.chunk[self.at..self.at + count]);
        self.at += count;
        Ok(count)
    }
}

pub fn open(path: &Path) -> io::Result<Box<dyn Read + Send>> {
    let mut file = File::open(path)?;
    let mut magic = [0; 4];
    let compressed = file.read_exact(&mut magic).is_ok() && magic == MAGIC;
    drop(file);
    let file = File::open(path)?;
    if !compressed {
        return Ok(Box::new(file));
    }
    Ok(Box::new(Planes {
        decoder: zstd::Decoder::with_buffer(BufReader::new(file))?,
        planes: vec![0; CHUNK],
        chunk: Vec::with_capacity(CHUNK),
        at: 0,
    }))
}
