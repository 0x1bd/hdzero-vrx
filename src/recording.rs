use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::os::unix::fs::FileTypeExt;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, sync_channel};
use std::thread;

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

pub struct Prefetch {
    chunks: Receiver<io::Result<Vec<u8>>>,
    chunk: Vec<u8>,
    at: usize,
}

pub fn chunks(chunks: Receiver<io::Result<Vec<u8>>>) -> Prefetch {
    Prefetch {
        chunks,
        chunk: Vec::new(),
        at: 0,
    }
}

pub fn prefetch(mut inner: impl Read + Send + 'static) -> Prefetch {
    let (sender, chunks) = sync_channel(64);
    thread::spawn(move || {
        loop {
            let mut chunk = vec![0; 1 << 16];
            match inner.read(&mut chunk) {
                Ok(0) => break,
                Ok(count) => {
                    chunk.truncate(count);
                    if sender.send(Ok(chunk)).is_err() {
                        break;
                    }
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => {
                    let _ = sender.send(Err(error));
                    break;
                }
            }
        }
    });
    self::chunks(chunks)
}

impl Read for Prefetch {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        if self.at == self.chunk.len() {
            match self.chunks.recv() {
                Ok(Ok(chunk)) => {
                    self.chunk = chunk;
                    self.at = 0;
                }
                Ok(Err(error)) => return Err(error),
                Err(_) => return Ok(0),
            }
        }
        let count = buffer.len().min(self.chunk.len() - self.at);
        buffer[..count].copy_from_slice(&self.chunk[self.at..self.at + count]);
        self.at += count;
        Ok(count)
    }
}

pub fn open(path: &Path) -> io::Result<Box<dyn Read + Send>> {
    if std::fs::metadata(path)?.file_type().is_fifo() {
        return Ok(Box::new(File::open(path)?));
    }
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
