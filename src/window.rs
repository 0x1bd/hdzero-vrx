use std::io;
use std::sync::mpsc::{
    Receiver, RecvTimeoutError, Sender, SyncSender, TrySendError, channel, sync_channel,
};
use std::time::{Duration, Instant};

use minifb::{Key, Window, WindowOptions};

pub struct Preview {
    frames: SyncSender<Vec<u32>>,
    spares: Receiver<Vec<u32>>,
    frame: Vec<u32>,
    spare: Option<Vec<u32>>,
    width: usize,
    stride: usize,
}

pub struct Display {
    frames: Receiver<Vec<u32>>,
    spares: Sender<Vec<u32>>,
    width: usize,
    height: usize,
}

pub fn open(width: usize, height: usize, columns: usize) -> (Preview, Display) {
    let (frame_sender, frames) = sync_channel(1);
    let (spare_sender, spares) = channel();
    let preview = Preview {
        frames: frame_sender,
        spares,
        frame: vec![0; width * columns * height],
        spare: None,
        width,
        stride: width * columns,
    };
    let display = Display {
        frames,
        spares: spare_sender,
        width: width * columns,
        height,
    };
    (preview, display)
}

impl Preview {
    pub fn draw(&mut self, column: usize, rgbx: &[u8]) {
        for (row, pixels) in rgbx.chunks_exact(4 * self.width).enumerate() {
            let start = row * self.stride + column * self.width;
            for (out, pixel) in self.frame[start..start + self.width]
                .iter_mut()
                .zip(pixels.chunks_exact(4))
            {
                *out = u32::from(pixel[0]) << 16 | u32::from(pixel[1]) << 8 | u32::from(pixel[2]);
            }
        }
    }

    pub fn show(&mut self) -> bool {
        let next = self
            .spare
            .take()
            .or_else(|| self.spares.try_recv().ok())
            .unwrap_or_else(|| vec![0; self.frame.len()]);
        match self
            .frames
            .try_send(std::mem::replace(&mut self.frame, next))
        {
            Ok(()) => true,
            Err(TrySendError::Full(frame)) => {
                self.spare = Some(std::mem::replace(&mut self.frame, frame));
                true
            }
            Err(TrySendError::Disconnected(_)) => false,
        }
    }
}

impl Display {
    pub fn run(self, status: impl Fn() -> (bool, f32, u64)) -> io::Result<()> {
        let failed = |error: minifb::Error| io::Error::other(format!("window: {error}"));
        let mut window = Window::new(
            "hdzero-vrx",
            self.width,
            self.height,
            WindowOptions::default(),
        )
        .map_err(failed)?;
        window.set_target_fps(0);
        let mut shown = 0;
        let mut title_at = Instant::now() + Duration::from_secs(1);
        while window.is_open() && !window.is_key_down(Key::Escape) {
            match self.frames.recv_timeout(Duration::from_millis(10)) {
                Ok(frame) => {
                    window
                        .update_with_buffer(&frame, self.width, self.height)
                        .map_err(failed)?;
                    let _ = self.spares.send(frame);
                    shown += 1;
                }
                Err(RecvTimeoutError::Timeout) => window.update(),
                Err(RecvTimeoutError::Disconnected) => {
                    window.set_title("hdzero-vrx: stream ended");
                    while window.is_open() && !window.is_key_down(Key::Escape) {
                        window.update();
                        std::thread::sleep(Duration::from_millis(30));
                    }
                    break;
                }
            }
            let now = Instant::now();
            if now >= title_at {
                let (locked, evm, dropped) = status();
                window.set_title(&format!(
                    "hdzero-vrx: {} | EVM {evm:.1} dB | dropped {dropped} | {shown} fps",
                    if locked { "locked" } else { "searching" },
                ));
                shown = 0;
                title_at = now + Duration::from_secs(1);
            }
        }
        Ok(())
    }
}
