mod color;
mod encoder;
mod fields;
mod fir;
mod ofdm;
mod picture;
mod quality;
mod repair;
mod resampler;
mod tables;
pub mod tx;

pub use ofdm::Demodulator;
pub use picture::PictureDecoder;
pub use quality::CellQuality;
pub use repair::{Repair, RepairStats, risk_map};
pub use resampler::Resampler;

#[derive(Clone, Copy)]
pub enum Format {
    Standard720p60,
    Nano720p60,
    Wide90,
    Narrow60,
}

#[derive(Clone, Copy)]
pub struct Layout {
    pub width: usize,
    pub height: usize,
    pub fps: usize,
    pub symbol_count: usize,
    pub input_msps: u32,
    pub ofdm_msps: u32,
    luma_cells: usize,
    chroma_cells: usize,
}

impl Format {
    pub fn layout(self) -> Layout {
        let (width, height, fps, symbol_count, input_msps, ofdm_msps, luma_cells, chroma_cells) =
            match self {
                Self::Standard720p60 => (960, 720, 60, 426, 40, 27, 22, 9),
                Self::Nano720p60 => (960, 720, 60, 426, 40, 27, 20, 8),
                Self::Wide90 => (720, 540, 90, 284, 40, 27, 23, 10),
                Self::Narrow60 => (720, 540, 60, 268, 20, 17, 22, 9),
            };
        Layout {
            width,
            height,
            fps,
            symbol_count,
            input_msps,
            ofdm_msps,
            luma_cells,
            chroma_cells,
        }
    }
}

impl Layout {
    pub fn picture_rows(self) -> usize {
        self.height.div_ceil(8)
    }

    pub fn cells_per_row(self) -> usize {
        (self.width / 16) * 2 * (self.luma_cells + self.chroma_cells)
    }

    pub fn picture_cells(self) -> usize {
        if self.luma_cells == 22 && self.width == 960 {
            334_180
        } else {
            self.picture_rows() * self.cells_per_row()
        }
    }

    pub fn frame_bytes(self) -> usize {
        self.width * self.height * 4
    }
}
