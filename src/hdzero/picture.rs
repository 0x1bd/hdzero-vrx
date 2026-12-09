use std::f32::consts::PI;
use std::ops::Range;

use super::tables::{CFIELD, LUMA_TAB, ZIGZAG};
use super::{Layout, color};

pub(super) struct Bits {
    word: u128,
    pub(super) len: usize,
}

impl Bits {
    pub(super) fn new(cells: &[u8]) -> Self {
        let mut signs = 0u64;
        let mut magnitudes = 0u64;
        let mut chunks = cells.chunks_exact(8);
        for chunk in &mut chunks {
            let (sign, magnitude) = unpack_eight(chunk.try_into().unwrap());
            signs = (signs << 16) | sign;
            magnitudes = (magnitudes << 16) | magnitude;
        }
        let tail = chunks.remainder().len() * 2;
        let n = cells.len();
        if tail != 0 {
            let (sign, magnitude) = unpack_eight(cells[n - 8..].try_into().unwrap());
            let mask = (1 << tail) - 1;
            signs = (signs << tail) | (sign & mask);
            magnitudes = (magnitudes << tail) | (magnitude & mask);
        }
        let word = (((signs as u128) << (2 * n)) | magnitudes as u128) << (128 - 4 * n);
        let len = match n {
            8 => 36,
            20 => 88,
            _ => 4 * n,
        };
        Self { word, len }
    }

    pub(super) fn number(&self, start: usize, width: usize) -> i32 {
        if width == 0 || start >= 128 {
            return 0;
        }
        ((self.word << start) >> (128 - width)) as i32
    }

    pub(super) fn signed(&self, sign: usize, magnitude: i32) -> i32 {
        (1 - 2 * self.number(sign, 1)) * magnitude
    }

    fn group(&self, start: usize, width: usize, step: i32, out: &mut [i32]) -> usize {
        if width == 0 {
            return start;
        }
        let first = start + out.len();
        for (index, value) in out.iter_mut().enumerate() {
            let at = first + index * width;
            if at + width <= self.len {
                *value = self.signed(start + index, self.number(at, width)) * step;
            }
        }
        first + out.len() * width
    }
}

#[inline]
fn unpack_eight(cells: [u8; 8]) -> (u64, u64) {
    let word = u64::from_be_bytes(cells);
    let mask = 0x0505_0505_0505_0505;
    let swapped = ((word & mask) << 1) | ((word >> 1) & mask);
    let gather = |word: u64| {
        let pairs = word & 0x0303_0303_0303_0303;
        let nibbles = (pairs | (pairs >> 6)) & 0x000f_000f_000f_000f;
        let bytes = (nibbles | (nibbles >> 12)) & 0x0000_00ff_0000_00ff;
        (bytes | (bytes >> 24)) & 0xffff
    };
    (gather(swapped), gather(swapped >> 2))
}

pub(super) fn luma(bits: Bits) -> [i32; 32] {
    let mut out = [0; 32];
    let (dc, ac) = LUMA_TAB[bits.number(0, 6) as usize];
    let mut start = 99;
    if dc >= 0 {
        let (dc, ac) = (dc as usize, ac as usize);
        out[0] = bits.signed(21, bits.number(25, dc)) * 1024;
        for (index, value) in out[1..4].iter_mut().enumerate() {
            let at = 25 + dc + index * ac;
            *value = bits.signed(22 + index, 2 * bits.number(at, ac) + 1) * 512;
        }
        start = 25 + dc + 3 * ac;
    }
    start = bits.group(start, bits.number(6, 3) as usize, 2048, &mut out[4..8]);
    let (a, b) = CFIELD[bits.number(9, 4) as usize];
    let mut next = 99;
    if a >= 0 && start < bits.len {
        let mut at = start + 4;
        let widths = [a as usize, a as usize, b as usize, b as usize];
        if a + b > 0 {
            for (index, width) in widths.into_iter().enumerate() {
                if at + width <= bits.len {
                    out[8 + index] = bits.signed(start + index, bits.number(at, width)) * 4096;
                }
                at += width;
            }
            next = at;
        } else {
            next = start;
        }
    }
    next = bits.group(next, bits.number(13, 3) as usize, 4096, &mut out[12..16]);
    next = bits.group(next, bits.number(16, 3) as usize, 4096, &mut out[16..24]);
    bits.group(next, bits.number(19, 2) as usize, 4096, &mut out[24..32]);
    out
}

pub(super) fn chroma(bits: Bits) -> [i32; 16] {
    let mut out = [0; 16];
    let code = bits.number(0, 5) as usize;
    let mut start = 10;
    if code != 0 {
        let (dc, ac) = LUMA_TAB[code];
        let (dc, ac) = (dc as usize, ac as usize);
        out[0] = bits.signed(10, bits.number(14, dc)) * 256;
        for (index, value) in out[1..4].iter_mut().enumerate() {
            let at = 14 + dc + index * ac;
            if at + ac <= bits.len {
                *value = bits.signed(11 + index, 2 * bits.number(at, ac) + 1) * 80;
            }
        }
        start = 14 + dc + 3 * ac;
    }
    start = bits.group(start, bits.number(5, 3) as usize, 320, &mut out[4..8]);
    bits.group(start, bits.number(8, 2) as usize, 320, &mut out[8..16]);
    out
}

pub struct PictureDecoder {
    layout: Layout,
    basis: [[f32; 8]; 8],
}

impl PictureDecoder {
    pub fn new(layout: Layout) -> Self {
        let basis = std::array::from_fn(|k| {
            let scale = if k == 0 { 0.125_f32.sqrt() } else { 0.5 };
            std::array::from_fn(|n| scale * (PI * (n as f32 + 0.5) * k as f32 / 8.0).cos())
        });
        Self { layout, basis }
    }

    pub fn decode_rows(&self, cells: &[u8], pixels: &mut [u8], rows: Range<usize>) {
        match (self.layout.luma_cells, self.layout.chroma_cells) {
            (22, 9) => self.decode_grid::<22, 9>(cells, pixels, rows),
            (20, 8) => self.decode_grid::<20, 8>(cells, pixels, rows),
            (23, 10) => self.decode_grid::<23, 10>(cells, pixels, rows),
            _ => unreachable!(),
        }
    }

    fn decode_grid<const Y: usize, const C: usize>(
        &self,
        cells: &[u8],
        pixels: &mut [u8],
        rows: Range<usize>,
    ) {
        let cells = &cells[..cells.len().min(self.layout.picture_cells())];
        let Layout { width, height, .. } = self.layout;
        let unit_size = 2 * (Y + C);
        let stride = width * 4;
        let mut pad = [0; 66];
        let mut start = rows.start * self.layout.cells_per_row();
        for row in rows.map(|row| row * 8) {
            for col in (0..width).step_by(16) {
                let unit = cells.get(start..start + unit_size).unwrap_or_else(|| {
                    pad[..unit_size].fill(0);
                    if let Some(tail) = cells.get(start..) {
                        pad[..tail.len()].copy_from_slice(tail);
                    }
                    &pad[..unit_size]
                });
                start += unit_size;
                let left = self.idct(luma(Bits::new(&unit[..Y])), 128.0 / 24576.0);
                let right = self.idct(luma(Bits::new(&unit[Y..2 * Y])), 128.0 / 24576.0);
                let cb = self.idct(chroma(Bits::new(&unit[2 * Y..2 * Y + C])), 127.0 / 1920.0);
                let cr = self.idct(chroma(Bits::new(&unit[2 * Y + C..])), 127.0 / 1920.0);
                for line in 0..(height - row).min(8) {
                    let at = (row + line) * stride + col * 4;
                    let pixels = &mut pixels[at..at + 64];
                    let (left_pixels, right_pixels) = pixels.split_at_mut(32);
                    let (cb_left, cb_right) = cb[line].split_at(4);
                    let (cr_left, cr_right) = cr[line].split_at(4);
                    color::convert(
                        &left[line],
                        cb_left.try_into().unwrap(),
                        cr_left.try_into().unwrap(),
                        left_pixels.try_into().unwrap(),
                    );
                    color::convert(
                        &right[line],
                        cb_right.try_into().unwrap(),
                        cr_right.try_into().unwrap(),
                        right_pixels.try_into().unwrap(),
                    );
                }
            }
        }
    }

    #[inline]
    fn idct<const N: usize>(&self, coef: [i32; N], scale: f32) -> [[f32; 8]; 8] {
        let mut coeff = [[0.0_f32; 8]; 8];
        for (index, (v, u)) in ZIGZAG[..N].iter().copied().enumerate() {
            coeff[v][u] = coef[index] as f32 * scale;
        }
        let mut horizontal = [[0.0_f32; 8]; 8];
        let last = if N == 32 { 6 } else { 4 };
        let diagonal = if N == 32 { 7 } else { 5 };
        for (v, row) in horizontal[..=last].iter_mut().enumerate() {
            for (&value, pattern) in coeff[v][..=diagonal - v].iter().zip(&self.basis) {
                for (out, &basis) in row.iter_mut().zip(pattern) {
                    *out += value * basis;
                }
            }
        }
        let mut result = [[0.0_f32; 8]; 8];
        for y in 0..4 {
            let mut even = [0.0; 8];
            let mut odd = [0.0; 8];
            for v in (0..=last).step_by(2) {
                for (out, &entry) in even.iter_mut().zip(&horizontal[v]) {
                    *out += entry * self.basis[v][y];
                }
            }
            for v in (1..=last).step_by(2) {
                for (out, &entry) in odd.iter_mut().zip(&horizontal[v]) {
                    *out += entry * self.basis[v][y];
                }
            }
            result[y] = std::array::from_fn(|x| even[x] + odd[x]);
            result[7 - y] = std::array::from_fn(|x| even[x] - odd[x]);
        }
        result
    }
}
