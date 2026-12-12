use std::f32::consts::PI;

use super::Layout;
use super::fields::{
    CHROMA_FIRST_STEP, CHROMA_LOW_STEP, CHROMA_MEAN_STEP, CHROMA_TOP_STEP, LUMA_FIRST_STEP,
    LUMA_LOW_STEP, LUMA_MEAN_STEP, LUMA_TOP_STEP, luma_high_step, luma_middle_step,
};
use super::tables::{CFIELD, LUMA_TAB, ZIGZAG};

const LUMA_SCALE: f32 = 24576.0 / 128.0;
const CHROMA_SCALE: f32 = 1920.0 / 127.0;

pub struct Picture {
    width: usize,
    height: usize,
    y: Vec<f32>,
    cb: Vec<f32>,
    cr: Vec<f32>,
    rgbx: Vec<u8>,
}

impl Picture {
    pub fn new(layout: Layout) -> Self {
        let (width, height) = (layout.width, layout.height);
        Self {
            width,
            height,
            y: vec![128.0; width * height],
            cb: vec![0.0; width / 2 * height],
            cr: vec![0.0; width / 2 * height],
            rgbx: vec![0; width * height * 4],
        }
    }

    pub fn set_rgbx(&mut self, _layout: Layout, pixels: &[u8]) {
        let half = self.width / 2;
        for line in 0..self.height {
            for column in 0..half {
                let mut sums = [0.0f32; 2];
                for x in [2 * column, 2 * column + 1] {
                    let at = (line * self.width + x) * 4;
                    let (r, g, b) = (
                        f32::from(pixels[at]),
                        f32::from(pixels[at + 1]),
                        f32::from(pixels[at + 2]),
                    );
                    let y = 0.299 * r + 0.587 * g + 0.114 * b;
                    self.y[line * self.width + x] = y;
                    sums[0] += (b - y) / 1.772;
                    sums[1] += (r - y) / 1.402;
                }
                self.cb[line * half + column] = sums[0] / 2.0;
                self.cr[line * half + column] = sums[1] / 2.0;
            }
        }
    }

    pub fn test_card(&mut self, layout: Layout, frame: u64) {
        let mut rgbx = std::mem::take(&mut self.rgbx);
        render_test_card(frame, self.width, self.height, &mut rgbx);
        self.set_rgbx(layout, &rgbx);
        self.rgbx = rgbx;
    }

    fn block(
        &self,
        plane: &[f32],
        stride: usize,
        x: usize,
        y: usize,
        offset: f32,
    ) -> [[f32; 8]; 8] {
        std::array::from_fn(|row| {
            let line = (y + row).min(self.height - 1);
            std::array::from_fn(|column| plane[line * stride + x + column] - offset)
        })
    }
}

pub(super) fn render_test_card(frame: u64, width: usize, height: usize, rgbx: &mut [u8]) {
    const BARS: [[u8; 3]; 8] = [
        [191, 191, 191],
        [191, 191, 0],
        [0, 191, 191],
        [0, 191, 0],
        [191, 0, 191],
        [191, 0, 0],
        [0, 0, 191],
        [0, 0, 0],
    ];
    let rows = height / 8;
    let (bar_lines, box_line) = (rows * 2 / 3 * 8, rows * 7 / 9 * 8);
    let left = (frame as usize * 16) % (width - 64);
    for (index, pixel) in rgbx.chunks_exact_mut(4).enumerate() {
        let (x, line) = (index % width, index / width);
        let [r, g, b] = if line < bar_lines {
            BARS[(x / (width / 8)).min(7)]
        } else if (box_line..box_line + 8).contains(&line) && (left..left + 64).contains(&x) {
            [235; 3]
        } else {
            [(16 + 220 * x / (width - 1)) as u8; 3]
        };
        pixel.copy_from_slice(&[r, g, b, 255]);
    }
}

struct Transform {
    basis: [[f32; 8]; 8],
}

impl Transform {
    fn new() -> Self {
        Self {
            basis: std::array::from_fn(|k| {
                let scale = if k == 0 { 0.125_f32.sqrt() } else { 0.5 };
                std::array::from_fn(|n| scale * (PI * (n as f32 + 0.5) * k as f32 / 8.0).cos())
            }),
        }
    }

    fn forward<const COUNT: usize>(&self, block: &[[f32; 8]; 8], scale: f32) -> [f32; COUNT] {
        let mut rows = [[0.0f32; 8]; 8];
        for (row, out) in block.iter().zip(&mut rows) {
            for (k, value) in out.iter_mut().enumerate() {
                *value = row.iter().zip(&self.basis[k]).map(|(a, b)| a * b).sum();
            }
        }
        std::array::from_fn(|index| {
            let (v, u) = ZIGZAG[index];
            (0..8).map(|y| rows[y][u] * self.basis[v][y]).sum::<f32>() * scale
        })
    }
}

#[derive(Clone, Copy)]
struct Choice {
    bits: i32,
    distortion: f32,
    value: usize,
}

struct Component {
    choices: Vec<Choice>,
    current: usize,
}

fn allocate(components: &mut [Component], budget: i32) {
    for component in components.iter_mut() {
        component.current = (0..component.choices.len())
            .min_by(|&a, &b| {
                let (a, b) = (component.choices[a], component.choices[b]);
                (a.bits, a.distortion)
                    .partial_cmp(&(b.bits, b.distortion))
                    .unwrap()
            })
            .unwrap();
    }
    let mut used: i32 = components
        .iter()
        .map(|component| component.choices[component.current].bits)
        .sum();
    loop {
        let mut best: Option<(usize, usize, f32)> = None;
        for (index, component) in components.iter().enumerate() {
            let current = component.choices[component.current];
            for (option, choice) in component.choices.iter().enumerate() {
                let extra = choice.bits - current.bits;
                if extra <= 0 || used + extra > budget || choice.distortion >= current.distortion {
                    continue;
                }
                let gain = (current.distortion - choice.distortion) / extra as f32;
                if best.is_none_or(|(_, _, best)| gain > best) {
                    best = Some((index, option, gain));
                }
            }
        }
        let Some((index, option, _)) = best else {
            return;
        };
        let component = &mut components[index];
        used += component.choices[option].bits - component.choices[component.current].bits;
        component.current = option;
    }
}

fn quantize(value: f32, step: f32, width: usize) -> (u32, f32) {
    let limit = (1u32 << width) - 1;
    let magnitude = ((value.abs() / step).round() as u32).min(limit);
    let restored = magnitude as f32 * step * value.signum();
    (magnitude, (value - restored).powi(2))
}

fn code_choices(
    coef: &[f32],
    codes: std::ops::Range<usize>,
    dc_step: f32,
    ac_step: f32,
) -> Vec<Choice> {
    codes
        .map(|code| {
            let (dc, ac) = LUMA_TAB[code];
            let (dc, ac) = (dc as usize, ac as usize);
            let mut distortion = quantize(coef[0], dc_step, dc).1;
            for &value in &coef[1..4] {
                distortion += quantize(value, ac_step, ac).1;
            }
            Choice {
                bits: (dc + 3 * ac) as i32,
                distortion,
                value: code,
            }
        })
        .collect()
}

fn group_choices(values: &[f32], step: f32, widths: usize) -> Vec<Choice> {
    (0..widths)
        .map(|width| {
            let distortion = if width == 0 {
                values.iter().map(|value| value * value).sum()
            } else {
                values
                    .iter()
                    .map(|&value| quantize(value, step, width).1)
                    .sum()
            };
            Choice {
                bits: if width == 0 {
                    0
                } else {
                    (values.len() * (1 + width)) as i32
                },
                distortion,
                value: width,
            }
        })
        .collect()
}

struct Writer<'a> {
    bits: &'a mut [u8],
}

impl Writer<'_> {
    fn put(&mut self, at: usize, width: usize, value: u32) {
        for i in 0..width {
            self.bits[at + i] = ((value >> (width - 1 - i)) & 1) as u8;
        }
    }

    fn sign(&mut self, at: usize, value: f32) {
        self.bits[at] = u8::from(value < 0.0);
    }

    fn group(&mut self, start: usize, values: &[f32], step: f32, width: usize) -> usize {
        if width == 0 {
            return start;
        }
        let first = start + values.len();
        for (index, &value) in values.iter().enumerate() {
            let (magnitude, _) = quantize(value, step, width);
            self.bits[start + index] = u8::from(value < 0.0);
            self.put(first + index * width, width, magnitude);
        }
        first + values.len() * width
    }
}

fn encode_luma(coef: &[f32; 32], bits: &mut [u8]) {
    let mut components = [
        Component {
            choices: code_choices(coef, 0..64, LUMA_MEAN_STEP as f32, LUMA_FIRST_STEP as f32),
            current: 0,
        },
        Component {
            choices: group_choices(&coef[4..8], LUMA_LOW_STEP as f32, 8),
            current: 0,
        },
        Component {
            choices: CFIELD
                .iter()
                .enumerate()
                .map(|(index, &(a, b))| {
                    let (a, b) = (a as usize, b as usize);
                    let part = |values: &[f32], width: usize| -> f32 {
                        values
                            .iter()
                            .map(|&value| {
                                if width == 0 {
                                    value * value
                                } else {
                                    quantize(value, 2048.0, width).1
                                }
                            })
                            .sum()
                    };
                    Choice {
                        bits: if a + b == 0 {
                            0
                        } else {
                            (4 + 2 * a + 2 * b) as i32
                        },
                        distortion: part(&coef[8..10], a) + part(&coef[10..12], b),
                        value: index,
                    }
                })
                .collect(),
            current: 0,
        },
        Component {
            choices: group_choices(&coef[12..16], 2048.0, 8),
            current: 0,
        },
        Component {
            choices: group_choices(&coef[16..24], LUMA_TOP_STEP as f32, 8),
            current: 0,
        },
        Component {
            choices: group_choices(&coef[24..32], LUMA_TOP_STEP as f32, 4),
            current: 0,
        },
    ];
    allocate(&mut components, bits.len() as i32 - 25);
    let [code, w1, cfield, w3, w4, w5] = components.map(|c| c.choices[c.current].value);
    bits.fill(0);
    let mut writer = Writer { bits };
    writer.put(0, 6, code as u32);
    writer.put(6, 3, w1 as u32);
    writer.put(9, 4, cfield as u32);
    writer.put(13, 3, w3 as u32);
    writer.put(16, 3, w4 as u32);
    writer.put(19, 2, w5 as u32);
    let (dc, ac) = LUMA_TAB[code];
    let (dc, ac) = (dc as usize, ac as usize);
    writer.sign(21, coef[0]);
    writer.put(25, dc, quantize(coef[0], LUMA_MEAN_STEP as f32, dc).0);
    for index in 0..3 {
        writer.sign(22 + index, coef[1 + index]);
        writer.put(
            25 + dc + index * ac,
            ac,
            quantize(coef[1 + index], LUMA_FIRST_STEP as f32, ac).0,
        );
    }
    let low = LUMA_LOW_STEP as f32;
    let mut start = writer.group(25 + dc + 3 * ac, &coef[4..8], low, w1);
    let step = luma_middle_step(start) as f32;
    let (a, b) = CFIELD[cfield];
    let (a, b) = (a as usize, b as usize);
    if a + b > 0 {
        let mut at = start + 4;
        for (index, width) in [a, a, b, b].into_iter().enumerate() {
            let value = coef[8 + index];
            let (magnitude, _) = if width == 0 {
                (0, 0.0)
            } else {
                quantize(value, step, width)
            };
            writer.bits[start + index] = u8::from(value < 0.0);
            writer.put(at, width, magnitude);
            at += width;
        }
        start = at;
    }
    start = writer.group(start, &coef[12..16], luma_middle_step(start) as f32, w3);
    start = writer.group(start, &coef[16..24], luma_high_step(start) as f32, w4);
    writer.group(start, &coef[24..32], LUMA_TOP_STEP as f32, w5);
}

fn encode_chroma(coef: &[f32; 16], bits: &mut [u8]) {
    let mut code = code_choices(
        coef,
        1..32,
        CHROMA_MEAN_STEP as f32,
        CHROMA_FIRST_STEP as f32,
    );
    code.push(Choice {
        bits: -4,
        distortion: coef[..4].iter().map(|value| value * value).sum(),
        value: 0,
    });
    let mut components = [
        Component {
            choices: code,
            current: 0,
        },
        Component {
            choices: group_choices(&coef[4..8], CHROMA_LOW_STEP as f32, 8),
            current: 0,
        },
        Component {
            choices: group_choices(&coef[8..16], CHROMA_TOP_STEP as f32, 4),
            current: 0,
        },
    ];
    allocate(&mut components, bits.len() as i32 - 14);
    let [code, w1, w2] = components.map(|c| c.choices[c.current].value);
    bits.fill(0);
    let mut writer = Writer { bits };
    writer.put(0, 5, code as u32);
    writer.put(5, 3, w1 as u32);
    writer.put(8, 2, w2 as u32);
    let start = if code == 0 {
        10
    } else {
        let (dc, ac) = LUMA_TAB[code];
        let (dc, ac) = (dc as usize, ac as usize);
        writer.sign(10, coef[0]);
        writer.put(14, dc, quantize(coef[0], CHROMA_MEAN_STEP as f32, dc).0);
        for index in 0..3 {
            writer.sign(11 + index, coef[1 + index]);
            writer.put(
                14 + dc + index * ac,
                ac,
                quantize(coef[1 + index], CHROMA_FIRST_STEP as f32, ac).0,
            );
        }
        14 + dc + 3 * ac
    };
    let start = writer.group(start, &coef[4..8], CHROMA_LOW_STEP as f32, w1);
    writer.group(start, &coef[8..16], CHROMA_TOP_STEP as f32, w2);
}

fn to_cells(bits: &[u8], out: &mut [u8]) {
    let n = out.len();
    for (c, cell) in out.iter_mut().enumerate() {
        *cell = bits[2 * c]
            | bits[2 * c + 1] << 1
            | bits[2 * n + 2 * c] << 2
            | bits[2 * n + 2 * c + 1] << 3;
    }
}

pub fn encode(layout: Layout, picture: &Picture, cells: &mut Vec<u8>) {
    assert!(layout.luma_cells == 22 && layout.chroma_cells == 9);
    let (luma, chroma) = (layout.luma_cells, layout.chroma_cells);
    let units = layout.width / 16;
    let transform = Transform::new();
    cells.clear();
    cells.resize(layout.picture_rows() * layout.cells_per_row(), 0);
    let mut luma_bits = vec![0u8; 4 * luma];
    let mut chroma_bits = vec![0u8; 4 * chroma];
    let half = picture.width / 2;
    for (index, unit) in cells.chunks_exact_mut(2 * (luma + chroma)).enumerate() {
        let (row, column) = (index / units, index % units);
        for side in 0..2 {
            let block = picture.block(
                &picture.y,
                picture.width,
                column * 16 + side * 8,
                row * 8,
                128.0,
            );
            encode_luma(&transform.forward::<32>(&block, LUMA_SCALE), &mut luma_bits);
            to_cells(&luma_bits, &mut unit[side * luma..(side + 1) * luma]);
        }
        for (side, plane) in [&picture.cb, &picture.cr].into_iter().enumerate() {
            let block = picture.block(plane, half, column * 8, row * 8, 0.0);
            encode_chroma(
                &transform.forward::<16>(&block, CHROMA_SCALE),
                &mut chroma_bits,
            );
            let start = 2 * luma + side * chroma;
            to_cells(&chroma_bits, &mut unit[start..start + chroma]);
        }
    }
    cells.truncate(layout.picture_cells());
}
