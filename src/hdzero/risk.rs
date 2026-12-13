use super::Layout;
use super::fields::{CHROMA_LAYOUT_BITS, Fields, LUMA_LAYOUT_BITS, chroma_fields, luma_fields};
use super::picture::Bits;
use super::quality::CellQuality;

const LUMA_SCALE: f32 = 128.0 / 24576.0;
const CHROMA_SCALE: f32 = 127.0 / 1920.0;
const ERASED_RISK: f32 = 1e4;

pub fn risk_map(layout: Layout, cells: &[u8], uncertainty: &[CellQuality], out: &mut Vec<f32>) {
    let Layout {
        width,
        luma_cells,
        chroma_cells,
        ..
    } = layout;
    let unit_size = 2 * (luma_cells + chroma_cells);
    let units = width / 16;
    let rows = layout.picture_rows();
    let picture_cells = layout.picture_cells();
    out.clear();
    out.resize(rows * units * 8, 0.0);
    for unit in 0..rows * units {
        let at = unit * unit_size;
        let parts = [
            (at, luma_cells, true),
            (at + luma_cells, luma_cells, true),
            (at + 2 * luma_cells, chroma_cells, false),
            (at + 2 * luma_cells + chroma_cells, chroma_cells, false),
        ];
        let mut values = [0.0f32; 4];
        let mut header = 0.0f32;
        for (value, (start, size, luma)) in values.iter_mut().zip(parts) {
            match block_risk(cells, uncertainty, picture_cells, start, size, luma) {
                None => {
                    *value = ERASED_RISK;
                    header = 1.0;
                }
                Some((expected, block_header)) => {
                    let scale = if luma { LUMA_SCALE } else { CHROMA_SCALE };
                    *value = expected * scale * scale / 64.0;
                    header = header.max(block_header);
                }
            }
        }
        for side in 0..2 {
            let at = 8 * unit + 4 * side;
            out[at..at + 4].copy_from_slice(&[values[side], values[2], values[3], header]);
        }
    }
}

fn block_risk(
    cells: &[u8],
    uncertainty: &[CellQuality],
    picture_cells: usize,
    start: usize,
    size: usize,
    luma: bool,
) -> Option<(f32, f32)> {
    if start >= picture_cells {
        return Some((0.0, 0.0));
    }
    let available = cells
        .len()
        .min(picture_cells)
        .saturating_sub(start)
        .min(size);
    if available < size.min(picture_cells - start) || uncertainty.len() < start + available {
        return None;
    }
    let qualities = &uncertainty[start..start + available];
    if qualities
        .iter()
        .all(|quality| quality.bits().iter().all(|&p| p < 1e-6))
    {
        return Some((0.0, 0.0));
    }
    let mut padded = [0u8; 32];
    padded[..available].copy_from_slice(&cells[start..start + available]);
    let bits = Bits::new(&padded[..size]);
    let fields: Fields = if luma {
        luma_fields(&bits)
    } else {
        chroma_fields(&bits)
    };
    let values = fields.decode(&bits);
    let mut risks = [0.0f32; 128];
    for (c, quality) in qualities.iter().enumerate() {
        let [sign_re, sign_im, magnitude_re, magnitude_im] = quality.bits();
        risks[2 * c] = sign_re;
        risks[2 * c + 1] = sign_im;
        risks[2 * size + 2 * c] = magnitude_re;
        risks[2 * size + 2 * c + 1] = magnitude_im;
    }
    let layout_bits = if luma {
        LUMA_LAYOUT_BITS
    } else {
        CHROMA_LAYOUT_BITS
    };
    let header = 1.0
        - risks[..layout_bits]
            .iter()
            .map(|p| 1.0 - p)
            .product::<f32>();
    let mut expected = 0.0;
    for field in &fields.fields[..fields.count] {
        let value = values[usize::from(field.index)] as f32;
        let sign = risks.get(usize::from(field.sign)).copied().unwrap_or(0.0);
        expected += sign * 4.0 * value * value;
        let width = usize::from(field.width);
        let unit = field.step as f32;
        for bit in 0..width {
            let p = risks
                .get(usize::from(field.start) + bit)
                .copied()
                .unwrap_or(0.0);
            let change = unit * (1u32 << (width - 1 - bit)) as f32;
            expected += p * change * change;
        }
    }
    Some((expected, header))
}
