use super::picture::Bits;
use super::tables::{CFIELD, LUMA_TAB};

pub(super) const LUMA_LAYOUT_BITS: usize = 21;
pub(super) const CHROMA_LAYOUT_BITS: usize = 10;

pub(super) const LUMA_MEAN_STEP: i32 = 1024;
pub(super) const LUMA_FIRST_STEP: i32 = 1024;
pub(super) const LUMA_LOW_STEP: i32 = 2048;
pub(super) const LUMA_TOP_STEP: i32 = 768;
pub(super) const CHROMA_MEAN_STEP: i32 = 256;
pub(super) const CHROMA_FIRST_STEP: i32 = 160;
pub(super) const CHROMA_LOW_STEP: i32 = 80;
pub(super) const CHROMA_TOP_STEP: i32 = 40;

const NONE: (i32, i32) = (0, 0);
const LUMA_FIRST_ZERO: (i32, i32) = (384, 512);
const LUMA_ZERO: (i32, i32) = (768, 1024);
const CHROMA_FIRST_ZERO: (i32, i32) = (60, 80);
const CHROMA_LOW_ZERO: (i32, i32) = (20, 40);

pub(super) fn luma_middle_step(start: usize) -> i32 {
    if start > 64 { 4096 } else { 2048 }
}

pub(super) fn luma_high_step(start: usize) -> i32 {
    if start > 64 {
        3072
    } else if start > 48 {
        1536
    } else {
        768
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub(super) struct Field {
    pub index: u8,
    pub sign: u8,
    pub start: u8,
    pub width: u8,
    pub step: i32,
    pub zero: (i32, i32),
}

impl Field {
    pub fn value(&self, bits: &Bits) -> i32 {
        let magnitude = bits.number(usize::from(self.start), usize::from(self.width));
        let negative = bits.number(usize::from(self.sign), 1) == 1;
        let value = match (magnitude, negative) {
            (0, false) => self.zero.0,
            (0, true) => self.zero.1,
            _ => magnitude * self.step,
        };
        if negative { -value } else { value }
    }
}

pub(super) struct Fields {
    pub fields: [Field; 32],
    pub count: usize,
}

impl Fields {
    fn new() -> Self {
        Self {
            fields: [Field::default(); 32],
            count: 0,
        }
    }

    fn push(
        &mut self,
        index: usize,
        sign: usize,
        start: usize,
        width: usize,
        step: i32,
        zero: (i32, i32),
    ) {
        self.fields[self.count] = Field {
            index: index as u8,
            sign: sign.min(255) as u8,
            start: start.min(255) as u8,
            width: width as u8,
            step,
            zero,
        };
        self.count += 1;
    }

    fn group(
        &mut self,
        start: usize,
        first: usize,
        count: usize,
        widths: (usize, usize),
        step: i32,
        zero: (i32, i32),
    ) -> usize {
        if widths.0 + widths.1 == 0 {
            return start;
        }
        let mut at = start + count;
        for index in 0..count {
            let width = if index < count / 2 {
                widths.0
            } else {
                widths.1
            };
            self.push(first + index, start + index, at, width, step, zero);
            at += width;
        }
        at
    }

    fn head(&mut self, sign: usize, code: (i8, i8), steps: (i32, i32), zero: (i32, i32)) -> usize {
        let (mean, first) = (code.0 as usize, code.1 as usize);
        let start = sign + 4;
        self.push(0, sign, start, mean, steps.0, NONE);
        for index in 0..3 {
            let at = start + mean + index * first;
            self.push(1 + index, sign + 1 + index, at, first, steps.1, zero);
        }
        start + mean + 3 * first
    }

    pub fn decode(&self, bits: &Bits) -> [i32; 32] {
        let mut out = [0; 32];
        for field in &self.fields[..self.count] {
            out[usize::from(field.index)] = field.value(bits);
        }
        out
    }
}

pub(super) fn luma_fields(bits: &Bits) -> Fields {
    let mut fields = Fields::new();
    let low = bits.number(6, 3) as usize;
    let (a, b) = CFIELD[bits.number(9, 4) as usize];
    let middle = bits.number(13, 3) as usize;
    let high = bits.number(16, 3) as usize;
    let top = bits.number(19, 2) as usize;
    let code = LUMA_TAB[bits.number(0, 6) as usize];
    let start = fields.head(21, code, (LUMA_MEAN_STEP, LUMA_FIRST_STEP), LUMA_FIRST_ZERO);
    let start = fields.group(start, 4, 4, (low, low), LUMA_LOW_STEP, LUMA_ZERO);
    let widths = (a as usize, b as usize);
    let start = fields.group(start, 8, 4, widths, luma_middle_step(start), LUMA_ZERO);
    let step = luma_middle_step(start);
    let start = fields.group(start, 12, 4, (middle, middle), step, LUMA_ZERO);
    let step = luma_high_step(start);
    let start = fields.group(start, 16, 8, (high, high), step, NONE);
    fields.group(start, 24, 8, (top, top), LUMA_TOP_STEP, NONE);
    fields
}

pub(super) fn chroma_fields(bits: &Bits) -> Fields {
    let mut fields = Fields::new();
    let code = bits.number(0, 5) as usize;
    let low = bits.number(5, 3) as usize;
    let top = bits.number(8, 2) as usize;
    let start = if code == 0 {
        10
    } else {
        fields.head(
            10,
            LUMA_TAB[code],
            (CHROMA_MEAN_STEP, CHROMA_FIRST_STEP),
            CHROMA_FIRST_ZERO,
        )
    };
    let start = fields.group(start, 4, 4, (low, low), CHROMA_LOW_STEP, CHROMA_LOW_ZERO);
    fields.group(start, 8, 8, (top, top), CHROMA_TOP_STEP, NONE);
    fields
}
