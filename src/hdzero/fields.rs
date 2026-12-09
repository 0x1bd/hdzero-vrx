use super::picture::Bits;
use super::tables::{CFIELD, LUMA_TAB};

pub(super) const LUMA_LAYOUT_BITS: usize = 21;
pub(super) const CHROMA_LAYOUT_BITS: usize = 10;

#[derive(Clone, Copy, Default, Debug)]
pub(super) struct Field {
    pub index: u8,
    pub sign: u8,
    pub start: u8,
    pub width: u8,
    pub odd: bool,
    pub step: i32,
}

impl Field {
    pub fn value(&self, bits: &Bits) -> i32 {
        let magnitude = bits.number(usize::from(self.start), usize::from(self.width));
        let magnitude = if self.odd {
            2 * magnitude + 1
        } else {
            magnitude
        };
        bits.signed(usize::from(self.sign), magnitude) * self.step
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
        odd: bool,
        step: i32,
    ) {
        self.fields[self.count] = Field {
            index: index as u8,
            sign: sign.min(255) as u8,
            start: start.min(255) as u8,
            width: width as u8,
            odd,
            step,
        };
        self.count += 1;
    }

    fn group(
        &mut self,
        bits: &Bits,
        start: usize,
        width: usize,
        step: i32,
        first: usize,
        count: usize,
    ) -> usize {
        if width == 0 {
            return start;
        }
        let values = start + count;
        for index in 0..count {
            let at = values + index * width;
            if at + width <= bits.len {
                self.push(first + index, start + index, at, width, false, step);
            }
        }
        values + count * width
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
    let (dc, ac) = LUMA_TAB[bits.number(0, 6) as usize];
    let mut start = 99;
    if dc >= 0 {
        let (dc, ac) = (dc as usize, ac as usize);
        fields.push(0, 21, 25, dc, false, 1024);
        for index in 0..3 {
            fields.push(1 + index, 22 + index, 25 + dc + index * ac, ac, true, 512);
        }
        start = 25 + dc + 3 * ac;
    }
    start = fields.group(bits, start, bits.number(6, 3) as usize, 2048, 4, 4);
    let (a, b) = CFIELD[bits.number(9, 4) as usize];
    let mut next = 99;
    if a >= 0 && start < bits.len {
        let mut at = start + 4;
        let widths = [a as usize, a as usize, b as usize, b as usize];
        if a + b > 0 {
            for (index, width) in widths.into_iter().enumerate() {
                if at + width <= bits.len {
                    fields.push(8 + index, start + index, at, width, false, 4096);
                }
                at += width;
            }
            next = at;
        } else {
            next = start;
        }
    }
    next = fields.group(bits, next, bits.number(13, 3) as usize, 4096, 12, 4);
    next = fields.group(bits, next, bits.number(16, 3) as usize, 4096, 16, 8);
    fields.group(bits, next, bits.number(19, 2) as usize, 4096, 24, 8);
    fields
}

pub(super) fn chroma_fields(bits: &Bits) -> Fields {
    let mut fields = Fields::new();
    let code = bits.number(0, 5) as usize;
    let mut start = 10;
    if code != 0 {
        let (dc, ac) = LUMA_TAB[code];
        let (dc, ac) = (dc as usize, ac as usize);
        fields.push(0, 10, 14, dc, false, 256);
        for index in 0..3 {
            let at = 14 + dc + index * ac;
            if at + ac <= bits.len {
                fields.push(1 + index, 11 + index, at, ac, true, 80);
            }
        }
        start = 14 + dc + 3 * ac;
    }
    start = fields.group(bits, start, bits.number(5, 3) as usize, 320, 4, 4);
    fields.group(bits, start, bits.number(8, 2) as usize, 320, 8, 8);
    fields
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hdzero::picture::{chroma, luma};

    #[test]
    fn fields_decode_exactly_like_the_picture_decoder() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for (luma_cells, chroma_cells) in [(22, 9), (20, 8), (23, 10)] {
            for _ in 0..20_000 {
                let cells: Vec<u8> = (0..luma_cells).map(|_| (random() & 15) as u8).collect();
                let bits = Bits::new(&cells);
                assert_eq!(luma_fields(&bits).decode(&bits), luma(Bits::new(&cells)));
                let cells: Vec<u8> = (0..chroma_cells).map(|_| (random() & 15) as u8).collect();
                let bits = Bits::new(&cells);
                let mut expected = [0; 32];
                expected[..16].copy_from_slice(&chroma(Bits::new(&cells)));
                assert_eq!(chroma_fields(&bits).decode(&bits), expected);
            }
        }
    }
}
