pub const WIDTH: usize = 720;
pub const HEIGHT: usize = 576;
const NOISE_IRE: f32 = 8.0;
const SMOOTHING: f32 = 0.6;
const EDGE: usize = 2;
const ROUND: f32 = 12_582_912.0;

pub type Planes = [Vec<f32>; 3];

pub fn planes(pixels: usize) -> Planes {
    std::array::from_fn(|_| vec![0.0; pixels])
}

pub struct Picture {
    lines: usize,
    previous: Planes,
    previous_bottom: Option<bool>,
    frame: Planes,
    output: Planes,
    smoothed: bool,
    shifts: Vec<i8>,
    rgbx: Vec<u8>,
}

impl Picture {
    pub fn new() -> Self {
        Self {
            lines: 0,
            previous: planes(0),
            previous_bottom: None,
            frame: planes(0),
            output: planes(0),
            smoothed: false,
            shifts: vec![0; WIDTH],
            rgbx: vec![0; WIDTH * HEIGHT * 4],
        }
    }

    pub fn process(&mut self, field: &Planes, lines: usize, bottom: bool) -> &[u8] {
        let rows = 2 * lines;
        if lines != self.lines {
            self.lines = lines;
            self.previous_bottom = None;
            self.smoothed = false;
            self.frame = planes(rows * WIDTH);
            self.output = planes(rows * WIDTH);
            self.previous = planes(lines * WIDTH);
        }
        self.weave(field, lines, bottom);
        self.smooth();
        for (previous, field) in self.previous.iter_mut().zip(field) {
            previous.copy_from_slice(&field[..lines * WIDTH]);
        }
        self.previous_bottom = Some(bottom);
        self.scale(rows);
        &self.rgbx
    }

    fn weave(&mut self, field: &Planes, lines: usize, bottom: bool) {
        let own = usize::from(bottom);
        let temporal = self.previous_bottom == Some(!bottom);
        for line in 0..lines {
            let row = 2 * line + own;
            let missing = 2 * line + 1 - own;
            let (above, below) = if bottom {
                (line.saturating_sub(1), line)
            } else {
                (line, (line + 1).min(lines - 1))
            };
            edge_shifts(
                &field[0][above * WIDTH..][..WIDTH],
                &field[0][below * WIDTH..][..WIDTH],
                &mut self.shifts,
            );
            for ((source, frame), previous) in field.iter().zip(&mut self.frame).zip(&self.previous)
            {
                frame[row * WIDTH..][..WIDTH].copy_from_slice(&source[line * WIDTH..][..WIDTH]);
                let above = &source[above * WIDTH..][..WIDTH];
                let below = &source[below * WIDTH..][..WIDTH];
                let out = &mut frame[missing * WIDTH..][..WIDTH];
                if temporal {
                    let previous = &previous[line * WIDTH..][..WIDTH];
                    for (x, (out, &t)) in out.iter_mut().zip(previous).enumerate() {
                        let d = isize::from(self.shifts[x]);
                        let a = above[x.wrapping_add_signed(d)];
                        let b = below[x.wrapping_add_signed(-d)];
                        *out = median(a, b, t);
                    }
                } else {
                    for (x, out) in out.iter_mut().enumerate() {
                        let d = isize::from(self.shifts[x]);
                        let a = above[x.wrapping_add_signed(d)];
                        let b = below[x.wrapping_add_signed(-d)];
                        *out = 0.5 * (a + b);
                    }
                }
            }
        }
    }

    fn smooth(&mut self) {
        if !self.smoothed {
            for (output, frame) in self.output.iter_mut().zip(&self.frame) {
                output.copy_from_slice(frame);
            }
            self.smoothed = true;
            return;
        }
        let [out_y, out_u, out_v] = &mut self.output;
        let [y, u, v] = &self.frame;
        for (((((out_y, out_u), out_v), &y), &u), &v) in out_y
            .iter_mut()
            .zip(out_u.iter_mut())
            .zip(out_v.iter_mut())
            .zip(y)
            .zip(u)
            .zip(v)
        {
            let difference = (y - *out_y).abs();
            let keep = SMOOTHING * (1.0 - difference / NOISE_IRE).max(0.0);
            *out_y = y + keep * (*out_y - y);
            *out_u = u + keep * (*out_u - u);
            *out_v = v + keep * (*out_v - v);
        }
    }

    fn scale(&mut self, rows: usize) {
        let [luma, u, v] = &self.output;
        fn row(plane: &[f32], at: usize) -> &[f32] {
            &plane[at * WIDTH..][..WIDTH]
        }
        for (y, out) in self.rgbx.chunks_exact_mut(WIDTH * 4).enumerate() {
            let source = ((y as f32 + 0.5) * rows as f32 / HEIGHT as f32 - 0.5).max(0.0);
            let top = (source as usize).min(rows - 1);
            let bottom = (top + 1).min(rows - 1);
            let weight = source - top as f32;
            let lerp = |a: f32, b: f32| a + weight * (b - a);
            for ((((((pixel, &l0), &l1), &u0), &u1), &v0), &v1) in out
                .chunks_exact_mut(4)
                .zip(row(luma, top))
                .zip(row(luma, bottom))
                .zip(row(u, top))
                .zip(row(u, bottom))
                .zip(row(v, top))
                .zip(row(v, bottom))
            {
                let (luma, u, v) = (lerp(l0, l1), lerp(u0, u1), lerp(v0, v1));
                let byte = |value: f32| ((value * 2.55).clamp(0.0, 255.0) + ROUND).to_bits() & 0xff;
                let red = byte(luma + 1.140 * v);
                let green = byte(luma - 0.395 * u - 0.581 * v);
                let blue = byte(luma + 2.032 * u);
                pixel.copy_from_slice(&(red | green << 8 | blue << 16).to_le_bytes());
            }
        }
    }
}

fn edge_shifts(above: &[f32], below: &[f32], shifts: &mut [i8]) {
    for (x, shift) in shifts.iter_mut().enumerate() {
        let mut best = 0i8;
        let mut cost = (above[x] - below[x]).abs();
        if (EDGE..WIDTH - EDGE).contains(&x) {
            for d in [-1i8, 1, -2, 2] {
                let a = above[x.wrapping_add_signed(isize::from(d))];
                let b = below[x.wrapping_add_signed(-isize::from(d))];
                let candidate = (a - b).abs();
                let better = candidate < 0.7 * cost;
                cost = if better { candidate } else { cost };
                best = if better { d } else { best };
            }
        } else {
            for d in [-1i8, 1, -2, 2] {
                let (a, b) = (x as isize + isize::from(d), x as isize - isize::from(d));
                if !(0..WIDTH as isize).contains(&a) || !(0..WIDTH as isize).contains(&b) {
                    continue;
                }
                let candidate = (above[a as usize] - below[b as usize]).abs();
                if candidate < 0.7 * cost {
                    cost = candidate;
                    best = d;
                }
            }
        }
        *shift = best;
    }
}

fn median(a: f32, b: f32, c: f32) -> f32 {
    a.max(b).min(a.min(b).max(c))
}
