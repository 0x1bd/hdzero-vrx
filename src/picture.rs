pub const WIDTH: usize = 720;
pub const HEIGHT: usize = 576;
const NOISE_IRE: f32 = 8.0;
const SMOOTHING: f32 = 0.6;

pub type Pixel = [f32; 3];

pub struct Picture {
    lines: usize,
    previous: Vec<Pixel>,
    previous_bottom: Option<bool>,
    frame: Vec<Pixel>,
    output: Vec<Pixel>,
    smoothed: bool,
    rgbx: Vec<u8>,
}

impl Picture {
    pub fn new() -> Self {
        Self {
            lines: 0,
            previous: Vec::new(),
            previous_bottom: None,
            frame: Vec::new(),
            output: Vec::new(),
            smoothed: false,
            rgbx: vec![0; WIDTH * HEIGHT * 4],
        }
    }

    pub fn process(&mut self, field: &[Pixel], lines: usize, bottom: bool) -> &[u8] {
        let rows = 2 * lines;
        if lines != self.lines {
            self.lines = lines;
            self.previous_bottom = None;
            self.smoothed = false;
            self.frame = vec![[0.0; 3]; rows * WIDTH];
            self.output = vec![[0.0; 3]; rows * WIDTH];
        }
        let field = &field[..lines * WIDTH];
        self.weave(field, lines, bottom);
        self.smooth();
        self.previous.clear();
        self.previous.extend_from_slice(field);
        self.previous_bottom = Some(bottom);
        self.scale(rows);
        &self.rgbx
    }

    fn weave(&mut self, field: &[Pixel], lines: usize, bottom: bool) {
        let own = usize::from(bottom);
        let temporal = self.previous_bottom == Some(!bottom);
        for line in 0..lines {
            let row = 2 * line + own;
            self.frame[row * WIDTH..(row + 1) * WIDTH]
                .copy_from_slice(&field[line * WIDTH..(line + 1) * WIDTH]);
            let missing = 2 * line + 1 - own;
            let (above, below) = if bottom {
                (line.saturating_sub(1), line)
            } else {
                (line, (line + 1).min(lines - 1))
            };
            let above = &field[above * WIDTH..(above + 1) * WIDTH];
            let below = &field[below * WIDTH..(below + 1) * WIDTH];
            for x in 0..WIDTH {
                let (a, b) = edge_pair(above, below, x);
                let value = if temporal {
                    let t = self.previous[line * WIDTH + x];
                    [
                        median(a[0], b[0], t[0]),
                        median(a[1], b[1], t[1]),
                        median(a[2], b[2], t[2]),
                    ]
                } else {
                    [
                        0.5 * (a[0] + b[0]),
                        0.5 * (a[1] + b[1]),
                        0.5 * (a[2] + b[2]),
                    ]
                };
                self.frame[missing * WIDTH + x] = value;
            }
        }
    }

    fn smooth(&mut self) {
        if !self.smoothed {
            self.output.copy_from_slice(&self.frame);
            self.smoothed = true;
            return;
        }
        for (out, current) in self.output.iter_mut().zip(&self.frame) {
            let difference = (current[0] - out[0]).abs();
            let keep = SMOOTHING * (1.0 - difference / NOISE_IRE).max(0.0);
            for channel in 0..3 {
                out[channel] = current[channel] + keep * (out[channel] - current[channel]);
            }
        }
    }

    fn scale(&mut self, rows: usize) {
        for y in 0..HEIGHT {
            let source = ((y as f32 + 0.5) * rows as f32 / HEIGHT as f32 - 0.5).max(0.0);
            let top = (source as usize).min(rows - 1);
            let bottom = (top + 1).min(rows - 1);
            let weight = source - top as f32;
            let upper = &self.output[top * WIDTH..(top + 1) * WIDTH];
            let lower = &self.output[bottom * WIDTH..(bottom + 1) * WIDTH];
            let out = &mut self.rgbx[y * WIDTH * 4..(y + 1) * WIDTH * 4];
            for ((pixel, a), b) in out.chunks_exact_mut(4).zip(upper).zip(lower) {
                let [luma, u, v] =
                    [0, 1, 2].map(|channel| a[channel] + weight * (b[channel] - a[channel]));
                let rgb = [
                    luma + 1.140 * v,
                    luma - 0.395 * u - 0.581 * v,
                    luma + 2.032 * u,
                ];
                for (out, value) in pixel.iter_mut().zip(rgb) {
                    *out = (value * 2.55).clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
}

fn edge_pair(above: &[Pixel], below: &[Pixel], x: usize) -> (Pixel, Pixel) {
    let mut best = (above[x], below[x]);
    let mut cost = (above[x][0] - below[x][0]).abs();
    for shift in [1usize, 2] {
        if x < shift || x + shift >= WIDTH {
            continue;
        }
        for (a, b) in [(x - shift, x + shift), (x + shift, x - shift)] {
            let candidate = (above[a][0] - below[b][0]).abs();
            if candidate < 0.7 * cost {
                cost = candidate;
                best = (above[a], below[b]);
            }
        }
    }
    best
}

fn median(a: f32, b: f32, c: f32) -> f32 {
    a.max(b).min(a.min(b).max(c))
}
