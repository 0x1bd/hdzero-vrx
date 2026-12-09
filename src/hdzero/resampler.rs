use std::f64::consts::TAU;

use rustfft::num_complex::Complex32;

use super::fir::{self, TAPS, Taps};
const BLOCK_PAIRS: usize = 8192;
const MIX_PERIOD: usize = 256;

pub struct Resampler {
    phases: Vec<Taps>,
    step: usize,
    output_rate: usize,
    input_index: usize,
    phase: usize,
    i: Vec<f32>,
    q: Vec<f32>,
    cycles_per_sample: f64,
    consumed: u64,
    mix_re: [f32; MIX_PERIOD],
    mix_im: [f32; MIX_PERIOD],
}

impl Resampler {
    pub fn new(input_msps: u32, output_msps: u32, offset_hz: f64) -> Self {
        let output_rate = output_msps as usize;
        let length = output_rate * TAPS;
        let midpoint = (length - 1) as f64 / 2.0;
        let cutoff_hz = if output_msps == 17 { 8.12e6 } else { 12.9e6 };
        let cutoff = cutoff_hz / (input_msps as f64 * 1e6 * output_rate as f64);
        let kernel: Vec<_> = (0..length)
            .map(|index| {
                let t = index as f64 - midpoint;
                let x = t / midpoint;
                (TAU * cutoff * t).sin() / (std::f64::consts::PI * t)
                    * bessel(4.0 * (1.0 - x * x).sqrt())
            })
            .collect();
        let scale = output_rate as f64 / (kernel.iter().sum::<f64>() * 32768.0);
        let phases = (0..output_rate)
            .map(|phase| {
                std::array::from_fn(|tap| {
                    (kernel[phase + output_rate * (TAPS - 1 - tap)] * scale) as f32
                })
            })
            .collect();
        let cycles_per_sample = -offset_hz / (1e6 * input_msps as f64);
        Self {
            phases,
            step: input_msps as usize,
            output_rate,
            input_index: 0,
            phase: 0,
            i: vec![0.0; TAPS - 1 + BLOCK_PAIRS],
            q: vec![0.0; TAPS - 1 + BLOCK_PAIRS],
            cycles_per_sample,
            consumed: 0,
            mix_re: std::array::from_fn(|i| (TAU * cycles_per_sample * i as f64).cos() as f32),
            mix_im: std::array::from_fn(|i| (TAU * cycles_per_sample * i as f64).sin() as f32),
        }
    }

    pub fn process(&mut self, input: &[u8], output: &mut Vec<Complex32>) {
        output.clear();
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { self.process_avx2(input, output) };
            return;
        }

        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        let filter = fir::neon;
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        let filter = fir::scalar;
        self.process_rates(input, output, filter);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn process_avx2(&mut self, input: &[u8], output: &mut Vec<Complex32>) {
        self.process_rates(input, output, |i, q, coefficients| unsafe {
            fir::avx2(i, q, coefficients)
        });
    }

    #[inline(always)]
    fn process_rates(
        &mut self,
        input: &[u8],
        output: &mut Vec<Complex32>,
        filter: impl Fn(&Taps, &Taps, &Taps) -> Complex32,
    ) {
        match (self.output_rate, self.step) {
            (27, 40) => self.process_at::<27, 40>(input, output, filter),
            (17, 40) => self.process_at::<17, 40>(input, output, filter),
            (17, 20) => self.process_at::<17, 20>(input, output, filter),
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    fn process_at<const UP: usize, const STEP: usize>(
        &mut self,
        input: &[u8],
        output: &mut Vec<Complex32>,
        filter: impl Fn(&Taps, &Taps, &Taps) -> Complex32,
    ) {
        for block in input.chunks(BLOCK_PAIRS * 4) {
            let pairs = block.len() / 4;
            let end = TAPS - 1 + pairs;
            self.mix(block, end);
            let count = (pairs * UP)
                .saturating_sub(self.input_index * UP + self.phase)
                .div_ceil(STEP);
            let first = output.len();
            output.resize(first + count, Complex32::ZERO);
            let mut input_index = self.input_index;
            let mut phase = self.phase;
            for sample in &mut output[first..] {
                let coefficients = &self.phases[phase];
                let i: &Taps = self.i[input_index..][..TAPS].try_into().unwrap();
                let q: &Taps = self.q[input_index..][..TAPS].try_into().unwrap();
                *sample = filter(i, q, coefficients);
                phase += STEP % UP;
                let carry = usize::from(phase >= UP);
                phase -= carry * UP;
                input_index += STEP / UP + carry;
            }
            self.i.copy_within(pairs..end, 0);
            self.q.copy_within(pairs..end, 0);
            self.input_index = input_index - pairs;
            self.phase = phase;
            self.consumed += pairs as u64;
        }
    }

    #[inline(always)]
    fn mix(&mut self, input: &[u8], end: usize) {
        let i = &mut self.i[TAPS - 1..end];
        let q = &mut self.q[TAPS - 1..end];
        if self.cycles_per_sample == 0.0 {
            for ((re, im), pair) in i.iter_mut().zip(q).zip(input.chunks_exact(4)) {
                *re = i16::from_le_bytes([pair[0], pair[1]]) as f32;
                *im = i16::from_le_bytes([pair[2], pair[3]]) as f32;
            }
            return;
        }

        for (index, ((i, q), bytes)) in i
            .chunks_mut(MIX_PERIOD)
            .zip(q.chunks_mut(MIX_PERIOD))
            .zip(input.chunks(4 * MIX_PERIOD))
            .enumerate()
        {
            let phase = (self.cycles_per_sample
                * (self.consumed + (index * MIX_PERIOD) as u64) as f64)
                .fract();
            let (sin, cos) = (TAU * phase).sin_cos();
            let (sin, cos) = (sin as f32, cos as f32);
            for ((((re, im), &rot_re), &rot_im), pair) in i
                .iter_mut()
                .zip(q)
                .zip(&self.mix_re)
                .zip(&self.mix_im)
                .zip(bytes.chunks_exact(4))
            {
                let a = i16::from_le_bytes([pair[0], pair[1]]) as f32;
                let b = i16::from_le_bytes([pair[2], pair[3]]) as f32;
                let c = cos * rot_re - sin * rot_im;
                let s = cos * rot_im + sin * rot_re;
                *re = a * c - b * s;
                *im = b * c + a * s;
            }
        }
    }
}

fn bessel(x: f64) -> f64 {
    let mut term = 1.0;
    let mut sum = term;
    for k in 1..16 {
        term *= (x / (2 * k) as f64).powi(2);
        sum += term;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_and_fragmented_input_match_scalar() {
        let input: Vec<u8> = (0..4003)
            .flat_map(|i| {
                let real = (i * 3_841 + 501) as i16;
                let imag = (i * 2_500 - 101) as i16;
                real.to_le_bytes().into_iter().chain(imag.to_le_bytes())
            })
            .collect();

        for (rate, output_rate) in [(40, 27), (40, 17), (20, 17)] {
            for offset in [0.0, -1.98e6] {
                let mut reference = Resampler::new(rate, output_rate, offset);
                let mut actual = Resampler::new(rate, output_rate, offset);
                let mut expected = Vec::new();
                let mut samples = Vec::new();
                reference.process_rates(&input, &mut expected, fir::scalar);
                let mut at = 0;
                let mut chunk = 0;
                while at < input.len() {
                    let end = (at + [4, 1040, 12, 1184, 4][chunk % 5]).min(input.len());
                    actual.process(&input[at..end], &mut samples);
                    let first = (at / 4 * output_rate as usize).div_ceil(rate as usize);
                    let last = (end / 4 * output_rate as usize).div_ceil(rate as usize);
                    assert_eq!(samples.len(), last - first);
                    for (sample, expected) in samples.iter().zip(&expected[first..last]) {
                        assert!((sample - expected).norm() < 2e-6);
                    }
                    at = end;
                    chunk += 1;
                }
            }
        }
    }
}
