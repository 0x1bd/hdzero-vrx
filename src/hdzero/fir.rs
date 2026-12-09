use rustfft::num_complex::Complex32;

pub const TAPS: usize = 24;
pub type Taps = [f32; TAPS];

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
#[inline(always)]
pub fn scalar(i: &Taps, q: &Taps, coefficients: &Taps) -> Complex32 {
    fn dot(a: &Taps, b: &Taps) -> f32 {
        let mut partial = [0.0; 8];
        for offset in (0..TAPS).step_by(8) {
            for lane in 0..8 {
                partial[lane] += a[offset + lane] * b[offset + lane];
            }
        }
        partial.into_iter().sum()
    }
    Complex32::new(dot(i, coefficients), dot(q, coefficients))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub unsafe fn avx2(i: &Taps, q: &Taps, coefficients: &Taps) -> Complex32 {
    use std::arch::x86_64::*;

    unsafe {
        let a = _mm256_loadu_ps(coefficients.as_ptr());
        let b = _mm256_loadu_ps(coefficients.as_ptr().add(8));
        let c = _mm256_loadu_ps(coefficients.as_ptr().add(16));
        let dot = |samples: &Taps| {
            let first = _mm256_mul_ps(_mm256_loadu_ps(samples.as_ptr()), a);
            let second = _mm256_mul_ps(_mm256_loadu_ps(samples.as_ptr().add(8)), b);
            let third = _mm256_mul_ps(_mm256_loadu_ps(samples.as_ptr().add(16)), c);
            _mm256_add_ps(_mm256_add_ps(first, second), third)
        };
        let sum = _mm256_hadd_ps(dot(i), dot(q));
        let sum = _mm256_hadd_ps(sum, sum);
        let result = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps::<1>(sum));
        Complex32::new(
            _mm_cvtss_f32(result),
            _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(result, result)),
        )
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
pub fn neon(i: &Taps, q: &Taps, coefficients: &Taps) -> Complex32 {
    use std::arch::aarch64::*;

    unsafe {
        let mut i_even = vdupq_n_f32(0.0);
        let mut i_odd = vdupq_n_f32(0.0);
        let mut q_even = vdupq_n_f32(0.0);
        let mut q_odd = vdupq_n_f32(0.0);
        for at in (0..TAPS).step_by(8) {
            let a = vld1q_f32(coefficients.as_ptr().add(at));
            let b = vld1q_f32(coefficients.as_ptr().add(at + 4));
            i_even = vfmaq_f32(i_even, vld1q_f32(i.as_ptr().add(at)), a);
            i_odd = vfmaq_f32(i_odd, vld1q_f32(i.as_ptr().add(at + 4)), b);
            q_even = vfmaq_f32(q_even, vld1q_f32(q.as_ptr().add(at)), a);
            q_odd = vfmaq_f32(q_odd, vld1q_f32(q.as_ptr().add(at + 4)), b);
        }
        Complex32::new(
            vaddvq_f32(vaddq_f32(i_even, i_odd)),
            vaddvq_f32(vaddq_f32(q_even, q_odd)),
        )
    }
}
