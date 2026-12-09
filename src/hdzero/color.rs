#[cfg(target_arch = "x86_64")]
#[inline]
pub fn convert(y: &[f32; 8], cb: &[f32; 4], cr: &[f32; 4], pixels: &mut [u8; 32]) {
    use std::arch::x86_64::*;

    unsafe {
        let cb = _mm_loadu_ps(cb.as_ptr());
        let cr = _mm_loadu_ps(cr.as_ptr());
        let y_low = _mm_loadu_ps(y.as_ptr());
        let y_high = _mm_loadu_ps(y.as_ptr().add(4));
        let convert_four = |y, cb, cr| {
            let y = _mm_add_ps(y, _mm_set1_ps(128.0));
            let red = _mm_add_ps(y, _mm_mul_ps(_mm_set1_ps(1.402), cr));
            let green = _mm_sub_ps(
                _mm_sub_ps(y, _mm_mul_ps(_mm_set1_ps(0.344), cb)),
                _mm_mul_ps(_mm_set1_ps(0.714), cr),
            );
            let blue = _mm_add_ps(y, _mm_mul_ps(_mm_set1_ps(1.772), cb));
            let pack = |value| {
                _mm_cvttps_epi32(_mm_min_ps(
                    _mm_max_ps(value, _mm_setzero_ps()),
                    _mm_set1_ps(255.0),
                ))
            };
            let rg = _mm_or_si128(pack(red), _mm_slli_epi32::<8>(pack(green)));
            let ba = _mm_or_si128(
                _mm_slli_epi32::<16>(pack(blue)),
                _mm_set1_epi32(0xff00_0000u32 as i32),
            );
            _mm_or_si128(rg, ba)
        };
        let low = convert_four(y_low, _mm_unpacklo_ps(cb, cb), _mm_unpacklo_ps(cr, cr));
        let high = convert_four(y_high, _mm_unpackhi_ps(cb, cb), _mm_unpackhi_ps(cr, cr));
        _mm_storeu_si128(pixels.as_mut_ptr().cast(), low);
        _mm_storeu_si128(pixels.as_mut_ptr().add(16).cast(), high);
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline]
pub fn convert(y: &[f32; 8], cb: &[f32; 4], cr: &[f32; 4], pixels: &mut [u8; 32]) {
    use std::arch::aarch64::*;

    unsafe {
        let cb = vld1q_f32(cb.as_ptr());
        let cr = vld1q_f32(cr.as_ptr());
        let y_low = vld1q_f32(y.as_ptr());
        let y_high = vld1q_f32(y.as_ptr().add(4));
        let convert_four = |y, cb, cr| {
            let y = vaddq_f32(y, vdupq_n_f32(128.0));
            let red = vaddq_f32(y, vmulq_n_f32(cr, 1.402));
            let green = vsubq_f32(vsubq_f32(y, vmulq_n_f32(cb, 0.344)), vmulq_n_f32(cr, 0.714));
            let blue = vaddq_f32(y, vmulq_n_f32(cb, 1.772));
            let pack = |value| vcvtq_u32_f32(vminq_f32(value, vdupq_n_f32(255.0)));
            let rg = vorrq_u32(pack(red), vshlq_n_u32::<8>(pack(green)));
            let ba = vorrq_u32(vshlq_n_u32::<16>(pack(blue)), vdupq_n_u32(0xff00_0000));
            vorrq_u32(rg, ba)
        };
        let low = convert_four(y_low, vzip1q_f32(cb, cb), vzip1q_f32(cr, cr));
        let high = convert_four(y_high, vzip2q_f32(cb, cb), vzip2q_f32(cr, cr));
        vst1q_u8(pixels.as_mut_ptr(), vreinterpretq_u8_u32(low));
        vst1q_u8(pixels.as_mut_ptr().add(16), vreinterpretq_u8_u32(high));
    }
}

#[cfg(not(any(
    target_arch = "x86_64",
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )
)))]
#[inline]
pub fn convert(y: &[f32; 8], cb: &[f32; 4], cr: &[f32; 4], pixels: &mut [u8; 32]) {
    for (x, pixel) in pixels.chunks_exact_mut(4).enumerate() {
        let y = 128.0 + y[x];
        let cb = cb[x / 2];
        let cr = cr[x / 2];
        pixel.copy_from_slice(&[
            (y + 1.402 * cr) as u8,
            (y - 0.344 * cb - 0.714 * cr) as u8,
            (y + 1.772 * cb) as u8,
            255,
        ]);
    }
}
