//! AVX2 implementation of AT's signed nearest-even activation encoding.
use std::arch::x86_64::*;

/// `x` and `dst` have equal, nonzero lengths divisible by 32. The caller
/// checked AVX2. Neither slice has an alignment requirement.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn encode(x: &[f32], dst: &mut [i8]) -> Option<f32> {
    debug_assert!(x.len() == dst.len() && !x.is_empty() && x.len() % 32 == 0);
    // Clearing the sign bit maps all finite absolute values to monotonically
    // ordered positive i32s. Either infinity or any NaN outranks every finite
    // magnitude. MAXPS alone could drop a NaN depending on operand order.
    let abs = _mm256_set1_epi32(i32::MAX);
    let mut peaks = [_mm256_setzero_si256(); 4];
    unsafe {
        for chunk in x.chunks_exact(32) {
            for (i, peak) in peaks.iter_mut().enumerate() {
                let v = _mm256_castps_si256(_mm256_loadu_ps(chunk.as_ptr().add(i * 8)));
                *peak = _mm256_max_epi32(*peak, _mm256_and_si256(v, abs));
            }
        }
        let peak = _mm256_max_epi32(_mm256_max_epi32(peaks[0], peaks[1]), _mm256_max_epi32(peaks[2], peaks[3]));
        let pair = _mm_max_epi32(_mm256_castsi256_si128(peak), _mm256_extracti128_si256::<1>(peak));
        let pair = _mm_max_epi32(pair, _mm_shuffle_epi32::<0x4e>(pair));
        let bits = _mm_cvtsi128_si32(_mm_max_epi32(pair, _mm_shuffle_epi32::<0xb1>(pair))) as u32;
        if bits >= f32::INFINITY.to_bits() { return None; }
        let (scale, inv) = super::calibration(f32::from_bits(bits))?;
        if scale == 0. { dst.fill(0); return Some(scale); }
        let inv = _mm256_set1_ps(inv);
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for (input, output) in x.chunks_exact(32).zip(dst.chunks_exact_mut(32)) {
            let q = |i: usize| {
                let z = _mm256_mul_ps(_mm256_loadu_ps(input.as_ptr().add(i * 8)), inv);
                // Explicit rounding mode, independent of the worker's MXCSR.
                _mm256_cvttps_epi32(_mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(z))
            };
            let q = _mm256_packs_epi16(_mm256_packs_epi32(q(0), q(1)), _mm256_packs_epi32(q(2), q(3)));
            let q = _mm256_max_epi8(q, _mm256_set1_epi8(-127));
            _mm256_storeu_si256(output.as_mut_ptr().cast(), _mm256_permutevar8x32_epi32(q, order));
        }
        Some(scale)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::quant::quantize_scalar;

    #[test]
    fn matches_scalar_bytes_scales_and_rejection_including_every_lane() {
        if !std::is_x86_feature_detected!("avx2") { return; }
        let mut state = 1u32;
        let mut next = || { state ^= state << 13; state ^= state >> 17; state ^= state << 5; state };
        for n in [256, 448] {
            let mut input = vec![0.; n + 1];
            let (mut got, mut expected) = (vec![21i8; n + 2], vec![21i8; n + 2]);
            for sample in 0..70 {
                let x = &mut input[1..];
                for (i, v) in x.iter_mut().enumerate() {
                    *v = match sample {
                        0 => -0.,
                        1 | 2 => if i + 1 == n { 127. } else { (i % 191) as f32 - 95.5 },
                        3 => f32::from_bits(1),
                        4 => f32::MAX,
                        _ => (next() as i32 as f32) * 2.0f32.powi(sample - 48),
                    };
                }
                if (5..37).contains(&sample) { x[sample as usize - 5] = if sample % 2 == 0 { f32::NAN } else { f32::NEG_INFINITY }; }
                let a = unsafe { encode(x, &mut got[1..n + 1]) };
                let b = quantize_scalar(x, &mut expected[1..n + 1]);
                assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits), "width={n} sample={sample}");
                assert_eq!(got, expected, "width={n} sample={sample}");
            }
        }
    }
}
