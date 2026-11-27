use std::arch::x86_64::*;

/// Project 256 rows packed as [group][input quartet][64 rows][4 bytes].
/// Each offset is -128 times its signed row sum; no pointer alignment required.
/// On failure the caller must discard `out`.
///
/// # Safety
/// The CPU must support AVX2 and AVX-VNNI. `x` has 256 or 448 elements,
/// `packed` has 256 * x.len() elements, and `bias` and `out` have 256 each.
#[target_feature(enable = "avx2,avxvnni")]
pub(super) unsafe fn project(
    packed: &[i8], offsets: &[i32; 256], scales: &[f32; 256], bias: &[f32],
    x: &[i8], x_scale: f32, out: &mut [f32],
) -> bool {
    debug_assert!(matches!(x.len(), 256 | 448));
    debug_assert_eq!(packed.len(), 256 * x.len());
    debug_assert_eq!(bias.len(), 256);
    debug_assert_eq!(out.len(), 256);
    let zero = _mm256_setzero_si256();
    let x_scale = _mm256_set1_ps(x_scale);
    let mut invalid = zero;
    unsafe {
        for row in (0..256).step_by(64) {
            let mut acc = std::array::from_fn::<_, 8, _>(|p| {
                _mm256_loadu_si256(offsets.as_ptr().add(row + p * 8).cast())
            });
            for (q, bytes) in x.chunks_exact(4).enumerate() {
                let quartet = bytes.as_ptr().cast::<i32>().read_unaligned();
                let u = _mm256_set1_epi32(quartet ^ (0x80808080u32 as i32));
                let base = packed.as_ptr().add(row * x.len() + q * 256);
                for (p, a) in acc.iter_mut().enumerate() {
                    let w = _mm256_loadu_si256(base.add(p * 32).cast());
                    *a = _mm256_dpbusd_avx_epi32(*a, u, w);
                }
            }
            for (p, dot) in acc.into_iter().enumerate() {
                let i = row + p * 8;
                let bias = _mm256_loadu_ps(bias.as_ptr().add(i));
                let factor = _mm256_mul_ps(_mm256_loadu_ps(scales.as_ptr().add(i)), x_scale);
                let product = _mm256_mul_ps(_mm256_cvtepi32_ps(dot), factor);
                let sum = _mm256_add_ps(bias, product);
                let skip = _mm256_cmpeq_epi32(dot, zero);
                _mm256_storeu_ps(out.as_mut_ptr().add(i),
                    _mm256_blendv_ps(sum, bias, _mm256_castsi256_ps(skip)));
                let zero_factor = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_EQ_OQ>(factor, _mm256_setzero_ps()));
                let exp = _mm256_set1_epi32(0x7f800000);
                let nonfinite = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(sum), exp), exp);
                invalid = _mm256_or_si256(invalid,
                    _mm256_andnot_si256(skip, _mm256_or_si256(zero_factor, nonfinite)));
            }
        }
    }
    _mm256_testz_si256(invalid, invalid) != 0
}

#[cfg(test)]
mod tests {
    use super::project;

    #[test]
    fn matches_signed_scalar() {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("avxvnni")) { return; }
        for n in [256usize, 448] {
            let mut input = vec![0i8; n + 1];
            let x = &mut input[1..];
            for (k, v) in x.iter_mut().enumerate() {
                *v = [127, -127, 0, 126, -126, 1, -1][k % 7];
            }
            let mut weights = vec![0i8; n * 256 + 1];
            let packed = &mut weights[1..];
            let mut offsets = [0; 256];
            let mut dots = [0i32; 256];
            for r in 0..256 {
                for (k, &v) in x.iter().enumerate() {
                    let w = match r % 16 {
                        0 => 0, 1 => 127, 2 => -127, 3 => v, 4 => -v,
                        _ => (((k * 117 + r * 43) % 255) as i32 - 127) as i8,
                    };
                    packed[(r / 64 * n + k / 4 * 4) * 64 + r % 64 * 4 + k % 4] = w;
                    offsets[r] -= 128 * i32::from(w);
                    dots[r] += i32::from(w) * i32::from(v);
                }
            }
            let bias_store: [f32; 257] = std::array::from_fn(|i| if i % 16 == 1 { -0.0 } else { i as f32 * 0.3709 });
            let bias = &bias_store[1..];
            let mut scales: [f32; 256] = std::array::from_fn(|r| if r % 16 == 0 { f32::MAX } else { (r + 1) as f32 * 0.00317 });
            let xs = 2.7123;
            let mut out_store = [0.0; 257];
            let out = &mut out_store[1..];
            assert!(unsafe { project(packed, &offsets, &scales, bias, x, xs, out) });
            for r in 0..256 {
                let expected = if dots[r] == 0 { bias[r] } else { bias[r] + dots[r] as f32 * (scales[r] * xs) };
                assert_eq!(out[r].to_bits(), expected.to_bits(), "n={n}, row={r}");
            }
            assert_ne!(dots[243], 0);
            for bad in [0.0, f32::MAX, f32::MAX / 4.0] {
                scales[243] = bad;
                assert!(!unsafe { project(packed, &offsets, &scales, bias, x, xs, out) });
            }
        }
    }
}
