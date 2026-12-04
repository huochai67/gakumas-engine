#[inline]
pub(super) fn write_panels(weights: &[f32], bias: &[f32], x: &[f32], out: &mut [f32]) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        let filled = out.len() / 8 * 8;
        if filled != 0 && std::is_x86_feature_detected!("avx") {
            assert!(bias.len() >= filled && filled.checked_mul(x.len()).is_some_and(|n| n <= weights.len()));
            // SAFETY: AVX is available; each filled output has a bias and x.len() weights.
            unsafe { avx::write(weights, bias, x, out, filled) };
            return filled;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (weights, bias, x, out);
    0
}

#[inline]
pub(super) fn four_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    { std::is_x86_feature_detected!("avx") }
    #[cfg(not(target_arch = "x86_64"))]
    { false }
}

/// Four independent input/output pairs; no activation staging or tail path.
#[inline]
pub(super) fn write_four(weights: &[f32], bias: &[f32], lanes: [(&[f32], &mut [f32]); 4]) -> Option<()> {
    #[cfg(target_arch = "x86_64")]
    {
        let n = lanes[0].0.len();
        let rows = bias.len();
        if !four_available() || n == 0 || rows == 0 || rows % 16 != 0
            || n.checked_mul(rows) != Some(weights.len())
            || lanes.iter().any(|(x, y)| x.len() != n || y.len() != rows)
        { return None; }
        // SAFETY: both panels in every pair are complete, and every lane spans
        // precisely n inputs and rows outputs. The four mutable slices are disjoint.
        unsafe { avx::four(weights, bias, lanes, n) };
        Some(())
    }
    #[cfg(not(target_arch = "x86_64"))]
    { let _ = (weights, bias, lanes); None }
}

#[cfg(target_arch = "x86_64")]
mod avx {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx")]
    pub(super) unsafe fn write(weights: &[f32], bias: &[f32], x: &[f32], out: &mut [f32], filled: usize) {
        let mut row = 0;
        // SAFETY: each group fits within the checked prefix, with 8 adjacent lanes per panel.
        unsafe {
            while filled - row >= 32 {
                group::<4>(weights, bias, x, out, row);
                row += 32;
            }
            while row < filled {
                group::<1>(weights, bias, x, out, row);
                row += 8;
            }
        }
    }

    #[target_feature(enable = "avx")]
    pub(super) unsafe fn four(weights: &[f32], bias: &[f32], lanes: [(&[f32], &mut [f32]); 4], n: usize) {
        let ptrs = lanes.map(|(x, y)| (x.as_ptr(), y.as_mut_ptr()));
        // SAFETY: write_four checked the entire panel pair and all lane extents.
        unsafe {
            for row in (0..bias.len()).step_by(16) {
                let p = weights.as_ptr().add(row * n);
                let q = p.add(8 * n);
                let mut a = [_mm256_loadu_ps(bias.as_ptr().add(row)); 4];
                let mut b = [_mm256_loadu_ps(bias.as_ptr().add(row + 8)); 4];
                for i in 0..n {
                    let w0 = _mm256_loadu_ps(p.add(8 * i));
                    let w1 = _mm256_loadu_ps(q.add(8 * i));
                    for k in 0..4 {
                        let v = _mm256_set1_ps(*ptrs[k].0.add(i));
                        a[k] = _mm256_add_ps(a[k], _mm256_mul_ps(w0, v));
                        b[k] = _mm256_add_ps(b[k], _mm256_mul_ps(w1, v));
                    }
                }
                for k in 0..4 {
                    let dst = ptrs[k].1.add(row);
                    _mm256_storeu_ps(dst, a[k]);
                    _mm256_storeu_ps(dst.add(8), b[k]);
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn group<const N: usize>(weights: &[f32], bias: &[f32], x: &[f32], out: &mut [f32], row: usize) {
        // SAFETY: row..row+8*N is covered by bias/out and every panel contains 8*x.len()
        // weights. Loads and stores are unaligned; an empty input never loads weights.
        unsafe {
            let mut acc = std::array::from_fn::<_, N, _>(|p| _mm256_loadu_ps(bias.as_ptr().add(row + 8 * p)));
            let base = weights.as_ptr().add(row * x.len());
            for (i, &xi) in x.iter().enumerate() {
                let v = _mm256_set1_ps(xi);
                for (p, a) in acc.iter_mut().enumerate() {
                    let w = _mm256_loadu_ps(base.add(8 * (p * x.len() + i)));
                    *a = _mm256_add_ps(*a, _mm256_mul_ps(w, v));
                }
            }
            for (p, a) in acc.into_iter().enumerate() {
                _mm256_storeu_ps(out.as_mut_ptr().add(row + 8 * p), a);
            }
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::write_panels;

    #[test]
    fn panels_match_ordered_scalar_and_leave_tail_untouched() {
        if !std::is_x86_feature_detected!("avx") {
            return;
        }
        const OUTPUTS: usize = 59;
        const FILLED: usize = 56;
        for inputs in [0, 19] {
            let x: Vec<_> = (0..inputs).map(|i| (i as f32 - 7.25) / 3.7).collect();
            let weight = |r: usize, i: usize| (((r * 17 + i * 31) % 53) as f32 - 25.5) / 9.1;
            let mut packed = vec![0.0]; // Offset the slice; no alignment contract.
            for row in (0..FILLED).step_by(8) {
                for i in 0..inputs {
                    packed.extend((row..row + 8).map(|r| weight(r, i)));
                }
            }
            let bias: Vec<_> = (0..OUTPUTS).map(|r| r as f32 / 11.3 - 1.0).collect();
            let mut out = [f32::INFINITY; OUTPUTS + 1];
            assert_eq!(write_panels(&packed[1..], &bias, &x, &mut out[1..]), FILLED);
            assert_eq!(out[0], f32::INFINITY);
            for r in 0..FILLED {
                let expected = x.iter().enumerate().fold(bias[r], |acc, (i, &xi)| acc + weight(r, i) * xi);
                assert_eq!(out[1 + r].to_bits(), expected.to_bits(), "row {r}");
            }
            assert_eq!(out[FILLED + 1..], [f32::INFINITY; OUTPUTS - FILLED]);
        }
    }
}
