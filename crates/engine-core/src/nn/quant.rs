//! Approximate only the five teacher trunk affine transforms; the caller owns
//! the activation workspace and uses the original FP32 heads.
use super::{silu, silu_inplace, LayerNorm, LinearLayer, StateTrunk};
#[cfg(target_arch = "x86_64")]
mod activation;
#[cfg(target_arch = "x86_64")]
mod vnni;

const INPUT: usize = 448;
const WIDTH: usize = 256;
const GROUP: usize = 64; // eight independent eight-output accumulators

fn supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    { std::is_x86_feature_detected!("avx2") }
    #[cfg(not(target_arch = "x86_64"))]
    { false }
}

// A zero scale denotes an identically zero row/vector. Reject a nonzero
// range too small for this float scaling arithmetic, rather than silently
// converting it to a zero vector or treating NaN as an integer zero.
fn calibration(max: f32) -> Option<(f32, f32)> {
    if max == 0.0 { return Some((0.0, 0.0)); }
    let scale = max / 127.0;
    let inv = scale.recip();
    (scale.is_finite() && inv.is_finite()).then_some((scale, inv))
}

#[inline]
fn encode(v: f32, inv: f32) -> i8 {
    (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8
}

fn quantize(x: &[f32], dst: &mut [i8]) -> Option<f32> {
    assert_eq!(x.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if !x.is_empty() && x.len() % 32 == 0 && supported() {
        // SAFETY: checked the CPU and both slice dimensions.
        return unsafe { activation::encode(x, dst) };
    }
    quantize_scalar(x, dst)
}

fn quantize_scalar(x: &[f32], dst: &mut [i8]) -> Option<f32> {
    debug_assert_eq!(x.len(), dst.len());
    let mut max = 0.0f32;
    for &v in x {
        if !v.is_finite() { return None; }
        max = max.max(v.abs());
    }
    let (scale, inv) = calibration(max)?;
    if scale != 0.0 {
        for (q, &v) in dst.iter_mut().zip(x) { *q = encode(v, inv); }
    } else {
        dst.fill(0);
    }
    Some(scale)
}

struct Matrix {
    // [64-output group][quartet of inputs][8-output panel][lane][input byte]
    packed: Vec<i8>,
    scales: [f32; WIDTH],
    #[cfg(target_arch = "x86_64")]
    vnni_offsets: Option<Box<[i32; WIDTH]>>,
}

impl Matrix {
    fn new(layer: &LinearLayer, inputs: usize) -> crate::R<Self> {
        if !matches!(inputs, INPUT | WIDTH) || layer.in_dim != inputs || layer.out_dim != WIDTH
            || layer.weight.len() != WIDTH * inputs || layer.bias.len() != WIDTH
        { return Err("unsupported quantized teacher linear shape".into()); }
        if !layer.bias.iter().all(|v| v.is_finite()) { return Err("nonfinite teacher bias".into()); }
        let mut scales = [0.0; WIDTH];
        let mut packed = vec![0; WIDTH * inputs];
        #[cfg(target_arch = "x86_64")]
        let mut vnni_offsets = std::is_x86_feature_detected!("avxvnni").then(|| Box::new([0; WIDTH]));
        for (p, panel) in layer.weight.chunks_exact(inputs * 8).enumerate() {
            let mut maxima = [0.0f32; 8];
            for col in panel.chunks_exact(8) {
                for (m, &v) in maxima.iter_mut().zip(col) {
                    if !v.is_finite() { return Err("nonfinite teacher weight".into()); }
                    *m = m.max(v.abs());
                }
            }
            let mut inv = [0.0; 8];
            for lane in 0..8 {
                (scales[p * 8 + lane], inv[lane]) = calibration(maxima[lane])
                    .ok_or("unrepresentable teacher row scale")?;
            }
            let base = (p / 8) * GROUP * inputs + (p % 8) * 32;
            for (q, cols) in panel.chunks_exact(32).enumerate() {
                let start = base + q * GROUP * 4;
                for lane in 0..8 {
                    for k in 0..4 {
                        let value = encode(cols[k * 8 + lane], inv[lane]);
                        packed[start + lane * 4 + k] = value;
                        #[cfg(target_arch = "x86_64")]
                        if let Some(offsets) = vnni_offsets.as_mut() {
                            offsets[p * 8 + lane] -= 128 * i32::from(value);
                        }
                    }
                }
            }
        }
        Ok(Self { packed, scales, #[cfg(target_arch = "x86_64")] vnni_offsets })
    }

    fn forward(&self, bias: &[f32], x: &[f32], out: &mut [f32], q: &mut [i8]) -> bool {
        let Some(scale) = quantize(x, q) else { return false; };
        if scale == 0.0 { out.copy_from_slice(bias); return true; }
        #[cfg(target_arch = "x86_64")]
        if let Some(offsets) = self.vnni_offsets.as_deref() {
            // SAFETY: Matrix construction validated both dimensions; the
            // offsets exist only on AVX-VNNI hardware, and QuantTrunk checks AVX2.
            return unsafe { vnni::project(&self.packed, offsets, &self.scales, bias, q, scale, out) };
        }
        #[cfg(target_arch = "x86_64")]
        for (g, weights) in self.packed.chunks_exact(GROUP * q.len()).enumerate() {
            // SAFETY: constructor checked AVX2 and shape. Each chunk has GROUP
            // weights per input and both teacher input widths are multiples of 4.
            let dots = unsafe { dot_group(q, weights) };
            for (j, dot) in dots.into_iter().enumerate() {
                let row = g * GROUP + j;
                if dot == 0 { out[row] = bias[row]; continue; }
                let factor = self.scales[row] * scale;
                if factor == 0.0 { return false; }
                let v = bias[row] + (dot as f32) * factor;
                if !v.is_finite() { return false; }
                out[row] = v;
            }
        }
        cfg!(target_arch = "x86_64")
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_group(x: &[i8], packed: &[i8]) -> [i32; GROUP] {
    use std::arch::x86_64::*;
    debug_assert_eq!(packed.len(), x.len() * GROUP);
    debug_assert_eq!(x.len() % 4, 0);
    let mut acc = [_mm256_setzero_si256(); 8];
    let ones = _mm256_set1_epi16(1);
    // No -128: psignb can negate every weight, abs(x) is at most 127.
    // Each maddubs pair has magnitude <= 2*127² = 32258 (no i16 saturation).
    // Every partial i32 sum has magnitude <= 448*127² < 2^23.
    unsafe {
        for (k, bytes) in x.chunks_exact(4).enumerate() {
            let v = _mm256_set1_epi32(bytes.as_ptr().cast::<i32>().read_unaligned());
            let mag = _mm256_abs_epi8(v);
            let base = packed.as_ptr().add(k * 4 * GROUP);
            for (panel, a) in acc.iter_mut().enumerate() {
                let w = _mm256_loadu_si256(base.add(panel * 32).cast());
                let pairs = _mm256_maddubs_epi16(mag, _mm256_sign_epi8(w, v));
                *a = _mm256_add_epi32(*a, _mm256_madd_epi16(pairs, ones));
            }
        }
        let mut dots = [0; GROUP];
        for (p, a) in acc.into_iter().enumerate() {
            _mm256_storeu_si256(dots.as_mut_ptr().add(p * 8).cast(), a);
        }
        dots
    }
}

pub(super) struct QuantTrunk {
    input: Matrix,
    blocks: [[Matrix; 2]; 2],
}

impl QuantTrunk {
    pub(super) fn new(source: &StateTrunk) -> crate::R<Self> {
        if !supported() { return Err("quantized teacher requires x86_64 AVX2".into()); }
        let norm_ok = |n: &LayerNorm| n.dim == WIDTH && n.weight.len() == WIDTH && n.bias.len() == WIDTH
            && n.weight.iter().chain(&n.bias).all(|v| v.is_finite());
        if !norm_ok(&source.norm) || !source.blocks.iter().all(|b| norm_ok(&b.ln1) && norm_ok(&b.ln2)) {
            return Err("invalid quantized teacher layer norm".into());
        }
        let block = |i: usize| -> crate::R<_> {
            let b = &source.blocks[i];
            Ok([Matrix::new(&b.fc1, WIDTH)?, Matrix::new(&b.fc2, WIDTH)?])
        };
        Ok(Self { input: Matrix::new(&source.input, INPUT)?, blocks: [block(0)?, block(1)?] })
    }

    pub(super) fn forward(&self, source: &StateTrunk, x: &[f32], h: &mut [f32], tmp: &mut [f32],
                          out: &mut [f32], scratch: &mut Vec<i8>) -> bool {
        if x.len() != INPUT || h.len() != WIDTH || tmp.len() != WIDTH || out.len() != WIDTH { return false; }
        scratch.resize(INPUT, 0);
        if !self.input.forward(&source.input.bias, x, h, scratch) { return false; }
        source.norm.forward_inplace(h);
        silu_inplace(h);
        let q = &mut scratch[..WIDTH];
        for ([fc1, fc2], b) in self.blocks.iter().zip(&source.blocks) {
            if !fc1.forward(&b.fc1.bias, h, tmp, q) { return false; }
            b.ln1.forward_inplace(tmp);
            silu_inplace(tmp);
            if !fc2.forward(&b.fc2.bias, tmp, out, q) { return false; }
            b.ln2.forward_inplace(out);
            for (v, &r) in h.iter_mut().zip(out.iter()) { *v = silu(*v + r); }
        }
        h.iter().all(|v| v.is_finite())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_calibration_handles_zero_invalid_and_extremes() {
        let mut q = [42; 4];
        assert_eq!(quantize(&[-0.0; 4], &mut q), Some(0.0));
        assert_eq!(q, [0; 4]);
        assert_eq!(quantize(&[127.0, -127.0, 0.5, -1.5], &mut q), Some(1.0));
        assert_eq!(q, [127, -127, 0, -2]);
        for invalid in [f32::NAN, f32::INFINITY, f32::from_bits(1)] {
            assert!(quantize(&[invalid; 4], &mut q).is_none());
        }
    }

    #[test]
    fn rejects_bad_weight_and_shape() {
        let mut l = LinearLayer::from_rows(WIDTH, WIDTH, vec![0.0; WIDTH * WIDTH], vec![0.0; WIDTH]);
        assert!(Matrix::new(&l, INPUT).is_err());
        l.weight[400] = f32::NAN;
        assert!(Matrix::new(&l, WIDTH).is_err());
        l.weight[400] = 0.0;
        l.bias[0] = f32::NEG_INFINITY;
        assert!(Matrix::new(&l, WIDTH).is_err());
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn unaligned_extreme_dots_match_integer_reference() {
        if !supported() { return; }
        let mut x = vec![0i8; INPUT + 1];
        for (i, v) in x[1..].iter_mut().enumerate() { *v = [127, 127, -127, -127][i % 4]; }
        let x = &x[1..];
        let weight = |r: usize, i: usize| match r % 4 {
            0 => x[i], 1 => -x[i], 2 => 0, _ => ((r * 19 + i * 31) % 255) as i16 as i8,
        };
        let mut packed = vec![0i8; INPUT * GROUP + 1];
        for i in 0..INPUT {
            for r in 0..GROUP {
                packed[1 + i / 4 * GROUP * 4 + r * 4 + i % 4] = weight(r, i).max(-127);
            }
        }
        let dots = unsafe { dot_group(x, &packed[1..]) };
        for (r, dot) in dots.into_iter().enumerate() {
            let expected: i32 = (0..INPUT).map(|i| i32::from(x[i]) * i32::from(weight(r, i).max(-127))).sum();
            assert_eq!(dot, expected, "row {r}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn packed_projection_matches_scalar_quantized_rows() {
        if !supported() { return; }
        for inputs in [WIDTH, INPUT] {
            let row_value = |r: usize, i: usize| {
                if r % 11 == 0 { 0.0 } else { (((r * 29 + i * 17) % 101) as f32 - 50.5) * ((r % 7 + 1) as f32 / 13.0) }
            };
            let mut rows = Vec::with_capacity(WIDTH * inputs);
            for r in 0..WIDTH { rows.extend((0..inputs).map(|i| row_value(r, i))); }
            let bias = (0..WIDTH).map(|i| i as f32 / 19.0).collect();
            let l = LinearLayer::from_rows(inputs, WIDTH, rows, bias);
            let m = Matrix::new(&l, inputs).unwrap();
            let mut x: Vec<_> = (0..inputs).map(|i| ((i * 7 % 103) as f32 - 51.0) / 4.3).collect();
            let mut q = vec![0; inputs];
            let mut out = [0.0; WIDTH];
            assert!(m.forward(&l.bias, &x, &mut out, &mut q));
            let xs = x.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0;
            for (r, &v) in out.iter().enumerate() {
                let ws = (0..inputs).fold(0.0f32, |m, i| m.max(row_value(r, i).abs())) / 127.0;
                let mut dot = 0i32;
                if ws != 0.0 {
                    for (i, &xi) in x.iter().enumerate() {
                        let w = (row_value(r, i) * ws.recip()).round_ties_even() as i32;
                        let a = (xi * xs.recip()).round_ties_even() as i32;
                        dot += w * a;
                    }
                }
                assert_eq!(v, l.bias[r] + dot as f32 * (ws * xs), "row {r}");
            }
            x.fill(0.0);
            assert!(m.forward(&l.bias, &x, &mut out, &mut q));
            assert_eq!(out.as_slice(), l.bias.as_slice());
        }
    }
}
