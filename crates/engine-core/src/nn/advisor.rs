//! Fixed-size GKAR0001 afterstate residual. Kept separate from GKNN checkpoints.
use super::LinearLayer;
use crate::R;
use std::{fs::File, io::Read, path::Path};

const DIM: usize = 48;
const HIDDEN: usize = 48;
const HEADER: usize = 24;
const BYTES: usize = HEADER + 4 * (2 * DIM + DIM * HIDDEN + 2 * HIDDEN + 1);

pub struct ActionAdvisor {
    mean: [f32; DIM],
    inv_std: [f32; DIM],
    hidden: Option<LinearLayer>, // None for an all-zero output head (notably epoch 0).
    output: [f32; HIDDEN],
    bias: f32,
}

impl ActionAdvisor {
    /// Header: magic, u32 input width, u32 hidden width, u64 vocabulary hash.
    /// Payload: mean, inverse std, row-major W1, b1, W2, b2. All little endian.
    pub fn load(path: &Path, vocab_hash: u64) -> R<Self> {
        let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut bytes = [0; BYTES];
        file.read_exact(&mut bytes).map_err(|e| format!("read {}: {e}", path.display()))?;
        if file.read(&mut [0]).map_err(|e| e.to_string())? != 0 {
            return Err("trailing bytes in GKAR0001".into());
        }
        Self::decode(&bytes, vocab_hash)
    }

    fn decode(bytes: &[u8; BYTES], vocab_hash: u64) -> R<Self> {
        if &bytes[..8] != b"GKAR0001"
            || u32::from_le_bytes(bytes[8..12].try_into().unwrap()) != DIM as u32
            || u32::from_le_bytes(bytes[12..16].try_into().unwrap()) != HIDDEN as u32
        {
            return Err("invalid GKAR0001 magic or dimensions".into());
        }
        let hash = u64::from_le_bytes(bytes[16..HEADER].try_into().unwrap());
        if hash != vocab_hash {
            return Err(format!("GKAR0001 vocab hash mismatch (file={hash:#x}, master={vocab_hash:#x})"));
        }
        let mut floats = bytes[HEADER..].chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap()));
        if !floats.clone().all(f32::is_finite) {
            return Err("nonfinite GKAR0001 parameter".into());
        }
        // Length, dimensions and element size are fixed by the decoder.
        let mean = std::array::from_fn(|_| floats.next().unwrap());
        let inv_std = std::array::from_fn(|_| floats.next().unwrap());
        if inv_std.iter().any(|&v| v <= 0.0) {
            return Err("nonpositive GKAR0001 inverse standard deviation".into());
        }
        let weight = floats.by_ref().take(HIDDEN * DIM).collect();
        let hidden_bias = floats.by_ref().take(HIDDEN).collect();
        let output: [f32; HIDDEN] = std::array::from_fn(|_| floats.next().unwrap());
        let bias = floats.next().unwrap();
        let hidden = output.iter().any(|&w| w != 0.0)
            .then(|| LinearLayer::from_rows(DIM, HIDDEN, weight, hidden_bias));
        Ok(Self { mean, inv_std, hidden, output, bias })
    }

    /// Returns the full adjusted *centered* action score, not the residual alone.
    #[inline]
    pub fn adjust(&self, row: &[f32; DIM]) -> f32 {
        let Some(layer) = &self.hidden else { return row[0] + self.bias.clamp(-0.20, 0.20) };
        let x: [f32; DIM] = std::array::from_fn(|i| ((row[i] - self.mean[i]) * self.inv_std[i]).clamp(-8.0, 8.0));
        let mut hidden = [0.0; HIDDEN];
        layer.forward(&x, &mut hidden);
        let mut correction = self.bias;
        for (&h, &w) in hidden.iter().zip(&self.output) {
            correction += h.max(0.0) * w;
        }
        row[0] + correction.clamp(-0.20, 0.20)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put(bytes: &mut [u8; BYTES], i: usize, value: f32) {
        let offset = HEADER + 4 * i;
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    #[test]
    fn wire_order_and_residual_units() {
        let mut bytes = [0; BYTES];
        bytes[..8].copy_from_slice(b"GKAR0001");
        bytes[8..12].copy_from_slice(&(DIM as u32).to_le_bytes());
        bytes[12..16].copy_from_slice(&(HIDDEN as u32).to_le_bytes());
        for i in DIM..2 * DIM {
            put(&mut bytes, i, 1.0);
        }
        let mut x = [0.0; DIM];
        x[0] = -0.25;
        x[5] = 1.5;
        assert_eq!(ActionAdvisor::decode(&bytes, 0).unwrap().adjust(&x), x[0]);
        assert!(ActionAdvisor::decode(&bytes, 1).is_err());
        put(&mut bytes, 5, 1.0);
        put(&mut bytes, DIM + 5, 0.5);
        put(&mut bytes, 2 * DIM + 3 * DIM + 5, 2.0);
        put(&mut bytes, 2 * DIM + HIDDEN * DIM + HIDDEN + 3, 0.25);
        let advisor = ActionAdvisor::decode(&bytes, 0).unwrap();
        assert_eq!(advisor.adjust(&x), -0.125);
        x[5] = -2.0;
        assert_eq!(advisor.adjust(&x), x[0]); // ReLU
        x[5] = 2.0;
        assert_eq!(advisor.adjust(&x), x[0] + 0.20); // residual bound, not full-score bound
        put(&mut bytes, 0, f32::NAN);
        assert!(ActionAdvisor::decode(&bytes, 0).is_err());
    }
}
