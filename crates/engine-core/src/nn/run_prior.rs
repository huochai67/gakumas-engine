use super::GkNet;
use crate::R;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::path::Path;

/// Return calibration for a particular checkpoint, vocabulary, and policy weights.
#[derive(Clone, Copy, Debug)]
pub struct ReturnPrior {
    pub(crate) slope: f64,
    pub(crate) error: f64,
}

#[derive(Deserialize)]
struct Fit {
    format: String,
    model_sha256: String,
    vocab_hash: u64,
    val_weight: f32,
    pol_weight: f32,
    slope: f64,
    error: f64,
}

struct HashReader<R> {
    inner: R,
    hash: Sha256,
}

impl<R: Read> Read for HashReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.hash.update(&buf[..n]);
        Ok(n)
    }
}

impl GkNet {
    /// Digest exactly the stream used by the decoder, including its EOF check.
    pub fn read_fingerprinted(model: impl Read, path: &Path, vocab_hash: u64) -> R<(Self, [u8; 32])> {
        let mut reader = BufReader::new(HashReader { inner: model, hash: Sha256::new() });
        let net = Self::from_reader(&mut reader, path, Some(vocab_hash))?;
        if !reader.fill_buf().map_err(|e| format!("read {}: {e}", path.display()))?.is_empty() {
            return Err(format!("trailing .gknn bytes in {}", path.display()));
        }
        Ok((net, reader.into_inner().hash.finalize().into()))
    }

    /// Bind a separately trained policy to the same byte stream that was decoded.
    pub fn load_fingerprinted(path: &Path, vocab_hash: u64) -> R<(Self, [u8; 32])> {
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        Self::read_fingerprinted(file, path, vocab_hash)
    }
}

impl ReturnPrior {
    /// Load the checkpoint and its fit together, verifying the bytes used by the decoder.
    pub fn load_model(
        prior_path: &Path,
        model_path: &Path,
        vocab_hash: u64,
        val_weight: f32,
        pol_weight: f32,
    ) -> R<(GkNet, Self)> {
        let prior = File::open(prior_path).map_err(|e| format!("open {}: {e}", prior_path.display()))?;
        let fit: Fit = serde_json::from_reader(BufReader::new(prior))
            .map_err(|e| format!("read return prior {}: {e}", prior_path.display()))?;
        let model = File::open(model_path).map_err(|e| format!("open {}: {e}", model_path.display()))?;
        fit.bind(model, model_path, vocab_hash, val_weight, pol_weight)
    }
}

impl Fit {
    fn bind(
        self,
        model: impl Read,
        model_path: &Path,
        vocab_hash: u64,
        val_weight: f32,
        pol_weight: f32,
    ) -> R<(GkNet, ReturnPrior)> {
        if self.format != "GKPR0001" {
            return Err("unsupported return prior format".into());
        }
        if !(self.slope.is_finite() && self.slope > 0.0 && self.error.is_finite() && self.error > 0.0) {
            return Err("return prior slope and error must be finite and positive".into());
        }
        if self.vocab_hash != vocab_hash {
            return Err("return prior vocab hash mismatch".into());
        }
        if !val_weight.is_finite() || !pol_weight.is_finite()
            || self.val_weight != val_weight || self.pol_weight != pol_weight
        {
            return Err("return prior policy weights mismatch".into());
        }
        let hex = self.model_sha256.as_bytes();
        if hex.len() != 64 || !hex.iter().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return Err("return prior model_sha256 must be 64 lowercase hex digits".into());
        }

        let (net, digest) = GkNet::read_fingerprinted(model, model_path, vocab_hash)?;
        const HEX: &[u8; 16] = b"0123456789abcdef";
        if !digest.iter().zip(hex.chunks_exact(2)).all(|(&b, pair)| {
            pair[0] == HEX[(b >> 4) as usize] && pair[1] == HEX[(b & 15) as usize]
        }) {
            return Err(format!("return prior model SHA-256 mismatch for {}", model_path.display()));
        }
        Ok((net, ReturnPrior { slope: self.slope, error: self.error }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_binds_exact_checkpoint_and_policy() {
        // A GKNN0001 checkpoint with one entry per vocabulary, width-one layers,
        // and 140 zero-valued weights/biases (including the two output heads).
        let mut model = super::super::GKNN_MAGIC.to_vec();
        model.extend(1u32.to_le_bytes().repeat(3));
        model.extend(7u64.to_le_bytes());
        model.extend(1u32.to_le_bytes().repeat(4));
        model.resize(model.len() + 140 * 4, 0);
        let fit = |bytes: &[u8]| Fit {
            format: "GKPR0001".into(), model_sha256: format!("{:x}", Sha256::digest(bytes)),
            vocab_hash: 7, val_weight: 0.2, pol_weight: 0.02, slope: 2.2, error: 0.1176629,
        };
        let bind = |fit: Fit, model: &[u8], val, pol| {
            fit.bind(model, Path::new("synthetic.gknn"), 7, val, pol)
        };
        let (_, prior) = bind(fit(&model), &model, 0.2, 0.02).unwrap();
        assert_eq!((prior.slope, prior.error), (2.2, 0.1176629));
        assert!(bind(fit(&model), &model, f32::from_bits(0.2f32.to_bits() + 1), 0.02).is_err());
        assert!(bind(fit(&model), &model, 0.2, 0.0).is_err());

        let old_fit = fit(&model);
        *model.last_mut().unwrap() = 1;
        assert!(bind(old_fit, &model, 0.2, 0.02).is_err());
        model.push(0);
        // Even a matching SHA cannot legitimize unparsed trailing bytes.
        assert!(bind(fit(&model), &model, 0.2, 0.02).is_err());
    }
}
