//! Fixed-width public actor: offline readout fitting and paired inference.
use super::{cascade, GkNet};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::Path;
use std::sync::{Arc, OnceLock};

pub const DIM: usize = 64;
pub const SWITCH_INPUT: usize = 80;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Heads { Original, Alternate, Both }

/// A second advantage row bound to the exact loaded teacher instance.
pub struct CrossActor {
    pub(super) alternate: [f32; DIM],
    pub(super) teacher_epoch: u64,
    prefix: Arc<ModelPrefix>,
    alternate_sha256: OnceLock<String>,
}

struct ModelPrefix {
    teacher_sha256: String,
    before_adv: Sha256,
    biases: [u8; 8],
}

impl CrossActor {
    pub fn digests(&self) -> (&str, &str) {
        let other = self.alternate_sha256.get_or_init(|| {
            let mut hash = self.prefix.before_adv.clone();
            for w in &self.alternate { hash.update(w.to_le_bytes()); }
            hash.update(self.prefix.biases);
            format!("{:x}", hash.finalize())
        });
        (&self.prefix.teacher_sha256, other)
    }

    pub(crate) fn alternate_row(&self) -> &[f32; DIM] { &self.alternate }

    /// Same checkpoint prefix and biases, but this episode's own readout. If recorded,
    /// its digest is that of the actual alternate GKNN bytes, not the seed head's hash.
    pub(crate) fn specialized(&self, alternate: [f32; DIM]) -> crate::R<Self> {
        if !alternate.iter().all(|w| w.is_finite()) { return Err("nonfinite episode advantage row".into()); }
        Ok(Self { alternate, teacher_epoch: self.teacher_epoch, prefix: Arc::clone(&self.prefix),
            alternate_sha256: OnceLock::new() })
    }
}

/// The final output layer has only two rows, so neither is panel-packed.
/// Keep the bias-first f32 accumulation order of `LinearLayer::forward`.
#[inline]
pub(super) fn dot(bias: f32, weights: &[f32], hidden: &[f32]) -> f32 {
    debug_assert_eq!(weights.len(), hidden.len());
    let mut sum = bias;
    for (&w, &h) in weights.iter().zip(hidden) { sum += w * h; }
    sum
}

pub struct Basis {
    pub hidden: [f32; DIM],
    pub logit: f32,
    /// Unmodified teacher score, in deployed action-score units.
    pub raw: f32,
}

pub struct Readout {
    logit: [f32; DIM],
    adv: [f32; DIM],
    adv_bias: f32,
}

impl Readout {
    /// Original direction in learned-delta units, for temperature projection.
    pub fn fused(&self) -> [f64; DIM] {
        std::array::from_fn(|i| 0.02 * f64::from(self.logit[i]) + 0.20 * f64::from(self.adv[i]))
    }

    /// Round once, exactly as when storing the learned row in the checkpoint.
    pub fn baked_adv(&self, delta: &[f64; DIM]) -> [f32; DIM] {
        std::array::from_fn(|i| if delta[i] == 0.0 { self.adv[i] }
            else { (f64::from(self.adv[i]) + delta[i] / 0.20) as f32 })
    }

    /// Same bias-first scalar row accumulation as `LinearLayer::forward` for
    /// the two-output action head. Never use a fused f64 dot to race policies.
    pub fn score(&self, row: &Basis, baked_adv: &[f32; DIM]) -> f32 {
        let adv = dot(self.adv_bias, baked_adv, &row.hidden);
        cascade::POL_WEIGHT * row.logit + cascade::VAL_WEIGHT * adv
    }
}

impl GkNet {
    pub(super) fn supports_actor(&self) -> bool {
        self.has_adv_head && self.cascade.is_none() && self.trunk_hid == 256 && self.head_hid == DIM
            && self.pol_out.in_dim == DIM && self.pol_out.out_dim == 2
    }

    pub fn actor_head(&self) -> crate::R<Readout> {
        if !self.supports_actor() {
            return Err("actor requires a non-cascade GKNN0002 teacher with trunk 256 and head 64".into());
        }
        // A two-row LinearLayer has no packed eight-output panels.
        let (logit, adv) = self.pol_out.weight.split_at(DIM);
        Ok(Readout { logit: logit.try_into().unwrap(), adv: adv.try_into().unwrap(), adv_bias: self.pol_out.bias[1] })
    }

    /// Decode one complete model. Compare the alternate stream with those
    /// exact bytes, retaining only its finite 64-float advantage row.
    pub fn load_cross_actor(teacher: &Path, alternate: &Path, vocab_hash: u64,
                            val_weight: f32, pol_weight: f32) -> crate::R<(Self, CrossActor)> {
        if val_weight != cascade::VAL_WEIGHT || pol_weight != cascade::POL_WEIGHT {
            return Err("crossed actor requires .20 advantage and .02 policy weights".into());
        }
        let bytes = std::fs::read(teacher).map_err(|e| format!("read {}: {e}", teacher.display()))?;
        let mut input = bytes.as_slice();
        let net = Self::from_reader(&mut input, teacher, Some(vocab_hash))?;
        if !input.is_empty() { return Err(format!("trailing .gknn bytes in {}", teacher.display())); }
        if !net.supports_actor() { return Err("crossed actor requires GKNN0002 with trunk 256 and head 64".into()); }

        // In a fully decoded GKNN0002 the last layer ends in [adv row, two biases].
        let row = bytes.len() - 4 * (DIM + 2);
        let mut file = std::fs::File::open(alternate).map_err(|e| format!("open {}: {e}", alternate.display()))?;
        let read_err = |e: std::io::Error| format!("read {}: {e}", alternate.display());
        let mut scratch = [0; 8192];
        let mut shared_hash = Sha256::new();
        for expected in bytes[..row].chunks(scratch.len()) {
            let chunk = &mut scratch[..expected.len()];
            file.read_exact(chunk).map_err(read_err)?;
            if chunk != expected { return Err("alternate differs outside its advantage row".into()); }
            shared_hash.update(expected);
        }
        let before_adv = shared_hash.clone();
        shared_hash.update(&bytes[row..]);
        let tail = &mut scratch[..4 * (DIM + 2)];
        file.read_exact(tail).map_err(read_err)?;
        if tail[4 * DIM..] != bytes[row + 4 * DIM..] { return Err("alternate output biases differ".into()); }
        let mut adv = [0.; DIM];
        for (w, raw) in adv.iter_mut().zip(tail.chunks_exact(4)) {
            *w = f32::from_le_bytes(raw.try_into().unwrap());
            if !w.is_finite() { return Err("nonfinite alternate advantage weight".into()); }
        }
        if file.read(&mut scratch[..1]).map_err(read_err)? != 0 {
            return Err(format!("trailing .gknn bytes in {}", alternate.display()));
        }
        let actor = CrossActor {
            alternate: adv, teacher_epoch: net.cache_epoch,
            prefix: Arc::new(ModelPrefix { teacher_sha256: format!("{:x}", shared_hash.finalize()), before_adv,
                biases: bytes[row + 4*DIM..].try_into().unwrap() }),
            alternate_sha256: OnceLock::new(),
        };
        Ok((net, actor))
    }
}
