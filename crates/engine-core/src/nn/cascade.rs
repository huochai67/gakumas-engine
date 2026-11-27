//! GKCT0001: a selective policy trunk bound to the exact public GKNN0002.
use super::*;
use std::io::{BufRead, BufReader};

pub(super) const VAL_WEIGHT: f32 = 0.20;
pub(super) const POL_WEIGHT: f32 = 0.02;

pub(super) struct Cascade {
    pub(super) trunk: StateTrunk,
    pub(super) pol_state: LinearLayer,
    threshold: f32,
}

impl Cascade {
    pub(super) fn accepts(&self, scores: &[f32]) -> bool {
        let mut best = f32::NEG_INFINITY;
        let mut second = f32::NEG_INFINITY;
        for &s in scores {
            if !s.is_finite() { return false; }
            if s > best {
                second = best;
                best = s;
            } else if s > second {
                second = s;
            }
        }
        if scores.len() == 1 { return true; }
        let gap = best - second;
        gap.is_finite() && gap > self.threshold
    }
}

impl GkNet {
    /// Load a compact state trunk for rollout action scoring only. `forward_v2`
    /// and the value head always evaluate the original full model.
    pub fn load_cascade(teacher: &Path, compact: &Path, vocab_hash: u64,
                        val_weight: f32, pol_weight: f32) -> R<Self> {
        let open = |path: &Path| File::open(path).map_err(|e| format!("open {}: {e}", path.display()));
        let mut r = BufReader::new(open(compact)?);
        let mut magic = [0; 8];
        r.read_exact(&mut magic).map_err(|e| format!("read cascade magic: {e}"))?;
        if &magic != b"GKCT0001" { return Err("invalid cascade magic".into()); }
        let mut expected_sha = [0; 32];
        r.read_exact(&mut expected_sha).map_err(|e| format!("read cascade digest: {e}"))?;
        if read_u64(&mut r)? != vocab_hash { return Err("cascade vocab hash mismatch".into()); }
        let val = f32::from_bits(read_u32(&mut r)?);
        let pol = f32::from_bits(read_u32(&mut r)?);
        if val != VAL_WEIGHT || pol != POL_WEIGHT || val_weight != val || pol_weight != pol {
            return Err("cascade policy weights mismatch (requires .20 advantage, .02 logit)".into());
        }
        let threshold = f32::from_bits(read_u32(&mut r)?);
        if !threshold.is_finite() || threshold < 0.0 { return Err("invalid cascade threshold".into()); }
        let width = read_u32(&mut r)? as usize;
        let (mut net, digest) = Self::load_fingerprinted(teacher, vocab_hash)?;
        if digest != expected_sha { return Err("cascade teacher SHA-256 mismatch".into()); }
        if !net.has_adv_head { return Err("cascade requires GKNN0002 teacher".into()); }
        if width == 0 || width >= net.trunk_hid { return Err("invalid cascade trunk width".into()); }
        let trunk = StateTrunk::read(&mut r, net.trunk.input.in_dim, width)?;
        let pol_state = read_linear(&mut r, width, net.head_hid)?;
        if !r.fill_buf().map_err(|e| format!("read cascade: {e}"))?.is_empty() {
            return Err("trailing cascade bytes".into());
        }
        net.cascade = Some(Box::new(Cascade { trunk, pol_state, threshold }));
        Ok(net)
    }

    pub fn has_cascade(&self) -> bool { self.cascade.is_some() }
}
