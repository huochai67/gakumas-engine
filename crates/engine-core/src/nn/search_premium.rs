//! Expected additional future score from replanning rather than following one
//! fixed head. These fractions are not physical rewards or network action bids.
use super::actor::{CrossActor, DIM};
use serde::Deserialize;
use std::path::Path;

pub const INPUT: usize = DIM + 16;
const EXPANDED: usize = INPUT + DIM;
pub const SCHEMA: &str = "gk-search-premium80x144-v1";
#[cfg(test)]
pub(super) const GLOBALS: [usize; 16] = [0, 1, 2, 11, 12, 13, 14, 17, 18, 21, 24, 28, 29, 32, 35, 52];

#[derive(Deserialize)]
struct Artifact {
    format: String,
    schema: String,
    confirmed: bool,
    teacher_sha256: String,
    alternate_sha256: String,
    vocab_hash: u64,
    val_weight: f64,
    pol_weight: f64,
    weights: [Vec<f32>; 2],
    bias: [f32; 2],
    alpha: f32,
}

pub struct Premium {
    weights: [[f32; EXPANDED]; 2],
    bias: [f32; 2],
    alpha: f32,
}

impl Premium {
    pub fn load(path: &Path, actor: &CrossActor, vocab_hash: u64) -> crate::R<Self> {
        let raw = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let spec: Artifact = serde_json::from_slice(&raw).map_err(|e| format!("parse {}: {e}", path.display()))?;
        Self::bound(spec, actor.digests(), vocab_hash)
    }

    fn bound(s: Artifact, digests: (&str, &str), vocab: u64) -> crate::R<Self> {
        if !s.confirmed || s.format != "GKRP0001" || s.schema != SCHEMA || s.vocab_hash != vocab
            || (s.teacher_sha256.as_str(),s.alternate_sha256.as_str()) != digests
            || s.val_weight != 0.20 || s.pol_weight != 0.02 { return Err("incompatible or unconfirmed search premium".into()); }
        if ![0.25,0.5,1.].contains(&s.alpha) || !s.bias.iter().chain(s.weights.iter().flatten()).all(|w| w.is_finite()) {
            return Err("invalid search premium coefficients".into());
        }
        let row = |v: Vec<f32>| v.try_into().map_err(|_| "search premium requires 144 coefficients per head".to_string());
        let [a,b] = s.weights;
        Ok(Self { weights:[row(a)?,row(b)?],bias:s.bias,alpha:s.alpha })
    }

    #[inline]
    pub fn fraction(&self, head: usize, x: &[f32; INPUT]) -> Option<f64> {
        let w = self.weights.get(head)?;
        let mut z = self.bias[head];
        for (&a,&b) in w[..INPUT].iter().zip(x) { z += a*b; }
        let remaining = 1. - x[DIM];
        for (&a,&b) in w[INPUT..].iter().zip(&x[..DIM]) { z += a*(remaining*b); }
        z.is_finite().then(|| f64::from(self.alpha * z.clamp(-0.6, 1.5)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn spec() -> Artifact {
        Artifact { format:"GKRP0001".into(),schema:SCHEMA.into(),confirmed:true,teacher_sha256:"t".into(),
            alternate_sha256:"a".into(),vocab_hash:17,val_weight:0.20,pol_weight:0.02,
            weights:[vec![0.;EXPANDED],vec![0.;EXPANDED]],bias:[0.25,-0.25],alpha:0.5 }
    }
    #[test]
    fn model_must_match_both_checkpoints_and_price_the_specific_future_head() {
        assert!(Premium::bound(spec(), ("a","t"), 17).is_err());
        let mut rejected = spec(); rejected.confirmed = false;
        assert!(Premium::bound(rejected, ("t","a"), 17).is_err());
        let mut s = spec(); s.weights[0][INPUT] = 1.;
        let model = Premium::bound(s,("t","a"),17).unwrap();
        let mut x = [0.;INPUT]; x[0] = 1.; x[DIM] = 0.5;
        assert_eq!(model.fraction(0,&x),Some(0.375));
        assert_eq!(model.fraction(1,&x),Some(-0.125));
        x[0] = 10.; assert_eq!(model.fraction(0,&x),Some(0.75));
        x[0] = f32::NAN; assert_eq!(model.fraction(0,&x),None);
    }
}
