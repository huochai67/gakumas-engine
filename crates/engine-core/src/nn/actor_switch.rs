//! Confirmed public switch readout. Parameters are in raw (not standardized) units.
use super::{actor::{CrossActor, DIM, SWITCH_INPUT}, GkNet};
use serde::Deserialize;
use std::path::Path;

const EXPANDED: usize = SWITCH_INPUT + 2 * DIM;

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
    weights: Vec<f32>,
    bias: f32,
    threshold: f64,
}

pub(super) struct ActorSwitch {
    pub(super) actor: CrossActor,
    weights: [f32; EXPANDED],
    bias: f32,
    threshold: f32,
}

impl ActorSwitch {
    pub(super) fn selects_alternate(&self, x: &[f32; SWITCH_INPUT]) -> bool {
        let mut score = self.bias;
        for (&w, &v) in self.weights.iter().zip(x) { score += w * v; }
        let phase = 2.0 * x[66] - 1.0;
        let drink = x[77] - x[75];
        for (weights, scale) in self.weights[SWITCH_INPUT..].chunks_exact(DIM).zip([phase, drink]) {
            for (&w, &h) in weights.iter().zip(x) { score += w * (scale * h); }
        }
        score.is_finite() && score > self.threshold
    }
}

impl GkNet {
    pub fn attach_actor_switch(&mut self, actor: CrossActor, path: &Path) -> crate::R<()> {
        if actor.teacher_epoch != self.cache_epoch || !self.supports_actor() || self.actor_switch.is_some() {
            return Err("switch requires the matching, unmodified crossed teacher".into());
        }
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let spec: Artifact = serde_json::from_slice(&bytes).map_err(|e| format!("parse {}: {e}", path.display()))?;
        if spec.format != "GKSW0001" || spec.schema != "public-switch80x208-v1" || !spec.confirmed {
            return Err("incompatible or unconfirmed actor switch".into());
        }
        if actor.digests() != (spec.teacher_sha256.as_str(), spec.alternate_sha256.as_str()) || spec.vocab_hash != self.vocab_hash {
            return Err("actor switch checkpoint or vocabulary mismatch".into());
        }
        if spec.val_weight != 0.20 || spec.pol_weight != 0.02 || ![0.0, 0.025, 0.05, 0.10].contains(&spec.threshold)
            || !spec.bias.is_finite() || !spec.weights.iter().all(|w| w.is_finite()) {
            return Err("invalid actor switch coefficients or operating point".into());
        }
        let weights = spec.weights.try_into().map_err(|_| "actor switch requires 208 weights".to_string())?;
        self.actor_switch = Some(Box::new(ActorSwitch { actor, weights, bias: spec.bias, threshold: spec.threshold as f32 }));
        Ok(())
    }

    pub fn has_actor_switch(&self) -> bool { self.actor_switch.is_some() }
}
