//! Bind a price-free command manifest to the exact ordered public root before executing it.
use super::*;
use engine_core::nn::{GkNet, NnVocab};
use engine_core::search::{route::work_probe::prefix_value::inventory, NnGuidance};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::path::Path;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MenuEntry { code: i32, action: Value }

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Tape {
    tape: usize,
    cut_turn: i32,
    prefixes: Vec<Vec<(i32, Vec<Vec<usize>>)>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema: String,
    id: String,
    step: usize,
    turn: i32,
    menu: Vec<MenuEntry>,
    tapes: [Tape; 2],
}

impl Manifest {
    fn bind(&self, id: &Value, step: usize, turn: i32, menu: &[Value]) -> R<()> {
        if id.as_str() != Some(self.id.as_str()) || step != self.step || turn != self.turn
            || self.menu.len() != menu.len() || !self.menu.iter().zip(menu).all(|(issued, now)|
                now["code"].as_i64() == Some(i64::from(issued.code)) && now["action"] == issued.action) {
            return Err("prefix manifest does not match the certified root and ordered wire menu".into());
        }
        Ok(())
    }
}

pub(super) struct Capture {
    manifest: Manifest,
    manifest_sha: String,
    model_sha: String,
    pub(super) teacher: NnBundle,
}

impl Capture {
    pub(super) fn load(path: &Path, model: &Path, idx: &BenchMasterIndex) -> R<Self> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let manifest: Manifest = serde_json::from_slice(&bytes).map_err(|e| format!("prefix manifest: {e}"))?;
        if manifest.schema != "prefix-inventory-input.v1" || manifest.tapes.iter().enumerate().any(|(i, t)| t.tape != i) {
            return Err("expected prefix-inventory-input.v1 and two ordered tapes".into());
        }
        let vocab = NnVocab::from_master(&idx.master);
        let (net, digest) = GkNet::load_fingerprinted(model, vocab.vocab_hash)?;
        Ok(Self { manifest, teacher: NnBundle { net, vocab }, manifest_sha: format!("{:x}", Sha256::digest(&bytes)),
            model_sha: format!("{:x}", sha2::digest::Output::<Sha256>::from(digest)) })
    }

    pub(super) fn measure(&self, root: &Engine, codes: &[i32], id: &Value, step: usize, menu: &[Value],
                          hold: Option<usize>, nn: &NnGuidance<'_>) -> R<Value> {
        self.manifest.bind(id, step, root.turn, menu)?;
        let samples = self.manifest.tapes.iter().map(|t| {
            let rows = inventory::capture(root, codes, t.cut_turn, &t.prefixes, hold, nn)
                .map_err(|e| format!("prefix tape {}: {e}", t.tape))?;
            Ok(serde_json::json!({"tape":t.tape,"cutTurn":t.cut_turn,"rows":rows}))
        }).collect::<R<Vec<_>>>()?;
        Ok(serde_json::json!({"schema":"route-prefix-inventory.v1","id":id,"step":step,"turn":root.turn,"menu":menu,
            "manifestSha256":self.manifest_sha,"modelSha256":self.model_sha,"samples":samples}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn ordered_wire_slots_must_match_even_if_the_same_codes_exist() {
        let entries = [json!({"code":0,"action":["play",1]}), json!({"code":2,"action":["play",0]})];
        let manifest: Manifest = serde_json::from_value(json!({"schema":"prefix-inventory-input.v1","id":"root","step":3,"turn":2,
            "menu":entries,"tapes":[{"tape":0,"cutTurn":5,"prefixes":[]},{"tape":1,"cutTurn":5,"prefixes":[]}]})).unwrap();
        assert!(manifest.bind(&json!("root"), 3, 2, &entries).is_ok());
        let wrong = [json!({"code":0,"action":["play",0]}),json!({"code":2,"action":["play",1]})];
        assert!(manifest.bind(&json!("root"), 3, 2, &wrong).is_err());
        let mut reversed = entries;
        reversed.reverse();
        assert!(manifest.bind(&json!("root"), 3, 2, &reversed).is_err());
    }
}
