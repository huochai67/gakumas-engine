//! Conditional action logits distilled from non-core, open-information self-play.
//! No search values or deals are stored. Each label identifies only a reusable
//! skill or drink. A different Master can add actions without retraining.
use super::{fnv1a_const, LiveSim, END_ACTION_TAG};
use crate::status::Kind;
use std::sync::LazyLock;

// Pin the trainer's ordered feature semantics, not a particular Master or set of weights.
const MODEL_HEADER: &str =
    "#seed-prior-v1 sha256:dc972231abed615cffde0152b54c52205998de92ddb5285604445851248efe94";
const SCALE: f32 = 1.0 / 24.0;
type Weights = [i8; 32];
const SLOTS: usize = 1024;
const FNV: u64 = 0xcbf29ce484222325;

pub(super) struct Model {
    keys: Box<[u64]>,
    rows: Box<[Weights]>,
}

fn slot(key: u64) -> usize {
    key.wrapping_mul(0x9e3779b97f4a7c15)
        .wrapping_shr(64 - SLOTS.ilog2()) as usize
}

pub(super) static MODEL: LazyLock<Model> = LazyLock::new(|| {
    let mut lines = include_str!("prior.tsv").lines();
    assert_eq!(lines.next(), Some(MODEL_HEADER), "incompatible prior features");
    assert!(lines.clone().count() < SLOTS);
    let mut keys = vec![0; SLOTS];
    let mut rows = vec![[0; 32]; SLOTS];
    for line in lines {
        let (id, values) = line.split_once('\t').unwrap();
        let key = if id == "__END__" {
            END_ACTION_TAG
        } else if id.starts_with("pdrink_") {
            fnv1a_const(FNV ^ 0x9999_aaaa_bbbb_cccc, id.as_bytes())
        } else {
            fnv1a_const(FNV, id.as_bytes())
        };
        let mut i = slot(key);
        while keys[i] != 0 {
            assert_ne!(keys[i], key);
            i = (i + 1) % SLOTS;
        }
        keys[i] = key;
        let mut values = values.split_ascii_whitespace();
        for w in &mut rows[i] {
            *w = values.next().unwrap().parse().unwrap();
        }
        assert!(values.next().is_none());
    }
    Model {
        keys: keys.into_boxed_slice(),
        rows: rows.into_boxed_slice(),
    }
});

impl Model {
    #[inline]
    fn get(&self, id: u64) -> Option<&Weights> {
        let mut i = slot(id);
        loop {
            let tag = self.keys[i];
            if tag == 0 {
                return None;
            }
            if tag == id {
                return Some(&self.rows[i]);
            }
            i = (i + 1) % SLOTS;
        }
    }
}

pub(super) struct Context {
    features: [usize; 10],
}

impl Context {
    #[inline]
    pub(super) fn new(b: &LiveSim) -> Self {
        let left = b.limit_turn() - b.turn();
        let phase = if left == 0 {
            5
        } else if left <= 2 {
            4
        } else if 10 * b.turn() > 6 * b.limit_turn() {
            3
        } else if 10 * b.turn() > 3 * b.limit_turn() {
            2
        } else {
            1
        };
        Self {
            features: [
                phase,
                5 + b.plan_code().clamp(1, 3) as usize,
                9 + b.stance_ty().clamp(0, 3) as usize,
                match b.hand_len() {
                    0..=1 => 13,
                    2..=3 => 14,
                    4 => 15,
                    _ => 16,
                },
                16 + b.remaining_plays().clamp(1, 3) as usize,
                20 + usize::from(b.play_count() != 0),
                22 + usize::from(b.nn_has_layer(Kind::effectPlayCountBuff)),
                24 + usize::from(b.stamina() < 8),
                26 + usize::from(b.nn_has_layer(Kind::staminaConsumptionDown)),
                28 + usize::from(b.nn_has_layer(Kind::parameterBuff)),
            ],
        }
    }

    #[inline]
    pub(super) fn logit(&self, model: &Model, b: &LiveSim, a: i32) -> Option<f32> {
        let (key, up) = if a >= 0 {
            let (_, hash, up, custom, _) = b.hand_card_info(a as usize)?;
            (hash, up > 0 || custom > 0)
        } else if a == -1 {
            (END_ACTION_TAG, false)
        } else {
            (b.drink_id_hash((-2 - a) as usize), false)
        };
        let w = model.get(key)?;
        let mut sum = i32::from(w[0]) + i32::from(w[30 + usize::from(up)]);
        for i in self.features {
            sum += i32::from(w[i]);
        }
        Some(sum as f32 * SCALE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{data, master_pack::REQUIRED_TABLES, nn::NnVocab, Drink, Engine, Master, Status};
    use std::sync::Arc;

    fn master() -> Arc<Master> {
        let mut tables = data!({});
        for &t in REQUIRED_TABLES {
            tables[t] = data!([]);
        }
        tables["ProduceCard"] = data!([
            {"id":"p_card-03-act-2_102"}, {"id":"p_card-03-act-2_102","upgradeCount":1}, {"id":"novel"}
        ]);
        tables["ProduceCardGrowEffect"] = data!([{"id":"discount","effectType":"CostReduce","value":1}]);
        Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap())
    }

    #[test]
    fn gkds_and_live_features_match_shared_boundaries() {
        #[derive(serde::Deserialize)]
        struct Fixtures {
            columns: [usize; 18],
            cases: Vec<Case>,
        }
        #[derive(serde::Deserialize)]
        struct Case {
            turn: i32,
            limit: i32,
            plan: String,
            stance: i32,
            hand: usize,
            plays: i32,
            played: i32,
            stamina: i32,
            buffs: Vec<String>,
            upgrade: i32,
            custom: i32,
            global: [f32; 18],
            card: [f32; 2],
            features: [usize; 12],
        }
        let fixtures: Fixtures = serde_json::from_str(include_str!("prior_cases.json")).unwrap();
        let master = master();
        let vocab = NnVocab::from_master(&master);
        let id = "p_card-03-act-2_102";
        let weights = MODEL.get(fnv1a_const(FNV, id.as_bytes())).unwrap();
        for case in fixtures.cases {
            let mut e = Engine::empty(master.clone(), &mut data!({"planType":case.plan}));
            e.turn = case.turn;
            e.limit_turn = case.limit;
            e.stance.ty = case.stance;
            e.play_per_turn = case.plays;
            e.play_count = case.played;
            e.stamina = case.stamina;
            for kind in case.buffs {
                e.statuses.push(Status::new(&kind, &kind, 1, 1, None));
            }
            let slot = case.hand - 1;
            for _ in 0..slot {
                let c = e.add_card(data!({"id":id}));
                e.pools.hand.push(c);
            }
            let mut card = data!({"id":id,"upgradeCount":case.upgrade,"customizeCount":case.custom});
            if case.custom > 0 {
                card["customizeGrowEffectIds"] = data!(["discount"]);
            }
            let c = e.add_card(card);
            e.pools.hand.push(c);

            // Check the actual teacher's f32 input to train_seed_prior.samples, not
            // a second implementation of its GKDS normalization in the Python test.
            let action = slot as i32;
            let st = vocab.extract_state(&mut e, Some(&[action, -1]));
            assert_eq!(fixtures.columns.map(|i| st.global[i]), case.global);
            assert_eq!(st.hand_feats[slot][20..22], case.card);

            let b = LiveSim::try_from_engine_diag(&e).unwrap();
            let ctx = Context::new(&b);
            assert_eq!(ctx.features, case.features[1..11]);
            let sum: i32 = case.features.iter().map(|&i| i32::from(weights[i])).sum();
            assert_eq!(ctx.logit(&MODEL, &b, action), Some(sum as f32 * (1.0 / 24.0)));
        }
    }

    #[test]
    fn deployed_rows_match_card_and_drink_identifiers_and_unknowns_fall_back() {
        let mut e = Engine::empty(master(), &mut data!({"planType":"Plan3"}));
        e.turn = 3;
        e.limit_turn = 10;
        e.stamina = 10;
        e.play_per_turn = 1;
        e.drinks.push(Drink::new(data!("pdrink_00-3-001")).unwrap());
        for id in ["p_card-03-act-2_102", "novel"] {
            let handle = e.add_card(data!({"id":id}));
            e.pools.hand.push(handle);
        }
        let b = super::super::to_live_sim(&e).unwrap();
        let ctx = Context::new(&b);
        assert_eq!(ctx.features, [1, 8, 9, 14, 17, 20, 22, 24, 26, 28]);
        assert_eq!(ctx.logit(&MODEL, &b, 1), None);
        for (a, name) in [
            (0, "p_card-03-act-2_102"),
            (-1, "__END__"),
            (-2, "pdrink_00-3-001"),
        ] {
            let weights: Vec<i32> = include_str!("prior.tsv")
                .lines()
                .filter_map(|l| l.split_once('\t'))
                .find(|(id, _)| *id == name)
                .unwrap()
                .1
                .split_whitespace()
                .map(|v| v.parse().unwrap())
                .collect();
            let sum: i32 = [0, 1, 8, 9, 14, 17, 20, 22, 24, 26, 28, 30]
                .iter()
                .map(|&i: &usize| weights[i])
                .sum();
            assert_eq!(ctx.logit(&MODEL, &b, a), Some(sum as f32 * SCALE));
        }
    }
}
