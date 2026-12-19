//! Reusable, deck-free audition setup for comparing hypothetical loadouts.
use super::{master::attr_code, FastEngine};
use crate::{arr, b, data, s, Cell, Config, Master, R};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

/// Compiled turn-one options and subscriptions, before any draws or random events.
/// The template and the supplied deck are never mutated by [`Self::instantiate`].
pub struct AuditionTemplate {
    base: FastEngine,
    config: Config,
    items: Cell,
    entry_grows: Cell,
}

impl AuditionTemplate {
    /// Accepts fresh normalized engine options, not a board or a loadout export.
    /// All fields are optional. Supply `parameter`, `stamina`, `maxStamina`,
    /// `block`, `planType`, `limitTurn`, `limitBorder`, `drawPerTurn`,
    /// `playPerTurn`, `turnEndStaminaRecovery`, `autoEndTurn`, `rules`,
    /// `hostedAudition`, `strict` (default true), `selectionContext`,
    /// `delayMode`, `planIgnoreProduceCardWhiteList`, `produceCardBlackList`,
    /// compiled `turnGimmicks` and `supportCards` as for a native opening.
    /// Scoring accepts `turnTargets`, `turnPermils`, `attributePermils`,
    /// `judgeWeights`, `parameterRouting`, and `extendLastTurnTarget`.
    /// No stage, target schedule or score bonuses are inferred. `items` accepts
    /// master item IDs, `{id}`, or explicit `{id,effects:[{id,uses?}]}` enchant
    /// lists (including virtual buckets); `drinks` is one ID or `{id}` per copy.
    /// `entryGrows` maps item keys to `{growIds,targets:[{id,passes?}]}`.
    /// Deck, seed, state, history and turn-start controls are not options here.
    pub fn new(master: Arc<Master>, mut options: Cell) -> R<Self> {
        validate_options(&master, &options)?;
        options["startTurn"] = data!(1);
        if options["strict"].is_null() {
            options["strict"] = data!(true);
        }
        // Small master packs may lack ExamSetting defaults. Keep deal and
        // subsequent native draws consistent even for those packs.
        for (key, fallback) in [("turnStartDistribute", 3), ("handLimit", 5)] {
            if options["rules"][key].is_null() && master.rules[key].is_null() {
                options["rules"][key] = data!(fallback);
            }
        }
        let (base, config, items, entry_grows) = FastEngine::boot_from_cell::<true>(master, options)?;
        if base.st.draw_per_turn <= 0 || base.hand_limit() <= 0 {
            return Err("drawPerTurn and rules.handLimit must be positive".into());
        }
        Ok(Self { base, config, items, entry_grows })
    }

    /// Deal a playable turn-one audition. Rows require `id` and `upgradeCount`;
    /// optionally specify `customizeCount` with a zero-based `customizePath`,
    /// or resolved `customizeGrowEffectIds` (string IDs) instead of a path.
    /// Counts without a path must resolve unambiguously. No in-exam modifiers.
    ///
    /// Each form/customization/copy has its own seeded priority, so adding or
    /// removing cards preserves the relative shuffle of common copies. The
    /// native deal then prioritizes Initial cards, including InitialAdd grows.
    /// Event RNG is independent of shuffle size; this is not game seed replay.
    pub fn instantiate(&self, deck: &[Cell], seed: u64) -> R<FastEngine> {
        self.deal(deck.iter(), seed, None)
    }

    /// As [`Self::instantiate`], borrowing individual rows so related loadouts can
    /// share physical cards without building new owned decks for each world.
    pub fn instantiate_from(&self, deck: &[&Cell], seed: u64) -> R<FastEngine> {
        self.deal(deck.iter().copied(), seed, None)
    }

    /// As [`Self::instantiate`], optionally overriding the per-turn target
    /// attribute schedule for this world (recomputing `turnPermils` from
    /// `attributePermils` when any attribute permil is positive).
    pub fn instantiate_with_targets(
        &self,
        deck: &[Cell],
        seed: u64,
        turn_targets: Option<&[&str]>,
    ) -> R<FastEngine> {
        self.deal(deck.iter(), seed, turn_targets)
    }

    /// As [`Self::instantiate_from`], optionally overriding the per-turn target
    /// attribute schedule for this world.
    pub fn instantiate_from_with_targets(
        &self,
        deck: &[&Cell],
        seed: u64,
        turn_targets: Option<&[&str]>,
    ) -> R<FastEngine> {
        self.deal(deck.iter().copied(), seed, turn_targets)
    }

    fn deal<'a>(
        &self,
        deck: impl ExactSizeIterator<Item = &'a Cell>,
        seed: u64,
        turn_targets: Option<&[&str]>,
    ) -> R<FastEngine> {
        let ranked = shuffled(&self.base.master, deck, seed)?;
        let mut core = self.base.clone();
        if let Some(targets) = turn_targets {
            if targets.is_empty() || targets.len() > u16::MAX as usize {
                return Err("turn_targets override must be non-empty".into());
            }
            let mut turn_targets_inline = [0u8; 32];
            let mut extra_turn_targets = Vec::new();
            let has_attr_permils = self.config.attribute_permil("vocal") > 0
                || self.config.attribute_permil("dance") > 0
                || self.config.attribute_permil("visual") > 0;
            let mut turn_permils_inline = [0i32; 32];
            let mut extra_turn_permils = Vec::new();
            for (i, &t) in targets.iter().enumerate() {
                let code = attr_code(t);
                if code == 0 {
                    return Err(format!("invalid turn target attribute: {t}"));
                }
                if i < 32 {
                    turn_targets_inline[i] = code;
                } else {
                    extra_turn_targets.push(code);
                }
                if has_attr_permils {
                    let permil = self.config.attribute_permil(t);
                    if i < 32 {
                        turn_permils_inline[i] = permil;
                    } else {
                        extra_turn_permils.push(permil);
                    }
                }
            }
            let round = Arc::make_mut(&mut core.round);
            round.n_turn_targets = targets.len() as u16;
            round.turn_targets_inline = turn_targets_inline;
            round.extra_turn_targets = extra_turn_targets.into_boxed_slice();
            if has_attr_permils {
                round.turn_scoring = true;
                round.n_turn_permils = targets.len() as u16;
                round.turn_permils_inline = turn_permils_inline;
                round.extra_turn_permils = extra_turn_permils.into_boxed_slice();
            }
        }
        core.st.rng = event_seed(seed);
        core.boot_audition(&self.config, ranked, &self.items, &self.entry_grows)?;
        Ok(core)
    }
}

fn event_seed(seed: u64) -> u32 {
    (mix(seed ^ 0xd1b5_4a32_d192_ed03) as u32).max(1)
}

fn shuffled<'a>(
    master: &Master,
    deck: impl ExactSizeIterator<Item = &'a Cell>,
    seed: u64,
) -> R<impl ExactSizeIterator<Item = &'a Cell>> {
    if deck.len() == 0 || deck.len() >= u16::MAX as usize {
        return Err("expected a nonempty deck fitting native card handles".into());
    }
    let mut ranked = Vec::with_capacity(deck.len());
    for (index, row) in deck.enumerate() {
        let key = card_key(master, row).map_err(|e| format!("deck[{index}]: {e}"))?;
        ranked.push((key, row));
    }
    // Group identical copies without a second allocation or a randomized
    // hash map. The ordinal is local to the group, not a deck index.
    ranked.sort_unstable_by_key(|&(key, _)| key);
    let mut previous = None;
    let mut copy = 0u64;
    for (key, _) in &mut ranked {
        copy = if previous == Some(*key) { copy + 1 } else { 0 };
        previous = Some(*key);
        *key = mix(seed ^ mix(key.wrapping_add(copy)));
    }
    ranked.sort_unstable_by_key(|&(priority, _)| priority);
    Ok(ranked.into_iter().map(|(_, row)| row))
}

// SplitMix64 finalizer: diffuse both halves of the caller's seed before
// taking the native xorshift32 word (its very first roll uses that word).
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn count(value: &Cell) -> Option<i32> {
    value.as_u64().filter(|&v| v <= i8::MAX as u64).map(|v| v as i32)
}

fn card_key(master: &Master, row: &Cell) -> R<u64> {
    let fields = row.as_object().ok_or("expected a card object")?;
    for (key, _) in fields {
        if !matches!(key, "id" | "upgradeCount" | "customizeCount" | "customizePath" | "customizeGrowEffectIds") {
            return Err(format!("unexpected card field {key}"));
        }
    }
    let id = s(&row["id"]);
    let up = count(&row["upgradeCount"]).ok_or("invalid or missing upgradeCount")?;
    // Both card() and form_index_of() fall back to the family's first level.
    if id.is_empty() || !master.form_index_of(id, up).is_some_and(|i| {
        i < u16::MAX as usize && master.form_upgrade_at(i) == up
    }) {
        return Err(format!("unknown card form {id}#{up}"));
    }
    let custom = match row.get("customizeCount") {
        None => 0,
        Some(v) => count(v).ok_or("invalid customizeCount")?,
    };
    let path = match row.get("customizePath") {
        None => None,
        Some(v) if custom > 0 => Some(count(v).ok_or("invalid customizePath")?),
        Some(_) => return Err("customizePath requires a positive customizeCount".into()),
    };
    let ids = match row.get("customizeGrowEffectIds") {
        None => {
            if custom > 0 && b(&master.customization(id, up, custom, path)["ambiguous"]) {
                return Err(format!("ambiguous or invalid customization for {id}#{up}"));
            }
            &[][..]
        }
        Some(v) => {
            let ids = v.as_array().ok_or("expected an array of customizeGrowEffectIds")?;
            if path.is_some() || (custom > 0 && ids.is_empty()) {
                return Err("conflicting customization fields".into());
            }
            for gid in ids {
                if s(gid).is_empty() || master.grow(s(gid)).is_null() {
                    return Err(format!("unknown customization grow {gid}"));
                }
            }
            ids.as_slice()
        }
    };
    let mut hash = DefaultHasher::new();
    (id, up, custom, path, ids).hash(&mut hash);
    Ok(hash.finish())
}

fn validate_options(master: &Master, options: &Cell) -> R {
    // An allowlist rejects even null or empty snapshot fields. In particular,
    // presence of `start`, not its value, selects a different bootstrap path.
    for (key, v) in options.as_object().ok_or("expected an exam options object")? {
        let valid = match key {
            "strict" | "hostedAudition" | "autoEndTurn" | "extendLastTurnTarget" => v.as_bool().is_some(),
            "planType" | "parameterRouting" | "delayMode" => v.is_string(),
            "limitTurn" | "playPerTurn" | "drawPerTurn" | "maxStamina" => {
                v.as_u64().is_some_and(|x| (1..=i16::MAX as u64).contains(&x))
            }
            "limitBorder" | "turnEndStaminaRecovery" | "stamina" | "block" => {
                v.as_u64().is_some_and(|x| x <= i32::MAX as u64)
            }
            "parameter" | "attributePermils" | "judgeWeights" => v.as_object().is_some_and(|o| {
                o.iter().all(|(k, x)| matches!(k, "vocal" | "dance" | "visual") && x.is_number())
            }),
            "rules" | "entryGrows" | "selectionContext" => v.is_object(),
            "turnTargets" => v.as_array().is_some_and(|a| a.iter().all(|x| attr_code(s(x)) != 0)),
            "turnPermils" => v.as_array().is_some_and(|a| a.iter().all(|x| x.as_i64().is_some())),
            "planIgnoreProduceCardWhiteList" | "produceCardBlackList" => {
                v.as_array().is_some_and(|a| a.iter().all(Cell::is_string))
            }
            "supportCards" | "turnGimmicks" => v.as_array().is_some_and(|a| a.iter().all(Cell::is_object)),
            "items" | "drinks" => v.is_array(),
            _ => return Err(format!("not a fresh exam option: {key}")),
        };
        if !valid {
            return Err(format!("invalid exam option: {key}"));
        }
    }
    for item in arr(&options["items"]) {
        let id = item.as_str().unwrap_or_else(|| s(&item["id"]));
        if let Some(list) = item.get("effects") {
            for effect in list.as_array().ok_or("expected item effects array")? {
                let eid = s(&effect["id"]);
                if eid.is_empty() || master.enchant(eid).is_null() {
                    return Err(format!("unknown item enchant {eid}"));
                }
            }
        } else if id.is_empty() || master.row("ProduceItem", id).is_null() {
            return Err(format!("unknown item {id}"));
        }
    }
    for drink in arr(&options["drinks"]) {
        let id = drink.as_str().unwrap_or_else(|| s(&drink["id"]));
        if id.is_empty() || master.row("ProduceDrink", id).is_null() {
            return Err(format!("unknown drink {id}"));
        }
    }
    for sc in arr(&options["supportCards"]) {
        let search = s(&sc["cardSearchId"]);
        if s(&sc["supportCardId"]).is_empty()
            || !sc["produceCardUpgradePermil"].as_u64().is_some_and(|x| x <= 1000)
            || (!search.is_empty() && master.search_index(search).is_none())
        {
            return Err("invalid normalized support card".into());
        }
    }
    if let Some(entries) = options["entryGrows"].as_object() {
        for (item, entry) in entries {
            if !entry["growIds"].is_array() || !entry["targets"].is_array()
                || arr(&entry["growIds"]).iter().any(|id| master.grow(s(id)).is_null())
                || arr(&entry["targets"]).iter().any(|t| {
                    s(&t["id"]).is_empty() || t.get("passes").is_some_and(|v| count(v).is_none())
                })
            {
                return Err(format!("invalid entryGrows for {item}"));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Engine;

    fn master() -> Arc<Master> {
        let mut t = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES {
            t[name] = data!([]);
        }
        t["ProduceCard"] = data!([
            {"id":"hit","isInitial":true,"playEffects":[{"produceExamEffectId":"score"}]},
            {"id":"hit","upgradeCount":1,"isInitial":true,"playEffects":[{"produceExamEffectId":"score"}]},
            {"id":"a","produceCardCustomizeIds":["first","extra"]},
            {"id":"b"},{"id":"c"},{"id":"d"},{"id":"e"},{"id":"new"}
        ]);
        t["ProduceCardCustomize"] = data!([
            {"id":"first","customizeCount":1,"produceCardGrowEffectIds":["initial"]},
            {"id":"extra","customizeCount":1,"produceCardGrowEffectIds":["plus"]}
        ]);
        t["ProduceCardGrowEffect"] = data!([
            {"id":"initial","effectType":"InitialAdd"},
            {"id":"plus","effectType":"LessonAdd","value":3}
        ]);
        t["ProduceItem"] = data!([
            {"id":"passive","produceItemEffectIds":["open","turn"]},
            {"id":"direct","produceItemEffectIds":["shield"]}
        ]);
        t["ProduceItemEffect"] = data!([
            {"id":"open","effectType":"ExamStatusEnchant","produceExamStatusEnchantId":"start","effectCount":1},
            {"id":"turn","effectType":"ExamStatusEnchant","produceExamStatusEnchantId":"draw","effectCount":1},
            {"id":"shield","effectType":"ExamBlock","effectValue1":5}
        ]);
        t["ProduceExamStatusEnchant"] = data!([
            {"id":"start","produceExamTriggerId":"enter","produceExamEffectIds":["block"]},
            {"id":"draw","produceExamTriggerId":"begin","produceExamEffectIds":["one"]}
        ]);
        t["ProduceExamTrigger"] = data!([
            {"id":"enter","phaseTypes":["ProduceExamPhaseType_ExamStartExam"]},
            {"id":"begin","phaseTypes":["ProduceExamPhaseType_ExamStartTurn"]}
        ]);
        t["ProduceExamEffect"] = data!([
            {"id":"block","effectType":"ExamBlock","effectValue1":7},
            {"id":"one","effectType":"ExamCardDraw","effectValue1":1},
            {"id":"score","effectType":"ExamLesson","effectValue1":10,"effectCount":1}
        ]);
        let rules = data!({"handLimit":5,"turnStartDistribute":1,"fullPowerAutoEntry":10});
        Arc::new(Master::from_pack(data!({"version":2,"tables":t,"rules":rules})).unwrap())
    }

    fn cards(ids: &[&str]) -> Vec<Cell> {
        ids.iter().map(|id| data!({"id":id,"upgradeCount":0})).collect()
    }

    fn order(core: &FastEngine) -> Vec<&str> {
        (0..2).flat_map(|p| {
            (0..core.pool_len(p)).map(move |i| core.card_id_of(core.pool_card_at(p, i)))
        }).collect()
    }

    #[test]
    fn deck_audition_matches_native_opening_and_next_turn() {
        let m = master();
        let mut opts = data!({
            "limitTurn":3,"stamina":22,"maxStamina":31,"parameter":{"vocal":200,"dance":80,"visual":20},
            "turnTargets":["vocal","dance","visual"],"turnPermils":[1500,1200,1000],
            "turnGimmicks":[{"turn":1,"actions":[{"op":"block","value":2}]}],
            "items":["passive"],"autoEndTurn":false,"strict":true
        });
        let template = AuditionTemplate::new(m.clone(), opts.clone()).unwrap();
        // Exactly one non-Initial card: the reference needs no shuffle to
        // reproduce the hand, even when the template shuffles hit to the back.
        let deck = cards(&["b", "hit"]);
        let mut sim = template.instantiate(&deck, 42).unwrap();
        opts["startTurn"] = data!(1);
        opts["deck"] = Cell::array(deck);
        let mut reference = Engine::new(m, opts).unwrap();
        reference.fire_opening_audition_entry().unwrap();
        assert_eq!(sim.block(), 9);
        assert_eq!(sim.block(), reference.block);
        assert_eq!(sim.stamina(), 22);
        assert_eq!(sim.max_stamina(), 31);
        assert_eq!(sim.st.param, [200, 80, 20]);
        assert_eq!(sim.hand_len(), 2); // Initial deal plus exactly one item draw
        assert_eq!(sim.deck_len(), 0);
        assert_eq!(sim.hand_card_id(0), "hit");
        for (i, &h) in reference.pools.hand.iter().enumerate() {
            assert_eq!(sim.hand_card_id(i), reference.card(h).id());
        }
        assert!(sim.can_play_action(0));
        for action in [0, -1] {
            sim.step(action).unwrap();
            reference.step(action).unwrap();
            assert_eq!(sim.score_of(), reference.score_of());
            assert_eq!(sim.turn(), reference.turn);
            assert_eq!(sim.hand_len(), reference.pools.hand.len());
        }
        assert_eq!(sim.score_by_attr(), [15, 0, 0]);
        assert_eq!(sim.turn(), 2);
        assert_eq!(sim.hand_len(), 1); // recycled, one-use draw exhausted
    }

    #[test]
    fn deck_virtual_subscriptions_match_direct_native_deal() {
        let m = master();
        let mut opts = data!({
            "items":[{"id":"virtual","effects":[{"id":"start","uses":1},{"id":"draw","uses":1}]}],
            "supportCards":[{"supportCardId":"s","produceCardUpgradePermil":1000}],
            "strict":true, "hostedAudition":true, "limitTurn":3
        });
        let template = AuditionTemplate::new(m.clone(), opts.clone()).unwrap();
        // Identical non-Initial copies make the observable order independent
        // of the initial permutation, without sharing any shuffle code.
        let deck = cards(&["b", "hit", "b", "b"]);
        let mut sim = template.instantiate(&deck, 17).unwrap();
        opts["startTurn"] = data!(1);
        opts["randomState"] = data!(event_seed(17) as i32);
        opts["deck"] = Cell::array(deck);
        let mut direct = FastEngine::from_opening_cell(m, opts).unwrap();
        direct.fire_opening_audition_entry().unwrap();
        assert_eq!((sim.block(), sim.hand_len(), sim.hand_card_up(0)), (7, 2, 1));
        assert_eq!(sim.block(), direct.block());
        assert_eq!(sim.hand_card_up(0), direct.hand_card_up(0));
        assert_eq!(order(&sim), order(&direct));
        assert_eq!(sim.rng(), direct.rng());
        sim.step(-1).unwrap();
        direct.step(-1).unwrap();
        assert_eq!(sim.hand_len(), 1);
        assert_eq!(sim.hand_len(), direct.hand_len());
        assert_eq!(order(&sim), order(&direct));
        assert_eq!(sim.rng(), direct.rng());
    }

    #[test]
    fn deck_native_grows_and_initial_priority_survive_the_deal() {
        let m = master();
        let template = AuditionTemplate::new(m.clone(), data!({})).unwrap();
        let mut deck = cards(&["a", "b", "c", "d"]);
        deck[0]["customizeCount"] = data!(1);
        assert!(template.instantiate(&deck, 1).is_err()); // two paths
        deck[0]["customizePath"] = data!(0);
        for seed in 0..16 {
            let sim = template.instantiate(&deck, seed).unwrap();
            assert_eq!(sim.hand_card_id(0), "a");
            assert_eq!(sim.deck_len(), 3);
        }
        deck[0] = data!({"id":"a","upgradeCount":0,"customizeGrowEffectIds":["initial"]});
        for seed in 0..16 {
            assert_eq!(template.instantiate(&deck, seed).unwrap().hand_card_id(0), "a");
        }
        let entry = AuditionTemplate::new(m.clone(), data!({
            "entryGrows":{"bonus":{"growIds":["initial"],"targets":[{"id":"d"}]}}
        })).unwrap();
        let plain = cards(&["b", "c", "d"]);
        for seed in 0..16 {
            assert_eq!(entry.instantiate(&plain, seed).unwrap().hand_card_id(0), "d");
        }
        let opts = data!({
            "autoEndTurn":false,"items":["direct"],
            "entryGrows":{"bonus":{"growIds":["plus"],"targets":[{"id":"hit"}]}}
        });
        let template = AuditionTemplate::new(m, opts).unwrap();
        let mut sim = template.instantiate(&cards(&["hit"]), 0).unwrap();
        assert_eq!(sim.block(), 5);
        sim.step(0).unwrap();
        assert_eq!(sim.score_of(), 13);
    }

    #[test]
    fn deck_pairing_ignores_input_order_and_unrelated_additions() {
        let t = AuditionTemplate::new(master(), data!({"drawPerTurn":3})).unwrap();
        let deck = cards(&["a", "a", "b", "c", "d", "e"]);
        let larger = cards(&["e", "new", "b", "a", "c", "d", "a"]);
        let refs: Vec<_> = larger.iter().collect();
        let first = t.instantiate(&deck, 0).unwrap();
        let mut changed = false;
        for seed in [0, 1, 2, 3, 1 << 40, u64::MAX] {
            let a = t.instantiate(&deck, seed).unwrap();
            let b = t.instantiate_from(&refs, seed).unwrap();
            assert_eq!(a.hand_len(), 3);
            let copies: Vec<_> = (0..2).flat_map(|p| {
                let sim = &a;
                (0..sim.pool_len(p)).map(move |i| sim.pool_card_at(p, i))
            }).filter(|&c| a.card_id_of(c) == "a").collect();
            assert_eq!(copies.len(), 2);
            assert_ne!(copies[0], copies[1]);
            assert_eq!(a.rng(), b.rng());
            assert_ne!(a.rng(), 0);
            assert_eq!(order(&a), order(&b).into_iter().filter(|&id| id != "new").collect::<Vec<_>>());
            changed |= order(&first) != order(&a);
        }
        assert!(changed);
        assert_ne!(first.rng(), t.instantiate(&deck, 1 << 40).unwrap().rng());
        assert_eq!(order(&first), order(&t.instantiate(&deck, 0).unwrap()));
    }

    #[test]
    fn deck_support_rolls_reproducibly_use_event_rng() {
        let opts = data!({"supportCards":[{"supportCardId":"s","produceCardUpgradePermil":500}]});
        let m = master();
        let bare = AuditionTemplate::new(m.clone(), data!({})).unwrap();
        let t = AuditionTemplate::new(m, opts).unwrap();
        let deck = cards(&["hit"]);
        let larger = cards(&["hit", "a", "b"]);
        let mut levels = [false; 2];
        for seed in 0..32 {
            let mut expected_rng = bare.instantiate(&deck, seed).unwrap().rng();
            let upgraded = Engine::next_rand_u32(&mut expected_rng, 1000) < 500;
            let a = t.instantiate(&deck, seed).unwrap();
            let b = t.instantiate(&larger, seed).unwrap();
            assert_eq!(a.hand_card_up(0), i32::from(upgraded));
            assert_eq!(a.rng(), expected_rng);
            assert_eq!(a.hand_card_up(0), b.hand_card_up(0));
            assert_eq!(a.rng(), b.rng());
            levels[a.hand_card_up(0) as usize] = true;
        }
        assert_eq!(levels, [true, true]);
    }

    #[test]
    fn deck_rejects_running_state_and_inexact_forms() {
        let m = master();
        for key in ["start", "capture", "baseline", "initialState", "startTurn", "initialHand",
            "deck", "futureDeck", "skipInitialTurnStart", "statusEffects", "historyActions",
            "seed", "randomState", "pools", "nativeCreatedCards"] {
            let mut opts = data!({});
            opts[key] = Cell::Null;
            assert!(AuditionTemplate::new(m.clone(), opts).is_err(), "{key}");
        }
        let t = AuditionTemplate::new(m, data!({})).unwrap();
        assert!(t.instantiate(&[], 1).is_err());
        for row in [
            data!({"id":"a","upgradeCount":0,"customizePath":0}),
            data!({"id":"a","upgradeCount":0,"customizeCount":1,"customizePath":2}),
            data!({"id":"a","upgradeCount":0,"customizeCount":1,"customizePath":0,"customizeGrowEffectIds":["initial"]}),
            data!({"id":"a"}), data!({"id":"unknown","upgradeCount":0}),
            data!({"id":"hit","upgradeCount":2}), data!({"id":"hit","upgradeCount":-1}),
            data!({"id":"hit","upgradeCount":256}), data!({"id":"hit","upgradeCount":0.5}),
            data!({"id":"a","upgradeCount":0,"customizeGrowEffectIds":["missing"]}),
            data!({"id":"a","upgradeCount":0,"lessonValueAdd":99}),
            data!({"id":"a","upgradeCount":0,"fixedDeckOrder":1}),
        ] {
            assert!(t.instantiate(std::slice::from_ref(&row), 1).is_err(), "{row}");
        }
    }

    #[test]
    fn deck_instantiate_with_targets_overrides_schedule_and_permils() {
        let m = master();
        let opts = data!({
            "limitTurn": 2,
            "parameter": {"vocal": 100, "dance": 100, "visual": 100},
            "attributePermils": {"vocal": 2000, "dance": 1500, "visual": 1000},
            "turnTargets": ["vocal", "vocal"],
            "turnPermils": [2000, 2000],
            "autoEndTurn": false,
            "strict": true
        });
        let template = AuditionTemplate::new(m, opts).unwrap();
        let deck = cards(&["hit"]);
        let mut base = template.instantiate(&deck, 7).unwrap();
        base.step(0).unwrap();
        assert_eq!(base.score_of(), 20);
        assert_eq!(base.score_by_attr(), [20, 0, 0]);

        let mut overridden = template
            .instantiate_with_targets(&deck, 7, Some(&["dance", "visual"]))
            .unwrap();
        overridden.step(0).unwrap();
        assert_eq!(overridden.score_of(), 15);
        assert_eq!(overridden.score_by_attr(), [0, 15, 0]);

        let refs: Vec<_> = deck.iter().collect();
        let mut from_overridden = template
            .instantiate_from_with_targets(&refs, 7, Some(&["visual", "vocal"]))
            .unwrap();
        from_overridden.step(0).unwrap();
        assert_eq!(from_overridden.score_of(), 10);
        assert_eq!(from_overridden.score_by_attr(), [0, 0, 10]);

        assert!(template.instantiate_with_targets(&deck, 7, Some(&[])).is_err());
        assert!(template.instantiate_with_targets(&deck, 7, Some(&["bogus"])).is_err());
    }
}
