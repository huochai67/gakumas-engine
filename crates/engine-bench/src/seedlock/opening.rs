//! Public opening schedule and hand constraints. Xorshift is linear over XOR, so
//! one transformed block origin + a shared mask describe 512 candidate seeds.
use super::scan::{advance, bucket_seed_range, next_rand};

mod expanded;
pub(super) use expanded::Topup;

fn unchained(effect: &engine_core::Cell) -> bool {
    engine_core::s(&effect["chainProduceExamEffectId"]).is_empty()
        && engine_core::arr(&effect["chainProduceExamEffectIds"]).is_empty()
}

// Direct payouts of an active, non-encore enchant: none searches cards or
// consumes RNG. Core suppresses nested status/aggro/stamina notifications here.
fn entry_scalar(ty: &str) -> bool {
    matches!(ty, "ProduceExamEffectType_ExamBlock" | "ProduceExamEffectType_ExamCardPlayAggressive"
        | "ProduceExamEffectType_ExamStaminaReduce" | "ProduceExamEffectType_ExamStaminaReduceFix"
        | "ProduceExamEffectType_ExamStaminaRecoverMultiple" | "ProduceExamEffectType_ExamReviewMultiple")
}

// ExamBuffConsume is emitted by card cost payment, not by entry stamina loss.
// Registration itself just binds the child. Restrict its payout as well: even a
// forced play must not turn this subscription into a second card/queue program.
fn deferred_scalar_payout(master: &engine_core::Master, grant: &engine_core::Cell) -> bool {
    use engine_core::{arr, s};
    let child = master.enchant(s(&grant["produceExamStatusEnchantId"]));
    let trigger = master.trigger(s(&child["produceExamTriggerId"]));
    let [phase] = arr(&trigger["phaseTypes"]) else { return false; };
    let effects = arr(&child["produceExamEffectIds"]);
    s(phase) == "ProduceExamPhaseType_ExamBuffConsume"
        && arr(&child["produceCardGrowEffectIds"]).is_empty()
        && !effects.is_empty()
        && effects.iter().all(|id| {
            let leaf = master.effect(s(id));
            unchained(leaf) && entry_scalar(s(&leaf["effectType"]))
        })
}

/// Both kernels constrain the original deal. StartPlay may append cards after
/// that deal, but may not replace or reorder its prefix. Abstain on unknown programs.
pub(super) fn hosted_start_keeps_deal(template: &engine_core::Engine) -> bool {
    use engine_core::{arr, refs, s};
    let m = &template.master;
    template.enchantments.iter().filter(|slot| !slot.is_null()).all(|slot| {
        let enchant = m.enchant(slot.enchant_id());
        let trigger = m.trigger(s(&enchant["produceExamTriggerId"]));
        let phases = arr(&trigger["phaseTypes"]);
        let start = phases.iter().any(|p| s(p).ends_with("_StartPlay"));
        let entry = phases.iter().any(|p| s(p).ends_with("_ExamStartExam"));
        if !start && !entry { return true; }
        let grows = !arr(&enchant["produceCardGrowEffectIds"]).is_empty();
        if start && grows { return false; }
        let mut grants = false;
        let mut scalar_siblings = true;
        for id in refs(&enchant["produceExamEffectIds"], "produceExamEffectId") {
            let e = m.effect(id);
            if !unchained(e) { return false; }
            let ty = s(&e["effectType"]);
            if entry && ty.ends_with("_ExamStatusEnchant") {
                if ty != "ProduceExamEffectType_ExamStatusEnchant" || phases.len() != 1
                    || grows || !deferred_scalar_payout(m, e) { return false; }
                grants = true;
            } else if entry {
                scalar_siblings &= entry_scalar(ty);
            }
            if !start { continue; }
            let keeps_prefix = match ty.rsplit('_').next().unwrap_or("") {
                "ExamCardDraw" | "ExamAggressiveValueMultiple" | "ExamLessonBuff" | "ExamReview" |
                "ExamReviewReduce" | "ExamBlock" | "ExamExtraTurn" | "ExamStaminaReduceFix" |
                "ExamBuffConsumptionAdd" | "ExamLessonValueMultiple" | "ExamParameterBuff" => true,
                "ExamCardMove" => s(&e["movePositionType"]).ends_with("_Hand")
                    && matches!(s(&m.search(s(&e["produceCardSearchId"]))["cardPositionType"]).rsplit('_').next(),
                        Some("Deck" | "DeckGrave" | "Lost" | "Grave")),
                _ => false,
            };
            if !keeps_prefix { return false; }
        }
        // Do not open a previously refused installer with an unrelated mutation
        // in the same payout. Ordinary entry/shortage rules are unchanged.
        !grants || scalar_siblings
    })
}

const LANES: usize = 512;
const WORDS: usize = LANES / 64;
const SHIFT: u32 = 24;
const BINS: usize = 1 << (32 - SHIFT);

pub(super) fn block_start(seed: u64) -> u64 {
    seed & !(LANES as u64 - 1)
}

struct Stage {
    lo: u32,
    hi: u32,
    // Indexed by the high byte of the transformed block origin.
    rows: Box<[[u64; WORDS]]>,
}

impl Stage {
    fn new(lo: u32, hi: u32, lanes: &[u32; LANES]) -> Self {
        let mut rows = vec![[0; WORDS]; BINS];
        for (base, row) in rows.iter_mut().enumerate() {
            for (ix, &offset) in lanes.iter().enumerate() {
                let bin = base as u32 ^ (offset >> SHIFT);
                if bin >= lo >> SHIFT && bin <= hi >> SHIFT {
                    row[ix / 64] |= 1 << (ix % 64);
                }
            }
        }
        Self { lo, hi, rows: rows.into_boxed_slice() }
    }
}

// Xorshift is linear over XOR: four byte lookups replace a fixed run of draws.
pub(super) struct Jump {
    image: [[u32; 256]; 4],
}

impl Jump {
    pub(super) fn new(count: usize) -> Self {
        let mut image = [[0; 256]; 4];
        for (b, table) in image.iter_mut().enumerate() {
            for i in 1usize..256 {
                let bit = i & i.wrapping_neg();
                if bit == i {
                    let mut s = (i as u32) << (8 * b);
                    for _ in 0..count { advance(&mut s); }
                    table[i] = s;
                } else {
                    table[i] = table[i ^ bit] ^ table[bit];
                }
            }
        }
        Self { image }
    }

    #[inline]
    pub(super) fn state(&self, seed: u32) -> u32 {
        let [a, b, c, d] = seed.to_le_bytes();
        self.image[0][a as usize] ^ self.image[1][b as usize]
            ^ self.image[2][c as usize] ^ self.image[3][d as usize]
    }
}

const INITIAL: u8 = 128;
const MUST_REMAIN: u8 = 64;
const INDEX: u8 = 63;

struct Hand {
    cards: [u8; 64],
    allowed: [u64; 64],
    deck_len: usize,
    draw: usize,
    initial: usize,
    impossible: bool,
}

impl Hand {
    fn new(ids: &[u16], up: &[i8], init: &[u8], obs: &[u16], obs_up: &[i8]) -> Self {
        let initial = init.iter().filter(|&&x| x != 0).count();
        let take = initial.min(obs.len());
        let mut cards = [0; 64];
        let mut allowed = [0u64; 64];
        let mut impossible = false;
        for (i, &flag) in init.iter().enumerate() {
            cards[i] = i as u8 | if flag != 0 { INITIAL } else { 0 };
        }
        for k in 0..obs.len() {
            for i in 0..ids.len() {
                if ids[i] == obs[k] && up[i] <= obs_up[k] && (init[i] != 0) == (k < take) {
                    allowed[k] |= 1 << i;
                }
            }
            impossible |= allowed[k] == 0;
            // When all initials fit in hand, drawn regular cards must be in the
            // first `draw` shuffled slots. Discarding their sole eligible physical
            // card while finalizing the tail invalidates this seed immediately.
            if k >= take && allowed[k].is_power_of_two() {
                cards[allowed[k].trailing_zeros() as usize] |= MUST_REMAIN;
            }
        }
        Self { cards, allowed, deck_len: ids.len(), draw: obs.len(), initial, impossible }
    }

    #[inline(always)]
    fn accepts(&self, k: usize, card: u8) -> bool {
        self.allowed[k] & (1u64 << (card & INDEX)) != 0
    }

    #[inline]
    fn matches(&self, mut rng: u32) -> bool {
        let mut order = self.cards;
        let mut seen_init = 0;
        let take = self.initial.min(self.draw);
        // SimCore reverses the entire Initial partition, including cards that
        // won't fit in the opening hand. The leftover initials precede the rest.
        let prefix = self.draw.min(self.deck_len);
        if self.initial > 1 {
            // Descending Fisher-Yates emits each tail slot in its final position.
            // This is already the observed ordering of the initial cards.
            for i in (prefix..self.deck_len).rev() {
                let j = next_rand(&mut rng, (i + 1) as u32) as usize;
                let card = order[j];
                if card & MUST_REMAIN != 0 { return false; }
                if card & INITIAL != 0 {
                    if seen_init < take && !self.accepts(seen_init, card) { return false; }
                    seen_init += 1;
                    if take == self.draw && seen_init == take { return true; }
                }
                order[j] = order[i];
            }
        } else {
            // With zero or one initial card the initial prefix is deterministic
            // and was checked during setup. No need to read back finalized slots.
            if take == self.draw { return true; }
            for i in (prefix..self.deck_len).rev() {
                let j = next_rand(&mut rng, (i + 1) as u32) as usize;
                if order[j] & MUST_REMAIN != 0 { return false; }
                order[j] = order[i];
            }
        }
        for i in (1..prefix).rev() {
            let j = next_rand(&mut rng, (i + 1) as u32) as usize;
            order.swap(i, j);
        }
        if self.initial > 1 && seen_init < take {
            for &card in order[..prefix].iter().rev() {
                if card & INITIAL == 0 { continue; }
                if !self.accepts(seen_init, card) { return false; }
                seen_init += 1;
                if seen_init == take { break; }
            }
        }
        let mut k = take;
        for &card in &order[..prefix] {
            if k == self.draw { break; }
            if card & INITIAL == 0 {
                if !self.accepts(k, card) { return false; }
                k += 1;
            }
        }
        k == self.draw
    }
}

// These 16 independent shuffles use equal bounds at each step, which lets
// LLVM vectorize the multiply-high draws and the variable shifts. No CPU
// feature is required for correctness.
const DEAL_BATCH: usize = 16;

struct TailFilter {
    // Bit i marks a physical card that must remain in the shuffled prefix.
    required: u32,
    prefix: usize,
    deck_len: usize,
}

impl TailFilter {
    fn new(deck_len: usize, prefix: usize, required: u64) -> Option<Self> {
        if deck_len > 32 || prefix >= deck_len || required == 0 {
            return None;
        }
        Some(Self { required: required as u32, prefix, deck_len })
    }

    /// Skip the actual permutation. Once a required card is emitted in a
    /// finalized tail slot i, no later shuffle step can bring it back. With
    /// j <= i we only need to copy bit i into position j. OR suffices since
    /// a set destination already disqualifies that lane. Bits above i are
    /// never read again. Survivors still require the full hand check.
    #[inline]
    fn rejected(&self, mut rng: [u32; DEAL_BATCH]) -> [u32; DEAL_BATCH] {
        let mut marks = [self.required; DEAL_BATCH];
        let mut rejected = [0u32; DEAL_BATCH];
        for i in (self.prefix..self.deck_len).rev() {
            for k in 0..DEAL_BATCH {
                let j = next_rand(&mut rng[k], (i + 1) as u32);
                rejected[k] |= (marks[k] >> j) & 1;
                marks[k] |= ((marks[k] >> i) & 1) << j;
            }
        }
        rejected
    }
}

pub(super) struct OpeningScan {
    filter: Option<TailFilter>,
    stages: Vec<Stage>,
    first_variation: u32,
    burns: Vec<(u8, Jump)>,
    hand: OpeningHand,
}

enum OpeningHand {
    Original(Hand),
    Expanded(std::sync::Arc<Topup>),
}

impl OpeningScan {
    pub(super) fn new(remaining: [u8; 3], targets: &[u8], burns: &[u8], ids: &[u16],
        up: &[i8], init: &[u8], obs: &[u16], obs_up: &[i8]) -> Self {
        Self::build(remaining, targets, burns, OpeningHand::Original(Hand::new(ids, up, init, obs, obs_up)))
    }

    pub(super) fn expanded(remaining: [u8; 3], targets: &[u8], burns: &[u8], topup: std::sync::Arc<Topup>) -> Self {
        Self::build(remaining, targets, burns, OpeningHand::Expanded(topup))
    }

    fn build(mut remaining: [u8; 3], targets: &[u8], burns: &[u8], hand: OpeningHand) -> Self {
        let mut stages = Vec::with_capacity(targets.len() - 1);
        let mut lanes = std::array::from_fn(|i| i as u32);
        let mut first_variation = 0;
        for (i, &target) in targets.iter().enumerate().skip(1) {
            let rem = (targets.len() - i) as u32;
            let bucket = target as usize;
            let width = remaining[bucket] as u32;
            if width == rem { break; } // all remaining picks have this type
            let left = remaining[..bucket].iter().map(|&n| n as u32).sum::<u32>();
            let (lo, hi) = bucket_seed_range(rem, left, left + width);
            for s in &mut lanes { advance(s); }
            if i == 1 { first_variation = lanes.iter().fold(0, |a, s| a | s); }
            stages.push(Stage::new(lo, hi, &lanes));
            remaining[bucket] -= 1;
        }
        let filter = match &hand {
            OpeningHand::Original(h) => {
                let mut required = 0u64;
                for (i, &card) in h.cards[..h.deck_len].iter().enumerate() {
                    if card & MUST_REMAIN != 0 { required |= 1u64 << i; }
                }
                TailFilter::new(h.deck_len, h.draw, required)
            }
            OpeningHand::Expanded(topup) => topup.tail_filter(),
        };
        Self { stages, first_variation, burns: burns.iter().map(|&n| (n, Jump::new(n as usize))).collect(), hand, filter }
    }

    /// The caller supplies the first schedule bucket's seed interval, half-open
    /// in u64 so that 2^32 is a valid upper endpoint.
    pub(super) fn scan(&self, start: u64, end: u64, found: &mut Vec<(u32, u8)>) {
        match &self.hand {
            OpeningHand::Original(hand) if !hand.impossible => self.scan_with(start, end, found, |s| hand.matches(s)),
            OpeningHand::Original(_) => (),
            OpeningHand::Expanded(hand) => self.scan_with(start, end, found, |s| hand.matches(s)),
        }
    }

    #[inline]
    fn matches_schedule(&self, mut state: u32) -> bool {
        self.stages.iter().all(|stage| {
            advance(&mut state);
            state.wrapping_sub(stage.lo) <= stage.hi - stage.lo
        })
    }

    fn scan_with(&self, start: u64, end: u64, found: &mut Vec<(u32, u8)>, matches: impl Fn(u32) -> bool) {
        if let (Some(filter), [(burn, jump)]) = (&self.filter, self.burns.as_slice()) {
            let mut seeds = [0; DEAL_BATCH];
            let mut used = 0;
            self.visit_bins(start, end, |seed| {
                seeds[used] = seed;
                used += 1;
                if used == DEAL_BATCH {
                    let states = seeds.map(|s| jump.state(s));
                    let rejected = filter.rejected(states);
                    for k in 0..DEAL_BATCH {
                        if rejected[k] == 0 && matches(states[k]) && self.matches_schedule(seeds[k]) {
                            found.push((seeds[k], *burn));
                        }
                    }
                    used = 0;
                }
            });
            for &seed in &seeds[..used] {
                if self.matches_schedule(seed) && matches(jump.state(seed)) {
                    found.push((seed, *burn));
                }
            }
        } else {
            self.visit_bins(start, end, |seed| {
                if self.matches_schedule(seed) {
                    for (burn, jump) in &self.burns {
                        if matches(jump.state(seed)) { found.push((seed, *burn)); }
                    }
                }
            });
        }
    }

    // The high-byte bins are conservative at each interval edge. Both
    // consumers must check all 32 bits before accepting a candidate.
    #[inline]
    fn visit_bins(&self, start: u64, end: u64, mut visit: impl FnMut(u32)) {
        if start >= end { return; }
        let mut base = block_start(start);
        while base < end {
            let mut origin = base as u32;
            let mut mask = [u64::MAX; WORDS];
            if let Some((first, rest)) = self.stages.split_first() {
                advance(&mut origin);
                // All first-step outputs in this block lie between these two
                // words, regardless of the correlations among varying bits.
                if (origin | self.first_variation) < first.lo || (origin & !self.first_variation) > first.hi {
                    base += LANES as u64;
                    continue;
                }
                mask = first.rows[(origin >> SHIFT) as usize];
                for stage in rest {
                    advance(&mut origin);
                    let row = &stage.rows[(origin >> SHIFT) as usize];
                    for w in 0..WORDS { mask[w] &= row[w]; }
                }
            }
            let lo_lane = start.saturating_sub(base) as usize;
            let hi_lane = (end - base).min(LANES as u64) as usize;
            for w in lo_lane / 64..=(hi_lane - 1) / 64 {
                let first_bit = lo_lane.saturating_sub(w * 64);
                let bits = (hi_lane - w * 64).min(64);
                let mut hits = mask[w] & (u64::MAX << first_bit) & (u64::MAX >> (64 - bits));
                while hits != 0 {
                    let lane = w * 64 + hits.trailing_zeros() as usize;
                    hits &= hits - 1;
                    let seed = base as u32 | lane as u32;
                    visit(seed);
                }
            }
            base += LANES as u64;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seedlock::scan::{check_schedule_from_step1, match_t1_hand_fast};
    use engine_core::{data, Cell, Engine, Master};

    fn grant_tables() -> Cell {
        let mut t = data!({});
        for &name in engine_core::master_pack::REQUIRED_TABLES { t[name] = data!([]); }
        t["ProduceCard"] = data!([{"id":"first","isInitial":true},{"id":"a"},{"id":"b"}]);
        t["ProduceExamTrigger"] = data!([
            {"id":"entry","phaseTypes":["ProduceExamPhaseType_ExamStartExam"]},
            {"id":"cost","phaseTypes":["ProduceExamPhaseType_ExamBuffConsume"]}
        ]);
        t["ProduceExamStatusEnchant"] = data!([
            {"id":"item","produceExamTriggerId":"entry","produceExamEffectIds":["block","aggressive","debit","grant"]},
            {"id":"child","produceExamTriggerId":"cost","produceExamEffectIds":["heal","review"]}
        ]);
        t["ProduceExamEffect"] = data!([
            {"id":"block","effectType":"ExamBlock","effectValue1":7},
            {"id":"aggressive","effectType":"ExamCardPlayAggressive","effectValue1":4},
            {"id":"debit","effectType":"ExamStaminaReduce","effectValue1":800},
            {"id":"grant","effectType":"ExamStatusEnchant","produceExamStatusEnchantId":"child","effectTurn":-1},
            {"id":"heal","effectType":"ExamStaminaRecoverMultiple","effectValue1":200},
            {"id":"review","effectType":"ExamReviewMultiple","effectValue1":100,"effectTurn":-1}
        ]);
        t
    }

    fn grant_template(t: Cell) -> Engine {
        let master = Master::from_pack(data!({"version":2,"rules":{},"tables":t})).unwrap();
        Engine::new(std::sync::Arc::new(master), data!({"startTurn":1,"hostedAudition":true,
            "skipInitialTurnStart":true,"strict":true,"drawPerTurn":3,"deck":[
                {"id":"a"},{"id":"a","upgradeCount":1},{"id":"b"},{"id":"first","upgradeCount":1}]})).unwrap()
    }

    #[test]
    fn paid_buff_scalar_grant_preserves_deal() {
        use crate::seedlock::scan::instantiate_seed_engine;
        let bare = grant_template(grant_tables());
        let mut template = bare.clone();
        template.register_enchant("item", &data!({"fromItem":true,"charges":1})).unwrap().unwrap();
        assert!(hosted_start_keeps_deal(&template));
        for seed in [1, 37, 9103, 0x2164_3027] {
            let expected = instantiate_seed_engine(&bare, seed, 0).unwrap();
            let mut actual = instantiate_seed_engine(&template, seed, 0).unwrap();
            assert_eq!(actual.enchantments.iter().find(|s| s.enchant_id() == "item").unwrap().remaining_uses(), Some(0));
            assert!(actual.enchantments.iter().any(|slot| slot.enchant_id() == "child"));
            assert!(actual.stamina < expected.stamina);
            assert_eq!(actual.status_value_by_kind("reviewMultiple"), 0);
            assert_eq!(actual.rng, expected.rng);
            assert_eq!(actual.pools.hand, expected.pools.hand);
            assert_eq!(actual.pools.deck, expected.pools.deck);
            for &h in actual.pools.hand.iter().chain(&actual.pools.deck) {
                assert_eq!(actual.card(h).id(), expected.card(h).id());
                assert_eq!(actual.card(h).upgrade_count(), expected.card(h).upgrade_count());
            }
            let stamina = actual.stamina;
            actual.fire_phase_enchants(&["ProduceExamPhaseType_ExamBuffConsume"], &Cell::Null).unwrap();
            assert!(actual.stamina > stamina);
            assert_eq!(actual.status_value_by_kind("reviewMultiple"), 100);
        }
    }

    #[test]
    fn entry_grant_requires_known_phase_and_scalar_leaves_and_siblings() {
        for (table, row, field, bad) in [
            ("ProduceExamTrigger", 1, "phaseTypes", data!(["ProduceExamPhaseType_StartPlay"])),
            ("ProduceExamTrigger", 1, "phaseTypes", data!(["ProduceExamPhaseType_ExamBuffConsume","ProduceExamPhaseType_ExamTurnTimer"])),
            ("ProduceExamEffect", 3, "produceExamStatusEnchantId", data!("missing")),
            ("ProduceExamStatusEnchant", 1, "produceCardGrowEffectIds", data!(["grow"])),
            ("ProduceExamStatusEnchant", 1, "produceExamEffectIds", data!(["grant"])),
            ("ProduceExamEffect", 4, "chainProduceExamEffectId", data!("debit")),
            ("ProduceExamEffect", 5, "chainProduceExamEffectIds", data!(["grant"])),
            ("ProduceExamEffect", 4, "effectType", data!("ExamCardUpgrade")),
            ("ProduceExamEffect", 1, "effectType", data!("ExamCardMove")),
        ] {
            let mut t = grant_tables();
            t[table][row as usize][field] = bad;
            let mut template = grant_template(t);
            template.register_enchant("item", &Cell::Null).unwrap().unwrap();
            assert!(!hosted_start_keeps_deal(&template), "{table}[{row}].{field}");
        }
    }

    #[test]
    fn oversubscribed_initial_hand_and_remainder_match_full_partition() {
        use crate::seedlock::scan::queue_after_burn;
        let ids: Vec<_> = (1u16..=64).collect();
        let init: Vec<_> = ids.iter().map(|i| u8::from(*i % 3 != 0)).collect();
        let seed = 0x6a09_e667;
        let mut rng = seed;
        let mut order = ids.clone();
        for i in (1..order.len()).rev() {
            let j = next_rand(&mut rng, i as u32 + 1) as usize;
            order.swap(i, j);
        }
        let dealt: Vec<_> = order.iter().rev().filter(|&i| i % 3 != 0)
            .chain(order.iter().filter(|&i| i % 3 == 0)).copied().collect();
        let hand = Hand::new(&ids, &[0;64], &init, &dealt[..3], &[0;3]);
        assert!(hand.matches(seed));
        assert!(!Hand::new(&ids, &[0;64], &init, &dealt[1..4], &[0;3]).matches(seed));
        let (q, n, after) = queue_after_burn(seed, 64, &ids, &init, true, 3);
        assert_eq!(after, rng);
        assert_eq!(&q[..n], &dealt[3..]);
    }

    #[test]
    fn batch_filter_matches_full_fisher_yates_tail() {
        // Include the highest flag bit and both kinds of j == i. Move a
        // required card repeatedly, including into another required slot.
        for n in [2usize, 3, 8, 21, 31, 32] {
            for draw in [1, 2, 4, n - 1] {
                if draw >= n { continue; }
                for required in [1u64, 1 << (n - 1), 1 | (1 << (n - 1)), (1 << n) - 1] {
                    let filter = TailFilter::new(n, draw, required).unwrap();
                    for batch in 1..=32u32 {
                        let seeds = std::array::from_fn(|i| {
                            (batch * DEAL_BATCH as u32 + i as u32).wrapping_mul(0x9e37_79b9)
                        });
                        let bad = filter.rejected(seeds);
                        for (lane, mut rng) in seeds.into_iter().enumerate() {
                            let mut order = std::array::from_fn::<_, 32, _>(|i| i);
                            for i in (1..n).rev() {
                                let j = next_rand(&mut rng, (i + 1) as u32) as usize;
                                order.swap(i, j);
                            }
                            let actual = order[draw..n].iter().any(|&i| required & (1u64 << i) != 0);
                            assert_eq!(bad[lane] != 0, actual, "n={n} draw={draw} mask={required}");
                        }
                    }
                }
            }
        }
        assert!(TailFilter::new(33, 3, 1 << 32).is_none());
        assert!(TailFilter::new(20, 3, 0).is_none());
        assert!(TailFilter::new(3, 3, 1).is_none());
    }

    #[test]
    fn single_burn_candidates_match_scalar_with_copies_and_short_chunks() {
        let up = [0, 1, 0, 0, 1, 2, 0, 1];
        let ids = [1, 1, 2, 3, 4, 4, 5, 6];
        for (init, obs, level) in [
            ([0; 8], [1, 4, 6], [1, 2, 1]), // ambiguous copies plus one mandatory card
            ([1, 0, 0, 0, 0, 0, 0, 0], [1, 4, 1], [0, 1, 1]),
            ([1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 2], [1, 0, 0]),
        ] {
            let scan = OpeningScan::new([2, 0, 0], &[0, 0, 0], &[7], &ids, &up, &init, &obs, &level);
            assert!(scan.filter.is_some());
            let mut got = Vec::new();
            let hi = 8192;
            for edges in [1, 1, 2, 17, 33, 50, 495, 533, 4103, hi].windows(2) {
                scan.scan(edges[0], edges[1], &mut got);
            }
            let reference: Vec<_> = (1..hi as u32).filter(|&seed| {
                match_t1_hand_fast(seed, 7, ids.len(), &ids, &up, &init, init.contains(&1), &obs, &level, obs.len())
            }).map(|s| (s, 7)).collect();
            assert!(!reference.is_empty());
            assert_eq!(got, reference);
        }
    }

    #[test]
    fn opening_block_scan_matches_scalar_across_slices() {
        let burns = [0, 7, 33, 255];
        let ids = [1, 1, 2, 2, 1, 1, 2, 2];
        let up = [0, 1, 0, 1, 0, 0, 1, 0];
        for (anchor, counts, domain_end) in [
            (1u32, [2u8, 2, 2], 1u64 << 32),
            (0x5555_5555, [2, 2, 2], 1 << 32), // adjacent first-bucket edges
            (0x5555_5556, [2, 2, 2], 1 << 32),
            (0x7fff_ffff, [3, 2, 1], 1 << 31), // positive signed domain
            (0x8000_0000, [2, 3, 1], 1 << 32),
            (u32::MAX, [2, 2, 2], 1 << 32),
            (193, [6, 0, 0], 1 << 32), // no informative later draws
        ] {
            let mut c = counts;
            let mut rng = anchor;
            let mut targets = [0u8; 6];
            for (i, t) in targets.iter_mut().enumerate() {
                let pick = next_rand(&mut rng, (6 - i) as u32) as u8;
                *t = if pick < c[0] { 0 } else if pick < c[0] + c[1] { 1 } else { 2 };
                c[*t as usize] -= 1;
            }
            let mut remaining = counts;
            remaining[targets[0] as usize] -= 1;
            let left = counts[..targets[0] as usize].iter().map(|&n| n as u32).sum();
            let (bucket_lo, bucket_hi) = bucket_seed_range(targets.len() as u32, left,
                left + counts[targets[0] as usize] as u32);
            let lo = (anchor as u64).saturating_sub(3091).max(bucket_lo as u64);
            let hi = (anchor as u64 + 3789).min(bucket_hi as u64 + 1).min(domain_end);
            assert!(lo < hi);
            for init in [[0; 8], [0, 0, 1, 0, 0, 0, 0, 0], [1, 0, 1, 1, 0, 0, 0, 0]] {
                // A guaranteed witness in every interval prevents vacuous agreement.
                let mut rng = anchor;
                for _ in 0..33 { advance(&mut rng); }
                let mut order: Vec<_> = (0..ids.len()).collect();
                for i in (1..order.len()).rev() {
                    let j = next_rand(&mut rng, (i + 1) as u32) as usize;
                    order.swap(i, j);
                }
                let observed: Vec<_> = order.iter().copied().filter(|&i| init[i] != 0).rev()
                    .chain(order.iter().copied().filter(|&i| init[i] == 0)).take(3).collect();
                let obs = observed.iter().map(|&i| ids[i]).collect::<Vec<_>>();
                let obs_up = observed.iter().map(|&i| up[i]).collect::<Vec<_>>();
                let scan = OpeningScan::new(remaining, &targets, &burns, &ids, &up, &init, &obs, &obs_up);
                let mut got = Vec::new();
                for pair in [lo, lo + 1, lo + 181, hi - 1, hi].windows(2) {
                    scan.scan(pair[0], pair[1], &mut got);
                }
                let mut expected = Vec::new();
                for sd in lo..hi {
                    let seed = sd as u32;
                    if check_schedule_from_step1(seed, targets.len(), remaining, &targets) {
                        for &burn in &burns {
                            if match_t1_hand_fast(seed, burn, ids.len(), &ids, &up, &init,
                                init.contains(&1), &obs, &obs_up, obs.len()) {
                                expected.push((seed, burn));
                            }
                        }
                    }
                }
                assert!(expected.contains(&(anchor, 33)));
                assert_eq!(got, expected);

                let single = OpeningScan::new(remaining, &targets, &[33], &ids, &up, &init, &obs, &obs_up);
                let mut one = Vec::new();
                for pair in [lo, lo + 1, lo + 181, hi - 1, hi].windows(2) {
                    single.scan(pair[0], pair[1], &mut one);
                }
                expected.retain(|&(_, burn)| burn == 33);
                assert_eq!(one, expected);
            }
        }
    }
}
