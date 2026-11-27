//! A bounded bid for spending a one-use scoring card now. The stock model sees
//! bags of public faces, never positions, physical identities or future layers.
use crate::{arr, b, n, s, tail, Card, Cell, Engine, Master};
use std::{collections::HashMap, sync::Arc};

pub const DIM: usize = 10;
const CAP: f32 = 0.20;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Gauge { Lesson, Fixed, Review, Block, Aggressive, Good, Stamina }

#[derive(Clone, Copy, Default)]
struct Growth { value: i32, hits: i32, setup: bool }

// Only amount, hit, setup and cost grows leave the classified movement and
// scoring roots intact. In particular a move override is NOT another cost grow.
fn grow(g: &Cell, out: &mut Growth) -> Option<()> {
    let v = n(&g["value"]);
    match tail(s(&g["growType"])) {
        "LessonAdd" if v >= 0 => out.value = out.value.saturating_add(v),
        "LessonCountAdd" if v >= 0 => out.hits = out.hits.saturating_add(v),
        "LessonBuffAdd" | "AggressiveAdd" | "ReviewAdd" | "BlockAdd" | "FullPowerPointAdd" if v > 0 => out.setup = true,
        "CostAdd" | "CostReduce" | "CostPenetrateAdd" | "CostPenetrateReduce" |
        "CostReviewAdd" | "CostReviewReduce" | "CostLessonBuffAdd" | "CostLessonBuffReduce" |
        "CostFullPowerPointAdd" | "CostFullPowerPointReduce" | "CostAggressiveAdd" | "CostAggressiveReduce" |
        "CostParameterBuffAdd" | "CostParameterBuffReduce" | "CostParameterBuffMultiplePerTurnReduce" => (),
        _ => return None,
    }
    Some(())
}

#[derive(Clone, Copy)]
struct Profile { gauge: Gauge, growth: Growth, can_grow: bool }

fn profile(m: &Master, row: &Cell, resolved: &Cell, mods: &[&Cell]) -> Option<Profile> {
    let mut growth = Growth::default();
    // Structural rewrites (including additional roots) need a different program;
    // abstain rather than classify it as the unmodified Master face.
    for &g in mods { grow(g, &mut growth)?; }
    let mut gauge = None;
    for e in arr(&resolved["effects"]) {
        if b(&e["_produceExamTriggerId"]) { return None; }
        let score = match tail(s(&e["effectType"])) {
            "ExamLesson" | "ExamMultipleLessonBuffLesson" | "ExamLessonAddMultipleParameterBuff" => Gauge::Lesson,
            "ExamLessonFix" => Gauge::Fixed,
            "ExamLessonDependExamReview" => Gauge::Review,
            "ExamLessonDependBlock" => Gauge::Block,
            "ExamLessonDependExamCardPlayAggressive" => Gauge::Aggressive,
            "ExamLessonDependParameterBuff" => Gauge::Good,
            "ExamLessonDependStamina" => Gauge::Stamina,
            "ExamReview" | "ExamLessonBuff" | "ExamCardPlayAggressive" | "ExamFullPowerPoint" |
            "ExamBlock" | "ExamBlockFix" | "ExamBlockAddMultipleAggressive" | "ExamParameterBuff" |
            "ExamParameterBuffMultiplePerTurn" | "ExamConcentration" | "ExamPreservation" |
            "ExamFullPower" | "ExamEnthusiasticMultiple" | "ExamPlayableValueAdd" |
            "ExamStaminaRecoverFix" | "ExamStaminaConsumptionDown" | "ExamStaminaConsumptionDownFix" => {
                growth.setup = true; continue;
            }
            "ExamStaminaConsumptionAdd" => continue,
            _ => return None, // includes self-movement, timers, chains, searches and encores
        };
        if n(&e["effectValue1"]) <= 0 || gauge.is_some_and(|g| g != score) { return None; }
        gauge = Some(score);
    }
    let gauge = gauge?;
    let mut future = Growth::default();
    let status = s(&row["produceCardStatusEnchantId"]);
    if !status.is_empty() {
        let ench = m.enchant(status);
        let gs = arr(&ench["produceCardGrowEffectIds"]);
        if gs.is_empty() || !arr(&ench["produceExamEffectIds"]).is_empty() { return None; }
        for id in gs { grow(m.grow(s(id)), &mut future)?; }
    }
    Some(Profile { gauge, growth, can_grow: future.value > 0 || future.hits > 0 })
}

// Order doesn't identify a purchase; Master rebinds captured grow IDs as a multiset.
fn same_bag(a: &[Cell], z: &[Cell]) -> bool {
    a.len() == z.len() && (a == z || a.iter().all(|x| a.iter().filter(|y| *y == x).count() == z.iter().filter(|y| *y == x).count()))
}
struct Variant { count: i32, ids: Box<[Cell]>, profile: Profile }
struct Form { level: i32, base: Profile, variants: Vec<Variant> }
pub struct WindowCatalog {
    forms: HashMap<Arc<str>, Vec<Form>>,
    stable_subscriptions: std::collections::HashSet<Arc<str>>,
}

// A live public subscription can replay a Lost card or intercept departure.
// Do not inspect its private owner/trigger state to "prove" the card is safe.
fn stable_effect(m: &Master, id: &str, depth: usize) -> bool {
    let Some(e) = m.effect_view(id) else { return false; };
    if depth == 0 || !e.supported() { return false; }
    let row = e.as_row();
    match tail(e.ty()) {
        "ExamCardShuffleDeckLost" | "ExamStatusEnchantEncore" | "ExamStatusEnchant" => return false,
        "ExamCardMove" | "ExamForcePlayCardSearch" | "ExamForcePlayCardSearchWithCost" => {
            let search = m.search(s(&row["produceCardSearchId"]));
            if b(&search["isSelf"]) || !matches!(tail(s(&search["cardPositionType"])),
                "Deck" | "Grave" | "DeckGrave" | "Hold" | "RandomPool") { return false; }
        }
        "ExamAddGrowEffect" => {
            if !arr(&row["produceCardGrowEffectIds"]).iter()
                .all(|g| grow(m.grow(s(g)), &mut Growth::default()).is_some()) { return false; }
        }
        _ => (),
    }
    let child = s(&row["chainProduceExamEffectId"]);
    (child.is_empty() || stable_effect(m, child, depth - 1))
        && arr(&row["chainProduceExamEffectIds"]).iter().all(|c| stable_effect(m, s(c), depth - 1))
}

impl WindowCatalog {
    pub fn new(m: &Master) -> Self {
        let mut groups = HashMap::<Arc<str>, Vec<&Cell>>::new();
        for row in m.table("ProduceCard") {
            let Cell::String(id) = &row["id"] else { continue; };
            // Master's last duplicate row wins. Never accept its fallback to a different level.
            if !id.is_empty() && std::ptr::eq(row, m.card(id, n(&row["upgradeCount"]))) {
                groups.entry(id.clone()).or_default().push(row);
            }
        }
        let mut forms = HashMap::new();
        for (id, rows) in groups {
            let mut family = Vec::new();
            for &row in &rows {
                if !matches!(s(&row["playMovePositionType"]), "Lost" | "ProduceCardMovePositionType_Lost")
                    || b(&row["isEndTurnLost"]) || !arr(&row["moveProduceExamEffectIds"]).is_empty()
                    || !arr(&row["moveProduceExamTriggerIds"]).is_empty()
                    || !matches!(s(&row["moveEffectTriggerType"]), "" | "Unknown" | "ProduceCardMoveEffectTriggerType_Unknown")
                    || arr(&row["playEffects"]).iter().any(|p| b(&p["isOncePlayEffect"])) { continue; }
                let level = n(&row["upgradeCount"]);
                let resolved = m.card_effects(&id, level);
                if !arr(&resolved["unresolved"]).is_empty() { continue; }
                let Some(base) = profile(m, row, resolved, &[]) else { continue; };
                let mut variants = Vec::<Variant>::new();
                // A public purchase can originate on a different upgrade. Resolve it
                // to this exact level once, never allocate a customization on a menu.
                for &src in &rows {
                    for count in 1..=n(&src["maxCustomizeCount"]) {
                        let options = m.customization(&id, n(&src["upgradeCount"]), count, None);
                        for opt in arr(&options["options"]) {
                            let ids = arr(&opt["grows"]);
                            if ids.is_empty() || variants.iter().any(|v| v.count == count && same_bag(ids, &v.ids)) { continue; }
                            let names: Vec<_> = ids.iter().map(s).collect();
                            let Ok(Some(mapped)) = m.rebind_grows(&id, level, count, &names) else { continue; };
                            if mapped.is_empty() { continue; }
                            let mods: Vec<_> = mapped.into_iter().map(|g| m.grow(g)).collect();
                            if let Some(p) = profile(m, row, resolved, &mods) {
                                variants.push(Variant { count, ids: ids.into(), profile: p });
                            }
                        }
                    }
                }
                family.push(Form { level, base, variants });
            }
            if !family.is_empty() { forms.insert(id, family); }
        }
        let mut stable_subscriptions = std::collections::HashSet::new();
        for row in m.table("ProduceCardStatusEnchant").iter().chain(m.table("ProduceExamStatusEnchant")) {
            let Cell::String(id) = &row["id"] else { continue; };
            if std::ptr::eq(row, m.enchant(id))
                && arr(&row["produceExamEffectIds"]).iter().all(|e| stable_effect(m, s(e), 8))
                && arr(&row["produceCardGrowEffectIds"]).iter().all(|g| grow(m.grow(s(g)), &mut Growth::default()).is_some()) {
                stable_subscriptions.insert(id.clone());
            }
        }
        Self { forms, stable_subscriptions }
    }

    fn resolve(&self, board: &Engine, card: &Card) -> Option<Profile> {
        let level = card.upgrade_count();
        // Temporary support grants revert on departure. The public face does
        // not disclose provenance: abstain on upgraded faces when that rule is live.
        if level > 0 && !board.config.support_cards.is_empty() { return None; }
        let form = self.forms.get(card.id())?.iter().find(|f| f.level == level)?;
        let ids = card.captured_ids().unwrap_or_default();
        let mut p = if card.customize_count() == 0 && ids.is_empty() { form.base } else {
            form.variants.iter().find(|v| v.count == card.customize_count() && same_bag(ids, &v.ids))?.profile
        };
        // UIObs g lists these IDs together. Don't read private trigger counts,
        // contributor provenance, growth cache keys, or future enchant firings.
        for id in public_grows(card) { grow(board.master.grow(id), &mut p.growth)?; }
        Some(p)
    }

    /// Number of qualified legal arms, whether or not any preference is nonzero.
    pub fn apply(&self, board: &Engine, legal: &[i32], bids: &mut [f32], weights: &[f32; DIM]) -> usize {
        assert_eq!(bids.len(), legal.len());
        let enabled = weights.iter().all(|x| x.is_finite() && x.abs() <= CAP) && weights.iter().any(|&x| x != 0.);
        let mut eligible = 0;
        let mut menu = None;
        let mut cache: [Option<(&Card, f32)>; 8] = [None; 8];
        let mut used = 0;
        for (&a, bid) in legal.iter().zip(bids) {
            let Some(c) = arm(board, a) else { continue; };
            let Some(profile) = self.resolve(board, c) else { continue; };
            if eligible == 0 && board.enchantments.iter().map(|en| en.enchant_id())
                .any(|id| !id.is_empty() && !self.stable_subscriptions.contains(id)) { return 0; }
            eligible += 1;
            if !enabled { continue; }
            let delta = if let Some((_, d)) = cache[..used].iter().flatten().find(|(other, _)| same_face(c, other)) { *d } else {
                let menu = menu.get_or_insert_with(|| Menu::new(board, legal));
                let x = menu.features(board, legal, c, profile);
                let d = weights.iter().zip(x).map(|(w, v)| w * v).sum::<f32>().clamp(-CAP, CAP);
                if used < cache.len() { cache[used] = Some((c, d)); used += 1; }
                d
            };
            if delta != 0. { *bid += delta; }
        }
        eligible
    }
}

fn arm(b: &Engine, a: i32) -> Option<&Card> {
    usize::try_from(a).ok().and_then(|i| b.pools.hand.get(i)).map(|&c| b.card(c))
}
fn public_grows(c: &Card) -> impl Iterator<Item = &str> + Clone {
    c.dynamic_ids().iter().map(s).chain(c.added_grows().iter().map(|g| s(&g["growEffectId"])))
}
fn same_face(a: &Card, z: &Card) -> bool {
    a.id() == z.id() && a.upgrade_count() == z.upgrade_count() && a.customize_count() == z.customize_count()
        && same_bag(a.captured_ids().unwrap_or_default(), z.captured_ids().unwrap_or_default())
        && public_grows(a).eq(public_grows(z))
}

// P(no target in a uniform draw without replacement). Multiply along the
// smaller side, using the symmetry between drawing d slots and marking k slots.
fn miss(n: usize, k: usize, d: usize) -> f64 {
    let d = d.min(n);
    if d > n - k { return 0.; }
    let (short, long) = (k.min(d), k.max(d));
    (0..short).fold(1., |p, i| p * ((n - long - i) as f64 / (n - i) as f64))
}

struct Menu {
    left: i32, contrast: f32, draw: usize, per_turn: usize, recycle: bool, hand_discards: usize,
    multiplier: f32, slack: f32,
}
impl Menu {
    fn new(bd: &Engine, legal: &[i32]) -> Self {
        let left = bd.limit_turn.saturating_sub(bd.turn).max(0);
        let now = bd.permil_for_turn(bd.turn);
        // First highest *future* printed turn; the engine repeats the last
        // printed entry. With no future term there is no schedule contrast.
        let mut until = i32::from(left > 0);
        let mut peak = bd.permil_for_turn(bd.turn.saturating_add(until));
        let end = bd.limit_turn.min(bd.config.turn_permils.len() as i32);
        for t in bd.turn.saturating_add(2)..=end {
            let v = bd.permil_for_turn(t);
            if v > peak { until = t - bd.turn; peak = v; }
        }
        let contrast = (now as f32 - peak as f32) / (now.max(peak).max(1) as f32);
        let per_turn = if bd.config.no_draw { 0 } else {
            bd.draw_per_turn.saturating_sub(bd.status_value("drawDown")).clamp(0, bd.config.settings.hand_limit.max(0)) as usize
        };
        let hand_discards = bd.pools.hand.iter().filter(|&&c| {
            let card = bd.card(c);
            !b(&bd.master.card(card.id(), card.upgrade_count())["isEndTurnLost"])
        }).count();
        let actions = legal.iter().filter(|&&a| a >= 0).count().max(1);
        Self { left, contrast: contrast.clamp(-1., 1.), draw: per_turn.saturating_mul(until as usize), per_turn,
            recycle: bd.config.grave_recycle, hand_discards,
            multiplier: if bd.has("slump") { -1. } else { ((bd.parameter_multiplier() - 1000.) / 2000.).clamp(-1., 1.) },
            slack: (bd.remaining_plays().max(0) as f32 / actions as f32).min(1.) }
    }

    fn features(&self, bd: &Engine, legal: &[i32], c: &Card, p: Profile) -> [f32; DIM] {
        let count = |pile: &[usize]| pile.iter().filter(|&&h| same_face(c, bd.card(h))).count();
        let deck = &bd.pools.deck;
        let mut no_draw = 1.;
        if self.draw > 0 {
            no_draw = miss(deck.len(), count(deck), self.draw);
            if no_draw > 0. && self.recycle && self.draw > deck.len() {
                // Counterfactual: defer and discard this hand, then draw the
                // public allowance each turn. Prior full draws have also reached
                // grave when the first recycle occurs. Ignore plays, tutors,
                // generated cards, further cycles and future deal layers.
                let grave = &bd.pools.grave;
                let discarded_deck = deck.len() / self.per_turn * self.per_turn;
                no_draw *= miss(grave.len() + self.hand_discards + discarded_deck,
                    count(grave) + count(&bd.pools.hand), self.draw - deck.len());
            }
        }
        let duplicates = legal.iter().filter_map(|&a| arm(bd, a)).filter(|other| same_face(c, other)).count().saturating_sub(1);
        let gauge = match p.gauge {
            Gauge::Fixed => 0., Gauge::Lesson => bd.status_value("concentration") as f32 / 20.,
            Gauge::Review => bd.status_value("review") as f32 / 30., Gauge::Block => bd.block as f32 / 30.,
            Gauge::Aggressive => bd.status_value("enthusiastic") as f32 / 30.,
            Gauge::Good => bd.status_turns("parameterBuff") as f32 / 8.,
            Gauge::Stamina => bd.stamina as f32 / bd.max_stamina.max(1) as f32,
        };
        let urgent = 1. / (1. + self.left as f32);
        let g = p.growth;
        let progress = g.value as f32 / 30. + g.hits as f32 / 2.;
        [1., urgent, self.contrast, no_draw as f32, gauge.clamp(0., 1.), self.multiplier,
            self.slack, duplicates.min(2) as f32 / 2., if g.setup { 1. - urgent } else { 0. },
            (progress - if p.can_grow { 1. - urgent } else { 0. }).clamp(-1., 1.)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data;

    fn board() -> Engine {
        let mut t = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { t[name] = data!([]); }
        t["ProduceExamEffect"] = data!([
            {"id":"points","effectType":"ExamLesson","effectValue1":10},
            {"id":"setup","effectType":"ExamFullPowerPoint","effectValue1":3},
            {"id":"move","effectType":"ExamCardMove","movePositionType":"ProduceCardMovePositionType_Hand"}
        ]);
        t["ProduceCardGrowEffect"] = data!([
            {"id":"amount","effectType":"ProduceCardGrowEffectType_LessonAdd","value":6},
            {"id":"hits","effectType":"ProduceCardGrowEffectType_LessonCountAdd","value":1},
            {"id":"keep","effectType":"ProduceCardGrowEffectType_PlayMovePositionTypeChange","playMovePositionType":"ProduceCardMovePositionType_Hand"}
        ]);
        t["ProduceCardCustomize"] = data!([
            {"id":"path0","customizeCount":1,"produceCardGrowEffectIds":["amount"]},
            {"id":"path1","customizeCount":1,"produceCardGrowEffectIds":["hits"]},
            {"id":"keep_path","customizeCount":1,"produceCardGrowEffectIds":["keep"]}
        ]);
        t["ProduceCardStatusEnchant"] = data!([{"id":"mature","produceCardGrowEffectIds":["amount"]}]);
        t["ProduceExamStatusEnchant"] = data!([{"id":"reroute","produceExamTriggerId":"after","produceExamEffectIds":["move"]}]);
        t["ProduceExamTrigger"] = data!([{"id":"after","phaseTypes":["ProduceExamPhaseType_ExamCardPlayAfter"]}]);
        let scorer = |id: &str| data!({"id":id,"playMovePositionType":"ProduceCardMovePositionType_Lost",
            "isEndTurnLost":false,"playEffects":[{"produceExamEffectId":"points"}]});
        let mut vanilla = scorer("a");
        vanilla["maxCustomizeCount"] = 1.into();
        vanilla["produceCardCustomizeIds"] = data!(["path0","keep_path"]);
        let mut up = vanilla.clone(); up["upgradeCount"] = 1.into();
        up["produceCardCustomizeIds"] = data!(["path1","keep_path"]);
        let mut reusable = scorer("a"); reusable["upgradeCount"] = 2.into();
        reusable["playMovePositionType"] = "ProduceCardMovePositionType_Grave".into();
        let mut ephemeral = scorer("endLost"); ephemeral["isEndTurnLost"] = true.into();
        let mut moved = scorer("moved"); moved["playEffects"] = data!([{"produceExamEffectId":"points"},{"produceExamEffectId":"move"}]);
        let mut hooked = scorer("hooked"); hooked["moveProduceExamEffectIds"] = data!(["move"]);
        let mut missing = scorer("missing"); missing["playEffects"] = data!([{"produceExamEffectId":"points"},{"produceExamEffectId":"unresolved"}]);
        let mut mixed = scorer("hybrid"); mixed["playEffects"] = data!([{"produceExamEffectId":"points"},{"produceExamEffectId":"setup"}]);
        mixed["produceCardStatusEnchantId"] = "mature".into();
        t["ProduceCard"] = Cell::array(vec![vanilla, up, reusable, ephemeral, moved, hooked, missing, mixed]);
        let master = Master::from_pack(data!({"version":2,"rules":{"handLimit":5},"tables":t})).unwrap();
        let mut bd = Engine::empty(Arc::new(master), &mut data!({"turnPermils":[800,1000,1600]}));
        bd.turn = 1; bd.limit_turn = 3; bd.draw_per_turn = 1; bd.play_per_turn = 1;
        bd
    }

    #[test]
    fn exact_play_discard_and_customized_growth() {
        let mut bd = board();
        let cat = WindowCatalog::new(&bd.master);
        let cards = [
            data!({"id":"a"}), data!({"id":"a","upgradeCount":1,"customizeCount":1,"customizeGrowEffectIds":["amount"]}),
            data!({"id":"a","upgradeCount":2}), data!({"id":"a","upgradeCount":9}),
            data!({"id":"endLost"}), data!({"id":"moved"}), data!({"id":"hooked"}), data!({"id":"missing"}),
            data!({"id":"a","customizeCount":1,"customizeGrowEffectIds":["keep"]}), data!({"id":"a","customizeCount":1}),
            data!({"id":"a","dynamicGrowEffectIds":["unknown"]}), data!({"id":"a","dynamicGrowEffectIds":["keep"]}),
        ];
        for card in cards { let c = bd.add_card(card); bd.pools.hand.push(c); }
        let legal: Vec<i32> = (0..bd.pools.hand.len() as i32).collect();
        let mut bids = vec![0.; legal.len()]; let mut w = [0.; DIM]; w[9] = CAP;
        assert_eq!(cat.apply(&bd, &legal, &mut bids, &w), 2);
        // The level-zero captured amount rebinds to a hit on level one.
        assert_eq!(bids[1], CAP / 2.); assert!(bids.iter().skip(2).all(|v| *v == 0.));
        Arc::get_mut(&mut bd.config).unwrap().support_cards = vec![data!({})].into();
        assert_eq!(cat.apply(&bd, &legal, &mut bids, &w), 1);
        // The live movement grant has no public owner. Even the unupgraded
        // candidate must now abstain instead of guessing which copy it affects.
        assert!(bd.register_enchant("reroute", &data!({})).unwrap().is_some());
        assert_eq!(cat.apply(&bd, &legal, &mut bids, &w), 0);
    }

    #[test]
    fn draw_proxy_uses_unordered_faces_recycle_and_public_horizon() {
        let mut bd = board();
        let cat = WindowCatalog::new(&bd.master);
        for id in ["a","hybrid"] { let h = bd.add_card(data!({"id":id})); bd.pools.hand.push(h); }
        for id in ["hybrid","a","hybrid","hybrid"] { let h = bd.add_card(data!({"id":id})); bd.pools.deck.push(h); }
        let mut w = [0.; DIM]; w[3] = CAP;
        let score = |b: &Engine| {
            let mut bids = [0., 0.]; assert_eq!(cat.apply(b, &[0,-1], &mut bids, &w), 1); bids[0]
        };
        // Two chances out of four by the first peak; the unplayed copy is
        // unavailable until grave recycle. Neither deck order nor RNG matters.
        assert_eq!(score(&bd), CAP / 2.);
        bd.pools.deck.reverse(); bd.rng ^= 4319;
        assert_eq!(score(&bd), CAP / 2.);
        bd.pools.deck.clear();
        let h = bd.add_card(data!({"id":"hybrid"})); bd.pools.deck.push(h);
        let h = bd.add_card(data!({"id":"hybrid"})); bd.pools.grave.push(h);
        // First draw is a miss. At turn three recycle the two cards currently
        // in hand, the existing grave card and the card drawn at turn two.
        assert_eq!(score(&bd), CAP * 0.75);
        Arc::get_mut(&mut bd.config).unwrap().grave_recycle = false;
        assert_eq!(score(&bd), CAP);
        bd.turn = bd.limit_turn;
        assert_eq!(score(&bd), CAP);
    }

    #[test]
    fn bounded_public_preference_and_bit_exact_zero() {
        let mut bd = board();
        for id in ["a","hybrid","a"] { let h = bd.add_card(data!({"id":id})); bd.pools.hand.push(h); }
        let cat = WindowCatalog::new(&bd.master);
        let legal = [-2, 0, -1, 1, 2];
        let before = [f32::from_bits(0x7fc0abcd), -0., 0., 0., -0.];
        for w in [[0.; DIM], [f32::NAN; DIM], [CAP + 0.01; DIM]] {
            let mut bids = before; assert_eq!(cat.apply(&bd, &legal, &mut bids, &w), 3);
            assert_eq!(bids.map(f32::to_bits), before.map(f32::to_bits));
        }
        let mut w = [0.; DIM]; w[7] = CAP; w[8] = CAP;
        let mut bids = [0.; 5]; cat.apply(&bd, &legal, &mut bids, &w);
        assert_eq!(bids[0], 0.); assert_eq!(bids[2], 0.);
        assert_eq!(bids[1], CAP / 2.); assert_eq!(bids[4], bids[1]);
        assert!(bids[3] > bids[1]); // hybrid gets its early setup preference
        let mut swapped = [0.; 5]; cat.apply(&bd, &[2,1,-1,0,-2], &mut swapped, &w);
        swapped.reverse(); assert_eq!(swapped, bids);
        let mut sat = [0.; 1]; cat.apply(&bd, &[0], &mut sat, &[CAP; DIM]);
        assert_eq!(sat, [CAP]);
    }
}
