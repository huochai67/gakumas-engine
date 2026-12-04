//! Proposals over remaining physical charges. Calendars bias, never force, actions.
//! A bundle holds several charges for one hand; available plays, hand room and repeat
//! consumption determine whether the proposal prefers spending or playing the next card.
use super::{adapt, playout_with_bias, sample_u32, BestLine, Engine, Instant, PolicyMap, SearchStats};
use crate::tail;

const MAX: usize = 8;
const DRAW: u8 = 1;
const PLAY: u8 = 2;
const REPEAT: u8 = 4;
const SCORE: u8 = 8;

fn role(ty: &str) -> u8 {
    match tail(ty) {
        "ExamCardDraw" => DRAW,
        "ExamPlayableValueAdd" => PLAY,
        "ExamCardSearchEffectPlayCountBuff"
        | "ExamLessonValueMultiple"
        | "ExamParameterBuffMultiple" => REPEAT,
        "ExamLesson" | "ExamLessonFix" | "ExamLessonDependBlock" | "ExamLessonDependExamReview"
        | "ExamLessonDependExamCardPlayAggressive" | "ExamLessonDependParameterBuff"
        | "ExamLessonDependStamina" | "ExamMultipleLessonBuffLesson" | "ExamLessonAddMultipleParameterBuff"
        | "ExamForcePlayCardSearch" | "ExamForcePlayCardSearchWithCost" => SCORE,
        _ => 0,
    }
}

fn card_role(b: &Engine, slot: usize) -> u8 {
    let Some(&cid) = b.pools.hand.get(slot) else { return 0; };
    let c = b.card(cid);
    b.master.card_effect_views(c.id(), c.upgrade_count()).fold(0, |r, e| r | role(e.ty()))
}

#[derive(Clone, Copy)]
pub(super) struct Timing {
    ends: [u8; MAX],
    due: [i32; MAX],
    roles: [u8; MAX],
    window: Option<i32>,
    len: usize,
    slots: usize,
    first: i32,
    last: i32,
}
fn index(rng: &mut u32, n: usize) -> usize { ((u64::from(sample_u32(rng)) * n as u64) >> 32) as usize }

impl Timing {
    pub(super) fn new(b: &Engine) -> Option<Self> {
        if b.limit_turn - b.turn < 3 || b.drinks.len() > MAX { return None; }
        let mut t = Self { ends: [0; MAX], due: [i32::MAX; MAX], roles: [0; MAX], window: None, len: 0,
            slots: b.drinks.len(), first: b.turn, last: b.limit_turn };
        for (i,d) in b.drinks.iter().enumerate() {
            t.len += d.uses.max(0) as usize;
            if t.len > MAX { return None; }
            t.ends[i] = t.len as u8;
        }
        (t.len > 0).then_some(t)
    }
    #[inline]
    fn use_at(&self, b: &Engine, action: i32) -> Option<usize> {
        if action >= -1 { return None; }
        let slot = (-2 - action) as usize;
        if slot >= self.slots { return None; }
        let end = usize::from(self.ends[slot]);
        let start = if slot == 0 { 0 } else { usize::from(self.ends[slot-1]) };
        let left = b.drinks[slot].uses;
        (left > 0 && (left as usize) <= end - start).then(|| end - left as usize)
    }
    pub(super) fn note(&mut self, b: &Engine, action: i32) {
        if let Some(i) = self.use_at(b, action) { self.due[i] = b.turn; }
    }
    #[inline]
    pub(super) fn bias(&self, b: &Engine, action: i32) -> f32 {
        if let Some(i) = self.use_at(b, action) {
            if b.turn < self.due[i] { return -9.0; }
            if b.turn > self.due[i] { return 0.0; }
            if self.window != Some(b.turn) { return 2.0; }
            let r = self.roles[i];
            if r & DRAW != 0 {
                // In particular don't fire the next copy into the slots the first copy filled.
                if b.pools.hand.len() >= b.config.settings.hand_limit.max(0) as usize
                    || (b.pools.deck.is_empty() && (!b.config.grave_recycle || b.pools.grave.is_empty())) {
                    return -4.0;
                }
            }
            if r & REPEAT != 0 && (b.pools.hand.is_empty() || b.has("effectPlayCountBuff")) {
                return -3.0;
            }
            if r & PLAY != 0 && b.remaining_plays() > 1 { return 0.25; }
            return 3.25;
        }
        if self.window != Some(b.turn) || action < 0 { return 0.0; }
        let r = card_role(b, action as usize);
        if r & PLAY != 0 && b.remaining_plays() <= 1 { 2.25 }
        else if r & SCORE != 0 && b.has("effectPlayCountBuff") { 2.5 }
        else if r & DRAW != 0 && b.remaining_plays() > 1 { 1.5 }
        else { 0.0 }
    }
    fn order_uses(&mut self) {
        let mut start = 0;
        for &end in &self.ends[..self.slots] {
            let end = usize::from(end);
            self.due[start..end].sort_unstable();
            start = end;
        }
    }
    pub(super) fn spread(&mut self, rng: &mut u32) {
        self.window = None;
        let span = (self.last - self.first + 1) as usize;
        for i in 0..self.len {
            self.due[i] = self.first + ((i * span + index(rng, span)) / self.len) as i32;
        }
        for i in (1..self.len).rev() { self.due.swap(i, index(rng, i + 1)); }
        self.order_uses();
    }
    pub(super) fn retime(&mut self, rng: &mut u32) {
        self.window = None;
        let a = index(rng, self.len);
        if self.len > 1 && sample_u32(rng) & 1 == 0 {
            let b = (a + 1 + index(rng, self.len - 1)) % self.len;
            self.due.swap(a, b);
        } else {
            self.due[a] = self.first + index(rng, (self.last - self.first + 1) as usize) as i32;
        }
        self.order_uses();
    }

    /// A verified prefix may be reused only up to the proposed hand and only
    /// while it leaves every reserved charge available for its new date.
    pub(super) fn keep_prefix(&self, b: &Engine, action: i32) -> bool {
        self.window.is_some_and(|t| b.turn < t)
            && self.use_at(b, action).is_none_or(|i| self.due[i] <= b.turn)
    }

    /// The calendar for nonmembers is inherited or stratified. Choose charges, not
    /// slots; bias toward complementary functions without requiring a known effect.
    pub(super) fn bundle(&mut self, root: &Engine, guide: &[Engine], rng: &mut u32) -> Option<i32> {
        if self.len < 2 { return None; }
        let span = (self.last - self.first + 1) as usize;
        let mut turn = self.first + index(rng, span) as i32;
        if index(rng, 4) != 0 {
            let other = self.first + index(rng, span) as i32;
            let opportunity = |t| {
                let start = guide.partition_point(|b| b.turn < t);
                let states = &guide[start..];
                let mut weight = 2;
                if let Some(b) = states.first().filter(|b| b.turn == t) {
                    // A previously reachable hand and the length of its actual chain
                    // are evidence for a date, not a promise the new hand is identical.
                    let hand = (0..b.pools.hand.len()).fold(0, |r, i| r | card_role(b, i));
                    weight += (hand & (DRAW | PLAY) != 0) as i64 + (hand & SCORE != 0) as i64
                        + states.partition_point(|b| b.turn == t).min(5) as i64;
                }
                weight * i64::from(root.permil_for_turn(t).max(1))
            };
            if opportunity(other) > opportunity(turn) { turn = other; }
        }
        let mut start = 0;
        for (i, d) in root.drinks.iter().enumerate() {
            let end = usize::from(self.ends[i]);
            if end != start {
                let r = root.master.consumable_effect_views(d.id(), true).fold(0, |r, e| r | role(e.ty()));
                self.roles[start..end].fill(r);
            }
            start = end;
        }
        let size = 2 + index(rng, self.len - 1);
        let mut selected = 0u16;
        let mut covered = 0;
        for _ in 0..size {
            let mut total = 0;
            let mut chosen = 0;
            for i in 0..self.len {
                if selected & (1 << i) != 0 { continue; }
                let w = 1 + 2 * usize::from(self.roles[i] & !covered != 0);
                total += w;
                if index(rng, total) < w { chosen = i; }
            }
            selected |= 1 << chosen;
            covered |= self.roles[chosen];
        }
        for i in 0..self.len {
            if selected & (1 << i) != 0 { self.due[i] = turn; }
            else if index(rng, 4) == 0 { self.due[i] = i32::MAX; }
        }
        self.order_uses();
        self.window = Some(turn);
        Some(turn)
    }

    /// Resample competing *chains* on one reachable hand. Replay the setup once;
    /// a different card before the second drink can change the entire downstream hand.
    /// No estimate of a partially executed turn competes with a terminal score.
    pub(super) fn refine(&self, root: &Engine, best: &mut BestLine, policy: &mut PolicyMap,
        rng: &mut u32, stats: &mut SearchStats, cap: usize, deadline: Instant) {
        let Some(turn) = self.window else { return; };
        if best.commands.is_empty() || Instant::now() >= deadline { return; }
        let mut b = root.clone();
        b.select_live = false;
        let mut within = index(rng, 3);
        let mut cut = 0;
        for c in &best.commands {
            if b.turn > turn || Instant::now() >= deadline { return; }
            if b.turn == turn {
                // A nonempty prefix preserves the filtered root and its exact Select.
                if within == 0 && cut != 0 { break; }
                within = within.saturating_sub(1);
            }
            if b.step_with_selects(c.action, c.selects.clone()).is_err() { return; }
            cut += 1;
        }
        if cut == 0 || cut == best.commands.len() || b.turn != turn { return; }
        let mut tail = BestLine::empty(-1);
        for _ in 0..8 {
            if Instant::now() >= deadline { break; }
            let line = playout_with_bias::<false>(&b, policy, rng, None, 1.0, stats, |b,a| self.bias(b,a));
            if line.rank > tail.rank && cut + line.commands.len() <= cap { tail = line; }
            if !tail.seq.is_empty() { adapt(policy, &tail.seq, 0.9); }
        }
        if tail.rank > best.rank {
            best.rank = tail.rank;
            best.commands.truncate(cut);
            best.commands.append(&mut tail.commands);
            // This result is handed directly to strict replay, not policy adaptation.
            best.seq = Default::default();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{data, master_pack::REQUIRED_TABLES, Drink, Master};
    use std::sync::Arc;

    #[test]
    fn spending_one_identical_bottle_does_not_release_its_later_copy() {
        let mut tables = data!({});
        for &name in REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceDrink"] = data!([{"id":"boost","produceDrinkEffectIds":["gain"]}]);
        tables["ProduceExamEffect"] = data!([{"id":"gain","effectType":"ExamLesson","effectValue1":7,"effectCount":1}]);
        let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
        let mut b = Engine::empty(master, &mut data!({}));
        b.turn = 2; b.limit_turn = 9;
        b.drinks.push(Drink::new(data!("boost")).unwrap());
        b.drinks[0].uses = 2;
        let mut dates = Timing::new(&b).unwrap();
        dates.note(&b, -2);
        assert!(dates.bias(&b, -2) > 0.0);
        b.step_with_selects(-2, Vec::new()).unwrap();
        b.turn = 8;
        dates.note(&b, -2);
        assert!(dates.bias(&b, -2) > 0.0);
        b.turn = 2;
        assert!(dates.bias(&b, -2) < 0.0);
        assert_eq!(dates.bias(&b, -1), 0.0);
    }

    #[test]
    fn bundled_draws_interleave_with_a_free_play_at_hand_capacity() {
        let mut tables = data!({});
        for &name in REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceDrink"] = data!([{"id":"draw","produceDrinkEffectIds":["draw"]}]);
        tables["ProduceExamEffect"] = data!([
            {"id":"draw","effectType":"ExamCardDraw","effectValue1":1,"effectCount":1},
            {"id":"again","effectType":"ExamPlayableValueAdd","effectCount":1},
            {"id":"gain","effectType":"ExamLesson","effectValue1":10,"effectCount":1}
        ]);
        tables["ProduceCard"] = data!([
            {"id":"chain","upgradeCount":0,"playEffects":[{"produceExamEffectId":"again"},{"produceExamEffectId":"gain"}]}
        ]);
        let master = Master::from_pack(data!({"version":2,"rules":{"handLimit":2},"tables":tables})).unwrap();
        let mut b = Engine::empty(Arc::new(master), &mut data!({}));
        b.turn = 1; b.limit_turn = 8; b.play_per_turn = 1; b.stamina = 30; b.max_stamina = 30;
        b.drinks.push(Drink::new(data!("draw")).unwrap());
        b.drinks[0].uses = 2;
        for i in 0..3 {
            let c = b.add_card(data!({"id":"chain","upgradeCount":0}));
            if i == 0 { b.pools.hand.push(c); } else { b.pools.deck.push(c); }
        }
        let mut dates = Timing::new(&b).unwrap();
        let when = dates.bundle(&b, &[], &mut 0x8000_0000).unwrap();
        assert!(when > b.turn);
        assert!(dates.bias(&b, -2) < dates.bias(&b, 0));
        b.turn = when;
        // Spending both at once loses the second draw. Test the modal path through
        // the real sampler, legal menu and executor, not a schedule's internal dates.
        let mut waste = b.clone();
        waste.step_with_selects(-2, Vec::new()).unwrap();
        waste.step_with_selects(-2, Vec::new()).unwrap();
        assert_eq!(waste.pools.deck.len(), 1);
        let stats = &mut SearchStats { rollouts: 0, steps: 0 };
        let line = playout_with_bias::<false>(&b, &PolicyMap::default(), &mut 17, None, 100.0, stats,
            |state, action| dates.bias(state, action));
        let mut actions = Vec::new();
        for c in line.commands {
            if b.turn != when || c.action == -1 { break; }
            actions.push(c.action);
            b.step_with_selects(c.action, c.selects).unwrap();
        }
        assert_eq!(actions.len(), 5);
        assert!(actions[0] == -2 && actions[1] >= 0 && actions[2] == -2);
        assert!(actions[3..].iter().all(|&a| a >= 0));
        assert!(b.pools.deck.is_empty());
        assert_eq!(b.drinks[0].uses, 0);
    }
}
