//! Proposals over remaining physical charges. Calendars bias, never force, actions.
//! A bundle holds several charges for one hand; available plays, hand room and repeat
//! consumption determine whether the proposal prefers spending or playing the next card.
use super::{
    adapt, adapt_fast, playout_fast_with_extra, playout_with_bias, sample_u32, to_strict_sim,
    BestLine, FastPlayoutScratch, Instant, LiveSim, PolicyMap, PortfolioFastPolicy, SearchStats,
};

const MAX: usize = 8;
const DRAW: u8 = 1;
const PLAY: u8 = 2;
const REPEAT: u8 = 4;
const SCORE: u8 = 8;

#[inline]
fn card_role(b: &LiveSim, slot: usize) -> u8 {
    b.hand_card_role(slot)
}

// Soft tempo prior for a subset of open-search restarts. Preserve a neutral lane:
// a draw can spoil a known deck order and spending the last play can be optimal.
pub(super) fn tempo_bias(b: &LiveSim, action: i32) -> f32 {
    if action < 0 {
        return 0.0;
    }
    let role = card_role(b, action as usize);
    let mut bonus = 0.0;
    if role & PLAY != 0 {
        bonus += if b.hand_len() > 1 || role & DRAW != 0 { 1.8 } else { 0.4 };
    }
    if role & DRAW != 0 && (b.remaining_plays() > 1 || role & PLAY != 0) {
        bonus += 0.65;
    }
    if role & SCORE != 0 && b.nn_has_layer(crate::status::Kind::effectPlayCountBuff) {
        bonus += 0.9;
    }
    bonus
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
    pub(super) fn new(b: &LiveSim) -> Option<Self> {
        let nd = b.drinks_len();
        if b.limit_turn() - b.turn() < 3 || nd > MAX { return None; }
        let mut t = Self { ends: [0; MAX], due: [i32::MAX; MAX], roles: [0; MAX], window: None, len: 0,
            slots: nd, first: b.turn(), last: b.limit_turn() };
        for i in 0..nd {
            t.len += b.drink_uses(i).max(0) as usize;
            if t.len > MAX { return None; }
            t.ends[i] = t.len as u8;
        }
        (t.len > 0).then_some(t)
    }
    #[inline]
    fn use_at(&self, b: &LiveSim, action: i32) -> Option<usize> {
        if action >= -1 { return None; }
        let slot = (-2 - action) as usize;
        if slot >= self.slots { return None; }
        let end = usize::from(self.ends[slot]);
        let start = if slot == 0 { 0 } else { usize::from(self.ends[slot-1]) };
        let left = b.drink_uses(slot);
        (left > 0 && (left as usize) <= end - start).then(|| end - left as usize)
    }
    pub(super) fn note(&mut self, b: &LiveSim, action: i32) {
        if let Some(i) = self.use_at(b, action) { self.due[i] = b.turn(); }
    }
    #[inline]
    pub(super) fn bias(&self, b: &LiveSim, action: i32) -> f32 {
        let turn = b.turn();
        if let Some(i) = self.use_at(b, action) {
            if turn < self.due[i] { return -9.0; }
            if turn > self.due[i] { return 0.0; }
            if self.window != Some(turn) { return 2.0; }
            let r = self.roles[i];
            if r & DRAW != 0 {
                if b.hand_len() >= b.hand_limit().max(0) as usize
                    || (b.deck_len() == 0 && (!b.grave_recycle() || b.grave_len() == 0)) {
                    return -4.0;
                }
            }
            if r & REPEAT != 0 && (b.hand_len() == 0 || b.nn_has_layer(crate::status::Kind::effectPlayCountBuff)) {
                return -3.0;
            }
            if r & PLAY != 0 && b.remaining_plays() > 1 { return 0.25; }
            return 3.25;
        }
        if self.window != Some(turn) || action < 0 { return 0.0; }
        let r = card_role(b, action as usize);
        if r & PLAY != 0 && b.remaining_plays() <= 1 { 2.25 }
        else if r & SCORE != 0 && b.nn_has_layer(crate::status::Kind::effectPlayCountBuff) { 2.5 }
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
    pub(super) fn keep_prefix(&self, b: &LiveSim, action: i32) -> bool {
        let turn = b.turn();
        self.window.is_some_and(|t| turn < t)
            && self.use_at(b, action).is_none_or(|i| self.due[i] <= turn)
    }

    pub(super) fn bundle(&mut self, root: &LiveSim, guide: &[LiveSim], rng: &mut u32) -> Option<i32> {
        if self.len < 2 { return None; }
        let span = (self.last - self.first + 1) as usize;
        let mut turn = self.first + index(rng, span) as i32;
        if index(rng, 4) != 0 {
            let other = self.first + index(rng, span) as i32;
            let opportunity = |t| {
                let start = guide.partition_point(|b| b.turn() < t);
                let states = &guide[start..];
                let mut weight = 2;
                if let Some(b) = states.first().filter(|b| b.turn() == t) {
                    let hand = (0..b.hand_len()).fold(0, |r, i| r | card_role(b, i));
                    weight += (hand & (DRAW | PLAY) != 0) as i64 + (hand & SCORE != 0) as i64
                        + states.partition_point(|b| b.turn() == t).min(5) as i64;
                }
                weight * i64::from(root.nn_permil_for_turn(t).max(1))
            };
            if opportunity(other) > opportunity(turn) { turn = other; }
        }
        let mut start = 0;
        for i in 0..self.slots {
            let end = usize::from(self.ends[i]);
            if end != start {
                let r = root.drink_role(i);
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

    #[allow(clippy::too_many_arguments)]
    pub(super) fn refine_fast(&self, root: &LiveSim, best: &mut BestLine, policy: &mut PortfolioFastPolicy,
        scratch: &mut FastPlayoutScratch, rng: &mut u32, stats: &mut SearchStats, cap: usize, deadline: Instant) {
        let Some(turn) = self.window else { return; };
        if best.commands.is_empty() || Instant::now() >= deadline { return; }
        let mut b = to_strict_sim(root, false);
        let mut within = index(rng, 3);
        let mut cut = 0;
        for c in &best.commands {
            if b.turn() > turn || Instant::now() >= deadline { return; }
            if b.turn() == turn {
                if within == 0 && cut != 0 { break; }
                within = within.saturating_sub(1);
            }
            if b.step_with_selects(c.action, c.selects.clone()).is_err() { return; }
            cut += 1;
        }
        if cut == 0 || cut == best.commands.len() || b.turn() != turn { return; }
        let live_b = b.clone_with_selector(super::live_selector(false));
        let mut tail = BestLine::empty(-1);
        for _ in 0..8 {
            if Instant::now() >= deadline { break; }
            if let Some((rank, first_act)) = playout_fast_with_extra::<0>(
                &live_b, policy, rng, None, 1.0, |b, a| self.bias(b, a), stats, scratch,
            ) {
                if rank > tail.rank && cut + scratch.commands.len() <= cap {
                    tail.copy_from_scratch(rank, first_act, scratch);
                }
            }
            if !tail.seq.is_empty() { adapt_fast(policy, &tail.seq, 0.9); }
        }
        if tail.rank > best.rank {
            best.rank = tail.rank;
            best.commands.truncate(cut);
            best.commands.append(&mut tail.commands);
            best.seq = Default::default();
        }
    }

    #[allow(dead_code)]
    pub(super) fn refine(&self, root: &LiveSim, best: &mut BestLine, policy: &mut PolicyMap,
        rng: &mut u32, stats: &mut SearchStats, cap: usize, deadline: Instant) {
        let Some(turn) = self.window else { return; };
        if best.commands.is_empty() || Instant::now() >= deadline { return; }
        let mut b = to_strict_sim(root, false);
        let mut within = index(rng, 3);
        let mut cut = 0;
        for c in &best.commands {
            if b.turn() > turn || Instant::now() >= deadline { return; }
            if b.turn() == turn {
                if within == 0 && cut != 0 { break; }
                within = within.saturating_sub(1);
            }
            if b.step_with_selects(c.action, c.selects.clone()).is_err() { return; }
            cut += 1;
        }
        if cut == 0 || cut == best.commands.len() || b.turn() != turn { return; }
        let live_b = b.clone_with_selector(super::live_selector(false));
        let mut tail = BestLine::empty(-1);
        for _ in 0..8 {
            if Instant::now() >= deadline { break; }
            let line = playout_with_bias::<false>(&live_b, policy, rng, None, 1.0, stats, |b,a| self.bias(b,a));
            if line.rank > tail.rank && cut + line.commands.len() <= cap { tail = line; }
            if !tail.seq.is_empty() { adapt(policy, &tail.seq, 0.9); }
        }
        if tail.rank > best.rank {
            best.rank = tail.rank;
            best.commands.truncate(cut);
            best.commands.append(&mut tail.commands);
            best.seq = Default::default();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{data, master_pack::REQUIRED_TABLES, Drink, Engine, Master};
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
        let sb = super::super::to_live_sim(&b).unwrap();
        let mut dates = Timing::new(&sb).unwrap();
        dates.note(&sb, -2);
        assert!(dates.bias(&sb, -2) > 0.0);
        b.step_with_selects(-2, Vec::new()).unwrap();
        b.turn = 8;
        let sb8 = super::super::to_live_sim(&b).unwrap();
        dates.note(&sb8, -2);
        assert!(dates.bias(&sb8, -2) > 0.0);
        b.turn = 2;
        let sb2 = super::super::to_live_sim(&b).unwrap();
        assert!(dates.bias(&sb2, -2) < 0.0);
        assert_eq!(dates.bias(&sb2, -1), 0.0);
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
        let sb = super::super::to_live_sim(&b).unwrap();
        let mut dates = Timing::new(&sb).unwrap();
        let when = dates.bundle(&sb, &[], &mut 0x8000_0000).unwrap();
        assert!(when > b.turn);
        assert!(dates.bias(&sb, -2) < dates.bias(&sb, 0));
        b.turn = when;
        // Spending both at once loses the second draw. Test the modal path through
        // the real sampler, legal menu and executor, not a schedule's internal dates.
        let mut waste = b.clone();
        waste.step_with_selects(-2, Vec::new()).unwrap();
        waste.step_with_selects(-2, Vec::new()).unwrap();
        assert_eq!(waste.pools.deck.len(), 1);
        let sb_when = super::super::to_live_sim(&b).unwrap();
        let stats = &mut SearchStats { rollouts: 0, steps: 0 };
        let line = playout_with_bias::<false>(&sb_when, &PolicyMap::default(), &mut 17, None, 100.0, stats,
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
