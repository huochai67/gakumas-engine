//! A policy over public uses, not physical slots. The ordinal at a future screen
//! is the number of copies of that face already spent, including any forced root.
use super::sample_u32;
use crate::{nn::NnVocab, Engine};

const MAX: usize = 6;
const INITIAL: usize = 20;
const REFINED: usize = 16;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
enum Mode { Free, Reserve, Commit }
use Mode::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Release { face: u16, due: i32, mode: Mode, priority: u8 }
const EMPTY: Release = Release { face: 0, due: 0, mode: Free, priority: 0 };

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Calendar { entries: [Release; MAX], len: u8 }

impl Calendar {
    fn entries(&self) -> &[Release] { &self.entries[..usize::from(self.len)] }

    pub(super) fn describe(&self) -> Vec<(u16, u8, i32, u8, u8)> {
        let mut previous = 0;
        let mut ordinal = 0;
        self.entries().iter().map(|r| {
            if previous != r.face { previous = r.face; ordinal = 0; }
            let row = (r.face, ordinal, r.due, r.mode as u8, r.priority);
            ordinal += 1;
            row
        }).collect()
    }

    pub(super) fn live(&self, v: &NnVocab, b: &Engine) -> bool {
        b.drinks.iter().any(|d| d.uses > 0 && {
            let face = v.drink_idx(d.id());
            let entries = self.entries();
            let Some(last) = entries.iter().rposition(|r| r.face == face && r.mode != Free) else { return false };
            let trailing_free = entries[last + 1..].iter().take_while(|r| r.face == face).count() as i32;
            // Usually the final use is scheduled. Count duplicate physical
            // slots only when they could move us past the unscheduled suffix.
            d.uses > trailing_free || b.drinks.iter().filter(|s| s.uses > 0 && s.id() == d.id())
                .fold(0i32, |n, s| n.saturating_add(s.uses)) > trailing_free
        })
    }

    // Cache one cursor per face per screen. Count the whole public stock, not
    // just menu entries: a drink can be temporarily ineligible without being spent.
    fn release(&self, v: &NnVocab, b: &Engine, slot: usize, cursors: &mut [u8; MAX]) -> Option<Release> {
        let d = b.drinks.get(slot)?;
        if d.uses <= 0 { return None; }
        let id = d.id();
        let face = v.drink_idx(id);
        let last = self.entries().iter().rposition(|r| r.face == face)?;
        if cursors[last] == u8::MAX {
            let left = b.drinks.iter().filter(|s| s.uses > 0 && s.id() == id)
                .fold(0i32, |n, s| n.saturating_add(s.uses));
            // Extra copies not present at the root make the ordinal ambiguous.
            cursors[last] = (last + 1).checked_sub(left as usize)
                .filter(|&i| self.entries[i].face == face).map_or(MAX as u8, |i| i as u8);
        }
        self.entries().get(usize::from(cursors[last])).copied()
    }

    pub(super) fn act(&self, v: &NnVocab, b: &Engine, legal: &[i32], scores: &[f32], nominal: i32) -> i32 {
        let mut cursors = [u8::MAX; MAX];
        let mut force = None;
        let mut best = None;
        let mut keep = false;
        let mut nominal_legal = false;
        for (i, &a) in legal.iter().enumerate() {
            nominal_legal |= a == nominal;
            if a < -1 {
                let slot = (-2_i64 - i64::from(a)) as usize;
                if let Some(r) = self.release(v, b, slot, &mut cursors) {
                    if r.mode != Free && b.turn < r.due { continue; }
                    if r.mode == Commit {
                        let key = (r.due, r.priority);
                        if force.is_none_or(|(k, _)| key < k) { force = Some((key, a)); }
                    }
                }
            }
            keep |= a == nominal;
            let bid = scores.get(i).copied().filter(|s| s.is_finite()).unwrap_or(f32::NEG_INFINITY);
            if best.is_none_or(|(s, _)| bid > s) { best = Some((bid, a)); }
        }
        if let Some((_, a)) = force { return a; }
        if keep { return nominal; }
        if let Some((_, a)) = best { return a; }
        // All legal actions held: the calendar must not obstruct play.
        if nominal_legal { nominal } else { legal.first().copied().unwrap_or(nominal) }
    }
}

pub(super) struct Space { base: Calendar, first: i32, middle: i32, peak: i32, last: i32 }

fn pick(rng: &mut u32, n: usize) -> usize { sample_u32(rng) as usize % n }

impl Space {
    pub(super) fn new(v: &NnVocab, b: &Engine) -> Option<Self> {
        // Zero is UNK. A vocabulary too big for its u16 IDs can alias faces.
        if v.n_drinks > usize::from(u16::MAX) + 1 { return None; }
        let first = b.turn.max(1);
        let last = b.limit_turn;
        if last < first { return None; }
        let mut base = Calendar { entries: [EMPTY; MAX], len: 0 };
        for d in b.drinks.iter().filter(|d| d.uses > 0) {
            let start = usize::from(base.len);
            let count = d.uses as usize;
            let face = v.drink_idx(d.id());
            if count > MAX - start || face == 0 || usize::from(face) >= v.n_drinks { return None; }
            base.entries[start..start + count].fill(Release { face, due: first, ..EMPTY });
            base.len += count as u8;
        }
        if base.len < 2 { return None; }
        base.entries[..usize::from(base.len)].sort_unstable_by_key(|r| r.face);
        let middle = first + (last - first) / 2;
        // Prefer the middle of the remaining horizon on a flat schedule. Past
        // the finite public table the last multiplier repeats indefinitely.
        let mut peak = middle;
        let end = last.min(i32::try_from(b.config.turn_permils.len()).unwrap_or(i32::MAX));
        let key = |t: i32| (b.permil_for_turn(t), std::cmp::Reverse(t.abs_diff(middle)));
        let mut high = key(peak);
        for t in first..=end {
            let k = key(t);
            if k > high { peak = t; high = k; }
        }
        Some(Self { base, first, middle, peak, last })
    }

    fn shifted(&self, t: i32, by: i32) -> i32 { t.saturating_add(by).clamp(self.first, self.last) }

    // Canonicalize inactive dates and unused ordering degrees of freedom so a
    // tiny tournament doesn't pay for many copies of the same baseline.
    fn add(&self, out: &mut Vec<Calendar>, mut c: Calendar) {
        let n = usize::from(c.len);
        let mut order = [0usize; MAX];
        let mut commits = 0;
        for (i, r) in c.entries[..n].iter_mut().enumerate() {
            if r.mode == Reserve && r.due == self.first { r.mode = Free; }
            if r.mode == Free { r.due = self.first; }
            if r.mode != Commit { r.priority = 0; } else { order[commits] = i; commits += 1; }
        }
        if !c.entries().iter().any(|r| r.mode != Free) { return; }
        order[..commits].sort_unstable_by_key(|&i| (c.entries[i].due, c.entries[i].priority, i));
        for (k, &i) in order[..commits].iter().enumerate() {
            // Priorities only break equal dates; successive ordinals of a
            // single face can never compete on one screen.
            let peers = &order[..commits];
            c.entries[i].priority = if peers.iter().any(|&j| c.entries[j].due == c.entries[i].due
                && c.entries[j].face != c.entries[i].face) {
                peers[..k].iter().filter(|&&j| c.entries[j].due == c.entries[i].due).count() as u8
            } else { 0 };
        }
        if !out.contains(&c) { out.push(c); }
    }

    pub(super) fn initial(&self, rng: &mut u32) -> Vec<Calendar> {
        let mut out = Vec::with_capacity(INITIAL);
        let n = usize::from(self.base.len);
        for (due, mode, reverse) in [(self.peak, Commit, false), (self.peak, Commit, true),
            (self.middle, Reserve, false), (self.first, Commit, false), (self.middle, Commit, false),
            (self.last, Commit, false), (self.last, Commit, true)] {
            let mut c = self.base;
            for (i, r) in c.entries[..n].iter_mut().enumerate() {
                r.due = due; r.mode = mode; r.priority = if reverse { n - 1 - i } else { i } as u8;
            }
            self.add(&mut out, c);
        }
        for flip in 0..2 {
            let mut c = self.base;
            for (i, r) in c.entries[..n].iter_mut().enumerate() {
                r.mode = Commit; r.due = if (i + flip) % 2 == 0 { self.first } else { self.last };
            }
            self.add(&mut out, c);
        }
        for i in 0..n {
            let mut c = self.base;
            let r = &mut c.entries[i];
            (r.mode, r.due) = if i % 2 == 0 { (Commit, self.peak) } else { (Reserve, self.last) };
            self.add(&mut out, c);
        }
        // The deterministic set never exceeds 15. Fill with mixed-mode plans
        // and shuffled priorities using only the trainer's private RNG.
        let phases = [self.first, self.middle, self.peak, self.last];
        for _ in 0..INITIAL * 4 {
            if out.len() == INITIAL { break; }
            let mut c = self.base;
            for r in &mut c.entries[..n] {
                r.mode = [Free, Reserve, Commit, Commit][pick(rng, 4)];
                r.due = phases[pick(rng, phases.len())];
                r.priority = pick(rng, 256) as u8;
            }
            self.add(&mut out, c);
        }
        out
    }

    pub(super) fn refine(&self, elites: &[Calendar], rng: &mut u32) -> Vec<Calendar> {
        let mut out = Vec::with_capacity(REFINED);
        let n = usize::from(self.base.len);
        if elites.is_empty() { return out; }
        for &c in elites {
            self.add(&mut out, c);
            if out.len() == REFINED { return out; }
        }
        for attempt in 0..REFINED * 5 {
            if out.len() == REFINED { break; }
            let e = attempt % elites.len();
            let mut c = elites[e];
            let i = pick(rng, n);
            let delta = if pick(rng, 2) == 0 { -1 } else { 1 };
            match (e + attempt / elites.len()) % 7 {
                0 | 6 => { // Move one release, including installing it on a free use.
                    let r = &mut c.entries[i];
                    if r.mode == Free { r.mode = Commit; r.due = self.peak; }
                    r.due = self.shifted(r.due, delta);
                }
                1 | 5 => { // Move a whole coordinated plan together.
                    for r in &mut c.entries[..n] {
                        if r.mode != Free { r.due = self.shifted(r.due, delta); }
                    }
                }
                2 => { for r in &mut c.entries[..n] { r.priority = u8::MAX - r.priority; } }
                3 if elites.len() > 1 => {
                    let partner = (e + 1 + pick(rng, elites.len() - 1)) % elites.len();
                    let cut = 1 + pick(rng, n - 1);
                    c.entries[cut..n].copy_from_slice(&elites[partner].entries[cut..n]);
                }
                3 => {
                    let j = (i + 1 + pick(rng, n - 1)) % n;
                    let (a, b) = (c.entries[i], c.entries[j]);
                    c.entries[i] = Release { face: a.face, ..b };
                    c.entries[j] = Release { face: b.face, ..a };
                }
                _ => {
                    let r = &mut c.entries[i];
                    if r.mode == Free { r.due = self.peak; }
                    r.mode = match (r.mode, delta > 0) {
                        (Free, true) | (Reserve, false) => Commit,
                        (Free, false) | (Commit, true) => Reserve,
                        _ => Free,
                    };
                }
            }
            self.add(&mut out, c);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{data, Drink, Master};
    use std::sync::Arc;

    fn board(ids: &[&str]) -> (NnVocab, Engine) {
        let mut tables = data!({});
        for &k in crate::master_pack::REQUIRED_TABLES { tables[k] = data!([]); }
        tables["ProduceDrink"] = data!([{"id":"x"},{"id":"y"}]);
        let m = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
        let v = NnVocab::from_master(&m);
        let mut b = Engine::empty(m, &mut data!({}));
        b.turn = 1; b.limit_turn = 7;
        for &id in ids { b.drinks.push(Drink::new(data!(id)).unwrap()); }
        (v, b)
    }

    #[test]
    fn ordinals_survive_duplicate_slots_multi_use_and_compaction() {
        let (v, mut b) = board(&["x", "y", "x"]);
        b.drinks[0].uses = 2;
        let mut c = Space::new(&v, &b).unwrap().base;
        for (i, r) in c.entries[..3].iter_mut().enumerate() { r.mode = Commit; r.due = (i + 1) as i32; }
        assert_eq!(c.describe().iter().map(|r| r.1).collect::<Vec<_>>(), [0,1,2,0]);
        assert_eq!(c.act(&v, &b, &[-1,-4,-2], &[1.;3], -1), -4);
        b.drinks.remove(2);
        b.drinks.swap(0,1);
        assert_eq!(c.act(&v, &b, &[-1,-3], &[0.,2.], -3), -1);
        b.turn = 2;
        assert_eq!(c.act(&v, &b, &[-1,-3], &[0.;2], -1), -3);
        b.drinks[1].uses -= 1;
        assert_eq!(c.act(&v, &b, &[-1,-3], &[0.,2.], -3), -1);
        b.turn = 3;
        assert_eq!(c.act(&v, &b, &[-1,-3], &[0.;2], -1), -3);
        c.entries[2].mode = Free;
        assert!(!c.live(&v, &b)); // only an unscheduled x ordinal remains
        b.drinks.remove(1);
        assert!(!c.live(&v, &b));
    }

    #[test]
    fn unavailable_commit_waits_and_open_reserve_does_not_force() {
        let (v, mut b) = board(&["x","y"]);
        let card = b.add_card(data!({"id":"ordinary"})); b.pools.hand.push(card);
        let mut c = Space::new(&v, &b).unwrap().base;
        c.entries[0].mode = Commit; c.entries[0].due = 2;
        c.entries[1].mode = Reserve; c.entries[1].due = 3;
        assert_eq!(c.act(&v, &b, &[-2,-3], &[0.,1.], -2), -2); // all held
        assert_eq!(c.act(&v, &b, &[-2,-3,-1,0], &[4.,3.,1.,2.], -3), 0);
        b.turn = 3;
        assert_eq!(c.act(&v, &b, &[-3,-1], &[4.,0.], -1), -1);
        assert_eq!(c.act(&v, &b, &[-3,-1], &[0.,4.], -3), -3);
        assert_eq!(c.act(&v, &b, &[-3,-1,-2], &[5.,4.,0.], -3), -2);
        b.drinks[0].uses = 2; // grew: no longer a provable ordinal
        assert_eq!(c.act(&v, &b, &[-2,-1], &[3.,0.], -1), -1);
    }

    #[test]
    fn coordinated_releases_include_both_executable_orders() {
        let (v, b) = board(&["y", "x"]);
        let space = Space::new(&v, &b).unwrap();
        let candidates = space.initial(&mut 12);
        // A payoff requiring both drinks together on the final turn cannot
        // be realized by forcing just one while the ordinary policy passes.
        let mut ordered = [false; 2];
        let mut singles = 0;
        for c in &candidates {
            let active = c.entries().iter().filter(|r| r.mode != Free).count();
            singles += usize::from(active == 1);
            if c.entries().iter().any(|r| r.mode != Commit || r.due != b.limit_turn) { continue; }
            let mut sim = b.clone();
            let menu = [-1,-2,-3];
            assert_eq!(c.act(&v, &sim, &menu, &[0.;3], -2), -1);
            sim.turn = b.limit_turn;
            let a = c.act(&v, &sim, &menu, &[0.;3], -1);
            assert_eq!(a, c.act(&v, &sim, &[-3,-2,-1], &[0.;3], -1));
            let slot = (-2-a) as usize;
            ordered[slot] = true;
            sim.drinks.remove(slot);
            assert_eq!(c.act(&v, &sim, &[-1,-2], &[1.,0.], -1), -2);
        }
        assert!(singles > 0 && ordered == [true,true]);
    }

    #[test]
    fn candidates_are_bounded_deduplicated_and_blind_to_deal_and_engine_rng() {
        let (v, mut b) = board(&["x","y","y"]);
        for id in ["hidden-a", "hidden-b"] { let h = b.add_card(data!({"id":id})); b.pools.deck.push(h); }
        let s = Space::new(&v, &b).unwrap();
        let initial = s.initial(&mut 0);
        let refined = s.refine(&initial[..2], &mut 5);
        assert!(initial.len() <= INITIAL && refined.len() <= REFINED && refined.len() > 2);
        assert_eq!(&refined[..2], &initial[..2]);
        let mut other = b.clone(); other.rng = !b.rng; other.pools.deck.reverse(); other.drinks.reverse();
        other.future_deck.push(other.pools.deck.clone());
        let t = Space::new(&v, &other).unwrap();
        assert_eq!(initial, t.initial(&mut 0));
        assert_eq!(refined, t.refine(&initial[..2], &mut 5));
        other.drinks.reverse();
        for plans in [&initial, &refined] {
            for (i, c) in plans.iter().enumerate() {
                assert!(!plans[..i].contains(c));
                assert!(c.entries().iter().all(|r| (b.turn..=b.limit_turn).contains(&r.due)));
                assert!(c.entries().iter().any(|r| r.mode != Free));
                let menu = [-1,-2,-3,-4];
                assert_eq!(c.act(&v,&b,&menu,&[0.;4],-2), c.act(&v,&other,&menu,&[0.;4],-2));
            }
        }
        b.drinks[0].uses = 5;
        assert!(Space::new(&v, &b).is_none());
        b.drinks.truncate(1); b.drinks[0].uses = 1;
        assert!(Space::new(&v, &b).is_none());
        b.drinks.push(Drink::new(data!("not-in-vocabulary")).unwrap());
        assert!(Space::new(&v, &b).is_none());
    }
}
