//! Episode-local ridge regression on paired terminal-return contrasts. Fits neither
//! absolute state values nor action handles. The caller supplies *raw* network bids
//! and one signed, paired estimate from independently resampled continuations.
use crate::{nn::NnVocab, Engine};
use super::card_window::{WindowCatalog, DIM};
use std::sync::Arc;

const MAX_KEYS: usize = 384; // distinct comparisons; repeats accumulate in place
const RIDGE: f64 = 3.0;
const MIN_SUPPORT: f64 = 1.5; // one comparison has precision at most one
const BID_CAP: f32 = 0.16;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Face { Card(u16), Drink(u16), Pass }

impl Face {
    fn at(v: &NnVocab, b: &Engine, a: i32) -> Option<Self> {
        Some(match a {
            -1 => Self::Pass,
            0.. => Self::Card(v.card_idx(b.card(*b.pools.hand.get(a as usize)?).id())),
            _ => Self::Drink(v.drink_idx(b.drinks.get((-2_i64 - i64::from(a)) as usize)?.id())),
        })
    }
    fn role(self) -> usize { match self { Self::Card(_) => 0, Self::Drink(_) => 1, Self::Pass => 2 } }
    fn known(self) -> bool { !matches!(self, Self::Card(0) | Self::Drink(0)) }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Context { late: u8, window: u8, left: u8, low: u8, plays: u8 }
impl Context {
    fn of(b: &Engine) -> Self {
        let turn = b.turn.max(1);
        let remaining = b.limit_turn.saturating_sub(turn).max(0);
        let multiplier = b.permil_for_turn(turn) as f32 * b.parameter_multiplier();
        Self {
            late: u8::from(turn - 1 >= remaining),
            window: u8::from(multiplier >= 1150.0 * b.best_permil().max(1) as f32 && !b.has("slump")),
            left: match remaining { 0 => 0, 1..=3 => 1, _ => 2 },
            low: u8::from(3 * (i64::from(b.stamina) + i64::from(b.block)) <= i64::from(b.max_stamina)),
            plays: b.remaining_plays().clamp(0, 2) as u8,
        }
    }
}

// One nonzero per family: identity, face x phase/window, role x turns/window/
// low effective stamina/plays. Using smaller interaction scales shares a ridge
// budget with the face main effect without making every precise context a key.
const SCALES: [f32; 7] = [1., 0.75, 0.65, 0.70, 0.55, 0.55, 0.55];
const NONE: u16 = u16::MAX;
const ROLE_WIDTH: usize = 3 + 2 + 2 + 3;
const FACE_BASE: usize = 3 * ROLE_WIDTH;
const FACE_WIDTH: usize = 1 + 2 + 2;

fn columns(faces: &[Face], f: Face, c: Context) -> [u16; 7] {
    let r = (f.role() * ROLE_WIDTH) as u16;
    let mut cols = [NONE, NONE, NONE, r + u16::from(c.left), r + 3 + u16::from(c.window),
        r + 5 + u16::from(c.low), r + 7 + u16::from(c.plays)];
    if let Ok(i) = faces.binary_search(&f) {
        // At most 2 * MAX_KEYS known faces; their disjoint columns fit in u16.
        let k = (FACE_BASE + i * FACE_WIDTH) as u16;
        cols[..3].copy_from_slice(&[k, k + 1 + u16::from(c.late), k + 3 + u16::from(c.window)]);
    }
    cols
}

#[derive(Default, Clone)]
pub struct Program {
    faces: Vec<Face>, weights: Vec<f32>,
    window: Option<(Arc<WindowCatalog>, [f32; DIM])>,
    pub(super) stop: Option<super::stopping::Rule>,
    pub(super) calendar: Option<super::calendar::Calendar>,
}
impl Program {
    /// One globally trained public policy. Unlike the ridge, no episode-local data.
    pub fn card_window(catalog: Arc<WindowCatalog>, weights: [f32; DIM]) -> Self {
        Self { window: Some((catalog, weights)), ..Self::default() }
    }

    pub(crate) fn adjust_window(&self, b: &Engine, legal: &[i32], scores: &mut [f32]) -> usize {
        self.window.as_ref().map_or(0, |(catalog, w)| catalog.apply(b, legal, scores, w))
    }

    pub(super) fn is_empty(&self) -> bool { !self.has_bids() && self.stop.is_none() && self.calendar.is_none() }
    pub(super) fn scheduled(c: super::calendar::Calendar) -> Self { Self { calendar: Some(c), ..Self::default() } }
    pub fn calendar_expired(&self, v: &NnVocab, b: &Engine) -> bool {
        self.calendar.as_ref().is_some_and(|c| !c.live(v,b))
    }
    pub(super) fn has_bids(&self) -> bool { !self.weights.is_empty() || self.window.is_some() }

    /// Never masks or reorders actions. Returns the number of eligible card-window arms.
    pub(super) fn apply(&self, v: &NnVocab, b: &Engine, legal: &[i32], scores: &mut [f32]) -> usize {
        debug_assert_eq!(legal.len(), scores.len());
        if self.window.is_some() { return self.adjust_window(b, legal, scores); }
        if self.weights.is_empty() { return 0; }
        let ctx = Context::of(b);
        for (&a, bid) in legal.iter().zip(scores) {
            let Some(f) = Face::at(v, b, a) else { continue; };
            let mut delta = 0.;
            for (k, s) in columns(&self.faces, f, ctx).into_iter().zip(SCALES) {
                if k != NONE { delta += s * self.weights[usize::from(k)]; }
            }
            *bid += delta.clamp(-BID_CAP, BID_CAP);
        }
        0
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Key { pair: [Face; 2], ctx: Context }
pub(super) struct Evidence { key: Key, weight: f64, weighted_target: f64 }
#[derive(Default)]
pub(super) struct Trainer { rows: Vec<Evidence> }

impl Evidence {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn for_pair(v: &NnVocab, b: &Engine, first: i32, other: i32, raw: f64,
                           gain_fraction: f64, se_fraction: f64, slope: f64) -> Option<Self> {
        if !raw.is_finite() || !gain_fraction.is_finite() || !se_fraction.is_finite() || se_fraction < 0. { return None; }
        let (a, z) = (Face::at(v, b, first)?, Face::at(v, b, other)?);
        if a == z { return None; } // two copies of one face cannot train a face contrast
        let expected = raw.signum() * -(-slope * raw.abs()).exp_m1();
        // Convert residual fraction to bid units at the origin. Conservative far
        // from ties: no inverse-link explosion when the baseline nearly saturates.
        let residual = (gain_fraction - expected).clamp(-0.55, 0.55) / slope;
        let weight = 1. / (1. + (se_fraction / 0.08).powi(2));
        if weight == 0. { return None; }
        let mut ctx = Context::of(b);
        if a.role() == z.role() {
            // These role-only terms will cancel, even if these *screens* differ.
            ctx.left = 0; ctx.low = 0; ctx.plays = 0;
        }
        let (pair, target) = if a < z { ([a, z], residual) } else { ([z, a], -residual) };
        Some(Self { key: Key { pair, ctx }, weight, weighted_target: weight * target })
    }
}

impl Trainer {
    pub(super) fn add(&mut self, e: Evidence) {
        match self.rows.binary_search_by_key(&e.key, |r| r.key) {
            Ok(i) => { self.rows[i].weight += e.weight; self.rows[i].weighted_target += e.weighted_target; }
            Err(i) if self.rows.len() < MAX_KEYS => self.rows.insert(i, e),
            Err(_) => {} // hard episode budget; existing rows still accept repeats
        }
    }

    pub(super) fn finish(self) -> Program {
        if self.rows.is_empty() { return Program::default(); }
        let mut faces: Vec<_> = self.rows.iter().flat_map(|r| r.key.pair).filter(|f| f.known()).collect();
        faces.sort_unstable(); faces.dedup();
        let dim = FACE_BASE + FACE_WIDTH * faces.len();
        let mut support = vec![0.; dim];
        let mut rhs = vec![0.; dim];
        let mut design = Vec::with_capacity(self.rows.len());
        for e in self.rows {
            let [a, z] = e.key.pair.map(|f| columns(&faces, f, e.key.ctx));
            let mut row = Row { terms: [(0, 0.); 14], len: 0, weight: e.weight };
            for k in 0..SCALES.len() {
                if a[k] == z[k] { continue; } // shared columns buy neither support nor credit
                for (col, val) in [(a[k], SCALES[k]), (z[k], -SCALES[k])] {
                    if col == NONE { continue; }
                    row.terms[row.len] = (col, val);
                    row.len += 1;
                    support[usize::from(col)] += e.weight;
                    rhs[usize::from(col)] += f64::from(val) * e.weighted_target;
                }
            }
            design.push(row);
        }
        for (y, &n) in rhs.iter_mut().zip(&support) { if n < MIN_SUPPORT { *y = 0.; } }
        for r in &mut design {
            let mut used = 0;
            for i in 0..r.len {
                if support[usize::from(r.terms[i].0)] >= MIN_SUPPORT {
                    r.terms[used] = r.terms[i]; used += 1;
                }
            }
            r.len = used;
        }
        let mut norm = dot(&rhs, &rhs);
        if norm <= 1e-20 { return Program::default(); }
        // Matrix-free conjugate gradient on (X' W X + ridge I) w = X' W y.
        // Repeats change the data precision, not the strength of the ridge prior.
        let mut x = vec![0.; dim];
        let mut d = rhs.clone();
        let mut hd = vec![0.; dim];
        let stop = norm * 1e-12;
        for _ in 0..20 {
            for (h, &v) in hd.iter_mut().zip(&d) { *h = RIDGE * v; }
            for r in &design {
                let terms = &r.terms[..r.len];
                let p = r.weight * terms.iter().map(|&(k,s)| f64::from(s) * d[usize::from(k)]).sum::<f64>();
                for &(k, s) in terms { hd[usize::from(k)] += p * f64::from(s); }
            }
            let alpha = norm / dot(&d, &hd);
            for i in 0..dim { x[i] += alpha * d[i]; rhs[i] -= alpha * hd[i]; }
            let next = dot(&rhs, &rhs);
            if next <= stop { break; }
            let beta = next / norm;
            for i in 0..dim { d[i] = rhs[i] + beta * d[i]; }
            norm = next;
        }
        Program { faces, weights: x.into_iter().map(|n| n as f32).collect(), ..Program::default() }
    }
}

struct Row { terms: [(u16, f32); 14], len: usize, weight: f64 }
fn dot(x: &[f64], y: &[f64]) -> f64 { x.iter().zip(y).map(|(a, b)| a * b).sum() }

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{data, Master};
    use std::sync::Arc;

    fn board() -> (NnVocab, Engine) {
        let mut t = data!({});
        for &k in crate::master_pack::REQUIRED_TABLES { t[k] = data!([]); }
        t["ProduceCard"] = data!([{"id":"a","upgradeCount":0},{"id":"b","upgradeCount":0}]);
        let m = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":t})).unwrap());
        let v = NnVocab::from_master(&m);
        let mut b = Engine::empty(m, &mut data!({}));
        b.turn = 1; b.limit_turn = 8;
        for id in ["a", "b", "a"] { let h = b.add_card(data!({"id":id})); b.pools.hand.push(h); }
        for id in ["b", "a"] { let h = b.add_card(data!({"id":id})); b.pools.deck.push(h); }
        (v, b)
    }

    impl Trainer {
        fn observe(&mut self, v: &NnVocab, b: &Engine, legal: &[i32], bids: &[f32], i: usize, j: usize, gain: f64, se: f64) {
            if let Some(e) = Evidence::for_pair(v, b, legal[i], legal[j], f64::from(bids[i])-f64::from(bids[j]), gain, se, 2.2) {
                self.add(e);
            }
        }
    }

    #[test]
    fn repeated_contrasts_reverse_a_close_bid_without_tracking_slot_or_deal() {
        let (v, mut b) = board();
        let raw = [0., 0.035];
        let mut t = Trainer::default();
        let mut reversed = Trainer::default();
        for _ in 0..12 {
            t.observe(&v, &b, &[0,1], &raw, 0, 1, 0.16, 0.02);
            reversed.observe(&v, &b, &[1,0], &[raw[1],raw[0]], 0, 1, -0.16, 0.02);
        }
        let p = t.finish();
        let mut bids = raw;
        p.apply(&v, &b, &[0,1], &mut bids);
        assert!(bids[0] > bids[1]);
        let mut same = raw;
        reversed.finish().apply(&v, &b, &[0,1], &mut same);
        assert_eq!(bids, same);
        b.pools.hand.swap(1,2); b.pools.deck.reverse(); b.rng = 1234;
        let mut changed = [raw[1],raw[0],raw[0]];
        p.apply(&v, &b, &[2,0,1], &mut changed);
        assert_eq!(changed, [bids[1], bids[0], bids[0]]);
    }

    #[test]
    fn shared_terms_noise_and_calibrated_bids_supply_no_spurious_preference() {
        let (v, b) = board();
        let mut t = Trainer::default();
        for _ in 0..10 { t.observe(&v, &b, &[0,2], &[0.,0.1], 0, 1, 0.5, 0.); }
        t.observe(&v, &b, &[0,1], &[0.,0.], 0, 1, 0.9, 0.5);
        assert!(t.finish().is_empty());
        let raw = [0.125, 0.];
        let expected = 1. - (-2.2_f64 * 0.125).exp();
        let mut t = Trainer::default();
        for _ in 0..8 { t.observe(&v, &b, &[0,1], &raw, 0, 1, expected, 0.01); }
        assert!(t.finish().is_empty());
    }

    #[test]
    fn opposite_early_and_late_evidence_survives_pooling() {
        let (v, mut b) = board();
        let mut t = Trainer::default();
        for (turn, gain) in [(1, 0.2), (8, -0.2)] {
            b.turn = turn;
            for _ in 0..10 { t.observe(&v, &b, &[0,1], &[0.,0.], 0, 1, gain, 0.01); }
        }
        let p = t.finish();
        for turn in [2, 7] {
            b.turn = turn;
            let mut bids = [0.; 3];
            p.apply(&v, &b, &[0,1,-1], &mut bids);
            assert_eq!(bids[0] > bids[1], turn == 2);
            assert_eq!(bids[2], 0.); // no role contrast in this training set
        }
    }
}
