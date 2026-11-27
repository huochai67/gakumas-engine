//! One exercise right on the last visible consumable. Training labels and bids are
//! in terminal score points. No policy ever gets an individual path's future as input.
use crate::{nn::NnVocab, Engine};

pub(super) const D: usize = 7;
const K: usize = D + 1; // intercept followed by the public features
const MIN_PATHS: usize = 6;
const RIDGE: f64 = 3.;

pub(super) fn sole(v: &NnVocab, b: &Engine) -> Option<(usize, u16)> {
    let mut stock = b.drinks.iter().enumerate().filter(|(_, d)| d.uses > 0);
    let (slot, item) = stock.next()?;
    if item.uses != 1 || stock.next().is_some() { return None; }
    let face = v.drink_idx(item.id());
    (face != 0).then_some((slot, face))
}

/// Resolve the right against the live inventory, not an action index saved at the
/// root. `legal` is the caller's current engine menu; do not regenerate it here.
pub(super) fn options(v: &NnVocab, b: &Engine, legal: &[i32], bids: &[f32], target: u16)
    -> Option<(usize, usize)>
{
    if target == 0 || usize::from(target) >= v.n_drinks || legal.len() != bids.len() { return None; }
    let (slot, face) = sole(v,b)?;
    if face != target { return None; }

    let mut drink = None;
    let mut other = None;
    let mut best = f32::NEG_INFINITY;
    for (i, (&a, &bid)) in legal.iter().zip(bids).enumerate() {
        if a < -1 {
            if (-2_i64 - i64::from(a)) as usize != slot || drink.is_some() || !bid.is_finite() { return None; }
            drink = Some(i);
        } else {
            if a >= 0 && a as usize >= b.pools.hand.len() { return None; }
            if bid.is_finite() && bid > best { other = Some(i); best = bid; }
        }
    }
    Some((drink?, other?))
}

/// All transforms have fixed units across paths and turns. `drink` and `other`
/// index the same raw menu just accepted by `options` (not the engine slots).
pub(super) fn features(b: &Engine, legal: &[i32], bids: &[f32], drink: usize, other: usize) -> [f32; D] {
    let turn = b.turn.max(1);
    let current = b.permil_for_turn(turn).max(0);
    // The last entry repeats beyond the finite public schedule.
    let end = b.limit_turn.min(b.config.turn_permils.len() as i32);
    let peak = (turn.saturating_add(1)..=end).map(|t| b.permil_for_turn(t)).fold(current.max(1), i32::max);
    let window = current as f32 / peak as f32;
    let boost = if b.has("slump") { 0. } else { window * b.parameter_multiplier() / 1000. };
    let cards = legal.iter().filter(|&&a| a >= 0).count();
    [window, boost.clamp(0., 4.) - 1., cards.min(5) as f32 / 5., b.remaining_plays().clamp(0, 3) as f32 / 3.,
        ((b.stamina as f32 + b.block as f32) / b.max_stamina.max(1) as f32).clamp(0., 2.),
        (8. * (bids[drink] - bids[other])).clamp(-1., 1.), b.limit_turn.saturating_sub(turn).clamp(0, 16) as f32 / 16.]
}

pub(super) struct Node {
    pub(super) turn: i32,
    pub(super) x: [f32; D],
    pub(super) exercise: i32,
    pub(super) nominal: bool,
}

pub(super) struct Path {
    pub(super) nodes: Vec<Node>,
    pub(super) never: i32,
}

#[derive(Clone, Copy)]
struct Model([f64; K]);
impl Model {
    fn bid(&self, x: &[f32; D]) -> f32 {
        (self.0[0] + self.0[1..].iter().zip(x).map(|(&w, &v)| w * f64::from(v)).sum::<f64>()) as f32
    }
}

#[derive(Clone)]
pub(super) struct Rule {
    target: u16,
    turns: Vec<(i32, Model)>, // sorted ascending; store only supported dates
}
impl Rule {
    pub(super) fn target(&self) -> u16 { self.target }
    pub(super) fn bid(&self, turn: i32, x: &[f32; D]) -> Option<f32> {
        let i = self.turns.binary_search_by_key(&turn, |r| r.0).ok()?;
        Some(self.turns[i].1.bid(x))
    }
}

// Sufficient statistics for sum((y - Xw)^2) + RIDGE * sum(w_slopes^2).
// Positive definiteness follows from the slope penalty and at least one intercept.
#[derive(Default)]
struct Moments { gram: [[f64; K]; K], xy: [f64; K], n: usize }
impl Moments {
    fn push(&mut self, x: &[f32; D], y: f64) {
        let mut row = [1.; K];
        for (a, &b) in row[1..].iter_mut().zip(x) { *a = f64::from(b); }
        for i in 0..K {
            self.xy[i] += row[i] * y;
            for j in 0..=i { self.gram[i][j] += row[i] * row[j]; }
        }
        self.n += 1;
    }
    fn solve(self) -> Option<Model> {
        if self.n < MIN_PATHS { return None; }
        let mut l = self.gram;
        let mut w = self.xy;
        for i in 0..K {
            if i > 0 { l[i][i] += RIDGE; }
            for j in 0..=i {
                let v = l[i][j] - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f64>();
                l[i][j] = if i == j { v.sqrt() } else { v / l[j][j] };
            }
            w[i] = (w[i] - (0..i).map(|j| l[i][j] * w[j]).sum::<f64>()) / l[i][i];
        }
        for i in (0..K).rev() {
            w[i] = (w[i] - (i+1..K).map(|j| l[j][i] * w[j]).sum::<f64>()) / l[i][i];
        }
        Some(Model(w))
    }
}

fn exercise(model: Option<&Model>, n: &Node) -> bool {
    model.map_or(n.nominal, |m| m.bid(&n.x) > 0.)
}

pub(super) fn fit(paths: &[Path], target: u16) -> Option<Rule> {
    if target == 0 || paths.len() < MIN_PATHS { return None; }
    let mut rows: Vec<_> = paths.iter().enumerate().flat_map(|(i, p)| p.nodes.iter().map(move |n| (i, n))).collect();
    rows.sort_unstable_by_key(|&(i, n)| (std::cmp::Reverse(n.turn), i));
    let mut later: Vec<_> = paths.iter().map(|p| p.never).collect();
    // With enough paths, price continuation on each path using a policy fitted on
    // the other fold. `inside[i]` is separate: the fold's own regression targets
    // must NEVER depend on the opposite fold, even via an earlier backward step.
    // With <12 paths, use ordinary LSM and keep its executable later decisions.
    let mut inside = (paths.len() >= 2 * MIN_PATHS).then(|| later.clone());
    let mut turns = Vec::new();
    let mut remaining = rows.as_slice();
    while let Some(&(_, first)) = remaining.first() {
        let (date, rest) = remaining.split_at(remaining.partition_point(|&(_, n)| n.turn == first.turn));
        remaining = rest;
        let mut full = Moments::default();
        let mut folds = [Moments::default(), Moments::default()];
        let mut prev = None;
        for &(i, n) in date {
            if prev == Some(i) || !n.x.iter().all(|v| v.is_finite()) { return None; }
            prev = Some(i);
            full.push(&n.x, f64::from(n.exercise) - f64::from(later[i]));
            if let Some(own) = &inside {
                folds[i % 2].push(&n.x, f64::from(n.exercise) - f64::from(own[i]));
            }
        }
        let model = full.solve();
        if let Some(m) = model { turns.push((first.turn, m)); }
        let fold = folds.map(Moments::solve);
        for &(i, n) in date {
            let policy = if let Some(own) = &mut inside {
                if exercise(fold[i % 2].as_ref(), n) { own[i] = n.exercise; }
                fold[1 - i % 2].as_ref()
            } else { model.as_ref() };
            // Use the path return from the decision that policy actually makes,
            // never the larger of the path's two possible outcomes.
            if exercise(policy, n) { later[i] = n.exercise; }
        }
    }
    turns.reverse();
    (!turns.is_empty()).then_some(Rule { target, turns })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(turn: i32, cue: f32, exercise: i32) -> Node {
        let mut x = [0.; D];
        x[0] = cue;
        Node { turn, x, exercise, nominal: false }
    }

    #[test]
    fn identical_screens_wait_for_expected_points_not_pathwise_votes() {
        // Both folds see the same mixture: 3/4 would clairvoyantly exercise on
        // turn 2, but one large payoff makes waiting the better public decision.
        let paths: Vec<_> = (0..24).map(|i| Path { never: 0,
            nodes: vec![node(2, 0., 130), node(6, 0., if i / 2 % 4 == 0 { 500 } else { 100 })] }).collect();
        let r = fit(&paths, 17).unwrap();
        assert_eq!(r.target(), 17);
        assert!((r.bid(2, &[0.; D]).unwrap() + 70.).abs() < 0.001);
        assert!((r.bid(6, &[0.; D]).unwrap() - 200.).abs() < 0.001);
        assert!(r.bid(4, &[0.; D]).is_none());
    }

    #[test]
    fn continuation_is_executable_not_a_future_maximum() {
        // At 6 the observed screen cannot distinguish 200 from 0. An oracle
        // could obtain mean 155 there; the public policy defers for 110 instead.
        let paths: Vec<_> = (0..24).map(|i| Path { never: 110,
            nodes: vec![node(2, 0., 125), node(6, 0., if i / 2 % 2 == 0 { 200 } else { 0 })] }).collect();
        let r = fit(&paths, 1).unwrap();
        assert!(r.bid(6, &[0.; D]).unwrap() < 0.);
        assert!((r.bid(2, &[0.; D]).unwrap() - 15.).abs() < 0.001);
    }

    #[test]
    fn public_cue_can_change_decision_and_sparse_dates_use_nominal() {
        let paths: Vec<_> = (0..24).map(|i| {
            let good = i / 2 % 2 == 0;
            let mut later = node(4 + i, 0., 200);
            later.nominal = true;
            Path { never: 0, nodes: vec![node(2, if good { 1. } else { 0. }, if good { 300 } else { 100 }), later] }
        }).collect();
        assert!(fit(&paths[..MIN_PATHS - 1], 1).is_none());
        let r = fit(&paths, 1).unwrap();
        assert!(r.bid(4, &[0.; D]).is_none());
        assert!(r.bid(2, &paths[0].nodes[0].x).unwrap() > 0.);
        assert!(r.bid(2, &paths[2].nodes[0].x).unwrap() < 0.);
    }

    #[test]
    fn live_inventory_and_finite_menu_bind_the_right() {
        use crate::{data, Drink, Master};
        use std::sync::Arc;
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceDrink"] = data!([{"id":"x"}, {"id":"y"}]);
        let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
        let v = NnVocab::from_master(&master);
        let mut b = Engine::empty(master, &mut data!({}));
        let h = b.add_card(data!({"id":"card"}));
        b.pools.hand.push(h);
        for id in ["x", "y"] { b.drinks.push(Drink::new(data!(id)).unwrap()); }
        let target = v.drink_idx("y");
        let menu = [-1, -3, 0];
        let ties = [0., 1., 0.];
        assert_eq!(options(&v, &b, &menu, &ties, target), None); // hidden from menu, not spent
        b.drinks[0].uses = 0;
        assert_eq!(options(&v, &b, &menu, &ties, target), Some((1, 0)));
        assert_eq!(options(&v, &b, &menu, &[f32::NAN, 0., 1.], target), Some((1, 2)));
        assert_eq!(options(&v, &b, &menu, &ties, v.drink_idx("x")), None);
        assert_eq!(options(&v, &b, &menu, &ties, 0), None);
        assert_eq!(options(&v, &b, &menu, &ties, u16::MAX), None);
        assert_eq!(options(&v, &b, &[-1,-2], &[0.; 2], target), None);
        assert_eq!(options(&v, &b, &[-1,-3,-3], &ties, target), None);
        assert_eq!(options(&v, &b, &[-3], &[1.], target), None);
        b.drinks[1].uses = 2;
        assert_eq!(options(&v, &b, &menu, &ties, target), None);
        b.drinks[1].uses = 0;
        assert_eq!(options(&v, &b, &menu, &ties, target), None);
    }
}
