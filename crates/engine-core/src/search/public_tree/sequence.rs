//! Price a pair of concrete, currently visible follow-ups as one policy. A pilot
//! can propose intents, but only fresh public deals determine the real first move.
use super::*;

const STOP: i32 = i32::MIN;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Line([i32; 2]);
impl Default for Line { fn default() -> Self { Self([STOP; 2]) } }

// These indices describe faces on the ORIGINAL PUBLIC screen, not handles to follow
// through a hidden shuffle. Ambiguous copies cannot qualify a portable follow-up.
fn same(a: &Engine, a_i: i32, b: &Engine, b_i: i32) -> bool {
    if a_i >= 0 && b_i >= 0 {
        let x = a.card(a.pools.hand[a_i as usize]);
        let y = b.card(b.pools.hand[b_i as usize]);
        return x.id() == y.id() && x.upgrade_count() == y.upgrade_count() && contingent::graph::form(x) == contingent::graph::form(y);
    }
    if a_i < -1 && b_i < -1 {
        return a.drinks[(-2 - a_i) as usize].id() == b.drinks[(-2 - b_i) as usize].id();
    }
    a_i == -1 && b_i == -1
}

fn unique(mut options: impl Iterator<Item=i32>) -> Option<i32> {
    let a = options.next()?;
    options.next().is_none().then_some(a)
}

impl Line {
    pub(super) fn keys(self) -> [Option<i32>;2] { self.0.map(|k| (k != STOP).then_some(k)) }
    pub(super) fn take(&mut self, root: &Engine, now: &Engine, legal: &[i32]) -> Option<i32> {
        let [key, second] = self.0;
        if key == STOP { return None; }
        if root.turn == now.turn {
            if let Some(action) = unique(legal.iter().copied().filter(|&a| same(root,key,now,a))) {
                self.0 = [second, STOP];
                return Some(action);
            }
        }
        *self = Self::default(); // abandon, don't wait for a hypothetical later draw
        None
    }
}

fn visible_key(root: &Engine, b: &Engine, a: i32) -> Option<i32> {
    if a == -1 { return Some(-1); }
    if a >= 0 { unique((0..root.pools.hand.len() as i32).filter(|&k| same(root,k,b,a))) }
    else { unique(root.drinks.iter().enumerate().filter(|(_,d)| d.uses > 0)
        .map(|(i,_)| -2-i as i32).filter(|&k| same(root,k,b,a))) }
}

// Keep the best visible choice, a different resource class, and another strong
// option. Return both its portable key and the index in this proposal screen.
fn options(root: &Engine, b: &mut Engine, g: &NnGuidance<'_>, ws: &mut Scratch,
           ranked: &mut Vec<(i32, i32, f32)>) -> [(i32, i32); 3] {
    let mut out = [(STOP, STOP); 3];
    if b.turn != root.turn || b.is_finished() { return out; }
    legal_actions_into(b, &mut ws.actions);
    if ws.actions.len() < 2 { return out; }
    let scores = g.net.action_scores(g.vocab, b, &ws.actions, g.val_weight, g.pol_weight, &mut ws.nn);
    let scores = if let Some(p) = g.priority.filter(|p| p.has_bids()) {
        ws.weights.clear();
        ws.weights.extend_from_slice(scores);
        p.apply(g.vocab, b, &ws.actions, &mut ws.weights);
        &ws.weights[..]
    } else { scores };
    ranked.clear();
    for (&a, &v) in ws.actions.iter().zip(scores) {
        if let Some(k) = visible_key(root, b, a) { ranked.push((k, a, v)); }
    }
    ranked.sort_unstable_by(|a,b| b.2.total_cmp(&a.2).then(a.1.cmp(&b.1)));
    let Some(&(k, a, _)) = ranked.first() else { return out; };
    out[0] = (k, a);
    let class = |k| if k >= 0 { 0 } else if k < -1 { 1 } else { 2 };
    for i in 1..3 {
        let eligible = |x: &&(i32,i32,f32)| !out[..i].iter().any(|&(k,_)| k == x.0);
        let mut rest = ranked.iter().filter(eligible);
        let choice = if i == 1 { rest.clone().find(|x| class(x.0) != class(k)).or_else(|| rest.next()) } else { rest.next() };
        if let Some(&(k, a, _)) = choice { out[i] = (k, a); } else { break; }
    }
    out
}

#[derive(Default)]
pub(super) struct Sequences {
    lines: Vec<Line>,
    pub(super) candidates: usize,
    pub(super) selected: usize,
    pub(super) paired_rows: usize,
    pub(super) trials: u64,
}
impl Sequences {
    pub(super) fn line(&self, arm: usize) -> Line { self.lines.get(arm).copied().unwrap_or_default() }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn train(base: &Engine, actions: &[i32], g: &NnGuidance<'_>, mut rng: u32, worlds: usize,
                    until: Instant, portfolio: &portfolio::Portfolio, policy: &Arc<PolicyMap>,
                    tx: &mpsc::Sender<Job>, answers: &mpsc::Receiver<Answer>, counts: &mut Counts) -> Sequences {
    let mut result = Sequences::default();
    if worlds < 6 || Instant::now() >= until { return result; }
    let probe = public_draw(base, &mut rng);
    let mut ws = Scratch::default();
    let mut ranked = Vec::new();
    let mut cells = Vec::with_capacity(actions.len() * 10);
    let mut ranges = Vec::with_capacity(actions.len());
    for (arm, &a) in actions.iter().enumerate() {
        let lo = cells.len();
        if a != -1 && Instant::now() < until {
            let mut next = probe.clone();
            if next.step(a).is_ok() {
                for (k, reply) in options(base, &mut next, g, &mut ws, &mut ranked) {
                    if k == STOP { break; }
                    if cells.len() == lo { cells.push((arm, Line::default())); }
                    cells.push((arm, Line([k, STOP])));
                    if k == -1 { continue; }
                    let mut third = next.clone();
                    if third.step(reply).is_err() { continue; }
                    for &(k2, _) in &options(base, &mut third, g, &mut ws, &mut ranked)[..2] {
                        if k2 == STOP { break; }
                        cells.push((arm, Line([k, k2])));
                    }
                }
            }
        }
        ranges.push(lo..cells.len());
    }
    if cells.is_empty() { return result; }
    result.candidates = cells.len() - ranges.iter().filter(|r| !r.is_empty()).count();
    let mut edges = vec![Edge::default(); cells.len()];
    let mut ranks = vec![None; cells.len()];
    let mut strata = DrawStrata::new(base.pools.deck.len());
    for _ in 0..worlds {
        if Instant::now() >= until { break; }
        let board = Arc::new(strata.world(base, &mut rng));
        let tape = sample_u32(&mut rng);
        for (slot, &(arm, line)) in cells.iter().enumerate() {
            tx.send(Job::Roll { board: Arc::clone(&board), action: actions[arm], tape, policy: Arc::clone(policy),
                slot, style: Some(portfolio.style(actions[arm])), backup: None, line, until }).unwrap();
        }
        for _ in 0..cells.len() {
            let Answer::Roll(i, t) = answers.recv().unwrap() else { unreachable!() };
            ranks[i] = t.rank;
            result.trials += u64::from(t.started);
            counts.rollouts += u64::from(t.started);
            counts.steps += u64::from(t.steps);
        }
        for r in &ranges {
            if r.is_empty() || !ranks[r.clone()].iter().all(Option::is_some) { continue; }
            result.paired_rows += 1;
            for i in r.start + 1..r.end {
                let mut p = WorldPair::default();
                p.add(ranks[i].unwrap(), ranks[r.start].unwrap());
                edges[i].push(p, 1.0);
            }
        }
    }
    result.lines.resize(actions.len(), Line::default());
    for (arm, r) in ranges.into_iter().enumerate() {
        let mut best = 0.0;
        for i in r.skip(1) {
            let e = edges[i];
            if e.worlds < 6 { continue; }
            let n = f64::from(e.worlds);
            let lower = e.mean - 1.1 * e.se() - 0.01 * (e.scale / n).max(1.0) / n.sqrt();
            if lower > best { best = lower; result.lines[arm] = cells[i].1; }
        }
        result.selected += usize::from(best > 0.0);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pair_follows_visible_faces_and_stops_at_a_missing_link_or_new_turn() {
        let mut t = data!({});
        for &k in crate::master_pack::REQUIRED_TABLES { t[k] = data!([]); }
        let mut b = Engine::empty(Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":t})).unwrap()), &mut data!({}));
        for id in ["a","b","c"] { let c = b.add_card(data!({"id":id})); b.pools.hand.push(c); }
        let mut next = b.clone(); next.pools.hand.swap(0,2);
        let mut line = Line([0,1]);
        assert_eq!(line.take(&b,&next,&[0,1,2,-1]), Some(2));
        assert_eq!(line.take(&b,&next,&[0,2,-1]), None);
        assert_eq!(line.take(&b,&next,&[1,-1]), None);
        let mut line = Line([1,2]); next.turn += 1;
        assert_eq!(line.take(&b,&next,&[1,2,-1]), None);
    }
}
