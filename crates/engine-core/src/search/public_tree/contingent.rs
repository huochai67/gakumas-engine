//! Backward policy improvement on reachable public endgame decisions. No sampled
//! suffix is saved, and no training payoff is counted as a root observation.
use super::*;
pub(super) mod graph;
mod reach;
use graph::{H, Key, Move, Table};

#[derive(Default)]
pub(super) struct Outcome {
    pub chosen: Option<usize>,
    pub visits: u32,
    pub contexts: usize,
    pub retained: usize,
    pub priced: usize,
    pub rules: usize,
    pub eval_worlds: u32,
    pub hits: u64,
    pub changes: u64,
    pub rollouts: u64,
    pub steps: u64,
}

struct Menu {
    node: usize,
    k: Key,
    actions: [i32; 6],
    intents: [Option<Move>; 6],
    n: usize,
    offset: usize,
    sunk: i32,
    edges: [Edge; 5],
}

fn offer(e: Edge, sunk: i32) -> Option<f64> {
    if e.worlds < 4 { return None; }
    let n = f64::from(e.worlds);
    let future = (e.scale / n - f64::from(sunk)).max(1.);
    Some(e.mean - 0.85 * e.se() - 0.003 * future / n.sqrt())
}

#[allow(clippy::too_many_arguments)]
fn dispatch(tx: &mpsc::Sender<Job>, board: &Arc<Engine>, actions: &[i32], table: &Arc<Table>,
            ply: u8, tape: u32, offset: usize, until: Instant) {
    for (j,&action) in actions.iter().enumerate() {
        tx.send(Job::Graph { board: Arc::clone(board), action, tape, table: Arc::clone(table),
            ply, slot: offset+j, until }).unwrap();
    }
}

// All menus of one depth are evaluated against the SAME frozen, deeper policy.
// Only once every queued job replies may the new layer be added to the table.
#[allow(clippy::too_many_arguments)]
fn train(nodes: &mut [reach::Node], g: &NnGuidance<'_>, seed: u32, until: Instant, tx: &mpsc::Sender<Job>,
         answers: &mpsc::Receiver<Answer>, table: &mut Arc<Table>, out: &mut Outcome) {
    let mut scratch = Scratch::default();
    let mut menus = Vec::with_capacity(6);
    let mut ranks = Vec::with_capacity(36);
    let mut faces = Vec::new();
    for ply in (0..H).rev() {
        let now = Instant::now();
        if now >= until { break; }
        let layer_end = now + until.saturating_duration_since(now) / (u32::from(ply)+1);
        menus.clear(); ranks.clear();
        for (i,node) in nodes.iter_mut().enumerate().filter(|(_,n)| n.ply == ply).take(6) {
            legal_actions_into(&mut node.board, &mut scratch.actions);
            let legal = &scratch.actions;
            if legal.len() < 2 { continue; }
            let scores = g.net.action_scores(g.vocab,&mut node.board,legal,g.val_weight,g.pol_weight,&mut scratch.nn);
            if !scores.iter().all(|x| x.is_finite()) { continue; }
            let nominal = legal[(1..legal.len()).fold(0, |j,k| if scores[k] > scores[j] { k } else { j })];
            let (actions,n) = lookahead::menu::<6>(legal,scores,nominal,6);
            faces.clear();
            faces.extend(legal.iter().map(|&a| graph::movement(g.vocab,&node.board,a)));
            if faces.iter().any(Option::is_none) { continue; }
            let mut intents = [None; 6];
            for j in 1..n {
                let index = legal.iter().position(|&a| a == actions[j]).unwrap();
                if !faces.iter().enumerate().any(|(k,m)| k != index && m == &faces[index]) { intents[j] = faces[index]; }
            }
            if !intents[1..n].iter().any(Option::is_some) { continue; }
            let offset = ranks.len(); ranks.resize(offset+n,None);
            menus.push(Menu { node:i,k:node.k,actions,intents,n,offset,sunk:node.board.score_of(),edges:[Edge::default();5] });
        }
        if menus.is_empty() { continue; }
        for w in 0..8 {
            if Instant::now() >= layer_end { break; }
            for (i,m) in menus.iter().enumerate() {
                let tag = u32::from(ply)*256 + i as u32*16 + w*2;
                let board = Arc::new(afterstate::public_probe(&nodes[m.node].board,stream(seed,tag)));
                dispatch(tx,&board,&m.actions[..m.n],table,ply+1,stream(seed,tag+1),m.offset,layer_end);
            }
            for _ in 0..ranks.len() {
                let Answer::Roll(slot,t) = answers.recv().unwrap() else { unreachable!() };
                ranks[slot] = t.rank;
                out.rollouts += u64::from(t.started); out.steps += u64::from(t.steps);
            }
            for m in &mut menus {
                let row = &ranks[m.offset..m.offset+m.n];
                if row.iter().any(Option::is_none) { continue; }
                for j in 1..m.n {
                    let mut p = WorldPair::default(); p.add(row[j].unwrap(),row[0].unwrap());
                    m.edges[j-1].push(p,1.);
                }
            }
        }
        let layer = Arc::make_mut(table);
        for m in &menus {
            if m.edges[0].worlds < 4 { continue; }
            out.priced += 1;
            let mut best = 0.; let mut choice = None;
            for j in 1..m.n {
                if let (Some(a),Some(bid)) = (m.intents[j],offer(m.edges[j-1],m.sunk)) {
                    if bid > best { best = bid; choice = Some(a); }
                }
            }
            if let Some(a) = choice { out.rules += usize::from(layer.insert(ply,m.k,a)); }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compare(base: &Engine, actions: &[i32], incumbent: usize, bank: &[World], g: &NnGuidance<'_>,
        workers: usize, seed: u32, until: Instant, tx: &mpsc::Sender<Job>, answers: &mpsc::Receiver<Answer>) -> Outcome {
    let mut out = Outcome::default();
    let now = Instant::now(); let time = until.saturating_duration_since(now);
    if time < Duration::from_millis(12) || bank.is_empty() { return out; }
    let mut arms = [incumbent;3]; let mut roots = [actions[incumbent];3]; let mut primary = [0.;3];
    let mut n = 1;
    while n < if workers >= 8 { 3 } else { 2 } {
        let mut top = f64::NEG_INFINITY;
        for j in 0..actions.len() {
            if arms[..n].contains(&j) { continue; }
            let e = edge(bank,j,incumbent);
            if e.worlds < 4 { continue; }
            let scale = (e.scale / f64::from(e.worlds)).max(1.);
            let future = (scale - f64::from(base.score_of())).max(1.);
            let upper = (e.mean + e.se()) / future;
            if upper < -0.08 || upper <= top { continue; }
            top = upper; arms[n] = j; roots[n] = actions[j]; primary[n] = e.mean/scale;
        }
        if !top.is_finite() { break; }
        n += 1;
    }
    if n < 2 { return out; }
    let mut reached = reach::collect(base,&roots[..n],g,stream(seed,0x314a),now+time.mul_f64(0.18).min(Duration::from_millis(16)));
    out.visits = reached.visits; out.contexts = reached.distinct; out.retained = reached.nodes.len(); out.steps = u64::from(reached.steps);
    reached.nodes.sort_unstable_by_key(|a| (a.ply,std::cmp::Reverse(a.visits),a.k));
    let mut table = Arc::new(Table::default());
    train(&mut reached.nodes,g,stream(seed,0x2993),now+time.mul_f64(0.64),tx,answers,&mut table,&mut out);
    if table.is_empty() { return out; }
    let width = (workers*2/n).clamp(1,32);
    let mut rows = vec![(None,0);width*n];
    let mut margins = [Edge::default();3]; let mut responsive = [0;3];
    let mut rng = stream(seed,0x7253); let mut strata = DrawStrata::new(base.pools.deck.len());
    for first in (0..48).step_by(width) {
        if Instant::now() >= until { break; }
        let count = width.min(48-first);
        for i in 0..count {
            let board = Arc::new(strata.world(base,&mut rng));
            dispatch(tx,&board,&roots[..n],&table,0,sample_u32(&mut rng),i*n,until);
        }
        for _ in 0..count*n {
            let Answer::Roll(slot,t) = answers.recv().unwrap() else { unreachable!() };
            rows[slot] = (t.rank,t.graph_changes);
            out.rollouts += u64::from(t.started); out.steps += u64::from(t.steps);
            out.hits += u64::from(t.graph_hits); out.changes += u64::from(t.graph_changes);
        }
        for row in rows[..count*n].chunks_exact(n).filter(|r| r.iter().all(|a| a.0.is_some())) {
            out.eval_worlds += 1;
            for j in 1..n {
                let mut p = WorldPair::default(); p.add(row[j].0.unwrap(),row[0].0.unwrap());
                margins[j].push(p,1.); responsive[j] += u32::from(row[j].1 > 0 || row[0].1 > 0);
            }
        }
    }
    if out.eval_worlds < 6 { return out; }
    let mut best = 0.;
    for j in 1..n {
        if responsive[j] < 2 { continue; }
        let e = margins[j]; let scale = (e.scale / f64::from(e.worlds)).max(1.);
        let bid = 0.75 * offer(e,base.score_of()).unwrap() / scale + 0.25 * primary[j];
        if bid > best { best = bid; out.chosen = Some(arms[j]); }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_consistent_improvement_of_remaining_points_enters_the_policy() {
        let gains = |xs: &[f64]| {
            let mut e = Edge::default();
            for &x in xs { e.push(WorldPair { gain:x, scale:1_001_000., n:1, preference:0 },1.); }
            offer(e,1_000_000)
        };
        assert!(gains(&[200.,200.,200.]).is_none());
        assert!(gains(&[200.,200.,200.,200.]).unwrap()>0.);
        assert!(gains(&[1800.,-220.,-220.,-220.]).unwrap()<0.);
    }
}
