//! Single-player tree search on one supplied physical board. Each edge fixes a command
//! *and* its ordered Select answers; snapshots are shared only along literal prefixes.
//! Closing a sampled branch means we stopped searching it, never that it is solved.
use super::*;

const NODES: usize = 96;
const HORIZON: usize = 120;
const SELECT_TRIES: u8 = 4;
const POLICY_KEYS: usize = 1024;

struct Candidate {
    action: i32,
    priority: f32,
    tries: u8,
}

struct Node {
    board: Engine,
    parent: usize,
    edge: Option<RecordedCommand>,
    depth: usize,
    children: Vec<usize>,
    pending: Vec<Candidate>,
    closed: bool,
    visits: u64,
    terminals: u64,
    peak: i32,
    sum: f64,
}

struct Tree<'a> {
    nodes: Vec<Node>,
    cap: usize,
    menu: Vec<i32>,
    root_menu: Vec<i32>,
    rng: u32,
    warm: Option<&'a PolicyMap>,
    phase: PolicyMap,
    floor: i32,
}

impl<'a> Tree<'a> {
    fn new(tape: u32, warm: Option<&'a PolicyMap>, cap: usize) -> Self {
        Self { nodes: Vec::with_capacity(cap), cap, menu: Vec::new(), root_menu: Vec::new(),
            rng: tape.max(1), warm, phase: PolicyMap::default(), floor: i32::MAX }
    }

    fn insert(&mut self, mut board: Engine, parent: usize, edge: Option<RecordedCommand>,
              filter: Option<&[i32]>) -> Option<usize> {
        let depth = if edge.is_some() { self.nodes[parent].depth + 1 } else { 0 };
        let closed = board.is_finished();
        let mut pending = Vec::new();
        if !closed {
            if depth >= HORIZON || !legal_menu(&mut board, &mut self.menu).1 || !board.unsupported.is_empty() { return None; }
            if let Some(legal) = filter {
                self.menu.retain(|a| legal.contains(a));
                self.root_menu.clone_from(&self.menu);
            }
            if self.menu.is_empty() { return None; }
            let has_card = self.menu.iter().any(|&a| a >= 0);
            pending.reserve(self.menu.len());
            for &action in &self.menu {
                let prior = self.warm.and_then(|p| p.get(&move_code(&board, action))).copied().unwrap_or(0.0);
                let priority = prior + move_bias(&board, action, has_card) + 2.0 * sample_f32(&mut self.rng);
                pending.push(Candidate { action, priority, tries: 0 });
            }
        }
        let id = self.nodes.len();
        if edge.is_some() { self.nodes[parent].children.push(id); }
        self.nodes.push(Node { board, parent, edge, depth, children: Vec::new(), pending, closed,
            visits: 0, terminals: 0, peak: i32::MIN, sum: 0.0 });
        Some(id)
    }

    // Try each action before retrying an action that fired a Select. Sampled duplicates
    // cost a real command but are not separate arms. Hosted holds still use the host rule.
    fn expand(&mut self, at: usize, stats: &mut SearchStats) -> Option<usize> {
        let n = &self.nodes[at];
        let slot = n.pending.iter().enumerate().max_by(|(_, a), (_, b)|
            b.tries.cmp(&a.tries).then_with(|| a.priority.total_cmp(&b.priority)))?.0;
        let action = n.pending[slot].action;
        let mut board = n.board.clone();
        let seed = sample_u32(&mut self.rng);
        PICKS.with_borrow_mut(|p| { p.actual.clear(); p.hint.clear(); p.rng = seed; });
        board.select_live = true;
        board.select_fired = false;
        stats.steps += 1;
        let ok = board.step(action).is_ok();
        board.select_live = false;
        board.select_fired = false;
        let selects = PICKS.with_borrow_mut(|p| std::mem::take(&mut p.actual));
        let n = &mut self.nodes[at];
        n.pending[slot].tries += 1;
        if selects.is_empty() || n.pending[slot].tries == SELECT_TRIES { n.pending.swap_remove(slot); }
        if !ok || !board.unsupported.is_empty() { return None; }
        if self.nodes[at].children.iter().any(|&id| self.nodes[id].edge.as_ref()
            .is_some_and(|e| e.action == action && e.selects == selects)) { return None; }
        self.insert(board, at, Some(RecordedCommand { action, selects }), None)
    }

    fn child(&self, at: usize) -> Option<usize> {
        let n = &self.nodes[at];
        let scale = (f64::from(self.nodes[0].peak) - f64::from(self.floor)).max(1.0);
        let log_n = (n.visits as f64 + 2.0).ln();
        let mut pick = None;
        let mut high = f64::NEG_INFINITY;
        for &id in &n.children {
            let c = &self.nodes[id];
            if c.closed { continue; }
            let value = if c.terminals == 0 { 0.0 } else {
                // Favor attainable peaks without betting the whole budget on one lucky tail.
                (0.7 * f64::from(c.peak) + 0.3 * (c.sum / c.terminals as f64) - f64::from(self.floor)) / scale
            };
            let ucb = value + 0.65 * (log_n / c.visits.max(1) as f64).sqrt();
            if ucb > high { pick = Some(id); high = ucb; }
        }
        pick
    }

    fn reinforce(policy: &mut PolicyMap, key: u64, advantage: f32) {
        if let Some(w) = policy.get_mut(&key) { *w = (*w + advantage).clamp(-2.0, 2.0); }
        else if policy.len() < POLICY_KEYS { policy.insert(key, advantage); }
    }

    fn observe(&mut self, at: usize, line: &BestLine) {
        let score = line.rank.score;
        let done = line.rank != LineRank::MIN;
        let root = &self.nodes[0];
        let signal = if done && root.terminals != 0 {
            let scale = (f64::from(root.peak.max(score)) - f64::from(self.floor.min(score))).max(1.0);
            (0.4 * (f64::from(score) - root.sum / root.terminals as f64) / scale) as f32
        } else { 0.0 };
        if done { self.floor = self.floor.min(score); }
        // A cheap, bounded continuation policy shared by all leaves. Only actual terminal
        // outcomes train it; estimates/cutoffs do not masquerade as low-scoring games.
        if signal != 0.0 {
            for (options, chosen) in line.seq.menus() {
                Self::reinforce(&mut self.phase, options[chosen].0, signal);
            }
        }
        let mut id = at;
        loop {
            let n = &mut self.nodes[id];
            n.visits += 1;
            if done { n.terminals += 1; n.peak = n.peak.max(score); n.sum += f64::from(score); }
            let Some(edge) = &n.edge else { break };
            let action = edge.action;
            id = n.parent;
            if signal != 0.0 {
                let before = &self.nodes[id].board;
                Self::reinforce(&mut self.phase, move_key(before, action, move_context::<true>(before)), signal);
            }
        }
    }

    fn run(&mut self, root: &Engine, legal: &[i32], limit: u64, deadline: Option<Instant>) -> (BestLine, SearchStats) {
        let mut best = BestLine::empty(-1);
        let mut stats = SearchStats { steps: 0, rollouts: 0 };
        let expired = || deadline.is_some_and(|d| Instant::now() >= d);
        if limit == 0 || legal.is_empty() || expired() || root.is_finished() || !root.unsupported.is_empty()
            || self.insert(root.clone(), 0, None, Some(legal)).is_none() { return (best, stats); }
        'search: while stats.steps < limit && !self.nodes[0].closed && !expired() {
            let mut at = 0;
            loop {
                let n = &self.nodes[at];
                let child = self.child(at);
                let width = 1 + ((n.visits as f64 * 0.5).sqrt() as usize);
                if !n.pending.is_empty() && self.nodes.len() < self.cap && (n.children.len() < width || child.is_none()) {
                    let Some(id) = self.expand(at, &mut stats) else { continue 'search };
                    at = id;
                    break;
                }
                if let Some(id) = child { at = id; continue; }
                if n.pending.is_empty() { self.nodes[at].closed = true; continue 'search; }
                // Arena full: continue sampling from this exact leaf, without cloning or
                // replaying the root prefix. Untried commands here remain available.
                break;
            }
            let n = &self.nodes[at];
            let mut line = if n.board.is_finished() {
                stats.rollouts += 1;
                let mut terminal = BestLine::empty(-1);
                terminal.rank = LineRank::of(&n.board);
                terminal
            } else {
                if stats.steps >= limit || expired() { break; }
                let end = stats.steps.saturating_add((HORIZON - n.depth) as u64).min(limit);
                playout_credits::<true>(&n.board, &self.phase, &mut self.rng,
                    (at == 0).then_some(self.root_menu.as_slice()), 1.0, &mut stats, end)
            };
            self.observe(at, &line);
            if line.rank > best.rank {
                let mut commands = Vec::with_capacity(self.nodes[at].depth + line.commands.len());
                let mut id = at;
                while let Some(edge) = &self.nodes[id].edge {
                    commands.push(edge.clone());
                    id = self.nodes[id].parent;
                }
                commands.reverse();
                commands.append(&mut line.commands);
                best = BestLine { first_action: commands[0].action, commands, rank: line.rank, seq: Default::default() };
            }
        }
        (best, stats)
    }
}

pub(super) fn search(root: &Engine, legal: &[i32], limit: u64, deadline: Option<Instant>, tape: u32,
                     warm: Option<&PolicyMap>) -> (BestLine, SearchStats) {
    Tree::new(tape, warm, limit.saturating_add(1).min(NODES as u64) as usize).run(root, legal, limit, deadline)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_tree_branches_and_replays_the_same_terminal_under_a_cap() {
        let mut root = super::super::tests::juice_root();
        for _ in 0..3 { root.drinks.push(Drink::new(data!("juice")).unwrap()); }
        let legal = [-2, -3]; // Native menu also has two other drinks and pass.
        let run = || {
            let mut tree = Tree::new(317, None, 12);
            let (line, stats) = tree.run(&root, &legal, 2048, None);
            assert_eq!(tree.nodes.len(), tree.cap);
            assert_eq!(tree.nodes[0].children.len(), 2);
            assert!(tree.nodes.iter().any(|n| n.depth >= 3));
            assert!(stats.rollouts > tree.nodes.len() as u64 && stats.steps <= 2048);
            assert_eq!(line.rank.score, 300);
            assert!(legal.contains(&line.first_action));
            assert_eq!(Guide::follow(&root, &line.commands, |_| ()), Some(line.rank));
            let cmds: Vec<_> = line.commands.into_iter().map(|c| (c.action, c.selects)).collect();
            (cmds, stats.steps, stats.rollouts)
        };
        assert_eq!(run(), run());
        let (cut, stats) = search(&root, &legal, 1, None, 317, None);
        assert!(cut.commands.is_empty());
        assert_eq!((cut.rank, stats.steps), (LineRank::MIN, 1));
    }
}
