//! Sample physical command paths on a batch-local tree. A prefix/action has one
//! salted Select outcome, shared by both samplers; this does not enumerate Selects.
use super::*;
use std::hash::{DefaultHasher, Hasher};

const WIDTH: usize = 8;
const HORIZON: usize = 120;
const ROOT: usize = usize::MAX;

#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Work {
    greedy_completed: bool,
    started_batches: u64,
    completed_batches: u64,
    // Includes the base and every terminal reached in an interrupted batch.
    completed_paths: u64,
    // Final sample size; a priced absorbing leaf can subsequently be displaced.
    completed_batch_samples: u64,
    // Exact identities of ALL terminals reached, pooled only AFTER deduplication
    // within each completed batch. Never compare paths across different salts.
    unique_terminal_paths_in_completed_batches: u64,
    duplicate_terminal_paths_in_completed_batches: u64,
    two_survivor_branches: u64,
    // Actual prefix commands reused by the second successfully stepped child.
    shared_prefix_steps: u64,
    network_menus: u64,
}

fn keyed(key: u64, label: u64) -> u64 {
    let mut h = DefaultHasher::new();
    h.write_u64(key);
    h.write_u64(label);
    h.finish()
}

fn open_unit(rng: &mut u32) -> f64 {
    (f64::from(sample_u32(rng)) + 0.5) * (1.0 / 4_294_967_296.0)
}

#[derive(Clone, Copy)]
struct Priority { log_mass: f64, maximum: f64 }

impl Priority {
    fn root(rng: &mut u32) -> Self {
        Self { log_mass: 0.0, maximum: -(-open_unit(rng).ln()).ln() }
    }

    fn split(self, rng: &mut u32) -> [Self; 2] {
        let mut pair = [self; 2];
        pair[0].log_mass += (5.0f64 / 6.0).ln();
        pair[1].log_mass += (1.0f64 / 6.0).ln();
        // In exponential-race time the parent is the first arrival. Its winner
        // is categorical, independent of that time. By memorylessness the other
        // arrival is exp(-parent) + Exp(rate = sibling's subtree mass).
        let winner = usize::from(uniform_teacher_draw(sample_u32(rng), 0.0));
        let loser = &mut pair[1 - winner];
        let extra = loser.log_mass - (-open_unit(rng).ln()).ln();
        let p = self.maximum;
        loser.maximum = p.min(extra) - (-(p - extra).abs()).exp().ln_1p();
        pair
    }
}

// The simulator and the small deterministic test tree share the whole sampler,
// including admission, absorption, cloning, command recording and accounting.
trait Tree {
    type Board: Clone;
    fn menu(&mut self, board: &mut Self::Board, root: bool, work: &mut Work) -> Option<(i32, Option<i32>)>;
    fn step(&mut self, board: &mut Self::Board, action: i32, select_seed: Option<u32>) -> Option<RecordedCommand>;
    fn terminal(&self, board: &Self::Board) -> Option<LineRank>;
}

struct Teacher<'a, 'n> {
    legal: &'a [i32], nn: &'a NnGuidance<'n>, actions: Vec<i32>, ws: crate::nn::PolicyWorkspace,
}

impl Tree for Teacher<'_, '_> {
    type Board = Engine;
    fn menu(&mut self, b: &mut Engine, root: bool, work: &mut Work) -> Option<(i32, Option<i32>)> {
        if root { b.select_live = true; }
        if !legal_menu(b, &mut self.actions).1 || !b.unsupported.is_empty() { return None; }
        if root { self.actions.retain(|a| self.legal.contains(a)); }
        let &first = self.actions.first()?;
        if self.actions.len() == 1 { return Some((first, None)); }
        work.network_menus += 1;
        let bids = teacher_bids(self.nn, b, &self.actions, &mut self.ws)?;
        // Strict comparisons, including signed-zero ties, exactly as in sample_teacher.
        let (mut top, mut next) = if bids[1] > bids[0] { (1, 0) } else { (0, 1) };
        for i in 2..bids.len() {
            if bids[i] > bids[top] { next = top; top = i; }
            else if bids[i] > bids[next] { next = i; }
        }
        Some((self.actions[top], Some(self.actions[next])))
    }

    fn step(&mut self, b: &mut Engine, action: i32, select_seed: Option<u32>) -> Option<RecordedCommand> {
        if let Some(seed) = select_seed { reset_picks(seed); }
        let ok = b.step(action).is_ok();
        let selects = if std::mem::take(&mut b.select_fired) {
            PICKS.with_borrow_mut(|p| std::mem::take(&mut p.actual))
        } else { Vec::new() };
        (ok && b.unsupported.is_empty()).then_some(RecordedCommand { action, selects })
    }

    fn terminal(&self, b: &Engine) -> Option<LineRank> { b.is_finished().then(|| LineRank::of(b)) }
}

#[derive(Clone)]
struct Seat<B> { board: B, tip: usize, key: u64, priority: Priority, terminal: bool }

impl<B: Clone> Seat<B> {
    fn root(root: &B, salt: u64, priority: Priority) -> Self {
        Self { board: root.clone(), tip: ROOT, key: salt, priority, terminal: false }
    }
}

struct Edge { prev: usize, command: RecordedCommand }

struct Search {
    until: Instant, stats: SearchStats, work: Work, best: BestLine,
    // Reused each batch, at most WIDTH * HORIZON new edges (no terminal padding).
    edges: Vec<Edge>, terminals: Vec<(u64, usize)>,
}

impl Search {
    fn new(until: Instant) -> Self {
        Self { until, stats: SearchStats { steps: 0, rollouts: 0 }, work: Work::default(), best: BestLine::empty(-1),
            edges: Vec::with_capacity(HORIZON), terminals: Vec::with_capacity(WIDTH) }
    }

    fn live(&self) -> bool { Instant::now() < self.until }

    fn advance<T: Tree>(&mut self, tree: &mut T, s: &mut Seat<T::Board>, a: i32, salted: bool) -> Option<()> {
        if !self.live() { return None; }
        if salted { s.key = keyed(s.key, u64::from(a as u32)); }
        self.stats.steps += 1;
        let command = tree.step(&mut s.board, a, salted.then_some((s.key >> 32) as u32))?;
        if !self.live() { return None; }
        let tip = self.edges.len();
        self.edges.push(Edge { prev: s.tip, command });
        s.tip = tip;
        if let Some(rank) = tree.terminal(&s.board) {
            if !self.live() { return None; }
            s.terminal = true;
            self.work.completed_paths += 1;
            self.terminals.push((s.key, tip));
            if rank > self.best.rank {
                self.best.commands.clear();
                let mut i = tip;
                while i != ROOT {
                    self.best.commands.push(self.edges[i].command.clone());
                    i = self.edges[i].prev;
                }
                self.best.commands.reverse();
                self.best.first_action = self.best.commands[0].action;
                self.best.rank = rank;
            }
        }
        Some(())
    }

    fn direct<T: Tree>(&mut self, tree: &mut T, root: &T::Board, salt: u64, rng: &mut u32, noisy: bool) -> Option<()> {
        self.stats.rollouts += 1;
        let mut s = Seat::root(root, salt, Priority { log_mass: 0.0, maximum: 0.0 });
        for d in 0..HORIZON {
            if !self.live() { break; }
            let (first, second) = tree.menu(&mut s.board, d == 0, &mut self.work)?;
            let action = second.filter(|_| noisy && uniform_teacher_draw(sample_u32(rng), 0.0)).unwrap_or(first);
            self.advance(tree, &mut s, action, noisy)?;
            if s.terminal { return Some(()); }
        }
        None
    }

    fn same_path(edges: &[Edge], mut a: usize, mut b: usize) -> bool {
        while a != b {
            if a == ROOT || b == ROOT { return false; }
            let (x, y) = (&edges[a], &edges[b]);
            if x.command.action != y.command.action || x.command.selects != y.command.selects { return false; }
            (a, b) = (x.prev, y.prev);
        }
        true
    }

    fn finish_batch(&mut self, samples: usize) {
        self.work.completed_batches += 1;
        self.work.completed_batch_samples += samples as u64;
        // Hashes only filter comparisons: check the complete ordered witness
        // before declaring a duplicate, even on a path-key collision.
        self.terminals.sort_unstable_by_key(|&(key, _)| key);
        for group in self.terminals.chunk_by(|a, b| a.0 == b.0) {
            for (i, &(_, tip)) in group.iter().enumerate() {
                if group[..i].iter().any(|&(_, other)| Self::same_path(&self.edges, tip, other)) {
                    self.work.duplicate_terminal_paths_in_completed_batches += 1;
                } else { self.work.unique_terminal_paths_in_completed_batches += 1; }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Proposal { parent: usize, action: Option<i32>, priority: Priority }

struct Beam<B> { seats: Vec<Seat<B>>, proposals: Vec<Proposal> }

impl<B: Clone> Beam<B> {
    fn new() -> Self { Self { seats: Vec::with_capacity(WIDTH), proposals: Vec::with_capacity(2 * WIDTH) } }

    fn draw<T: Tree<Board = B>>(&mut self, tree: &mut T, root: &B, salt: u64, rng: &mut u32, search: &mut Search) -> Option<usize> {
        self.seats.clear();
        self.seats.push(Seat::root(root, salt, Priority::root(rng)));
        search.stats.rollouts += 1;
        for depth in 0..HORIZON {
            self.proposals.clear();
            for (parent, s) in self.seats.iter_mut().enumerate() {
                if !search.live() { return None; }
                let mut offer = |action, priority| self.proposals.push(Proposal { parent, action, priority });
                if s.terminal { offer(None, s.priority); continue; }
                let (first, second) = tree.menu(&mut s.board, depth == 0, &mut search.work)?;
                if let Some(second) = second {
                    let [a, b] = s.priority.split(rng);
                    offer(Some(first), a);
                    offer(Some(second), b);
                } else { offer(Some(first), s.priority); }
            }
            // One global cut at this depth. No engine evaluation or score (even
            // a known terminal's score) enters the choice of survivors.
            self.proposals.sort_unstable_by(|a, b| b.priority.maximum.total_cmp(&a.priority.maximum)
                .then_with(|| a.parent.cmp(&b.parent)).then_with(|| a.action.cmp(&b.action)));
            self.proposals.truncate(WIDTH);
            let mut count = [0u8; WIDTH];
            for p in &self.proposals { count[p.parent] += 1; }
            let mut spare = (0..WIDTH).filter(|&i| count[i] == 0);
            let mut forked = [false; WIDTH];
            for p in &mut self.proposals {
                if count[p.parent] == 2 && !forked[p.parent] {
                    // Both children survived: only now duplicate their board.
                    // Keep one child in place, reuse a discarded or unused seat.
                    let sibling = self.seats[p.parent].clone();
                    forked[p.parent] = true;
                    p.parent = spare.next().unwrap();
                    if p.parent == self.seats.len() { self.seats.push(sibling); }
                    else { self.seats[p.parent] = sibling; }
                    search.stats.rollouts += 1;
                }
            }
            for p in &self.proposals {
                if let Some(a) = p.action {
                    let s = &mut self.seats[p.parent];
                    s.priority = p.priority;
                    search.advance(tree, s, a, true)?;
                    if forked[p.parent] {
                        search.work.two_survivor_branches += 1;
                        search.work.shared_prefix_steps += depth as u64;
                    }
                }
            }
            if self.seats.iter().all(|s| s.terminal) { return Some(self.seats.len()); }
        }
        None
    }
}

pub(super) fn search(root: &Engine, legal: &[i32], nn: &NnGuidance<'_>, tape: u32, until: Instant,
                     treatment: bool) -> (BestLine, SearchStats, Work) {
    let mut run = Search::new(until);
    if !root.is_finished() && root.unsupported.is_empty() && !legal.is_empty() && run.live() {
        let mut teacher = Teacher { legal, nn, actions: Vec::with_capacity(12), ws: Default::default() };
        let mut rng = tape.max(1);
        // Preserve the original greedy Select tape, initialized by the driver.
        run.work.greedy_completed = run.direct(&mut teacher, root, u64::from(tape), &mut rng, false).is_some();
        let mut beam = treatment.then(Beam::new);
        while run.live() {
            let salt = keyed(u64::from(tape) ^ 0x4241_5443_4800_0000, run.work.started_batches);
            run.work.started_batches += 1;
            // Separate the policy race/draw tape from every physical Select tape.
            rng = keyed(salt, 0x504f_4c49_4359) as u32;
            run.edges.clear();
            run.terminals.clear();
            let samples = if let Some(beam) = &mut beam {
                beam.draw(&mut teacher, root, salt, &mut rng, &mut run)
            } else {
                let mut n = 0;
                for _ in 0..WIDTH {
                    if !run.live() { break; }
                    n += usize::from(run.direct(&mut teacher, root, salt, &mut rng, true).is_some());
                }
                (n == WIDTH).then_some(n)
            };
            if let Some(n) = samples { run.finish_batch(n); }
        }
    }
    (run.best, run.stats, run.work)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conditioned_exponential_race_preserves_parent_and_stays_finite() {
        let mut rng = 987_654;
        let mut runner_wins = 0;
        for i in 0..6000 {
            let p = Priority { log_mass: -120.0, maximum: [900.0, -110.0, -115.0][i % 3] };
            let [a, b] = p.split(&mut rng);
            assert_eq!(p.maximum, a.maximum.max(b.maximum));
            assert!(a.maximum.min(b.maximum).is_finite() && a.maximum.min(b.maximum) < p.maximum);
            let relative_mass = (a.log_mass - p.log_mass).exp() + (b.log_mass - p.log_mass).exp();
            assert!((relative_mass - 1.0).abs() < 1e-14);
            runner_wins += usize::from(b.maximum == p.maximum);
        }
        assert!((900..1100).contains(&runner_wins));
    }

    // One early terminal, then a forced step and a second pair. The same slot
    // number used at a different prefix is a different physical decision.
    struct Tiny;
    impl Tree for Tiny {
        type Board = u8;
        fn menu(&mut self, s: &mut u8, root: bool, _: &mut Work) -> Option<(i32, Option<i32>)> {
            assert_eq!(root, *s == 0);
            match *s { 0 => Some((6, Some(9))), 1 => Some((-1, None)), 2 => Some((6, Some(7))), _ => panic!("expanded absorbing terminal") }
        }
        fn step(&mut self, s: &mut u8, a: i32, seed: Option<u32>) -> Option<RecordedCommand> {
            *s = match (*s, a) { (0, 6) => 3, (0, 9) => 1, (1, -1) => 2, (2, 6) => 4, (2, 7) => 5, _ => panic!("non-menu step") };
            let seed = seed.unwrap() as usize;
            Some(RecordedCommand { action: a, selects: vec![vec![seed & 255], vec![seed >> 8]] })
        }
        fn terminal(&self, s: &u8) -> Option<LineRank> {
            (*s >= 3).then(|| LineRank { score: i32::from(*s), ..LineRank::MIN })
        }
    }

    fn witness(edges: &[Edge], mut tip: usize) -> Vec<(i32, Vec<Vec<usize>>)> {
        let mut path = Vec::new();
        while tip != ROOT {
            let c = &edges[tip].command;
            path.push((c.action, c.selects.clone()));
            tip = edges[tip].prev;
        }
        path.reverse();
        path
    }

    #[test]
    fn variable_length_beam_exhausts_tree_once_and_iid_reuses_identical_selects() {
        let until = Instant::now() + Duration::from_secs(5);
        let salt = 147;
        let mut beam = Beam::new();
        let mut run = Search::new(until);
        let mut rng = 9821;
        let n = beam.draw(&mut Tiny, &0, salt, &mut rng, &mut run).unwrap();
        run.finish_batch(n);
        assert_eq!((n, run.stats.steps, run.work.completed_paths), (3, 5, 3));
        assert_eq!((run.work.two_survivor_branches, run.work.shared_prefix_steps), (2, 2));
        assert_eq!((run.work.unique_terminal_paths_in_completed_batches, run.work.duplicate_terminal_paths_in_completed_batches), (3, 0));
        let paths: Vec<_> = run.terminals.iter().map(|&(_, tip)| witness(&run.edges, tip)).collect();
        let mut actions: Vec<Vec<i32>> = paths.iter().map(|p| p.iter().map(|c| c.0).collect()).collect();
        actions.sort();
        assert_eq!(actions, [vec![6], vec![9, -1, 6], vec![9, -1, 7]]);

        let mut iid = Search::new(until);
        for _ in 0..WIDTH { iid.direct(&mut Tiny, &0, salt, &mut rng, true).unwrap(); }
        iid.finish_batch(WIDTH);
        for &(_, tip) in &iid.terminals { assert!(paths.contains(&witness(&iid.edges, tip))); }
        let unique = iid.work.unique_terminal_paths_in_completed_batches;
        assert!((1..=3).contains(&unique));
        assert_eq!(iid.work.duplicate_terminal_paths_in_completed_batches, WIDTH as u64 - unique);
    }
}
