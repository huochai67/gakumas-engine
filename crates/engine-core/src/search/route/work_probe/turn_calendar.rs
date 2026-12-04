//! Offline search on a single certified root. A mutation changes a turn's policy,
//! not a recorded action: only the strictly replayed prefix before that turn survives.
use super::*;

pub mod design;
mod playout;

pub const LANE_MS: u64 = 200;
const GROUP: usize = 8;

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
enum Method { Noisy, Redraw, Walk, Climb }

#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Work {
    founders: u64,
    completed_mutations: u64,
    adoptions: u64, // mutations only; installing an independent founder is a reset
    inherited_score_improvements: u64,
    audit_commands: u64, // candidate suffix audits, including interrupted ones
    reused_prefix_commands: u64, // prefix skipped at the start of each mutation rollout
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Arm {
    method: Method,
    score: i32,
    first: i32,
    first_selects: Vec<Vec<usize>>,
    steps: u64,
    rollouts: u64,
    search_ms: f64,
    verify_commands: usize,
    verify_prompts: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    work: Option<Work>,
}

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

// A trial number identifies the same proposal randomness in every arm, even
// when a previous founder failed or walk and climb have different eligible turns.
struct Draw(u64);
impl Draw {
    fn new(tape: u32, trial: u64) -> Self { Self(mix(mix(u64::from(tape)).wrapping_add(trial))) }
    fn founder(&self) -> u64 { mix(self.0 ^ 0x299f_31d0_08a2_efa9) }
    fn replacement(&self) -> u64 { mix(self.0 ^ 0x082e_fa98_ec4e_6c89) }
    fn anchor(&self, n: usize) -> Option<usize> {
        if n == 0 { return None; }
        let n = n as u64;
        let threshold = n.wrapping_neg() % n;
        let mut address = self.0 ^ 0xa409_3822_299f_31d0;
        loop {
            let x = mix(address);
            if x >= threshold { return Some((x % n) as usize); }
            address = address.wrapping_add(0x9e37_79b9_7f4a_7c15);
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Calendar { seed: u64, edits: [(i32, u64); GROUP - 1], len: usize }
impl Calendar {
    fn gene(&self, turn: i32) -> u64 {
        self.edits[..self.len].iter().find(|e| e.0 == turn)
            .map_or_else(|| mix(self.seed ^ mix(u64::from(turn as u32))), |e| e.1)
    }
    fn changed(mut self, turn: i32, replacement: u64) -> Self {
        let gene = replacement ^ u64::from(replacement == self.gene(turn));
        if let Some(e) = self.edits[..self.len].iter_mut().find(|e| e.0 == turn) {
            e.1 = gene;
        } else {
            self.edits[self.len] = (turn, gene);
            self.len += 1;
        }
        self
    }
}

struct Anchor {
    command: usize, // absolute index in THIS parent's commands; never a turn ordinal
    turn: i32,
    board: Option<Engine>, // the original root is already available at command zero
}

#[derive(Default)]
struct Parent {
    calendar: Calendar,
    commands: Vec<RecordedCommand>,
    anchors: Vec<Anchor>, // distinct choice turns, in execution order
    score: i32,
    depth: u8,
}

impl Parent {
    fn accepts(&self, method: Method, founder: bool, score: i32) -> bool {
        match method {
            Method::Walk => true,
            Method::Climb => founder || score > self.score,
            Method::Redraw | Method::Noisy => false,
        }
    }
    fn adopt(&mut self, founder: bool, score: i32, work: &mut Work) {
        if founder {
            self.depth = 0;
        } else {
            work.adoptions += 1;
            work.inherited_score_improvements += u64::from(self.depth != 0 && score > self.score);
            self.depth += 1;
        }
        self.score = score;
    }
    fn splice(&mut self, prefix: usize, keep_anchors: usize, suffix: &mut Vec<RecordedCommand>,
              anchors: &mut Vec<Anchor>) {
        self.commands.truncate(prefix);
        self.commands.append(suffix);
        self.anchors.truncate(keep_anchors);
        self.anchors.append(anchors);
    }
}

// Capture only choice-turn starts, and only when the candidate could become a
// parent. Never modify the existing checkpoints until this entire audit passes.
#[allow(clippy::too_many_arguments)]
fn audit(start: &Engine, prefix: usize, mutation: bool, keep: bool, leaf: &playout::Leaf,
         rank: LineRank, until: Instant, anchors: &mut Vec<Anchor>, work: &mut Work) -> bool {
    anchors.clear();
    let mut i = prefix;
    let mut last_turn = None;
    let mut choice = 0;
    let replayed = Guide::follow_while(start, &leaf.commands, |b| {
        if Instant::now() >= until { return false; }
        if last_turn != Some(b.turn) && leaf.choice_turns.get(choice) == Some(&b.turn) {
            choice += 1;
            // At the mutation pivot, the parent already owns this exact board.
            if keep && !(mutation && i == prefix) {
                anchors.push(Anchor { command: i, turn: b.turn, board: (i != 0).then(|| b.clone()) });
            }
        }
        last_turn = Some(b.turn);
        work.audit_commands += 1;
        i += 1;
        true
    });
    replayed == Some(rank) && choice == leaf.choice_turns.len() && Instant::now() < until
}

fn search(root: &Engine, legal: &[i32], nn: &NnGuidance<'_>, tape: u32, method: Method,
          until: Instant) -> (BestLine, SearchStats, Work) {
    let mut parent = Parent::default();
    let mut best = BestLine::empty(-1);
    let mut stats = SearchStats { steps: 0, rollouts: 0 };
    let mut work = Work::default();
    let mut leaf = playout::Leaf::default();
    let mut anchors = Vec::new();
    for trial in 0.. {
        if Instant::now() >= until { break; }
        let draw = Draw::new(tape, trial);
        let founder = method == Method::Redraw || trial % GROUP as u64 == 0;
        let (pivot, start, prefix, calendar) = if founder {
            // If this founder fails, no mutation in its group can use an old parent.
            parent.commands.clear();
            parent.anchors.clear();
            (None, root, 0, Calendar { seed: draw.founder(), ..Default::default() })
        } else {
            let Some(p) = draw.anchor(parent.anchors.len()) else { continue; };
            let a = &parent.anchors[p];
            work.reused_prefix_commands += a.command as u64;
            (Some(p), a.board.as_ref().unwrap_or(root), a.command,
                parent.calendar.changed(a.turn, draw.replacement()))
        };
        let mask = (prefix == 0).then_some(legal);
        let Some(rank) = leaf.play(start, mask, prefix, nn, |t| calendar.gene(t), until, &mut stats) else { continue; };
        if leaf.commands.is_empty() || prefix + leaf.commands.len() > 120 ||
            mask.is_some_and(|m| !m.contains(&leaf.commands[0].action)) { continue; }
        let adopt = parent.accepts(method, founder, rank.score);
        // Trial seven's parent expires before the next proposal. Price and count
        // an adoption normally, but don't clone checkpoints no child can use.
        let carry = adopt && trial % GROUP as u64 != (GROUP - 1) as u64;
        if !audit(start, prefix, !founder, carry, &leaf, rank, until, &mut anchors, &mut work) { continue; }
        if founder { work.founders += 1; } else { work.completed_mutations += 1; }
        if carry {
            // A new suffix can shorten, remove or move later choices. Retain
            // the pivot checkpoint only if this new path still has a choice there.
            let keep = pivot.map_or(0, |p| p + usize::from(leaf.choice_turns.first() == Some(&start.turn)));
            parent.splice(prefix, keep, &mut leaf.commands, &mut anchors);
            parent.calendar = calendar;
        }
        if adopt { parent.adopt(founder, rank.score, &mut work); }
        if rank > best.rank {
            if carry {
                best.commands.clone_from(&parent.commands);
            } else if prefix == 0 {
                std::mem::swap(&mut best.commands, &mut leaf.commands);
            } else {
                best.commands.clear();
                best.commands.extend_from_slice(&parent.commands[..prefix]);
                best.commands.append(&mut leaf.commands);
            }
            best.rank = rank;
            best.first_action = best.commands[0].action;
        }
    }
    (best, stats, work)
}

pub fn measure(root: &Engine, public: &[i32], tape: u32, order: u8, hold: Option<usize>,
               nn: &NnGuidance<'_>) -> R<Vec<Arm>> {
    let methods = [Method::Noisy, Method::Redraw, Method::Walk, Method::Climb];
    let mut arms = Vec::with_capacity(methods.len());
    for i in 0..methods.len() {
        let method = methods[(i + usize::from(order)) % methods.len()];
        let start = Instant::now();
        let budget = Duration::from_millis(LANE_MS);
        let deadline = start + budget;
        let until = deadline - budget / 20;
        let _hold = AutoDeckHoldGuard::set(hold);
        reset_picks(tape);
        let legal = checked_menu(&mut root.clone(), public)?;
        let (mut line, stats, work) = if method == Method::Noisy {
            let (line, stats) = teacher_policy::restarts(root, &legal, nn, tape, until);
            (line, stats, None)
        } else {
            let (line, stats, work) = search(root, &legal, nn, tape, method, until);
            (line, stats, Some(work))
        };
        let first = line.commands.first().map(|c| c.action).filter(|a| legal.contains(a))
            .ok_or_else(|| format!("{method:?}: no completed line with a public first command"))?;
        if line.rank == LineRank::MIN || line.commands.len() > 120 || Instant::now() >= deadline ||
            Guide::follow_while(root, &line.commands, |_| Instant::now() < deadline) != Some(line.rank) {
            return Err(format!("{method:?}: timed original-root replay failed"));
        }
        let verify_commands = line.commands.len();
        let verify_prompts = line.commands.iter().map(|c| c.selects.len()).sum();
        let first_selects = std::mem::take(&mut line.commands[0].selects);
        let score = line.rank.score;
        drop(line);
        drop(_hold);
        let elapsed = start.elapsed();
        if elapsed >= budget { return Err(format!("{method:?}: original-root price exceeded {LANE_MS}ms")); }
        arms.push(Arm { method, first, first_selects, score, steps: stats.steps, rollouts: stats.rollouts,
            search_ms: elapsed.as_secs_f64() * 1000., verify_commands, verify_prompts, work });
    }
    Ok(arms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn climb_and_blind_inheritance_use_the_last_adopted_raw_score() {
        for (method, (adoptions, gains)) in [(Method::Climb, (2, 1)), (Method::Walk, (6, 3))] {
            let mut p = Parent::default();
            let mut w = Work::default();
            p.adopt(true, 50, &mut w);
            for score in [51, 30, 45, 51, 51] {
                if p.accepts(method, false, score) { p.adopt(false, score, &mut w); }
            }
            if p.accepts(method, false, 52) { p.adopt(false, 52, &mut w); }
            assert_eq!((w.adoptions, w.inherited_score_improvements), (adoptions, gains));
            p.adopt(true, 10, &mut w);
            p.adopt(false, 52, &mut w);
            assert_eq!(w.inherited_score_improvements, gains);
        }
    }

    #[test]
    fn audited_turn_start_replays_the_suffix_but_never_survives_a_changed_prefix() {
        let mut root = crate::search::route::tests::juice_root();
        root.limit_turn = 2;
        let commands = |actions: &[i32]| actions.iter().map(|&action| RecordedCommand {
            action, selects: Vec::new(),
        }).collect::<Vec<_>>();
        let mut leaf = playout::Leaf::default();
        leaf.commands = commands(&[-1, -2, -1]);
        leaf.choice_turns = vec![1, 2];
        let rank = Guide::follow(&root, &leaf.commands, |_| ()).unwrap();
        let until = Instant::now() + Duration::from_secs(1);
        let mut checkpoints = Vec::new();
        let mut work = Work::default();
        assert!(audit(&root, 0, false, true, &leaf, rank, until, &mut checkpoints, &mut work));
        assert_eq!(checkpoints.len(), 2);
        assert_eq!(checkpoints[1].command, 1);
        let later = checkpoints[1].board.as_ref().unwrap();
        assert_eq!(later.turn, 2);
        assert_eq!(Guide::follow(later, &leaf.commands[1..], |_| ()), Some(rank));

        // Spend the only drink before advancing instead. Turn two still exists,
        // but is no longer an eligible choice and its old drink is not playable.
        leaf.commands = commands(&[-2, -1, -1]);
        leaf.choice_turns = vec![1];
        let changed = Guide::follow(&root, &leaf.commands, |_| ()).unwrap();
        assert!(audit(&root, 0, true, true, &leaf, changed, until, &mut checkpoints, &mut work));
        assert!(checkpoints.is_empty()); // pivot is retained by splice, no later anchor
        assert!(Guide::follow(&root, &commands(&[-2, -1, -2, -1]), |_| ()).is_none());
    }

    #[test]
    fn splice_preserves_ordered_prefix_and_discards_stale_future_checkpoints() {
        let c = |action, selects| RecordedCommand { action, selects };
        let a = |command, turn| Anchor { command, turn, board: None };
        let mut p = Parent { commands: vec![c(3, vec![vec![2, 0], vec![]]), c(-1, vec![]),
            c(1, vec![]), c(-1, vec![])], anchors: vec![a(0, 4), a(2, 5), a(3, 6)], ..Default::default() };
        p.splice(2, 2, &mut vec![c(2, vec![vec![1]]), c(-2, vec![]), c(-1, vec![]), c(-1, vec![])],
            &mut vec![a(5, 6)]);
        assert_eq!(p.commands[0].selects, [vec![2, 0], vec![]]);
        assert_eq!(p.commands[2].selects, [vec![1]]);
        assert_eq!(p.anchors.iter().map(|a| (a.command, a.turn)).collect::<Vec<_>>(), [(0, 4), (2, 5), (5, 6)]);
        assert_eq!(p.commands.iter().map(|c| c.action).collect::<Vec<_>>(), [3, -1, 2, -2, -1, -1]);
    }
}
