//! Offline fixed-work comparison on hypothetical deals of one public inventory.
//! Split/cross transfer only policy preferences; the reply probe compares second commands on a common public menu.
use super::*;

mod coupled;
mod donors;
mod replies;
pub use coupled::{coupled_probe, crossed_prompt_probe, paired_fidelity_probe};
pub use donors::{donor_probe, menu_donor_probe};
pub use replies::reply_probe;

// A keyed permutation, cycle-walked on nonzero words (zero is a PRNG sentinel).
// Address by experiment role rather than consume a shared RNG as search progresses.
fn stream(tape: u32, mut id: u32) -> u32 {
    loop {
        id ^= tape;
        id ^= id >> 16;
        id = id.wrapping_mul(0x7feb_352d);
        id ^= id >> 15;
        id = id.wrapping_mul(0x846c_a68b);
        id ^= id >> 16;
        if id != 0 { return id; }
    }
}

struct Deal {
    board: Engine,
    select: u32,
    discover: u32,
    confirm: u32,
}

fn deal(base: &Engine, tape: u32, index: u32) -> Deal {
    let id = 1 + 4 * index;
    Deal { board: sample_world(base, stream(tape, id)), select: stream(tape, id + 1),
        discover: stream(tape, id + 2), confirm: stream(tape, id + 3) }
}

#[derive(Default)]
struct Work { steps: u64, verify: u64, verify_prompts: u64 }

// Strictly execute the complete intervention and its suffix, including the last command.
// Consume the witness so its ordered Select lists can move into the replay engine.
fn audit(world: &Engine, commands: impl Iterator<Item = RecordedCommand>, work: &mut Work) -> Option<i32> {
    let mut b = world.clone();
    b.select_live = false;
    for cmd in commands {
        if b.is_finished() { return None; }
        let legal = match cmd.action {
            -1 => true,
            a if a < -1 => b.drinks.get((-2_i64 - i64::from(a)) as usize).is_some_and(|d| d.uses > 0),
            a => (a as usize) < b.pools.hand.len() && b.can_play_card(a as usize).ok()?,
        };
        if !legal { return None; }
        work.verify += 1;
        let prompts = cmd.selects.len();
        b.step_with_selects(cmd.action, cmd.selects).ok()?;
        work.verify_prompts += prompts as u64;
    }
    (b.is_finished() && b.unsupported.is_empty()).then(|| b.score_of())
}

struct Quote {
    score: i32,
    seq: PolicySequence,
    next: Option<i32>,
}

fn force(world: &Engine, action: i32, select_tape: u32, cap: u64, work: &mut Work) -> Option<(Engine, RecordedCommand)> {
    if cap == 0 { return None; }
    work.steps += 1;
    let (mut child, selects) = belief::sample_intervention(world, action, select_tape)?;
    if !child.unsupported.is_empty() { return None; }
    child.select_fired = false;
    Some((child, RecordedCommand { action, selects }))
}

fn tail<const PHASE: bool>(world: &Engine, child: &Engine, prefix: impl Iterator<Item = RecordedCommand>,
    cap: u64, tape: u32, policy: Option<&PolicyMap>, work: &mut Work) -> Option<Quote> {
    let line = if child.is_finished() {
        BestLine { rank: LineRank::of(child), ..BestLine::empty(-1) }
    } else {
        let (line, stats) = search_world_bounded::<PHASE, 1>(child, tape, StepCap(cap),
            2, 20, 0.8, None, policy);
        work.steps += stats.steps;
        line
    };
    if line.rank == LineRank::MIN { return None; }
    let next = line.commands.first().map(|c| c.action);
    let score = audit(world, prefix.chain(line.commands), work)?;
    (score == line.rank.score).then_some(Quote { score, seq: line.seq, next })
}

fn quote<const PHASE: bool>(world: &Deal, action: i32, cap: u64, tape: u32,
    policy: Option<&PolicyMap>, work: &mut Work) -> Option<Quote> {
    let (child, root) = force(&world.board, action, world.select, cap, work)?;
    tail::<PHASE>(&world.board, &child, std::iter::once(root), cap - 1, tape, policy, work)
}

// Deterministic world-major allocation: the first remainder cells get one extra command.
fn share(total: u64, n: usize, i: usize) -> u64 {
    total / n as u64 + u64::from((i as u64) < total % n as u64)
}

fn method(bank: &[Deal], arms: &[i32], cap: u64, cross: bool) -> Cell {
    let train = if cross { bank.len() } else { bank.len() / 2 };
    let first_test = if cross { 0 } else { train };
    let explore = cap / 3;
    let mut work = Work::default();
    let mut donors = Vec::with_capacity(train);
    for (w, world) in bank[..train].iter().enumerate() {
        let mut winner: Option<Quote> = None;
        let mut complete = true;
        for (i, &a) in arms.iter().enumerate() {
            let credits = share(explore, train * arms.len(), w * arms.len() + i);
            match quote::<true>(world, a, credits, world.discover, None, &mut work) {
                Some(x) if winner.as_ref().is_none_or(|old| x.score > old.score) => winner = Some(x),
                Some(_) => (),
                None => complete = false,
            }
        }
        donors.push(winner.filter(|_| complete).map(|q| {
            let mut p = PolicyMap::default();
            adapt(&mut p, &q.seq, 1.0);
            p
        }));
    }
    let discovery_steps = work.steps;
    let discovery_verify = work.verify;
    let tests = &bank[first_test..];
    let mut sums = vec![0i64; arms.len()];
    let mut paired = Vec::new();
    let mut row = Vec::with_capacity(arms.len());
    let mut next = Vec::with_capacity(arms.len());
    for (j, world) in tests.iter().enumerate() {
        // Cycle across eligible foreign donors, not a policy averaged with the target's own winner.
        let donor = (0..train).map(|k| (j + usize::from(cross) + k) % train)
            .filter(|&d| d != j + first_test).find_map(|d| donors[d].as_ref());
        row.clear();
        next.clear();
        for (i, &a) in arms.iter().enumerate() {
            let credits = share(cap - explore, tests.len() * arms.len(), j * arms.len() + i);
            if let Some(q) = quote::<true>(world, a, credits, world.confirm, donor, &mut work) {
                row.push(q.score);
                next.push(q.next);
            }
        }
        if row.len() == arms.len() {
            for (sum, &score) in sums.iter_mut().zip(&row) { *sum += i64::from(score); }
            paired.push(data!({"world":j + first_test,"scores":row,"nextActions":next}));
        }
    }
    // First supplied arm wins an exact arithmetic tie; never nominate on unpaired evidence.
    let action = (!paired.is_empty()).then(|| {
        let mut best = 0;
        for i in 1..sums.len() { if sums[i] > sums[best] { best = i; } }
        arms[best]
    });
    data!({"action":action,"steps":work.steps,"verifyCommands":work.verify,"rows":paired.len(),
        "paired":Cell::array(paired),"discoverySteps":discovery_steps,"discoveryVerifyCommands":discovery_verify,
        "discoveryRows":donors.iter().flatten().count()})
}

fn validate(base: &Engine, actions: &[i32], worlds: usize, reference_transitions: u64) -> R {
    if !(2..=4).contains(&worlds) || actions.is_empty() || base.is_finished() || !base.unsupported.is_empty() {
        return Err("opening probe needs a supported live board, arms and 2..4 proposal worlds".into());
    }
    let mut legal = Vec::new();
    legal_actions_into(&mut base.clone(), &mut legal);
    if actions.iter().enumerate().any(|(i, a)| !legal.contains(a) || actions[..i].contains(a)) {
        return Err("opening probe arms must be distinct and legal".into());
    }
    if reference_transitions.checked_mul(4).and_then(|n| n.checked_mul(actions.len() as u64)).is_none() {
        return Err("reference work exceeds counter range".into());
    }
    Ok(())
}

/// `transitions` bounds simulation attempts per method, including the forced root;
/// exact replay attempts are reported separately. Reference credits are per world/arm.
/// `paired` rows are in ascending zero-based proposal world order; `scores` and
/// `nextActions` columns follow `actions`. Next commands are local to the post-root
/// hand and are diagnostics only (`null` when the root itself ended the exam).
/// `base` must be hydrated from the public inventory, not a private episode replay.
pub fn probe(base: &Engine, actions: &[i32], worlds: usize, transitions: u64,
    reference_transitions: u64, tape: u32) -> R<Cell> {
    validate(base, actions, worlds, reference_transitions)?;
    let _guard = AutoDeckHoldGuard::set(None);
    let bank: Vec<_> = (0..worlds).map(|w| deal(base, tape, w as u32)).collect();
    let split = method(&bank, actions, transitions, false);
    let cross = method(&bank, actions, transitions, true);
    let mut work = Work::default();
    let mut scores = vec![Vec::with_capacity(4); actions.len()];
    let mut row = Vec::with_capacity(actions.len());
    for index in 4..8 {
        let world = deal(base, tape, index);
        row.clear();
        for &a in actions {
            if let Some(q) = quote::<false>(&world, a, reference_transitions, world.confirm, None, &mut work) {
                row.push(q.score);
            }
        }
        if row.len() == actions.len() {
            for (arm, &score) in scores.iter_mut().zip(&row) { arm.push(score); }
        }
    }
    let reference = actions.iter().zip(scores).map(|(a, v)| data!({"action":a,"scores":v})).collect();
    Ok(data!({"split":split,"cross":cross,"reference":Cell::array(reference),
        "referenceSteps":work.steps,"referenceVerifyCommands":work.verify}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opening_market_requires_paired_replayed_terminals() {
        let root = score_drink_test_root();
        let run = |cap, reference| probe(&root, &[-1, -2], 2, cap, reference, 7).unwrap();
        let tiny = run(2, 1);
        for lane in ["split", "cross"] {
            assert_eq!(tiny[lane]["action"], Cell::Null);
            assert_eq!(tiny[lane]["rows"], data!(0));
            assert_eq!(tiny[lane]["steps"], data!(2));
        }
        assert_eq!(tiny["reference"][1]["scores"], data!([]));
        let enough = run(24, 2);
        assert_eq!(enough, run(24, 2));
        for lane in ["split", "cross"] {
            assert_eq!(enough[lane]["action"], data!(-2));
            assert!(enough[lane]["steps"].as_u64().unwrap() <= 24);
            assert!(enough[lane]["verifyCommands"].as_u64().unwrap() > 0);
        }
        assert_eq!(enough["referenceSteps"], data!(12));
        assert_eq!(enough["referenceVerifyCommands"], data!(12));
        assert_eq!(enough["reference"][0]["scores"], data!([0,0,0,0]));
        assert_eq!(enough["reference"][1]["scores"], data!([75,75,75,75]));
    }
}
