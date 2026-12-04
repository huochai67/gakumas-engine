//! Independent FC founder purchases followed by ordinary incumbent repair. Only
//! literal receipts survive a worker; comparison and serialization are untimed.
use super::*;
use serde::{Serialize, Serializer};

fn wire_rank<S: Serializer>(rank: &LineRank, s: S) -> Result<S::Ok, S::Error> {
    [rank.score, rank.drinks_remaining, rank.stamina, rank.neg_turn].serialize(s)
}

fn literals(commands: &[RecordedCommand]) -> impl Iterator<Item = (i32, &[Vec<usize>])> {
    commands.iter().map(|c| (c.action, c.selects.as_slice()))
}

fn wire_commands<S: Serializer>(commands: &[RecordedCommand], s: S) -> Result<S::Ok, S::Error> {
    s.collect_seq(literals(commands))
}

#[derive(Serialize)]
struct Trace {
    #[serde(serialize_with = "wire_rank")]
    rank: LineRank,
    #[serde(serialize_with = "wire_commands")]
    commands: Vec<RecordedCommand>,
}

impl Trace {
    fn take_guide(g: Arc<Guide>) -> R<Self> {
        let g = Arc::try_unwrap(g).map_err(|_| "repair retained a shared guide after search")?;
        Ok(Self { rank: g.rank, commands: g.commands }) // drop the checkpoint boards now
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Founder {
    id: usize,
    trace: Trace,
    logical_steps: u64,
    logical_multi: u64,
    #[serde(flatten)]
    work: grouped::Work,
}

impl Founder {
    fn agrees(&self, other: &Self) -> bool {
        self.id == other.id && self.logical_steps == other.logical_steps && self.logical_multi == other.logical_multi
            && self.trace.rank == other.trace.rank && literals(&self.trace.commands).eq(literals(&other.trace.commands))
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Arm {
    method: &'static str,
    founder: Option<Founder>,
    replacement: Option<Trace>,
    founder_ms: Option<f64>,
    search_steps: u64,
    search_rollouts: u64,
    search_ms: f64,
    verify_ms: f64,
    wall_ms: f64,
    verify_commands: usize,
    verify_prompts: usize,
    root_turn_commands: usize,
}

fn pay(root: &Engine, legal: &[i32], commands: &[RecordedCommand], rank: LineRank,
       deadline: Instant, mut before: impl FnMut(&Engine)) -> R {
    if Instant::now() >= deadline || commands.len() > LIMIT || !commands.first().is_some_and(|c| legal.contains(&c.action)) {
        return Err("late, empty, over-horizon or masked route".into());
    }
    let actual = Guide::follow_while(root, commands, |b| {
        if Instant::now() >= deadline { return false; }
        before(b);
        true
    });
    if actual != Some(rank) || Instant::now() >= deadline {
        return Err("strict original-root replay did not reproduce the full terminal rank in time".into());
    }
    Ok(())
}

fn audit_final(root: &Engine, legal: &[i32], trace: &Trace, deadline: Instant) -> R<usize> {
    let mut root_turn_commands = 0;
    let mut prefix = true;
    pay(root, legal, &trace.commands, trace.rank, deadline, |b| {
        prefix &= b.turn == root.turn;
        root_turn_commands += usize::from(prefix);
    })?;
    Ok(root_turn_commands)
}

fn ms(duration: Duration) -> f64 { duration.as_secs_f64() * 1000.0 }

fn arm(root: &Engine, public: &[i32], tape: u32, hold: Option<usize>, nn: &NnGuidance<'_>,
       schedule: Option<Schedule>) -> R<Arm> {
    let start = Instant::now();
    let until = start + Duration::from_millis(LANE_MS - 10);
    let deadline = start + Duration::from_millis(LANE_MS);
    let name = match schedule {
        Some(Schedule::Serial) => "serial", Some(Schedule::Fused) => "fused",
        Some(Schedule::Grouped) => "grouped", None => "noisy",
    };
    // Don't give the next worker a previous worker's Select buffers or hints.
    let previous = PICKS.take();
    let outcome = (|| -> R<_> {
        let _hold = AutoDeckHoldGuard::set(hold);
        let (legal, founder, replacement, founder_ms, stats) = if let Some(schedule) = schedule {
            let mut batch = kernel(root, public, tape, hold, nn, schedule, false)?;
            index(&mut batch)?;
            let Search { legal, mut book, work, winning_id } = batch;
            let logical_steps = book.steps;
            let logical_multi = book.scalar + book.fused;
            let line = book.lines.swap_remove(winning_id);
            drop(book);

            let mut before = Vec::with_capacity(line.commands.len());
            pay(root, &legal, &line.commands, line.rank, until, |b| before.push(b.clone()))?;
            let initial = Arc::new(Guide { before, rank: line.rank, commands: line.commands });
            let paid_at = Instant::now();
            if paid_at >= until { return Err("founder purchase exceeded the search slice".into()); }

            // Bridge starts its private scheduler from this public tape, not
            // the founder's last trajectory; reset the live Select stream too.
            reset_picks(tape);
            let (best, stats) = bridge::search(&initial, &legal, bridge::repair_clock(until), tape, false);
            let replacement = if Arc::ptr_eq(&best, &initial) { drop(best); None } else {
                if best.rank <= initial.rank { return Err("repair displaced a non-inferior founder".into()); }
                Some(Trace::take_guide(best)?)
            };
            let founder = Founder { id: winning_id, trace: Trace::take_guide(initial)?, logical_steps, logical_multi, work };
            (legal, Some(founder), replacement, Some(ms(paid_at - start)), stats)
        } else {
            if !nn.net.has_adv_head || !nn.net.supports_four_policy() { return Err("missing four-state GKNet-v2 teacher".into()); }
            reset_picks(tape);
            let legal = checked_menu(&mut DirectPath.start(root), public)?;
            let (best, stats) = teacher_policy::restarts(root, &legal, nn, tape, until);
            (legal, None, Some(Trace { rank: best.rank, commands: best.commands }), None, stats)
        };
        let search_end = Instant::now();
        let winner = replacement.as_ref().or_else(|| founder.as_ref().map(|f| &f.trace)).ok_or("missing final route")?;
        let root_turn_commands = audit_final(root, &legal, winner, deadline)?;
        let verify_commands = winner.commands.len();
        let verify_prompts = winner.commands.iter().map(|c| c.selects.len()).sum();
        Ok((Arm { method: name, founder, replacement, founder_ms, search_steps: stats.steps, search_rollouts: stats.rollouts,
            search_ms: ms(search_end - start), verify_ms: 0., wall_ms: 0., verify_commands, verify_prompts, root_turn_commands }, search_end))
    })();
    PICKS.set(previous);
    let end = Instant::now();
    let (mut result, search_end) = outcome.map_err(|e| format!("{name}: {e}"))?;
    if end >= deadline { return Err(format!("{name}: final payment and cleanup exceeded {LANE_MS}ms")); }
    result.verify_ms = ms(end - search_end);
    result.wall_ms = ms(end - start);
    Ok(result)
}

pub fn measure(root: &Engine, public: &[i32], tape: u32, order: u8, hold: Option<usize>, nn: &NnGuidance<'_>) -> R<Vec<Arm>> {
    let mut sequence = [Some(Schedule::Serial), Some(Schedule::Fused), Some(Schedule::Grouped), None];
    sequence.rotate_left(usize::from(order) % 4);
    if order % 2 == 1 { sequence.reverse(); }
    let mut arms = Vec::with_capacity(sequence.len());
    for method in sequence { arms.push(arm(root, public, tape, hold, nn, method)?); }
    let mut founders = arms.iter().filter_map(|a| a.founder.as_ref());
    let first = founders.next().ok_or("missing matched founder")?;
    if !founders.all(|f| f.agrees(first)) { return Err("matched arms disagree on founder identity, literal route, rank or logical work".into()); }
    Ok(arms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::route::tests::juice_root;

    #[test]
    fn payment_counts_only_commands_started_on_the_root_turn() {
        let mut root = juice_root();
        root.limit_turn = 2;
        let commands = [-2, -1, -1].into_iter().map(|action| RecordedCommand { action, selects: Vec::new() }).collect::<Vec<_>>();
        let rank = Guide::follow(&root, &commands, |_| ()).unwrap();
        let mut trace = Trace { rank, commands };
        let later = Instant::now() + Duration::from_secs(2);
        assert_eq!(audit_final(&root, &[-2], &trace, later).unwrap(), 2);
        assert!(audit_final(&root, &[-1], &trace, later).is_err());
        assert!(audit_final(&root, &[-2], &trace, Instant::now()).is_err());
        trace.rank.stamina += 1;
        assert!(audit_final(&root, &[-2], &trace, later).is_err());
    }
}
