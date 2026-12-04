//! No historical path ids: every arm discovers, verifies and pays its own two
//! founders before using its remaining wall clock on switches or restarts.
use super::*;
mod discovery;
mod relay;

const FULL_FOUNDERS: usize = 32;
const CYCLE: [bool; 3] = [false, true, true];

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct FounderReceipt {
    id: usize, score: i32, first: i32, first_selects: Vec<Vec<usize>>, commands: usize, prompts: usize, witness: String,
}

fn pay_founder(root: &Engine, legal: &[i32], line: &Terminal, snapshots: bool, until: Instant) -> R<(FounderReceipt, Option<Guide>)> {
    let commands = &line.commands;
    let first = commands.first().filter(|c| legal.contains(&c.action)).ok_or("founder missing legal first command")?;
    if commands.len() > LIMIT { return Err("founder exceeds native horizon".into()); }
    let mut before = snapshots.then(|| Vec::with_capacity(commands.len()));
    let actual = Guide::follow_while(root, commands, |b| {
        if Instant::now() >= until { return false; }
        if let Some(v) = &mut before { v.push(b.clone()); }
        true
    });
    if actual != Some(line.rank) { return Err("founder did not settle with its full original rank in time".into()); }
    let mut hash = Sha256::new();
    let mut prompts = 0;
    for c in commands { hash_command(&mut hash, c); prompts += c.selects.len(); }
    for x in [line.rank.score, line.rank.drinks_remaining, line.rank.stamina, line.rank.neg_turn] { hash.update(x.to_le_bytes()); }
    let receipt = FounderReceipt { id: line.id, score: line.rank.score, first: first.action, first_selects: first.selects.clone(),
        commands: commands.len(), prompts, witness: format!("{:x}", hash.finalize()) };
    let guide = before.map(|before| Guide { before, commands: commands.clone(), rank: line.rank });
    if Instant::now() >= until { return Err("200ms arm could not purchase both complete founder quotas".into()); }
    Ok((receipt, guide))
}

struct Retained {
    origin: usize, rank: LineRank, commands: Vec<RecordedCommand>, source: &'static str, id: Option<usize>,
}

impl Retained {
    fn challenge(&mut self, origin: usize, offer: &Terminal) {
        // A better tiebreak inside a restarted role cannot buy a new first
        // command, or steal credit for the equally valued earlier incumbent.
        if offer.rank.score <= self.rank.score { return; }
        self.origin = origin; self.rank = offer.rank; self.commands.clone_from(&offer.commands);
        self.source = "restart"; self.id = Some(offer.id);
    }
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Arm {
    method: &'static str, founders: [FounderReceipt; 2], founder_work: [discovery::Counts; 2],
    all_discovery: [discovery::Counts; 2], relay: Option<relay::Stats>,
    score: i32, first: i32, first_selects: Vec<Vec<usize>>, origin: usize, source: &'static str, best_path: Option<usize>,
    founder_ms: f64, relay_ms: f64, search_ms: f64, verify_ms: f64, verify_commands: usize, verify_prompts: usize,
}

fn arm(root: &Engine, public: &[i32], tape: u32, hold: Option<usize>, nn: &NnGuidance<'_>,
       method: &'static str, sweep: Option<Sweep>) -> R<Arm> {
    let start = Instant::now();
    let budget = Duration::from_millis(LANE_MS);
    let deadline = start + budget;
    let until = deadline - budget / 20;
    let (mut result, search_end) = {
        check_teacher(nn)?;
        let _hold = AutoDeckHoldGuard::set(hold);
        reset_picks(tape);
        let legal = checked_menu(&mut DirectPath.start(root), public)?;
        let mut cold = discovery::Discovery::new(root, &legal, nn, until)?;
        for _ in 0..FULL_FOUNDERS {
            for narrow in CYCLE {
                if !cold.one(root, nn, tape, narrow, until)? { return Err(format!("{method}: incomplete founder quota")); }
            }
        }
        let founder_work = cold.work();
        let (full, full_guide) = pay_founder(root, &legal, cold.best(false)?, sweep.is_some(), until)?;
        let (narrow, narrow_guide) = pay_founder(root, &legal, cold.best(true)?, sweep.is_some(), until)?;
        let founders = [full, narrow];
        let policies = [Policy { narrow: false, id: founders[0].id }, Policy { narrow: true, id: founders[1].id }];
        let paid_at = Instant::now();
        let (mut kept, relay) = if let Some(mode) = sweep {
            let w = relay::run(root, &legal, tape, policies, [full_guide.unwrap(), narrow_guide.unwrap()], nn, mode, until)?;
            let changed = w.stats.accepted[w.origin] > 0;
            (Retained { origin: w.origin, rank: w.rank, commands: w.commands, source: if changed { "relay" } else { "founder" },
                id: (!changed).then_some(policies[w.origin].id) }, Some(w.stats))
        } else {
            let o = usize::from(founders[1].score > founders[0].score);
            let saved = cold.best(o != 0)?;
            (Retained { origin: o, rank: saved.rank, commands: saved.commands.clone(), source: "founder", id: Some(saved.id) }, None)
        };
        let swept_at = Instant::now();
        'fill: loop {
            for narrow in CYCLE {
                if Instant::now() >= until { break 'fill; }
                if cold.one(root, nn, tape, narrow, until)? { kept.challenge(usize::from(narrow), cold.best(narrow)?); }
            }
        }
        let all_discovery = cold.work();
        drop(cold);
        let search_end = Instant::now();
        let verify_commands = kept.commands.len();
        let verify_prompts = kept.commands.iter().map(|c| c.selects.len()).sum();
        if verify_commands == 0 || verify_commands > LIMIT || !legal.contains(&kept.commands[0].action)
            || Guide::follow_while(root, &kept.commands, |_| Instant::now() < deadline) != Some(kept.rank) {
            return Err(format!("{method}: final original-root payment failed"));
        }
        let first = &mut kept.commands[0];
        (Arm { method, founders, founder_work, all_discovery, relay, score: kept.rank.score, first: first.action,
            first_selects: std::mem::take(&mut first.selects), origin: kept.origin, source: kept.source, best_path: kept.id,
            founder_ms: (paid_at - start).as_secs_f64() * 1000., relay_ms: (swept_at - paid_at).as_secs_f64() * 1000.,
            search_ms: 0., verify_ms: 0., verify_commands, verify_prompts }, search_end)
    };
    let end = Instant::now();
    if end >= deadline { return Err(format!("{method}: winner verification or cleanup exceeded {LANE_MS}ms")); }
    result.search_ms = (search_end - start).as_secs_f64() * 1000.;
    result.verify_ms = (end - search_end).as_secs_f64() * 1000.;
    Ok(result)
}

pub fn measure(root: &Engine, public: &[i32], tape: u32, order: u8, hold: Option<usize>, nn: &NnGuidance<'_>) -> R<Vec<Arm>> {
    let methods = [("restart", None), ("oneSwitch", Some(Sweep::OneSwitch)), ("headOnly", Some(Sweep::HeadOnly)),
        ("tapeOnly", Some(Sweep::TapeOnly)), ("joint", Some(Sweep::Joint))];
    (0..methods.len()).map(|i| {
        let (name, mode) = methods[(2 * usize::from(order) + i) % methods.len()];
        arm(root, public, tape, hold, nn, name, mode)
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restarted_secondary_record_cannot_change_the_paid_wire_command() {
        let rank = LineRank { score: 42, drinks_remaining: 0, stamina: 1, neg_turn: -4 };
        let mut held = Retained { origin: 0, rank, commands: vec![RecordedCommand { action: 2, selects: vec![vec![1]] }],
            source: "relay", id: None };
        let mut candidate = Terminal { id: 35, rank: LineRank { stamina: 10, ..rank }, digest: None,
            commands: vec![RecordedCommand { action: -2, selects: vec![vec![3, 0]] }] };
        held.challenge(1, &candidate);
        assert_eq!((held.commands[0].action, &held.commands[0].selects, held.source), (2, &vec![vec![1]], "relay"));
        candidate.rank.score += 1;
        held.challenge(1, &candidate);
        assert_eq!((held.commands[0].action, &held.commands[0].selects, held.origin, held.id), (-2, &vec![vec![3,0]], 1, Some(35)));
    }
}
