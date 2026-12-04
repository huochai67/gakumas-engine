//! A root-local panel of cold, completed rollouts. Labels do not nominate a
//! checkpoint: admit the first distinct literal paths AND public feature vectors.
use super::*;
use crate::nn::{NnVocab, GLOBAL_DIM};
use serde::{Serialize, Serializer};

pub mod inventory;

const TRAIN: usize = 64;
const HELD: usize = 12;
const REF_BUDGET: u64 = 2048;
type Features = [f32; GLOBAL_DIM];

fn prescribed_cut(root: &Engine) -> R<i32> {
    let turn = i64::from(root.turn);
    i32::try_from(turn + ((i64::from(root.limit_turn) - turn) / 3).max(2))
        .map_err(|_| "prefix cut exceeds the turn range".into())
}

fn serialize_features<S: Serializer>(features: &[f32], s: S) -> Result<S::Ok, S::Error> {
    features.serialize(s)
}

fn serialize_prefix<S: Serializer>(commands: &[RecordedCommand], s: S) -> Result<S::Ok, S::Error> {
    s.collect_seq(commands.iter().map(|c| (c.action, &c.selects)))
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Row {
    ordinal: usize, split: &'static str,
    #[serde(serialize_with = "serialize_prefix")]
    prefix: Vec<RecordedCommand>,
    #[serde(serialize_with = "serialize_features")]
    features: Features,
    boundary_score: i32, pilot_score: i32, reference_scores: Vec<i32>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ReferenceFailure {
    ordinal: usize, trial: usize, reason: &'static str, steps: u64, verify_commands: u64,
}

#[derive(Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct Sample {
    cut_turn: i32, bank_complete: bool, generation_steps: u64, attempts: u64,
    unpriced_playouts: u64, pilot_replay_failures: u64, no_boundary: u64,
    duplicate_prefixes: u64, duplicate_features: u64, pilot_verify_commands: u64,
    ref_steps: u64, ref_verify_commands: u64, reference_failures: Vec<ReferenceFailure>, rows: Vec<Row>,
}

// T^(2^28), where T is the existing xorshift32(13,17,5) planner generator.
// Unlike successive xorshift outputs used as seeds, these streams don't just
// repeat a sibling's draws one place later. Live NRPA Selects take their seed
// from the associated action stream; route replay has its own fallback stream.
fn jump(mut rng: u32) -> u32 {
    let mut result = 0;
    for bit in 0..32 {
        if 0xe772_825fu32 & (1 << bit) != 0 { result ^= rng; }
        sample_u32(&mut rng);
    }
    result
}

// Count an attempted replay command even if it fails during engine/Select
// resolution. Joining prefix and suffix via an iterator copies neither.
fn replay<'a>(root: &Engine, legal: &[i32], cmds: impl Iterator<Item = &'a RecordedCommand>, steps: &mut u64,
              mut before: impl FnMut(usize, &Engine)) -> Option<LineRank> {
    let mut cmds = cmds.peekable();
    if !legal.contains(&cmds.peek()?.action) { return None; }
    let mut depth = 0;
    Guide::follow_while(root, cmds, |b| {
        before(depth, b);
        depth += 1;
        *steps += 1;
        true
    })
}

fn same_prefix(a: &[RecordedCommand], b: &[RecordedCommand]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.action == y.action && x.selects == y.selects)
}

enum Cut { DuplicatePrefix, DuplicateFeatures, New }

fn collect(root: &Engine, legal: &[i32], limit: u64, mut rng: u32, held: &mut Vec<Engine>, s: &mut Sample) {
    let mut stats = SearchStats { steps: 0, rollouts: 0 };
    let blank = PolicyMap::default();
    reset_picks(jump(rng));
    while stats.steps < limit && s.rows.len() < TRAIN + HELD {
        let start = stats.steps;
        let mut line = playout_credits::<false>(root, &blank, &mut rng, Some(legal), 1.0, &mut stats, limit);
        if line.rank == LineRank::MIN {
            // Includes invalid/unsupported lines, the 120-command horizon and
            // the last budget-interrupted rollout. None supplies a terminal.
            s.unpriced_playouts += 1;
            if stats.steps == start { break; }
            continue;
        }
        let ordinal = s.rows.len();
        let mut cut = None;
        let mut prefix_len = 0;
        let mut boundary_score = 0;
        let mut features = [0.; GLOBAL_DIM];
        let mut child = None;
        let verified = replay(root, legal, line.commands.iter(), &mut s.pilot_verify_commands, |depth, b| {
            if cut.is_some() || b.turn < s.cut_turn { return; }
            // This callback is before the next playable command: terminal
            // states are never candidates, even if their turn reaches the cut.
            prefix_len = depth;
            cut = Some(if s.rows.iter().any(|r| same_prefix(&r.prefix, &line.commands[..depth])) {
                Cut::DuplicatePrefix
            } else {
                features = NnVocab::global_features(b);
                if s.rows.iter().any(|r| r.features == features) { Cut::DuplicateFeatures } else {
                    boundary_score = b.score_of();
                    if ordinal >= TRAIN { child = Some(b.clone()); }
                    Cut::New
                }
            });
        });
        if verified != Some(line.rank) { s.pilot_replay_failures += 1; continue; }
        match cut {
            None => s.no_boundary += 1,
            Some(Cut::DuplicatePrefix) => s.duplicate_prefixes += 1,
            // Count only novel literal paths whose public representation already occurred.
            Some(Cut::DuplicateFeatures) => s.duplicate_features += 1,
            Some(Cut::New) => {
                if let Some(b) = child { held.push(b); }
                line.commands.truncate(prefix_len);
                s.rows.push(Row { ordinal, split: if ordinal < TRAIN { "train" } else { "held" },
                    prefix: line.commands, features, boundary_score, pilot_score: line.rank.score,
                    reference_scores: if ordinal < TRAIN { Vec::new() } else { Vec::with_capacity(2) } });
            }
        }
    }
    s.generation_steps = stats.steps;
    s.attempts = stats.rollouts;
    s.bank_complete = s.rows.len() == TRAIN + HELD;
}

fn references(root: &Engine, legal: &[i32], tape: u32, held: Vec<Engine>, s: &mut Sample) {
    let first = jump(jump(tape));
    let second = jump(jump(first));
    let streams = [(first, jump(first)), (second, jump(second))];
    let mut menu = Vec::with_capacity(12);
    for (row, mut child) in s.rows[TRAIN..].iter_mut().zip(held) {
        let supported = legal_menu(&mut child, &mut menu).1 && child.unsupported.is_empty();
        for (trial, &(moves, picks)) in streams.iter().enumerate() {
            // Restart the same two cold planners on *each* held checkpoint.
            // Never initialize either from the rollout that supplied the cut.
            let mut steps = 0;
            let mut verify = 0;
            let failure = if !supported { Some("unsupported checkpoint menu") } else {
                reset_picks(picks);
                let (line, stats) = fixed_fine(&child, &menu, REF_BUDGET, moves, None);
                steps = stats.steps;
                if steps != REF_BUDGET { Some("incomplete reference budget") }
                else if line.rank == LineRank::MIN { Some("no supported complete suffix") }
                else if replay(root, legal, row.prefix.iter().chain(&line.commands), &mut verify, |_, _| {}) != Some(line.rank) {
                    Some("prefix and suffix did not reproduce the terminal rank at the public root")
                } else { row.reference_scores.push(line.rank.score); None }
            };
            s.ref_steps += steps;
            s.ref_verify_commands += verify;
            if let Some(reason) = failure {
                s.reference_failures.push(ReferenceFailure { ordinal: row.ordinal, trial, reason, steps, verify_commands: verify });
            }
        }
    }
}

pub fn measure(root: &Engine, public: &[i32], limit: u64, tape: u32, hold: Option<usize>) -> R<Sample> {
    if !(1..=8192).contains(&limit) { return Err("prefix-value needs 1..=8192 generation commands".into()); }
    let _hold = AutoDeckHoldGuard::set(hold);
    let legal = checked_menu(&mut root.clone(), public)?;
    let mut sample = Sample { cut_turn: prescribed_cut(root)?,
        rows: Vec::with_capacity(TRAIN + HELD), ..Sample::default() };
    let mut held = Vec::with_capacity(HELD);
    collect(root, &legal, limit, tape.max(1), &mut held, &mut sample);
    if sample.bank_complete { references(root, &legal, tape.max(1), held, &mut sample); }
    Ok(sample)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_value_rejects_missing_public_opening_and_surplus_suffix_prompt() {
        let root = super::super::super::tests::juice_root();
        let prefix = [RecordedCommand { action: -2, selects: vec![] }];
        let mut suffix = [RecordedCommand { action: -1, selects: vec![] }];
        let mut work = 0;
        assert_eq!(replay(&root, &[-1], prefix.iter().chain(&suffix), &mut work, |_, _| {}), None);
        assert_eq!(work, 0);
        assert_eq!(replay(&root, &[-2], prefix.iter().chain(&suffix), &mut work, |_, _| {}).unwrap().score, 75);
        suffix[0].selects.push(vec![]); // an unconsumed prompt is not a valid zero-length answer
        assert_eq!(replay(&root, &[-2], prefix.iter().chain(&suffix), &mut work, |_, _| {}), None);
        assert_eq!(work, 4);
    }

    #[test]
    fn prefix_value_planner_jump_matches_the_full_xorshift_period() {
        // 16 jumps of 2^28 = (period 2^32 - 1) + one draw.
        for bit in 0..32 {
            let mut seed = 1 << bit;
            assert_eq!((0..16).fold(seed, |r, _| jump(r)), sample_u32(&mut seed));
        }
    }
}
