//! Offline ownership control. Only the decoded rule pack differs between lanes;
//! config, card records and the rest of the source position retain their usual sharing.
use super::*;
use sha2::{Digest, Sha256};
use std::sync::Barrier;

const LANES: usize = team::THREADS;
const WARM: u64 = 128;

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Lane {
    first: i32,
    score: i32,
    steps: u64,
    rollouts: u64,
    commands: usize,
    prompts: usize,
    menus: usize,
    witness_sha256: String,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Pair {
    isolated_first: bool,
    shared_ms: f64,
    isolated_ms: f64,
    lanes: Vec<Lane>,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Report {
    pack_bytes: usize,
    first_decode_ms: f64,
    all_decode_ms: f64,
    warm_ms: f64,
    warm_steps_per_owner: u64,
    pairs: Vec<Pair>,
}

fn ms(d: Duration) -> f64 { d.as_secs_f64() * 1000.0 }

type Outcome = (BestLine, SearchStats);

fn race(boards: &[Engine], legal: &[i32], limit: u64, tape: u32, hold: Option<usize>) -> (Duration, Vec<Outcome>) {
    let ready = &Barrier::new(boards.len() + 1);
    let go = &Barrier::new(boards.len() + 1);
    std::thread::scope(|scope| {
        let handles: Vec<_> = boards.iter().enumerate().map(|(lane, board)| scope.spawn(move || {
            let _hold = AutoDeckHoldGuard::set(hold);
            let stream = tape.wrapping_add((lane as u32 + 1).wrapping_mul(0x9e37_79b9));
            reset_picks(stream);
            ready.wait();
            go.wait();
            let out = fixed_fine(board, legal, limit, stream, None);
            (Instant::now(), out)
        })).collect();
        ready.wait();
        let start = Instant::now();
        go.wait();
        let mut last = start;
        let outcomes = handles.into_iter().map(|h| {
            let (finish, out) = h.join().unwrap();
            last = last.max(finish);
            out
        }).collect();
        (last - start, outcomes)
    })
}

// Stable across program versions. Frame every variable-length sequence, including an empty pick.
fn witness(line: &BestLine) -> String {
    let mut h = Sha256::new();
    for x in [line.rank.score, line.rank.drinks_remaining, line.rank.stamina, line.rank.neg_turn, line.first_action] {
        h.update(x.to_le_bytes());
    }
    h.update((line.commands.len() as u64).to_le_bytes());
    for c in &line.commands {
        h.update(c.action.to_le_bytes());
        h.update((c.selects.len() as u64).to_le_bytes());
        for pick in &c.selects {
            h.update((pick.len() as u64).to_le_bytes());
            for &i in pick { h.update((i as u64).to_le_bytes()); }
        }
    }
    for (opts, chosen) in line.seq.menus() {
        h.update((opts.len() as u64).to_le_bytes());
        h.update((chosen as u64).to_le_bytes());
        for &(code, bias) in opts { h.update(code.to_le_bytes()); h.update(bias.to_le_bytes()); }
    }
    format!("{:x}", h.finalize())
}

pub fn measure(root: &Engine, public: &[i32], pack: &std::path::Path, limit: u64,
               tapes: impl Iterator<Item = u32>, hold: Option<usize>) -> R<Report> {
    if !(1..=8192).contains(&limit) { return Err("rule-sharing needs 1..=8192 commands per lane".into()); }
    let _hold = AutoDeckHoldGuard::set(hold);
    let legal = checked_menu(&mut root.clone(), public)?;
    let bytes = std::fs::read(pack).map_err(|e| format!("read {}: {e}", pack.display()))?;
    if !bytes.starts_with(crate::master_pack::MASTER_PACK_MAGIC) { return Err("rule-sharing needs a packed .gkmp fixture".into()); }
    let mut isolated = Vec::with_capacity(LANES);
    let start = Instant::now();
    let mut first_decode_ms = 0.0;
    for i in 0..LANES {
        let mut b = root.clone();
        b.master = Arc::new(Master::from_bytes(&bytes)?);
        isolated.push(b);
        if i == 0 { first_decode_ms = ms(start.elapsed()); }
    }
    let all_decode_ms = ms(start.elapsed());
    let shared = vec![isolated[0].clone(); LANES];
    let start = Instant::now();
    let warm = WARM.min(limit);
    for b in &isolated {
        let tape = 0x731c_4f21;
        reset_picks(tape);
        if fixed_fine(b, &legal, warm, tape, None).1.steps != warm { return Err("incomplete rule-pack warmup".into()); }
    }
    let warm_ms = ms(start.elapsed());
    let mut pairs = Vec::new();
    for (j, tape) in tapes.enumerate() {
        let run = |boards: &[Engine]| race(boards, &legal, limit, tape, hold);
        let isolated_first = j % 2 != 0;
        let ((a_ms, a), (b_ms, b)) = if isolated_first {
            let b = run(&isolated); (run(&shared), b)
        } else { (run(&shared), run(&isolated)) };
        let mut lanes = Vec::with_capacity(LANES);
        for (i, ((x, s), (y, t))) in a.into_iter().zip(b).enumerate() {
            if s.steps != limit || t.steps != limit || s.rollouts != t.rollouts || x.rank != y.rank
                || x.first_action != y.first_action || !x.seq.menus().eq(y.seq.menus()) || x.commands.len() != y.commands.len()
                || !x.commands.iter().zip(&y.commands).all(|(p, q)| p.action == q.action && p.selects == q.selects) {
                return Err(format!("rule-sharing tape {j} lane {i}: work, witness or learning menu differs"));
            }
            for l in [&x, &y] {
                if !l.commands.first().is_some_and(|c| c.action == l.first_action && legal.contains(&c.action))
                    || Guide::follow(root, &l.commands, |_| ()) != Some(l.rank) {
                    return Err(format!("rule-sharing tape {j} lane {i}: terminal replay on original root failed"));
                }
            }
            lanes.push(Lane { first: x.first_action, score: x.rank.score, steps: s.steps, rollouts: s.rollouts,
                commands: x.commands.len(), prompts: x.commands.iter().map(|c| c.selects.len()).sum(),
                menus: x.seq.ends.len(), witness_sha256: witness(&x) });
        }
        pairs.push(Pair { isolated_first, shared_ms: ms(a_ms), isolated_ms: ms(b_ms), lanes });
    }
    Ok(Report { pack_bytes: bytes.len(), first_decode_ms, all_decode_ms, warm_ms, warm_steps_per_owner: warm, pairs })
}
