//! One clock and one payment rule for scalar policies on named paths.
use super::*;

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Paid {
    score: i32, first: i32, first_selects: Vec<Vec<usize>>, best_path: usize,
    steps: u64, rollouts: u64, completed: u64,
    search_ms: f64, verify_ms: f64, verify_commands: usize, verify_prompts: usize,
}

// The opening is shared by every path (both ranks are needed). After that the
// requested rank belongs to this path and command, not to the pricing policy.
pub(super) fn run(start: Instant, root: &Engine, public: &[i32], tape: u32, hold: Option<usize>,
    mut pair: impl FnMut(&mut Engine, &[i32], u64, usize, usize, &mut PolicyWorkspace) -> Option<[i32; 2]>,
) -> R<Paid> {
    let budget = Duration::from_millis(LANE_MS);
    let deadline = start + budget;
    let until = Some(deadline - budget / 20);
    let (mut paid, search_end) = {
        let _hold = AutoDeckHoldGuard::set(hold);
        reset_picks(tape);
        let mut book = Book::new(until);
        let legal = {
            let mut ws = PolicyWorkspace::default();
            let mut original = DirectPath.start(root);
            let legal = checked_menu(&mut original, public)?;
            let opening = if legal.len() == 1 { [legal[0]; 2] } else {
                if expired(until) { return Err("masked root price out of time".into()); }
                pair(&mut original, &legal, path_key(tape, 0), 0, 0, &mut ws).ok_or("masked root inference failed")?
            };
            if !original.unsupported.is_empty() { return Err("unsupported masked root".into()); }
            drop(original);
            let mut path = Path::default();
            for id in 0.. {
                if expired(until) { break; }
                let mut b = DirectPath.start(root);
                path.begin(id, tape, &None);
                path.step(&mut b, opening, &mut book)?;
                while path.open && !expired(until) {
                    path.drain(&mut b, &mut book)?;
                    if !path.open || expired(until) { break; }
                    let ordinal = path.commands.len();
                    let (draw, select) = event(path.key, ordinal);
                    let rank = requested_rank(id, draw);
                    let Some(actions) = pair(&mut b, &path.menu, path.key, ordinal, rank, &mut ws) else { break; };
                    path.execute(&mut b, actions[rank], select, &mut book)?;
                }
            }
            legal
        }; // All search scratch is destroyed on the worker clock.
        let search_end = Instant::now();
        let line = book.lines.first_mut().ok_or("no completed terminal line")?;
        audit(root, &legal, line, Some(deadline))?;
        let verify_commands = line.commands.len();
        let verify_prompts = line.commands.iter().map(|c| c.selects.len()).sum();
        let first = &mut line.commands[0];
        (Paid { score: line.rank.score, first: first.action, first_selects: std::mem::take(&mut first.selects),
            best_path: line.id, steps: book.steps, rollouts: book.rollouts, completed: book.completed,
            search_ms: 0., verify_ms: 0., verify_commands, verify_prompts }, search_end)
    };
    let end = Instant::now(); // Includes winner/book cleanup and restoration of Hold behavior.
    if end >= deadline { return Err(format!("strict terminal payment exceeded {LANE_MS}ms")); }
    paid.search_ms = (search_end - start).as_secs_f64() * 1000.;
    paid.verify_ms = (end - search_end).as_secs_f64() * 1000.;
    Ok(paid)
}
