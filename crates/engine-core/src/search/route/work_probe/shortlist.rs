//! The teacher proposes three physical root moves, never their prices. Give each exact
//! child its own bounded teacher-menu student, then verify all three from the original root.
use super::*;

const WIDTH: usize = 3;

fn top_three(bids: &[f32]) -> [usize; WIDTH] {
    let mut best = [usize::MAX; WIDTH];
    for (i, &bid) in bids.iter().enumerate() {
        if let Some(at) = best.iter().position(|&j| j == usize::MAX || bid > bids[j]) {
            best[at..].rotate_right(1);
            best[at] = i;
        }
    }
    best
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Quote {
    teacher_bid: Option<f32>, first: i32, root_selects: Vec<Vec<usize>>,
    rank: [i32; 4], cap: u64, steps: u64, rollouts: u64, verify_commands: usize, verify_prompts: usize,
}

pub(super) fn price(root: &Engine, legal: &[i32], mut prefix: Option<RecordedCommand>, mut line: BestLine,
         stats: SearchStats, cap: u64, teacher_bid: Option<f32>) -> R<Quote> {
    let first = prefix.as_ref().or_else(|| line.commands.first()).ok_or("missing teacher route")?.action;
    let n = usize::from(prefix.is_some()) + line.commands.len();
    if stats.steps > cap || !legal.contains(&first) || n > 120 || line.rank == LineRank::MIN {
        return Err("teacher proposal lacks a valid bounded terminal".into());
    }
    let mut prompts = 0;
    let path = prefix.iter().chain(&line.commands).inspect(|c| prompts += c.selects.len());
    if Guide::follow_while(root, path, |_| true) != Some(line.rank) {
        return Err("teacher proposal failed original-root rank or ordered Select check".into());
    }
    let cmd = prefix.as_mut().or_else(|| line.commands.first_mut()).unwrap();
    let r = line.rank;
    Ok(Quote { teacher_bid, first, root_selects: std::mem::take(&mut cmd.selects),
        rank: [r.score, r.drinks_remaining, r.stamina, r.neg_turn], cap, steps: stats.steps, rollouts: stats.rollouts,
        verify_commands: n, verify_prompts: prompts })
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Sample { split: bool, chosen: usize, quotes: Vec<Quote>, search_ms: f64, verify_ms: f64 }

fn run(root: &Engine, legal: &[i32], limit: u64, tape: u32, nn: &NnGuidance<'_>, split: bool) -> R<Sample> {
    let begin = Instant::now();
    let mut verification = Duration::ZERO;
    let mut quotes = Vec::with_capacity(if split { WIDTH } else { 1 });
    let mut submit = |prefix, line, stats, cap, bid| -> R<()> {
        let check = Instant::now();
        quotes.push(price(root, legal, prefix, line, stats, cap, bid)?);
        verification += check.elapsed();
        Ok(())
    };
    let student = |board: &Engine, menu: &[i32], cap: u64| {
        reset_picks(tape);
        teacher_policy::search(board, menu, StepCap(cap), tape, nn, teacher_policy::Prior::Menu)
    };
    if split {
        let mut ws = crate::nn::PolicyWorkspace::default();
        let bids = teacher_bids(nn, &mut root.clone(), legal, &mut ws).ok_or("missing legal root teacher bids")?;
        let mut menu = Vec::new();
        for (i, at) in top_three(bids).into_iter().enumerate() {
            let action = legal[at];
            let cap = limit / WIDTH as u64 + u64::from((i as u64) < limit % WIDTH as u64);
            let (mut child, selects) = belief::sample_intervention(root, action, tape ^ 0x613c_a87f)
                .filter(|(b, _)| b.unsupported.is_empty()).ok_or("unplayable shortlisted root move")?;
            child.select_fired = false;
            let (line, mut stats) = if child.is_finished() {
                (BestLine { rank: LineRank::of(&child), ..BestLine::empty(-1) }, SearchStats { steps: 0, rollouts: 0 })
            } else {
                if !legal_menu(&mut child, &mut menu).1 || menu.is_empty() { return Err("incomplete shortlisted child menu".into()); }
                student(&child, &menu, cap - 1)
            };
            stats.steps += 1; // The intervention was executed once, not once per child rollout.
            submit(Some(RecordedCommand { action, selects }), line, stats, cap, Some(bids[at]))?;
        }
    } else {
        let (line, stats) = student(root, legal, limit);
        submit(None, line, stats, limit, None)?;
    }
    let chosen = (1..quotes.len()).fold(0, |best, i| if quotes[i].rank > quotes[best].rank { i } else { best });
    Ok(Sample { split, chosen, quotes, search_ms: (begin.elapsed() - verification).as_secs_f64() * 1000.0,
        verify_ms: verification.as_secs_f64() * 1000.0 })
}

pub fn measure(root: &Engine, public: &[i32], limit: u64, tape: u32, split_first: bool,
               hold: Option<usize>, nn: &NnGuidance<'_>) -> R<[Sample; 2]> {
    let _hold = AutoDeckHoldGuard::set(hold);
    let legal = checked_menu(&mut root.clone(), public)?;
    if legal.len() < WIDTH || !(6..=32768).contains(&limit) {
        return Err("teacher-shortlist needs at least three legal commands and 6..=32768 transitions".into());
    }
    Ok([run(root, &legal, limit, tape, nn, split_first)?, run(root, &legal, limit, tape, nn, !split_first)?])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn third_seat_goes_to_the_first_tied_physical_move_not_the_last_arrival() {
        assert_eq!(top_three(&[0.0, 0.0, 1.0, 2.0, -1.0]), [3, 2, 0]);
        assert_eq!(top_three(&[1.0, 1.0, 1.0, 1.0]), [0, 1, 2]);
    }

    #[test]
    fn a_child_quote_cannot_hide_a_wrong_root_prompt_or_a_forbidden_move() {
        let b = super::super::super::tests::juice_root();
        let check = |legal: &[i32], selects: Vec<Vec<usize>>| {
            let (child, _) = belief::sample_intervention(&b, -2, 1).unwrap();
            let end = RecordedCommand { action: -1, selects: Vec::new() };
            let line = BestLine { rank: Guide::follow(&child, std::slice::from_ref(&end), |_| ()).unwrap(),
                first_action: -1, commands: vec![end], seq: Default::default() };
            price(&b, legal, Some(RecordedCommand { action: -2, selects }), line, SearchStats { steps: 2, rollouts: 1 }, 2, Some(0.5))
        };
        let q = check(&[-1, -2], vec![]).unwrap();
        assert_eq!((q.first, q.rank[0], q.verify_commands), (-2, 75, 2));
        assert!(check(&[-1], vec![]).is_err());
        assert!(check(&[-2], vec![vec![0]]).is_err());
    }
}
