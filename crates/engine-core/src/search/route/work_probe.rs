//! Offline comparisons on one supplied board. Fixed-work methods count attempted
//! engine commands; the team comparison times the whole production solver call.
use super::*;

mod choice_budget;
pub mod consumable_card;
pub mod crossover;
pub mod draw_context;
pub mod elite_batch;
pub mod fortified;
pub mod frozen_gradient;
pub mod islands;
pub mod margin;
pub mod neighbors;
pub mod order;
pub mod passive;
pub mod payout;
pub mod policy_space;
pub mod plateau;
pub mod prefix_value;
pub mod profile;
pub mod quartet;
mod refund;
pub mod rollout_style;
pub mod sampled_policy;
pub mod separated;
pub mod sharing;
pub mod shortlist;
pub mod signed_batch;
pub mod stranded;
pub mod team;
pub mod teacher_discrepancy;
pub mod turn_beam;
pub mod turn_budget;
pub mod turn_calendar;
pub use refund::RefundWork;

fn reset_picks(tape: u32) {
    PICKS.with_borrow_mut(|p| { p.actual.clear(); p.hint.clear(); p.rng = tape.max(1); });
}

// Independent scheduler, move and Select streams. Equal trial numbers draw the
// same window proposal even if the two prior rollouts had different lengths.
fn repair_trial(clock: &mut u32, len: usize) -> (usize, usize, u32) {
    let mut schedule = sample_u32(clock);
    let rng = sample_u32(clock);
    reset_picks(sample_u32(clock));
    let pivot = match index(&mut schedule, 5) {
        0 => 0, 1 => index(&mut schedule, len.div_ceil(2)), _ => index(&mut schedule, len),
    };
    let span = [1, 1, 1, 2, 2, 3, 5, 8][index(&mut schedule, 8)];
    (pivot, span, rng)
}

pub struct Settings<'a> {
    pub transitions: u64,
    pub warm_transitions: u64,
    pub method: Option<&'a str>,
    pub lane_ms: Option<u64>,
    pub rollout_prior: Option<&'a CorpusPrior<'a>>,
    pub parent_paths: &'a [usize],
    pub sharing_pack: Option<&'a std::path::Path>,
}

#[derive(Clone, Copy)]
pub struct Setup {
    pub score: i32,
    pub transitions: u64,
    pub verify_commands: usize,
    pub ms: f64,
}

pub struct CreditReport {
    pub menus: usize,
    pub pilot_steps: u64,
    pub pilot_score: i32,
}

pub struct LeafAudit {
    pub index: usize,
    pub original: Option<i32>,
    pub pivot: Option<usize>,
    pub tail_steps: u64,
    pub tail_verify: usize,
    pub replayed: bool,
}

pub struct Sample {
    pub method: &'static str,
    pub score: Option<i32>,
    pub first: Option<i32>,
    pub transitions: u64,
    pub rollouts: u64,
    pub verify_commands: usize,
    pub search_ms: f64,
    pub setup: Option<Setup>,
    pub exhaustive: Option<bool>,
    pub credit: Option<CreditReport>,
    pub branch_comparisons: Option<usize>,
    pub suffix_fit: Option<(usize, f64)>, // menu count and incremental preparation time (ms)
    pub prefix_reuse: Option<(u64, usize, u64)>, // skipped physical steps, retained states, prompt barriers
    pub exact_teacher: Option<(usize, u64, f64)>, // distinct inferences, advised draws, inference/clone ms
    pub refund: Option<RefundWork>,
    pub leaf: Option<LeafAudit>,
}

/// Estimate how many leaves can actually finish on this root. Both arms pay for
/// the same four untrained rollouts, retain their best terminal score, and use
/// the same next sampler tape. Only the nesting shape of the continuation differs.
fn pilot_nesting(root: &Engine, legal: &[i32], limit: u64, mut tape: u32, fit: bool) -> (BestLine, SearchStats) {
    let mut stats = SearchStats { steps: 0, rollouts: 0 };
    let blank = PolicyMap::default();
    let mut best = BestLine::empty(-1);
    let mut completed = 0;
    for _ in 0..4 {
        if stats.steps >= limit { break; }
        let line = playout_credits::<false>(root, &blank, &mut tape, Some(legal), 1.0, &mut stats, limit);
        if line.rank != LineRank::MIN { completed += 1; }
        if line.rank > best.rank { best = line; }
    }
    let remaining = limit - stats.steps;
    if remaining == 0 { return (best, stats); }
    let (level, fan) = if fit && completed != 0 {
        // Failed attempts also contribute to the measured cost per valid leaf.
        // Aim for two complete outer iterations rather than starting a 20² tree
        // on a budget that cannot finish even one. The cap, not the estimate,
        // still enforces the actual allowance after the rollout lengths change.
        let leaves = remaining / stats.steps.div_ceil(completed).max(1);
        let level = if leaves >= 2 * 4u64.pow(3) { 3 } else if leaves >= 2 * 3u64.pow(2) { 2 } else { 1 };
        let fan = (2u64..=20).rev().find(|n| 2 * n.pow(level) <= leaves).unwrap_or(2);
        (level as u8, fan as usize)
    } else { (2, 20) };
    let (line, rest) = search_world_bounded::<false, 1>(root, sample_u32(&mut tape), StepCap(remaining),
        level, fan, 0.8, Some(legal), None);
    stats.steps += rest.steps;
    stats.rollouts += rest.rollouts;
    if line.rank > best.rank { best = line; }
    (best, stats)
}

fn checked_menu(root: &mut Engine, public: &[i32]) -> R<Vec<i32>> {
    if root.is_finished() || !root.unsupported.is_empty() { return Err("need a supported live root".into()); }
    let mut legal = Vec::new();
    if !legal_menu(root, &mut legal).1 || public.iter().any(|a| !legal.contains(a)) {
        return Err("public root contains a move which cannot be evaluated".into());
    }
    legal.retain(|a| public.contains(a));
    if legal.is_empty() { return Err("empty public menu".into()); }
    Ok(legal)
}

pub fn compare(root: &Engine, public: &[i32], settings: &Settings<'_>, tape: u32, order: u8, hosted_hold: Option<usize>,
               nn: Option<&NnGuidance<'_>>) -> R<Vec<Sample>> {
    let limit = settings.transitions;
    let only = settings.method;
    let duel_group = only == Some("branch-credit");
    let split_group = only == Some("choice-budget");
    let suffix_group = only == Some("suffix-prior");
    let reuse_group = only == Some("prefix-reuse");
    let teacher_group = only == Some("prefix-teacher");
    let refund_group = only == Some("last-credit");
    let corpus_group = only == Some("corpus-prior");
    if corpus_group != settings.rollout_prior.is_some() {
        return Err("corpus-prior requires --rollout-prior; other methods do not take one".into());
    }
    if corpus_group && (nn.is_some() || settings.warm_transitions != 0) {
        return Err("corpus-prior compares two cold planners without a teacher".into());
    }
    if refund_group && (nn.is_some() || settings.warm_transitions != 0) {
        return Err("last-credit compares two cold planners; omit teacher and warm incumbent".into());
    }
    if teacher_group && (nn.is_none() || settings.warm_transitions != 0) {
        return Err("prefix-teacher requires a policy network and a cold root".into());
    }
    if reuse_group && (nn.is_some() || settings.warm_transitions != 0) {
        return Err("prefix-reuse compares the same cold ordinary NRPA; omit teacher and warm incumbent".into());
    }
    if (split_group || suffix_group) && (nn.is_some() || settings.warm_transitions != 0) {
        return Err("the pilot supplies its own incumbent; omit teacher and warm incumbent".into());
    }
    if duel_group && (nn.is_some() || settings.warm_transitions != 0) {
        return Err("branch-credit compares three cold policies on the same root; omit teacher and warm incumbent".into());
    }
    if limit == 0 { return Err("need a positive transition budget".into()); }
    let legal = checked_menu(&mut root.clone(), public)?;
    let _guard = AutoDeckHoldGuard::set(hosted_hold);
    if only == Some("leaf-audit") {
        if nn.is_some() || settings.warm_transitions != 0 { return Err("leaf-audit uses only cold ordinary rollouts".into()); }
        return leaf_tail::audit(root, &legal, limit, tape);
    }
    use teacher_policy::Prior;
    if only == Some("tail-proof") && (nn.is_some() || settings.warm_transitions != 0) {
        return Err("tail-proof takes just the public root and its transition ceiling".into());
    }
    let warm = if settings.warm_transitions == 0 { None } else {
        if nn.is_some() { return Err("warm repair uses one matched ordinary NRPA incumbent; omit --nn-model".into()); }
        let begin = Instant::now();
        let (line, s) = fixed_gnrpa(root, &legal, settings.warm_transitions, tape ^ 0x64b1_9a47, false);
        let guide = Guide::replay(root, &legal, line.commands).filter(|g| g.rank == line.rank)
            .ok_or("warm allowance did not buy a strictly replayable terminal incumbent")?;
        let info = Setup { score: guide.rank.score, transitions: s.steps, verify_commands: guide.commands.len(),
            ms: begin.elapsed().as_secs_f64() * 1000.0 };
        Some((Arc::new(guide), info))
    };
    let pilot = if split_group || suffix_group { Some(choice_budget::Pilot::run(root, &legal, limit, tape, suffix_group)?) } else { None };
    let methods: &[&str] = if duel_group { &["nrpa", "duel-control", "duel-contrast"] }
        else if split_group { &["nrpa", "before-choice", "after-choice"] }
        else if suffix_group { &["suffix-pick", "suffix-menu"] }
        else if corpus_group && order % 2 == 0 { &["nrpa", "corpus-prior"] }
        else if corpus_group { &["corpus-prior", "nrpa"] }
        else if reuse_group && tape & 1 == 0 { &["nrpa", "cached-nrpa", "cached-nrpa", "nrpa"] }
        else if reuse_group { &["cached-nrpa", "nrpa", "nrpa", "cached-nrpa"] }
        else if refund_group && order % 2 == 0 { &["nrpa", "refund-prior"] }
        else if refund_group { &["refund-prior", "nrpa"] }
        else if teacher_group { match order % 3 {
            0 => &["nrpa", "teacher-menu", "local-teacher"],
            1 => &["teacher-menu", "local-teacher", "nrpa"],
            _ => &["local-teacher", "nrpa", "teacher-menu"],
        } }
        else if only == Some("tail-proof") { &["tail-proof"] }
        else if warm.is_some() && only.is_some() { &["repair", "bridge", "credit-pick", "credit-menu"] }
        else if warm.is_some() { &["repair", "bridge"] }
        else if nn.is_some() { &["teacher-pick", "teacher-menu", "teacher-race"] }
        else if matches!(only, Some("nest-control" | "nest-fit")) { &["nest-control", "nest-fit"] }
        else { &["nrpa", "stabilized", "turn-race", "frontier"] };
    let only = only.filter(|_| !duel_group && !split_group && !suffix_group && !reuse_group && !teacher_group && !refund_group && !corpus_group);
    if only.is_some_and(|m| !methods.contains(&m)) { return Err(format!("available with these inputs: {}", methods.join(", "))); }
    let mut samples = Vec::with_capacity(if only.is_some() { 1 } else { methods.len() });
    let mut reuse_witness: Option<BestLine> = None;
    for &method in methods.iter().filter(|&&m| only.is_none_or(|s| s == m)) {
        reset_picks(tape);
        let begin = Instant::now();
        let mut exhaustive = None;
        let mut credit = None;
        let mut branch_comparisons = None;
        let mut prefix_reuse = None;
        let mut exact_teacher = None;
        let mut refund_work = None;
        let mut verified = None;
        let allocation = pilot.as_ref().filter(|_| method != "nrpa");
        let prefix = allocation.filter(|_| method != "before-choice").map(|p| &p.first);
        let advice = allocation.and_then(|p| p.advice.as_ref());
        let suffix_fit = advice.filter(|_| method == "suffix-menu").map(|a| (a.fits, a.extra_ms));
        let (line, stats) = match method {
            "nrpa" => fixed_gnrpa(root, &legal, limit, tape, false),
            "corpus-prior" => corpus_prior::search(root, &legal, StepCap(limit), tape, 2, 20, 0.8, settings.rollout_prior.unwrap()),
            "cached-nrpa" => {
                let (line, stats, r) = fixed_reused(root, &legal, limit, tape);
                prefix_reuse = Some((r.hits, r.nodes, r.barriers));
                (line, stats)
            }
            "refund-prior" => {
                let (line, stats, work) = refund::run(root, &legal, limit, tape);
                refund_work = Some(work);
                (line, stats)
            }
            "local-teacher" => {
                let g = nn.unwrap();
                let mut ws = crate::nn::PolicyWorkspace::default();
                let (mut menus, mut elapsed, mut valid) = (0, Duration::ZERO, true);
                let (line, stats, r) = prefix_reuse::fixed_with_advice::<true>(root, &legal, limit, tape, |b, actions, options| {
                    if menus == 24 || !valid { return false; }
                    let start = Instant::now();
                    // Scoring may populate derived caches. Never let it change the board being certified.
                    let Some(bids) = teacher_bids(g, &mut b.clone(), actions, &mut ws) else { valid = false; return false; };
                    for ((_, bias), offset) in options.iter_mut().zip(teacher_policy::menu_offsets(bids)) { *bias += offset; }
                    menus += 1;
                    elapsed += start.elapsed();
                    true
                });
                if !valid || menus == 0 { return Err("no complete finite teacher evaluation on eligible prefixes".into()); }
                prefix_reuse = Some((r.hits, r.nodes, r.barriers));
                exact_teacher = Some((menus, r.advised_draws, elapsed.as_secs_f64() * 1000.0));
                (line, stats)
            }
            "before-choice" | "after-choice" | "suffix-pick" | "suffix-menu" => {
                let p = allocation.unwrap();
                verified = Some((p.rank, p.first.action));
                let prior = advice.map(|a| if method == "suffix-menu" { &a.menu } else { &a.picks });
                p.challenge(root, &legal, limit, tape, prefix.is_some(), prior)
            }
            "duel-control" | "duel-contrast" => {
                let (line, stats, n) = duel::search(root, &legal, limit, tape, method == "duel-contrast");
                branch_comparisons = Some(n);
                (line, stats)
            }
            "nest-control" | "nest-fit" => pilot_nesting(root, &legal, limit, tape, method == "nest-fit"),
            "stabilized" => fixed_gnrpa(root, &legal, limit, tape, true),
            "turn-race" => turn_race::fixed(root, &legal, limit, tape),
            "frontier" => frontier::search(root, &legal, limit, None, tape, None),
            "teacher-pick" => teacher_policy::search(root, &legal, StepCap(limit), tape, nn.unwrap(), Prior::Pick),
            "teacher-menu" => teacher_policy::search(root, &legal, StepCap(limit), tape, nn.unwrap(), Prior::Menu),
            "teacher-race" => teacher_policy::search(root, &legal, StepCap(limit), tape, nn.unwrap(), Prior::Race),
            "credit-pick" | "credit-menu" => {
                let (line, stats, pilot) = credit::search(root, &warm.as_ref().unwrap().0, &legal,
                    limit, tape, method == "credit-menu");
                verified = pilot.best;
                credit = Some(pilot.report);
                (line, stats)
            }
            "repair" | "bridge" => {
                let (g, s) = bridge::search(&warm.as_ref().unwrap().0, &legal, StepCap(limit), tape, method == "bridge");
                let rank = g.rank;
                let commands = Arc::try_unwrap(g).map_or_else(|g| g.commands.clone(), |g| g.commands);
                (BestLine { rank, first_action: commands[0].action, commands, seq: Default::default() }, s)
            }
            "tail-proof" => {
                let (line, steps, complete) = endgame::fixed(root, limit, Some(&legal));
                exhaustive = Some(complete);
                (line, SearchStats { steps, rollouts: 0 })
            }
            _ => unreachable!(),
        };
        let setup = allocation.map(|p| Setup { ms: p.setup.ms + suffix_fit.map_or(0.0, |(_, ms)| ms), ..p.setup });
        let search_ms = begin.elapsed().as_secs_f64() * 1000.0 + setup.map_or(0.0, |s| s.ms);
        if stats.steps > limit { return Err(format!("{method}: {} attempted commands exceed limit {limit}", stats.steps)); }
        let mut verify_commands = 0;
        if verified.is_none_or(|(rank, _)| line.rank > rank)
            && (line.rank != LineRank::MIN || !line.commands.is_empty()) {
            let a = prefix.or_else(|| line.commands.first()).map(|c| c.action).filter(|a| legal.contains(a));
            let commands = prefix.into_iter().chain(&line.commands);
            if a.is_none() || Guide::follow_while(root, commands, |_| { verify_commands += 1; true }) != Some(line.rank) {
                return Err(format!("{method}: proposal does not reproduce its terminal rank"));
            }
            verified = a.map(|a| (line.rank, a));
        }
        let (score, first) = (verified.map(|(r, _)| r.score), verified.map(|(_, a)| a));
        samples.push(Sample { method, score, first, transitions: stats.steps, rollouts: stats.rollouts,
            verify_commands, search_ms, setup: setup.or_else(|| warm.as_ref().map(|(_, s)| *s)),
            exhaustive, credit, branch_comparisons, suffix_fit, prefix_reuse, exact_teacher, refund: refund_work, leaf: None });
        if reuse_group {
            if let Some(old) = &reuse_witness {
                if old.rank != line.rank || old.first_action != line.first_action || old.commands.len() != line.commands.len()
                    || !old.commands.iter().zip(&line.commands).all(|(a, b)| a.action == b.action && a.selects == b.selects)
                    || !old.seq.menus().eq(line.seq.menus()) {
                    return Err("cached and ordinary NRPA disagree on the terminal witness or its learning menus".into());
                }
            } else { reuse_witness = Some(line); }
        }
    }
    Ok(samples)
}
