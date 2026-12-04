//! Root-local cold search. All arms get the same public menu and an independent
//! copy of the planner tape. Only complete, strictly replayed simulator prices count.
use super::*;

mod readout;
mod unique;

pub const LANE_MS: u64 = 200;

#[derive(Clone, Copy, Debug, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
enum Method { Nrpa, Menu, Noisy, FreshHead, InheritedHead, IidPath, UniquePath }

#[derive(serde::Serialize)]
#[serde(untagged)]
enum Work { Readout(readout::Work), Paths(unique::Work) }

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Arm {
    method: Method,
    first: i32,
    first_selects: Vec<Vec<usize>>,
    score: i32,
    steps: u64,
    rollouts: u64,
    search_ms: f64, // Includes the independent root audit, not JSON serialization.
    verify_commands: usize,
    verify_prompts: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    work: Option<Work>,
}

pub fn measure(root: &Engine, public: &[i32], tape: u32, order: u8, hold: Option<usize>,
               nn: &NnGuidance<'_>, heads: bool, paths: bool) -> R<Vec<Arm>> {
    use Method::*;
    let methods: &[Method] = match (heads, paths) {
        (true, true) => &[Nrpa, Menu, Noisy, FreshHead, InheritedHead, IidPath, UniquePath],
        (true, false) => &[Nrpa, Menu, Noisy, FreshHead, InheritedHead],
        (false, true) => &[Nrpa, Menu, Noisy, IidPath, UniquePath],
        (false, false) => return Err("no policy-space experiment selected".into()),
    };
    let _hold = AutoDeckHoldGuard::set(hold);
    let legal = checked_menu(&mut root.clone(), public)?;
    let mut arms = Vec::with_capacity(methods.len());
    let budget = Duration::from_millis(LANE_MS);
    let offset = usize::from(order) * 2;
    for i in 0..methods.len() {
        let method = methods[(offset + if order % 2 == 0 { i } else { methods.len() - i }) % methods.len()];
        reset_picks(tape);
        let start = Instant::now();
        let deadline = start + budget;
        let until = deadline - budget / 20;
        let (mut line, stats, work) = match method {
            Nrpa => {
                let (line, stats) = search_world_gnrpa_cfg::<false>(root, tape, until, team::LEVEL, team::INNER, 0.8, Some(&legal), None);
                (line, stats, None)
            }
            Menu => {
                let (line, stats) = teacher_policy::search(root, &legal, until, tape, nn, teacher_policy::Prior::Menu);
                (line, stats, None)
            }
            Noisy => {
                let (line, stats) = teacher_policy::restarts(root, &legal, nn, tape, until);
                (line, stats, None)
            }
            FreshHead | InheritedHead => {
                let (line, stats, w) = readout::search(root, &legal, nn, tape, until, matches!(method, InheritedHead));
                (line, stats, Some(Work::Readout(w)))
            }
            IidPath | UniquePath => {
                let (line, stats, w) = unique::search(root, &legal, nn, tape, until, matches!(method, UniquePath));
                (line, stats, Some(Work::Paths(w)))
            }
        };
        let first = line.commands.first().map(|c| c.action).filter(|a| legal.contains(a))
            .ok_or_else(|| format!("{method:?}: no terminal line with a public first command"))?;
        if line.rank == LineRank::MIN || line.commands.len() > 120 || Instant::now() >= deadline ||
            Guide::follow_while(root, &line.commands, |_| Instant::now() < deadline) != Some(line.rank) || Instant::now() >= deadline {
            return Err(format!("{method:?}: timed original-root terminal/Select validation failed"));
        }
        let search_ms = start.elapsed().as_secs_f64() * 1000.0;
        let verify_prompts = line.commands.iter().map(|c| c.selects.len()).sum();
        arms.push(Arm { method, first, first_selects: std::mem::take(&mut line.commands[0].selects),
            score: line.rank.score, steps: stats.steps, rollouts: stats.rollouts, search_ms,
            verify_commands: line.commands.len(), verify_prompts, work });
    }
    Ok(arms)
}
