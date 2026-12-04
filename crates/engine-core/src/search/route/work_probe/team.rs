//! Wall-clock experiments that change only cold discovery inside the complete route solver.
use super::*;
use std::sync::OnceLock;

pub const THREADS: usize = 16;
pub const LEVEL: u8 = 2;
pub const INNER: usize = 20;

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Discovery {
    teacher: bool,
    corpus_prior: bool,
    steps: u64,
    rollouts: u64,
    verified_score: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    published: Option<bool>,
    ready_ms: f64,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TeamSample {
    #[serde(skip)]
    pub first: i32,
    extra_teacher: bool,
    early_repair: bool,
    lane_ten: Option<Discovery>,
    corpus_prior: bool,
    lane_three: Option<Discovery>,
    score: i32,
    rollouts: u64,
    search_ms: f64,
    verify_ms: f64,
    verify_commands: usize,
    verify_prompts: usize,
    #[cfg(feature = "route-ledger")]
    #[serde(skip_serializing_if = "Option::is_none")]
    ledger: Option<serde_json::Value>,
}

pub fn measure(root: &Engine, public: &[i32], ms: u64, tape: u32, cold: ColdLanes<'_>,
               hold: Option<usize>, nn: &NnGuidance<'_>, _single_base: bool) -> R<TeamSample> {
    if ms < 48 || public.len() < 3 || root.limit_turn - root.turn < 3 {
        return Err("need at least 48 ms, three public commands and three remaining turns".into());
    }
    let three = OnceLock::new();
    let ten = OnceLock::new();
    #[cfg(feature = "route-ledger")]
    let journal = _single_base.then(ledger::Journal::default);
    let start = Instant::now();
    let note = |lane, teacher, corpus_prior, stats: &SearchStats, verified_score, published| {
        let slot = if lane == 3 { &three } else { &ten };
        let _ = slot.set(Discovery { teacher, corpus_prior, steps: stats.steps, rollouts: stats.rollouts, verified_score,
            ready_ms: start.elapsed().as_secs_f64() * 1000.0, published });
    };
    let route = improve_lanes::<1>(root, public, &[], ms, THREADS, LEVEL, INNER, tape, Some(nn), hold, cold, note, |_, _, _| {},
        #[cfg(feature = "route-ledger")] journal.as_ref());
    if matches!(cold, ColdLanes::Fortified) && !ten.get().is_some_and(|d| d.teacher && d.verified_score.is_some()) {
        return Err("fortified lane did not produce a verified full route in its cold slice".into());
    }
    let search_ms = start.elapsed().as_secs_f64() * 1000.0;
    let route = route.ok_or("team found no terminal route")?;
    let first = route.commands.first().map(|c| c.action).filter(|a| public.contains(a)).ok_or("team missed public menu")?;
    let verify = Instant::now();
    if replay_route_score(root, &route.commands, hold) != Some(route.score) {
        return Err("team's route did not replay to its terminal quote".into());
    }
    let verify_ms = verify.elapsed().as_secs_f64() * 1000.0;
    Ok(TeamSample { first, extra_teacher: matches!(cold, ColdLanes::ExtraTeacher), corpus_prior: matches!(cold, ColdLanes::Corpus(_)),
        early_repair: matches!(cold, ColdLanes::EarlyRepair),
        lane_three: three.into_inner(), lane_ten: ten.into_inner(), score: route.score,
        rollouts: route.rollouts, search_ms, verify_ms, verify_commands: route.commands.len(),
        verify_prompts: route.commands.iter().map(|c| c.selects.len()).sum(),
        #[cfg(feature = "route-ledger")]
        ledger: journal.map(|j| j.finish(root, public, &route, hold)).transpose()? })
}
