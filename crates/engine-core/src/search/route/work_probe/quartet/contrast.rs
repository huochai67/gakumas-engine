//! Ask the full teacher where to edit one already-paid narrow route. No cold
//! search or stored valuation enters this fixed-fork diagnostic.
use super::*;

mod source;
mod forks;

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Sample {
    parent_path: usize, parent_score: i32, parent_first: i32, parent_first_selects: Vec<Vec<usize>>,
    parent_commands: usize, parent_prompts: usize, compact_calls: usize, full_calls: usize,
    source_ms: f64, forks_ms: f64, sites: Vec<source::Site>, contrast: Vec<usize>, uncertain: Vec<usize>,
    forks: forks::ForkReport,
}

pub fn measure(root: &Engine, public: &[i32], tape: u32, id: usize, hold: Option<usize>, nn: &NnGuidance<'_>) -> R<Sample> {
    let start = Instant::now();
    if !nn.net.has_cascade() || nn.net.has_actor_switch() || !nn.net.has_adv_head || nn.net.vocab_hash != nn.vocab.vocab_hash
        || (nn.net.n_cards, nn.net.n_drinks, nn.net.n_enchs) != (nn.vocab.n_cards, nn.vocab.n_drinks, nn.vocab.n_enchs) {
        return Err("teacher-contrast needs the original bound GKCT and public vocabulary".into());
    }
    let _hold = AutoDeckHoldGuard::set(hold);
    reset_picks(tape);
    let legal = checked_menu(&mut DirectPath.start(root), public)?;
    let source = source::load(root, &legal, tape, id, nn)?;
    let ready = Instant::now();
    let forks = forks::evaluate(root, &legal, tape, id, nn, &source)?;
    let done = Instant::now();
    let source::Source { mut guide, sites, contrast, uncertain, compact_calls, full_calls } = source;
    let parent_commands = guide.commands.len();
    let parent_prompts = guide.commands.iter().map(|c| c.selects.len()).sum();
    let first = guide.commands.first_mut().ok_or("missing regenerated parent command")?;
    Ok(Sample { parent_path: id, parent_score: guide.rank.score, parent_first: first.action,
        parent_first_selects: std::mem::take(&mut first.selects), parent_commands, parent_prompts, compact_calls, full_calls,
        source_ms: (ready - start).as_secs_f64() * 1000., forks_ms: (done - ready).as_secs_f64() * 1000.,
        sites, contrast, uncertain, forks })
}
