//! Paired, independent solves of clean capture openings. JSONL on stdout, summary on stderr.
use clap::Args;
use engine_core::search::{gnrpa_solve_board_with_options, SolveOptions};
use engine_core::{sim, Engine, Master, R};
use engine_corpus::{extract_clean_opening, GkcArchive};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

#[derive(Args)]
pub(super) struct OpenBench {
    /// Human capture archive (.gkc)
    input: PathBuf,
    #[arg(short, long)]
    master: PathBuf,
    #[arg(long, default_value_t = 12)]
    cases: usize,
    #[arg(long, default_value_t = 10)]
    min_turns: i32,
    /// Independent of the search seed; change to draw a new panel
    #[arg(long, default_value_t = 20261212)]
    sample_seed: u32,
    #[arg(long, default_value_t = 1)]
    seed: u32,
    /// Threads per solve
    #[arg(short = 'j', long, default_value_t = 1)]
    threads: usize,
    /// Concurrent captures (use 1 for isolated timings)
    #[arg(long, default_value_t = 1)]
    jobs: usize,
    #[arg(long, default_value_t = 350)]
    short_ms: u64,
    #[arg(long, default_value_t = 5000)]
    long_ms: u64,
    /// Also run the AutoSelect GNRPA kernel as an equal-budget control
    #[arg(long)]
    with_fast: bool,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct Run {
    score: i32,
    stamina: i32,
    drinks_remaining: i32,
    turn: i32,
    actions: Vec<i32>,
    selects: Vec<Vec<Vec<usize>>>,
    proven_optimal: bool,
    rollouts: u64,
    steps: u64,
    elapsed_ms: f64,
}

impl Run {
    fn solve(base: &Engine, opts: SolveOptions, fast: bool) -> R<Self> {
        let start = Instant::now();
        let result = if fast {
            sim::gnrpa_solve_board_fast(
                base,
                opts.budget_ms,
                opts.threads,
                opts.level,
                opts.inner_iter,
                opts.seed,
                None,
            )
            .ok_or("AutoSelect solver failed")?
        } else {
            gnrpa_solve_board_with_options(base, opts, None)
        };
        let wall_ms = start.elapsed().as_secs_f64() * 1000.0;
        let mut run: Run =
            serde_json::from_value(serde_json::to_value(result).map_err(|e| e.to_string())?)
                .map_err(|e| format!("invalid solve result: {e}"))?;
        run.elapsed_ms = wall_ms;
        if run.actions.is_empty() || run.actions.len() != run.selects.len() {
            return Err("missing commands or mismatched Select transcript".into());
        }
        let mut b = base.clone();
        for (&action, picks) in run.actions.iter().zip(&run.selects) {
            if b.is_finished() {
                return Err("command after terminal".into());
            }
            b.step_with_selects(action, picks.clone())?;
        }
        let drinks: i32 = b.drinks.iter().map(|d| d.uses.max(0)).sum();
        if !b.is_finished()
            || !b.unsupported.is_empty()
            || (b.score_of(), b.stamina, drinks, b.turn)
                != (run.score, run.stamina, run.drinks_remaining, run.turn)
        {
            return Err("terminal rank failed strict Engine replay".into());
        }
        Ok(run)
    }
}

struct Case {
    id: String,
    turns: i32,
    border: i32,
    human: Option<i32>,
    runs: Vec<Run>,
}

impl Case {
    fn score(&self, i: usize) -> i32 {
        let score = self.runs[i].score;
        if self.border > 0 {
            score.min(self.border)
        } else {
            score
        }
    }
}

fn compare(rows: &[Case], a: usize, b: usize, label: &str) {
    let (mut wins, mut losses, mut first, mut route) = (0, 0, 0, 0);
    let mut log_sum = 0.0;
    for row in rows {
        let (x, y) = (row.score(a), row.score(b));
        wins += usize::from(y > x);
        losses += usize::from(y < x);
        log_sum += (f64::from(y) + 1.0).ln() - (f64::from(x) + 1.0).ln();
        let (u, v) = (&row.runs[a], &row.runs[b]);
        first += usize::from(u.actions[0] != v.actions[0]);
        route += usize::from(u.actions != v.actions || u.selects != v.selects);
    }
    let n = rows.len();
    eprintln!("{label}: {wins}W {losses}L {}T  geo(score+1) {:+.2}%  changed first={first}/{n} route={route}/{n}",
        n - wins - losses, (log_sum / n as f64).exp_m1() * 100.0);
}

impl OpenBench {
    pub(super) fn run(self) -> R<i32> {
        if !(1..=32).contains(&self.threads)
            || !(1..=32).contains(&self.jobs)
            || self.cases == 0
            || self.short_ms < 10
            || self.long_ms <= self.short_ms
        {
            return Err(
                "require 1..=32 threads/jobs, cases > 0 and 10 <= short-ms < long-ms".into(),
            );
        }
        let master = Arc::new(Master::open(&self.master)?);
        let archive = GkcArchive::open(&self.input)?;
        // Shuffle a stable ID order without consulting scores, actions or search results.
        let mut panel: Vec<_> = (0..archive.entries.len())
            .filter(|&i| archive.entries[i].meta.limit_turn >= self.min_turns)
            .collect();
        if panel.len() < self.cases {
            return Err(format!("only {} eligible captures", panel.len()));
        }
        panel.sort_unstable_by_key(|&i| &archive.entries[i].id);
        let mut rng = if self.sample_seed == 0 {
            0x9e37_79b9
        } else {
            self.sample_seed
        };
        // The game RNG scales the *old* state. Mix small seeds before the first draw.
        for _ in 0..3 {
            Engine::next_rand_u32(&mut rng, 1);
        }
        for i in 0..self.cases {
            let j = i + Engine::next_rand_u32(&mut rng, (panel.len() - i) as u32) as usize;
            panel.swap(i, j);
        }
        panel.truncate(self.cases);
        let mut modes = vec![
            ("open-short", self.short_ms, false),
            ("open-long", self.long_ms, false),
        ];
        if self.with_fast {
            modes.extend([
                ("fast-short", self.short_ms, true),
                ("fast-long", self.long_ms, true),
            ]);
        }
        let rows = archive
            .par_for_each(self.jobs, Some(&panel), |entry, bundle| -> R<Case> {
                let opening = extract_clean_opening(&bundle, &master)?;
                let board = Engine::new(Arc::clone(&master), opening)?;
                // Counterbalance ordering; each invocation starts at the identical, untouched root.
                let reverse = entry.meta.seed & 1 != 0;
                let mut runs = Vec::with_capacity(modes.len());
                for i in 0..modes.len() {
                    let (name, budget_ms, fast) =
                        modes[if reverse { modes.len() - 1 - i } else { i }];
                    let opts = SolveOptions {
                        budget_ms,
                        threads: self.threads,
                        seed: self.seed,
                        ..Default::default()
                    };
                    runs.push(
                        Run::solve(&board, opts, fast)
                            .map_err(|e| format!("{} {name}: {e}", entry.id))?,
                    );
                }
                if reverse {
                    runs.reverse();
                }
                Ok(Case {
                    id: entry.id.clone(),
                    turns: board.limit_turn,
                    border: board.limit_border,
                    human: entry.meta.score,
                    runs,
                })
            })?
            .into_iter()
            .collect::<R<Vec<_>>>()?;
        for row in &rows {
            for (&(name, budget_ms, _), run) in modes.iter().zip(&row.runs) {
                println!(
                    "{}",
                    serde_json::json!({
                        "id": row.id, "limitTurn": row.turns, "limitBorder": row.border, "human": row.human,
                        "seed": self.seed, "threads": self.threads, "mode": name, "budgetMs": budget_ms, "run": run
                    })
                );
            }
        }
        let n = rows.len() as f64;
        for (i, (name, ms, _)) in modes.iter().enumerate() {
            let wall = rows.iter().map(|r| r.runs[i].elapsed_ms).sum::<f64>() / n;
            let rollouts = rows.iter().map(|r| r.runs[i].rollouts).sum::<u64>() as f64 / n;
            let steps = rows.iter().map(|r| r.runs[i].steps).sum::<u64>() as f64 / n;
            let score = rows.iter().map(|r| f64::from(r.score(i))).sum::<f64>() / n;
            eprintln!("{name} ({ms}ms): mean score={score:.0} wall={wall:.2}ms rollouts={rollouts:.0} steps={steps:.0}");
        }
        compare(&rows, 0, 1, "open long vs short");
        if self.with_fast {
            compare(&rows, 2, 3, "fast long vs short");
            compare(&rows, 2, 0, "open vs fast short");
            compare(&rows, 3, 1, "open vs fast long");
        }
        Ok(0)
    }
}
