use engine_core::{Master, R};
use engine_deck::{Context, Mean};
use std::{
    fs::File,
    io::BufReader,
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

#[derive(clap::Args)]
pub(super) struct DeckArgs {
    /// Fresh pre-draw Context JSON; no observations or results from a later exam.
    input: PathBuf,
    #[arg(short, long)]
    master: PathBuf,
    #[arg(short = 'j', long, default_value_t = 12)]
    threads: usize,
    #[arg(long, default_value_t = 144)]
    samples: usize,
    #[arg(long, default_value_t = 257761)]
    seed: u64,
    #[arg(long, default_value_t = 8700, value_parser = clap::value_parser!(u64).range(1..=3600000))]
    budget_ms: u64,
}

impl DeckArgs {
    pub(super) fn run(self) -> R<i32> {
        let start = Instant::now();
        let file = File::open(&self.input).map_err(|e| e.to_string())?;
        let ctx: Context =
            serde_json::from_reader(BufReader::new(file)).map_err(|e| e.to_string())?;
        let master = Arc::new(Master::open(&self.master)?);
        let result = Mean::new(self.threads)?.choose(
            master,
            ctx,
            self.samples,
            self.seed,
            start + Duration::from_millis(self.budget_ms),
        )?;
        println!(
            "{}",
            serde_json::to_string(&result).map_err(|e| e.to_string())?
        );
        Ok(0)
    }
}
