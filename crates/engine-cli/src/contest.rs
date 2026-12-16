use engine_core::{Master, R};
use serde_json::{json, Value};
use std::{
    fs::File,
    io::BufReader,
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(clap::Args)]
pub(super) struct ContestArgs {
    /// pvp_state snapshot, optionally wrapped in a Pilot response.
    input: PathBuf,
    #[arg(short, long)]
    master: PathBuf,
    #[arg(long, default_value = "simulate", value_parser = ["simulate", "play", "replay", "predict", "verify", "optimize"])]
    mode: String,
    /// Actual pre-match snapshot for verify; select its opponent with --rival.
    #[arg(long, requires = "rival", conflicts_with = "rules")]
    preview: Option<PathBuf>,
    /// Matching rules object or preview for older battle exports.
    #[arg(long)]
    rules: Option<PathBuf>,
    #[arg(long, value_parser = ["high", "middle", "low"])]
    rival: Option<String>,
    #[arg(long, default_value_t = 1)]
    seed: u32,
    #[arg(long, default_value_t = 128)]
    samples: usize,
    #[arg(short = 'j', long)]
    threads: Option<usize>,
    #[arg(long, default_value_t = 60000)]
    budget_ms: u64,
    #[arg(long, default_value_t = 64)]
    candidate_limit: usize,
}

fn read(path: &Path) -> R<Value> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_reader(BufReader::new(file)).map_err(|e| format!("{}: {e}", path.display()))
}

impl ContestArgs {
    pub(super) fn run(self) -> R<i32> {
        let mut request = json!({"mode":self.mode, "rival":self.rival, "seed":self.seed,
            "samples":self.samples, "budgetMs":self.budget_ms, "candidateLimit":self.candidate_limit});
        request["snapshot"] = read(&self.input)?;
        if let Some(path) = self.rules {
            request["rules"] = read(&path)?;
        }
        if let Some(path) = self.preview {
            request["preview"] = read(&path)?;
        }
        if let Some(n) = self.threads {
            request["threads"] = Value::from(n);
        }
        let input = engine_contest::Input::new(request)?;
        let result = engine_contest::run(Arc::new(Master::open(&self.master)?), input, &|| false)?;
        println!("{result}");
        Ok(i32::from(result["aligned"] == false))
    }
}
