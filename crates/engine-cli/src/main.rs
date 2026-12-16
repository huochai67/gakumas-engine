//! `gakumas-engine` unified CLI:
//!   - `master build/info`            Compile raw JSON/YAML master tables -> `.gkmp`
//!   - `corpus pack/unpack/info`      Pack/unpack raw capture dirs <-> single `.gkc` Zstd archive
//!   - `corpus extract-openings`      Extract leak-free solver openings (`.gko` JSONL.zst)
//!   - `audit`                        Pure-Rust strict native audit (`.gkc` or raw dir)
//!   - `solve`                        Open-info multi-threaded GNRPA solver
//!   - `bench`                        Multi-threaded fork+step / fork+line throughput benchmark
//!   - `open-bench`                   Paired, replay-checked open-information budget comparison
mod contest;
mod deck;
mod open_bench;

// On Windows the last few milliseconds of a short parallel search were
// dominated by concurrent destruction of the per-worker route checkpoints.
// Keep this choice local to the CLI and leave embedders' allocators alone.
#[cfg(all(windows, feature = "windows-mimalloc"))]
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

use clap::{Parser, Subcommand};
use engine_bench::{
    generate_adv_training_dataset, generate_cases, generate_corpus_training_dataset,
    load_cases, load_jsonl_rows, load_problems,
    print_comparison_report, run_hosted_eval, run_offline_eval, run_offline_oracle,
    BenchMasterIndex, GenDataConfig, HostedConfig, NnBundle, PimcConfig, DEFAULT_BASE_URL,
};
use engine_core::{master_pack, Engine, Master, R};
use engine_corpus::{
    audit_archive, audit_directory, extract_clean_opening, pack_directory, GkcArchive, PackOptions,
};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[derive(Parser)]
#[command(name = "gakumas", version, about = "Standalone high-throughput Gakumas offline exam engine, Zstd corpus archiver, strict auditor, and GNRPA/PIMC solver")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Score visible card rewards against paired hypothetical final decks
    Deck(deck::DeckArgs),
    /// Offline contest replay, prediction, paired sampling and lineup search
    Contest(contest::ContestArgs),
    /// Manage compiled `.gkmp` master rule packs
    Master {
        #[command(subcommand)]
        action: MasterCmd,
    },
    /// Manage `.gkc` Zstd capture archives & clean solver openings
    Corpus {
        #[command(subcommand)]
        action: CorpusCmd,
    },
    /// Run pure-Rust strict native audit on a `.gkc` archive or raw capture directory
    Audit {
        /// Path to `.gkc` archive or raw capture directory
        input: PathBuf,
        /// Path to `.gkmp` master pack (or raw master JSON/YAML directory)
        #[arg(short, long)]
        master: PathBuf,
        /// Parallel worker threads (0 = auto)
        #[arg(short = 'j', long, default_value_t = 0)]
        workers: usize,
        /// Limit number of captures audited (optional)
        #[arg(long)]
        limit: Option<usize>,
        /// Write per-capture audit results to a single JSONL file (never mutates capture dirs)
        #[arg(long)]
        report: Option<PathBuf>,
        /// Output summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Solve an opening (`.json` or `.gkc` + `--id`) using multi-threaded GNRPA
    Solve {
        /// Path to opening JSON, capture directory, or `.gkc` archive
        input: PathBuf,
        /// Path to `.gkmp` master pack or raw master dir
        #[arg(short, long)]
        master: PathBuf,
        /// Capture ID (required when `input` is a `.gkc` archive)
        #[arg(long)]
        id: Option<String>,
        /// Time budget in milliseconds
        #[arg(short, long, default_value_t = 500)]
        budget_ms: u32,
        /// Worker threads
        #[arg(short = 'j', long, default_value_t = 8)]
        threads: u32,
        /// GNRPA nesting level (1 or 2)
        #[arg(long, default_value_t = 2)]
        level: u32,
        /// Inner NRPA iterations per level
        #[arg(long, default_value_t = 16)]
        inner_iter: u32,
        /// RNG seed
        #[arg(long, default_value_t = 1)]
        seed: u32,
    },
    /// Compare two search budgets on the same clean openings (JSONL + stderr summary)
    OpenBench(open_bench::OpenBench),
    /// Measure pure-Rust engine throughput (`fork+step` and `fork+line`)
    Bench {
        /// Path to `.gkc` archive or capture directory
        input: PathBuf,
        /// Path to `.gkmp` master pack or raw master dir
        #[arg(short, long)]
        master: PathBuf,
        /// Number of openings to sample from corpus
        #[arg(long, default_value_t = 8)]
        openings: usize,
        /// Repetitions per round (total across all threads)
        #[arg(long, default_value_t = 400)]
        reps: usize,
        /// Thread counts to benchmark (e.g. `1,6,12,24`)
        #[arg(long, default_value = "1,6,12,24")]
        threads: String,
    },
    /// `gakumas-bench` blind-play evaluation, oracle generator, comparator & hosted runner
    Gkbench {
        /// Request Windows HighQoS for this process (useful for background benchmarks on hybrid CPUs)
        #[cfg(windows)]
        #[arg(long, global = true)]
        high_qos: bool,
        #[command(subcommand)]
        action: GkbenchCmd,
    },
}

#[derive(Subcommand)]
enum GkbenchCmd {
    /// Run local offline blind-play evaluation (strict publicObs isolation)
    Eval {
        /// Path to gakumas-bench problem JSON (`hif-problems.json`, etc.)
        #[arg(short, long)]
        problems: PathBuf,
        /// Path to `.gkmp` master pack (built with Produce/IdolCard/SupportCard/Audition tables) or master dir
        #[arg(short, long)]
        master: PathBuf,
        /// Optional case list JSON (`dev.json`, `core.json`)
        #[arg(short, long)]
        cases: Option<PathBuf>,
        /// Use only core problems when `--cases` is omitted
        #[arg(long, default_value_t = true)]
        core_only: bool,
        /// Seeds per problem when `--cases` is omitted
        #[arg(long, default_value_t = 2)]
        seeds: usize,
        /// Optional limit on episodes to run
        #[arg(long)]
        limit: Option<usize>,
        /// Policy mode (`ismcts` for screen | `seedlock-fast` for seed | `nn` for pure network)
        #[arg(long, default_value = "ismcts")]
        mode: String,
        /// Optional `.gknn` policy and value weights
        #[arg(long)]
        nn_model: Option<PathBuf>,
        /// NN value/advantage head blend weight (in ln-score units)
        #[arg(long, default_value_t = 0.20)]
        nn_val_weight: f32,
        /// NN policy log-prob blend weight
        #[arg(long, default_value_t = 0.02)]
        nn_pol_weight: f32,
        /// Nominal think budget per step in ms (seedlock-fast defaults to 500, with episode admission control)
        #[arg(short, long, default_value_t = 300, default_value_if("mode", "seedlock-fast", "500"))]
        budget_ms: u64,
        /// Total local compute budget per seedlock-fast episode, including seed recovery
        #[arg(long, default_value_t = engine_bench::policy::DEFAULT_SEED_EPISODE_MS)]
        episode_ms: u64,
        /// Sampled worlds per step (0 = auto dynamic scaling with budget)
        #[arg(short, long, default_value_t = 0)]
        worlds: usize,
        /// Worker threads per decision (seedlock-fast defaults to 24)
        #[arg(short = 'j', long, default_value_t = 16, default_value_if("mode", "seedlock-fast", "24"))]
        threads: usize,
        /// GNRPA nesting level (1 or 2)
        #[arg(long, default_value_t = 2)]
        level: u8,
        /// Inner NRPA iterations
        #[arg(long, default_value_t = 20)]
        inner: usize,
        /// Optional step timeout limit in seconds (counts `over_steps`)
        #[arg(long)]
        step_seconds: Option<f64>,
        /// Output JSONL file path
        #[arg(short, long)]
        out: Option<PathBuf>,
        /// Write per-decision public state, choice, policy metadata and timing to a new JSONL file (fresh runs only)
        #[arg(long, value_name = "PATH", conflicts_with = "resume")]
        trace: Option<PathBuf>,
        /// Play turns 1..N with the same pure screen NN before comparing screen continuations
        #[arg(long, value_name = "N", default_value_t = 0, conflicts_with = "resume")]
        nn_prefix_turns: u32,
        /// Resume from existing `--out` JSONL
        #[arg(long)]
        resume: bool,
        /// Optional oracle JSONL for `geo_vs_oracle` report
        #[arg(long)]
        oracle: Option<PathBuf>,
        /// Optional baseline JSONL for `geo_vs_base` report
        #[arg(long)]
        baseline: Option<PathBuf>,
        /// Label shown in report
        #[arg(long, default_value = "rust-gnrpa-pimc")]
        label: String,
    },
    /// Generate local open-information reference scores from fixed cases
    Oracle {
        #[arg(short, long)]
        problems: PathBuf,
        #[arg(short, long)]
        master: PathBuf,
        #[arg(short, long)]
        cases: Option<PathBuf>,
        #[arg(long, default_value_t = true)]
        core_only: bool,
        #[arg(long, default_value_t = 2)]
        seeds: usize,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(short, long, default_value_t = 1500)]
        budget_ms: u64,
        #[arg(short = 'j', long, default_value_t = 16)]
        threads: usize,
        #[arg(long, default_value_t = 2)]
        level: u8,
        #[arg(long, default_value_t = 20)]
        inner: usize,
        /// Solve an OpenGNRPA route and verify every command through the local judge.
        /// Requires a case list with explicit game seeds and writes a fresh JSONL with wire actions.
        #[arg(long, requires = "cases", conflicts_with = "resume")]
        route_repair: bool,
        /// Optional GKNet opening route proposals (only used by --route-repair).
        #[arg(long, requires = "route_repair")]
        nn_model: Option<PathBuf>,
        /// Replay this public wire prefix before solving one explicit local case.
        /// JSON: {"actions":[["play",0]],"planningTape":123}; never used by a blind or hosted policy.
        #[arg(long, requires = "route_repair")]
        public_prefix: Option<PathBuf>,
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long)]
        resume: bool,
    },
    /// Rejudge a completed local eval --trace against every recorded public screen.
    TraceCheck {
        trace: PathBuf,
        #[arg(short, long)]
        problems: PathBuf,
        #[arg(short, long)]
        master: PathBuf,
        /// Explicit local cases (id, slot and seed) in the same order as the trace.
        #[arg(short, long)]
        cases: PathBuf,
    },
    /// Compare a candidate JSONL run against oracle and/or baseline JSONL
    Compare {
        /// Candidate JSONL file
        candidate: PathBuf,
        /// Optional oracle JSONL file
        #[arg(long)]
        oracle: Option<PathBuf>,
        /// Optional baseline JSONL file
        #[arg(long)]
        baseline: Option<PathBuf>,
        #[arg(long, default_value = "candidate")]
        label: String,
        #[arg(long, default_value = "baseline")]
        baseline_label: String,
    },
    /// Compare one-step model predictions with a saved full hosted replay; no network or search for actions.
    ReplayCheck {
        replay: PathBuf,
        #[arg(short, long)]
        problems: PathBuf,
        #[arg(short, long)]
        master: PathBuf,
        /// Reconstruct only the screen (never search for a game seed); check public scheduled effects.
        #[arg(long)]
        screen: bool,
    },
    /// Offline replay diagnosis. Default action prices may use a later lock.
    ReplayValue {
        replay: PathBuf,
        #[arg(short, long)]
        problems: PathBuf,
        #[arg(short, long)]
        master: PathBuf,
        /// Zero-based replay step of a play, drink, or end command
        #[arg(long)]
        step: usize,
        /// Search one unrestricted continuation, requiring a lock at this step
        #[arg(long)]
        joint: bool,
        /// Before a lock, price all actions twice on up to N public hypotheses (2..32)
        #[arg(long, conflicts_with = "joint")]
        opening_worlds: Option<usize>,
        /// Budget per solve. Opening mode uses 2 x actions x sampled worlds solves
        #[arg(short, long, default_value_t = 250)]
        budget_ms: u64,
        #[arg(short = 'j', long, default_value_t = 16)]
        threads: usize,
    },
    /// Run online hosted evaluation against `https://gakumas.wiki` (requires GKBENCH_TOKEN env var)
    Hosted {
        #[arg(short, long)]
        master: PathBuf,
        /// Server base URL
        #[arg(long, default_value = DEFAULT_BASE_URL)]
        base_url: String,
        /// `dev` (safe fixed mergeKey, max 4 eps) or `formal` (requires `--confirm-formal`)
        #[arg(long, default_value = "dev")]
        mode: String,
        /// Explicit confirmation required for `--mode formal`
        #[arg(long)]
        confirm_formal: bool,
        /// Problem set (`hif` | `nia` | `hajime`)
        #[arg(long, default_value = "hif")]
        set: String,
        /// Run label (ignored in `dev` mode which locks `gakumas-engine-pimc-dev`)
        #[arg(long, default_value = "gakumas-engine-pimc-v1",
            default_value_if("pimc_mode", "seedlock-fast", "gakumas-engine-seedlock-v21"))]
        label: String,
        /// Leaderboard family grouping
        #[arg(long, default_value = "gakumas-engine-pimc", default_value_if("pimc_mode", "seedlock-fast", "gakumas-engine-seedlock"))]
        family: String,
        /// Seeds per formal problem (seedlock-fast defaults to two)
        #[arg(long, default_value_t = 8, default_value_if("pimc_mode", "seedlock-fast", "2"))]
        seeds: usize,
        /// Per-step server limit in seconds
        #[arg(long, default_value_t = 5.0)]
        step_seconds: f64,
        /// Max episodes to run (0 = default: 4 in dev, all in formal)
        #[arg(long, default_value_t = 0)]
        max_episodes: usize,
        /// Comma-separated problem IDs to restrict to
        #[arg(long, default_value = "")]
        only: String,
        /// Resume an existing hosted eval ID
        #[arg(long)]
        resume: Option<String>,
        /// Policy search mode (`ismcts` for screen | `seedlock-fast` for seed | `nn` for pure network)
        #[arg(long, default_value = "ismcts")]
        pimc_mode: String,
        /// Optional `.gknn` neural network weights path
        #[arg(long)]
        nn_model: Option<PathBuf>,
        /// NN value/advantage head blend weight
        #[arg(long, default_value_t = 0.20)]
        nn_val_weight: f32,
        /// NN policy log-prob blend weight
        #[arg(long, default_value_t = 0.02)]
        nn_pol_weight: f32,
        /// Nominal local think budget in ms (seedlock-fast defaults to 500; hosted also reserves RTT)
        #[arg(short, long, default_value_t = 3000, default_value_if("pimc_mode", "seedlock-fast", "500"))]
        budget_ms: u64,
        /// Compute budget for one seedlock-fast game, in ms. HTTP time is excluded.
        #[arg(long, default_value_t = engine_bench::policy::DEFAULT_SEED_EPISODE_MS)]
        episode_ms: u64,
        /// Optional seed-only target including HTTP. 0 uses the compute budget alone (no background search).
        #[arg(long, default_value_t = 0)]
        wall_ms: u64,
        /// Sampled worlds per step (0 = auto dynamic scaling with budget)
        #[arg(short, long, default_value_t = 0)]
        worlds: usize,
        /// Worker threads per decision (seedlock-fast defaults to 24)
        #[arg(short = 'j', long, default_value_t = 16, default_value_if("pimc_mode", "seedlock-fast", "24"))]
        threads: usize,
        #[arg(long, default_value_t = 2)]
        level: u8,
        #[arg(long, default_value_t = 20)]
        inner: usize,
        /// New JSONL log path, or an existing receipt log with the matching --resume ID
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
    /// Generate `.gkds` training dataset for `GKNet` strictly from non-core problems
    GenData {
        /// One or more gakumas-bench problem JSON files
        #[arg(short, long, required = true, num_args = 1..)]
        problems: Vec<PathBuf>,
        /// Path to `.gkmp` master pack or raw master dir
        #[arg(short, long)]
        master: PathBuf,
        /// Seeds per non-core problem
        #[arg(long, default_value_t = 32)]
        seeds: usize,
        /// First locally generated training slot. Use disjoint ranges for successive teachers.
        #[arg(long, default_value_t = 0)]
        seed_offset: usize,
        /// Open-info oracle GNRPA budget per episode in ms
        #[arg(short, long, default_value_t = 160)]
        budget_ms: u64,
        /// Parallel worker threads (1 episode per thread)
        #[arg(short = 'j', long, default_value_t = 24)]
        threads: usize,
        /// Extra fraction of short noisy episodes for Value diversity (`pol_weight = 0.0`)
        #[arg(long, default_value_t = 0.15)]
        noisy_ratio: f32,
        /// Allow `core == true` problems (DEFAULT FALSE — never enable for Core-120 eval!)
        #[arg(long, default_value_t = false)]
        include_core: bool,
        /// Use multiple OpenGNRPA workers per teacher episode.
        #[arg(long, default_value_t = false)]
        strong_route: bool,
        /// Output `.gkds` binary dataset path
        #[arg(short, long)]
        out: PathBuf,
    },
    /// Generate `.gkds` training dataset directly from a `.gkc` leaderboard capture archive
    /// (strictly excludes any capture matching `core == true` deck fingerprints in `--exclude-core`)
    GenCorpusData {
        /// Path to `.gkc` archive (e.g. `data/examcapture-full.gkc`)
        #[arg(short, long)]
        corpus: PathBuf,
        /// Path to `.gkmp` master pack or raw master dir
        #[arg(short, long)]
        master: PathBuf,
        /// Problem JSON file(s) whose `core == true` problems must be strictly excluded
        #[arg(long, num_args = 0..)]
        exclude_core: Vec<PathBuf>,
        /// Open-info oracle GNRPA budget per capture in ms
        #[arg(short, long, default_value_t = 160)]
        budget_ms: u64,
        /// Parallel worker threads
        #[arg(short = 'j', long, default_value_t = 24)]
        threads: usize,
        /// Extra fraction of short noisy episodes for Value diversity (`pol_weight = 0.0`)
        #[arg(long, default_value_t = 0.15)]
        noisy_ratio: f32,
        /// Minimum `source.json` `producerLevel` (PLv) to keep (filters out low-level card pools)
        #[arg(long, default_value_t = 60)]
        min_plv: i32,
        /// Minimum recorded capture score to keep (0 = no score floor)
        #[arg(long, default_value_t = 0)]
        min_score: i32,
        /// Minimum exam turn limit to keep (9 includes all H.I.F midterms & finals)
        #[arg(long, default_value_t = 9)]
        min_turns: i32,
        /// Optional cap on number of archive captures to process
        #[arg(long)]
        limit: Option<usize>,
        /// Output `.gkds` binary dataset path
        #[arg(short, long)]
        out: PathBuf,
    },
    /// Generate on-policy blind-play counterfactual multi-world Advantage (`GKDS0002`) dataset
    /// strictly from non-core problems (evaluates ALL legal actions per step across paired worlds)
    GenAdvData {
        /// One or more gakumas-bench problem JSON files (strictly filters `!p.core`)
        #[arg(short, long, required = true, num_args = 1..)]
        problems: Vec<PathBuf>,
        /// Path to `.gkmp` master pack or raw master dir
        #[arg(short, long)]
        master: PathBuf,
        /// Episodes (seeds) per non-core problem
        #[arg(long, default_value_t = 5)]
        seeds: usize,
        /// Paired reshuffled worlds evaluated per decision step
        #[arg(short, long, default_value_t = 6)]
        worlds: usize,
        /// Milliseconds per `(action, world)` Level-2 GNRPA slice
        #[arg(long, default_value_t = 3)]
        ms_per_slice: u64,
        /// Optional GKNN0002 model for ISMCTS guidance during counterfactual labeling
        #[arg(long, value_name = "MODEL")]
        nn_model: Option<PathBuf>,
        /// Label every decision step via blind-play paired `ismcts::eval_root_actions_ismcts` with this per-step ms budget
        #[arg(long, value_name = "MS")]
        ismcts_ms: Option<u64>,
        /// Parallel worker threads
        #[arg(short = 'j', long, default_value_t = 24)]
        threads: usize,
        /// Output `.gkds2` binary dataset path
        #[arg(short, long)]
        out: PathBuf,
    },
    /// Verify pure-Rust `.gknn` forward outputs against Python PyTorch reference JSON
    NnParity {
        #[arg(short, long)]
        master: PathBuf,
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        ref_json: PathBuf,
        #[arg(long)]
        data: PathBuf,
    },
}

#[derive(Subcommand)]
enum MasterCmd {
    /// Compile raw JSON (`gakumas-master`) or YAML (`gakumasu-diff`) directory -> `.gkmp`
    Build {
        /// Source master directory containing JSON or YAML tables
        src: PathBuf,
        /// Output `.gkmp` file path
        #[arg(short, long)]
        out: PathBuf,
        /// Zstd compression level (1..19)
        #[arg(long, default_value_t = 6)]
        level: i32,
    },
    /// Inspect `.gkmp` header, checksum, and load latency
    Info {
        path: PathBuf,
    },
}

#[derive(Subcommand)]
enum CorpusCmd {
    /// Pack a directory of capture folders into a single Zstd-compressed `.gkc` archive
    Pack {
        /// Source directory containing capture subdirectories (or one capture dir)
        src: PathBuf,
        /// Output `.gkc` file path
        #[arg(short, long)]
        out: PathBuf,
        /// Zstd compression level (1..19, default 3 is ~150x and very fast)
        #[arg(long, default_value_t = 3)]
        level: i32,
        /// Compression worker threads (0 = auto)
        #[arg(short = 'j', long, default_value_t = 0)]
        workers: usize,
        /// Strip non-audit diagnostic checkpoints (`PhaseChange`/`SeparateActivity`/etc.) for ~240x compression
        #[arg(long)]
        compact: bool,
        /// Optional limit on number of captures to pack
        #[arg(long)]
        limit: Option<usize>,
    },
    /// Unpack a `.gkc` archive back to directories with SHA-256 verification
    Unpack {
        archive: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
        /// Optional single capture ID to extract
        #[arg(long)]
        id: Option<String>,
        #[arg(short = 'j', long, default_value_t = 0)]
        workers: usize,
    },
    /// Inspect `.gkc` archive metadata without decompressing frames
    Info {
        archive: PathBuf,
        /// Print first N entries
        #[arg(long, default_value_t = 5)]
        head: usize,
    },
    /// Extract leak-free solver openings from `.gkc` into a Zstd-compressed JSONL (`.gko`)
    ExtractOpenings {
        archive: PathBuf,
        #[arg(short, long)]
        master: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
        #[arg(short = 'j', long, default_value_t = 0)]
        workers: usize,
        #[arg(long)]
        limit: Option<usize>,
    },
}

fn run() -> R<i32> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Deck(args) => args.run(),
        Commands::Contest(args) => args.run(),
        Commands::Master { action } => match action {
            MasterCmd::Build { src, out, level } => {
                let t0 = Instant::now();
                let hdr = master_pack::build_pack_file(&src, &out, level)?;
                let ratio = hdr.uncompressed_len as f64 / hdr.compressed_len.max(1) as f64;
                println!(
                    "Built {} (v{}, raw {:.2} MiB -> zstd {:.2} MiB, {:.1}x, sha256={}, {:.1} ms)",
                    out.display(),
                    hdr.version,
                    hdr.uncompressed_len as f64 / 1048576.0,
                    hdr.compressed_len as f64 / 1048576.0,
                    ratio,
                    &hdr.sha256_hex()[..16],
                    t0.elapsed().as_secs_f64() * 1000.0
                );
                Ok(0)
            }
            MasterCmd::Info { path } => {
                let bytes = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
                let hdr = master_pack::inspect_header(&bytes)?;
                let t0 = Instant::now();
                let m = Master::from_bytes(&bytes)?;
                let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
                println!(
                    "GKMP v{} | raw {:.2} MiB -> zstd {:.2} MiB ({:.1}x) | cards={} effects={} | sha256={} | load {:.1} ms",
                    hdr.version,
                    hdr.uncompressed_len as f64 / 1048576.0,
                    hdr.compressed_len as f64 / 1048576.0,
                    hdr.uncompressed_len as f64 / hdr.compressed_len.max(1) as f64,
                    m.table("ProduceCard").len(),
                    m.table("ProduceExamEffect").len(),
                    hdr.sha256_hex(),
                    load_ms
                );
                Ok(0)
            }
        },
        Commands::Corpus { action } => match action {
            CorpusCmd::Pack {
                src,
                out,
                level,
                workers,
                compact,
                limit,
            } => {
                let opts = PackOptions {
                    zstd_level: level,
                    workers,
                    compact,
                    limit,
                };
                let stats = pack_directory(&src, &out, &opts, |done, total, raw, comp| {
                    eprintln!(
                        "  packed {done}/{total} | raw {:.1} MiB -> zstd {:.1} MiB ({:.1}x)",
                        raw as f64 / 1048576.0,
                        comp as f64 / 1048576.0,
                        raw as f64 / comp.max(1) as f64
                    );
                })?;
                let ratio = stats.raw_bytes as f64 / stats.archive_bytes.max(1) as f64;
                let mb_s = (stats.raw_bytes as f64 / 1048576.0)
                    / (stats.elapsed_ms.max(1) as f64 / 1000.0);
                println!(
                    "Packed {} captures -> {} ({}) | raw {:.2} MiB -> archive {:.2} MiB ({:.1}x) | {:.2}s ({:.1} MiB/s raw)",
                    stats.entries,
                    out.display(),
                    if compact { "compact" } else { "lossless" },
                    stats.raw_bytes as f64 / 1048576.0,
                    stats.archive_bytes as f64 / 1048576.0,
                    ratio,
                    stats.elapsed_ms as f64 / 1000.0,
                    mb_s
                );
                Ok(0)
            }
            CorpusCmd::Unpack {
                archive,
                out,
                id,
                workers,
            } => {
                let t0 = Instant::now();
                let arc = GkcArchive::open(&archive)?;
                let count = arc.unpack(&out, id.as_deref(), workers)?;
                println!(
                    "Unpacked {count} capture(s) with SHA-256 verification to {} in {:.2}s",
                    out.display(),
                    t0.elapsed().as_secs_f64()
                );
                Ok(0)
            }
            CorpusCmd::Info { archive, head } => {
                let t0 = Instant::now();
                let arc = GkcArchive::open(&archive)?;
                let open_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let file_len = fs::metadata(&archive).map(|m| m.len()).unwrap_or(0);
                let raw_total: u64 = arc.entries.iter().map(|e| e.raw_len as u64).sum();
                let comp_total: u64 = arc.entries.iter().map(|e| e.compressed_len as u64).sum();
                let with_hist = arc.entries.iter().filter(|e| e.meta.has_history).count();
                println!(
                    "GKC1 {} | mode={} | entries={} (history={}) | raw {:.2} MiB -> file {:.2} MiB ({:.1}x, frames {:.2} MiB) | index open {:.1} ms",
                    archive.display(),
                    if arc.is_compact() { "compact" } else { "lossless" },
                    arc.entries.len(),
                    with_hist,
                    raw_total as f64 / 1048576.0,
                    file_len as f64 / 1048576.0,
                    raw_total as f64 / file_len.max(1) as f64,
                    comp_total as f64 / 1048576.0,
                    open_ms
                );
                for e in arc.entries.iter().take(head) {
                    println!(
                        "  {} | char={} T{} seed={} score={:?} | {:.1} KiB -> {:.1} KiB ({:.1}x)",
                        e.id,
                        e.meta.character_id,
                        e.meta.limit_turn,
                        e.meta.seed,
                        e.meta.score,
                        e.raw_len as f64 / 1024.0,
                        e.compressed_len as f64 / 1024.0,
                        e.raw_len as f64 / e.compressed_len.max(1) as f64
                    );
                }
                Ok(0)
            }
            CorpusCmd::ExtractOpenings {
                archive,
                master,
                out,
                workers,
                limit,
            } => {
                let t0 = Instant::now();
                let master = Arc::new(Master::open(&master)?);
                let arc = GkcArchive::open(&archive)?;
                let filter: Option<Vec<usize>> =
                    limit.map(|n| (0..n.min(arc.entries.len())).collect());
                let rows = arc.par_for_each(workers, filter.as_deref(), |entry, bundle| {
                    extract_clean_opening(&bundle, &master).map(|cell| (entry.id.clone(), cell))
                })?;
                if let Some(parent) = out.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                    }
                }
                let f = File::create(&out).map_err(|e| format!("create {}: {e}", out.display()))?;
                let mut enc = zstd::stream::Encoder::new(BufWriter::with_capacity(1 << 20, f), 3)
                    .map_err(|e| format!("zstd encoder: {e}"))?;
                let mut ok = 0usize;
                let mut err = 0usize;
                for r in rows {
                    match r {
                        Ok((id, cell)) => {
                            let line = serde_json::json!({ "id": id, "opening": cell });
                            serde_json::to_writer(&mut enc, &line)
                                .map_err(|e| format!("write opening: {e}"))?;
                            enc.write_all(b"\n").map_err(|e| e.to_string())?;
                            ok += 1;
                        }
                        Err(_) => err += 1,
                    }
                }
                finish_openings(enc)?;
                let size = fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
                println!(
                    "Extracted {ok} clean openings ({err} skipped) -> {} ({:.2} MiB) in {:.2}s",
                    out.display(),
                    size as f64 / 1048576.0,
                    t0.elapsed().as_secs_f64()
                );
                Ok(0)
            }
        },
        Commands::Audit {
            input,
            master,
            workers,
            limit,
            report,
            json,
        } => {
            let t_master = Instant::now();
            let master = Arc::new(Master::open(&master)?);
            let master_ms = t_master.elapsed().as_secs_f64() * 1000.0;

            let (summary, all_rows) = if input.is_file() {
                let arc = GkcArchive::open(&input)?;
                audit_archive(&arc, &master, workers, limit)?
            } else {
                audit_directory(&input, &master, workers, limit)?
            };

            if let Some(report_path) = report {
                if let Some(parent) = report_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                    }
                }
                let f = File::create(&report_path)
                    .map_err(|e| format!("create {}: {e}", report_path.display()))?;
                let mut w = BufWriter::new(f);
                for row in &all_rows {
                    serde_json::to_writer(&mut w, row).map_err(|e| e.to_string())?;
                    w.write_all(b"\n").map_err(|e| e.to_string())?;
                }
                w.flush().map_err(|e| e.to_string())?;
            }

            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?
                );
            } else {
                for f in summary.failures.iter().take(20) {
                    for d in &f.failures {
                        println!(
                            "FAIL {} {}@T{} seed={} | {}",
                            f.id,
                            d.exam,
                            d.limit,
                            d.seed,
                            d.reasons.join("; ")
                        );
                    }
                }
                if summary.failures.len() > 20 {
                    println!("... and {} more failed captures", summary.failures.len() - 20);
                }
                let rate = summary.total_captures as f64 / (summary.elapsed_ms.max(1) as f64 / 1000.0);
                println!(
                    "Strict Rust audit: {}/{} clean EXACT ({} captures, master {:.0} ms, audit {:.2}s, {:.1} cap/s) -> {}",
                    summary.total_clean,
                    summary.total_attempted,
                    summary.total_captures,
                    master_ms,
                    summary.elapsed_ms as f64 / 1000.0,
                    rate,
                    summary.verdict
                );
            }
            Ok(if summary.verdict == "PASS" { 0 } else { 1 })
        }
        Commands::Solve {
            input,
            master,
            id,
            budget_ms,
            threads,
            level,
            inner_iter,
            seed,
        } => {
            let master = Arc::new(Master::open(&master)?);
            let opening_cell = load_opening_input(&input, id.as_deref(), &master)?;
            let board = Engine::new(Arc::clone(&master), opening_cell)?;
            let res = engine_core::search::gnrpa_solve_board(
                &board,
                budget_ms as u64,
                threads as usize,
                level.clamp(1, 2) as u8,
                inner_iter.clamp(4, 64) as usize,
                seed,
            );
            println!(
                "{}",
                serde_json::to_string_pretty(&res).map_err(|e| e.to_string())?
            );
            Ok(0)
        }
        Commands::OpenBench(args) => args.run(),
        Commands::Bench {
            input,
            master,
            openings,
            reps,
            threads,
        } => {
            run_bench(&input, &master, openings, reps, &threads)?;
            Ok(0)
        }
        Commands::Gkbench { action, #[cfg(windows)] high_qos } => {
            #[cfg(windows)]
            if high_qos { request_high_qos()?; }
            run_gkbench(action)
        }
    }
}

#[cfg(windows)]
fn request_high_qos() -> R<()> {
    use windows_sys::Win32::System::Threading::*;
    // Explicitly opt this process out of automatic execution-speed throttling.
    // No priority, affinity, power plan or timer resolution changes.
    let state = PROCESS_POWER_THROTTLING_STATE {
        Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
        StateMask: 0,
    };
    // SAFETY: GetCurrentProcess returns the calling process pseudo-handle and
    // the initialized buffer remains valid for the synchronous call.
    let ok = unsafe {
        SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling,
            std::ptr::from_ref(&state).cast(), std::mem::size_of_val(&state) as u32)
    };
    if ok == 0 { return Err(format!("HighQoS: {}", std::io::Error::last_os_error())); }
    Ok(())
}

fn saved_replay(replay: &Path, problems: &Path, master: &Path) -> R<(BenchMasterIndex, serde_json::Value, serde_json::Value)> {
    let bytes = fs::read(replay).map_err(|e| format!("{}: {e}", replay.display()))?;
    let replay: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    let id = replay["id"].as_str().ok_or("replay missing problem ID")?;
    let problem = load_problems(problems)?.into_iter().find(|p| p.id == id).ok_or_else(|| format!("problem not found: {id}"))?;
    let idx = BenchMasterIndex::build(Arc::new(Master::open(master)?));
    Ok((idx, problem.loadout, replay))
}

fn run_gkbench(action: GkbenchCmd) -> R<i32> {
    match action {
        GkbenchCmd::Eval {
            problems,
            master,
            cases,
            core_only,
            seeds,
            limit,
            mode,
            nn_model,
            nn_val_weight,
            nn_pol_weight,
            budget_ms,
            episode_ms,
            worlds,
            threads,
            level,
            inner,
            step_seconds,
            out,
            trace,
            nn_prefix_turns,
            resume,
            oracle,
            baseline,
            label,
        } => {
            let master = Arc::new(Master::open(&master)?);
            let idx = BenchMasterIndex::build(master);
            let nn = nn_model.as_deref().map(|p| NnBundle::load(&idx, p)).transpose()?;
            let prob_list = load_problems(&problems)?;
            let mut case_list = if let Some(cp) = cases {
                load_cases(&cp)?
            } else {
                generate_cases(&prob_list, core_only, seeds)
            };
            if let Some(lim) = limit {
                case_list.truncate(lim);
            }
            let prob_map: HashMap<String, _> =
                prob_list.into_iter().map(|p| (p.id.clone(), p)).collect();
            let cfg = PimcConfig {
                mode,
                budget_ms,
                episode_ms,
                worlds,
                threads,
                level,
                inner_iter: inner,
                nn_val_weight,
                nn_pol_weight,
                nn,
                step_cap_ms: step_seconds.map_or(0, |s| ((s * 1000.0) - 500.0).clamp(500.0, 6400.0) as u64),
            };
            cfg.validate()?;
            let rows = run_offline_eval(
                &idx,
                &prob_map,
                &case_list,
                &cfg,
                nn_prefix_turns,
                step_seconds.map(|s| s * 1000.0),
                out.as_deref(),
                trace.as_deref(),
                resume,
            )?;
            let orc = oracle.as_deref().map(load_jsonl_rows).transpose()?;
            let base = baseline.as_deref().map(load_jsonl_rows).transpose()?;
            print_comparison_report(
                &label,
                &rows,
                orc.as_deref(),
                base.as_deref().map(|b| ("baseline", b)),
            );
            Ok(0)
        }
        GkbenchCmd::Oracle {
            problems,
            master,
            cases,
            core_only,
            seeds,
            limit,
            budget_ms,
            threads,
            level,
            inner,
            route_repair,
            nn_model,
            public_prefix,
            out,
            resume,
        } => {
            let master = Arc::new(Master::open(&master)?);
            let idx = BenchMasterIndex::build(master);
            let prob_list = load_problems(&problems)?;
            let mut case_list = if let Some(cp) = cases {
                load_cases(&cp)?
            } else {
                generate_cases(&prob_list, core_only, seeds)
            };
            if let Some(lim) = limit {
                case_list.truncate(lim);
            }
            let prob_map: HashMap<String, _> =
                prob_list.into_iter().map(|p| (p.id.clone(), p)).collect();
            if route_repair {
                let rows = engine_bench::judge::open_route::run(&idx, &prob_map, &case_list, budget_ms,
                    threads, level, inner, nn_model.as_deref(), public_prefix.as_deref(), &out)?;
                print_comparison_report("local explicit-seed route repair", &rows, None, None);
                return Ok(0);
            }
            let rows = run_offline_oracle(
                &idx,
                &prob_map,
                &case_list,
                budget_ms,
                threads,
                level,
                inner,
                Some(&out),
                resume,
            )?;
            print_comparison_report("oracle", &rows, None, None);
            Ok(0)
        }
        GkbenchCmd::Compare {
            candidate,
            oracle,
            baseline,
            label,
            baseline_label,
        } => {
            let rows = load_jsonl_rows(&candidate)?;
            let orc = oracle.as_deref().map(load_jsonl_rows).transpose()?;
            let base = baseline.as_deref().map(load_jsonl_rows).transpose()?;
            print_comparison_report(
                &label,
                &rows,
                orc.as_deref(),
                base.as_deref().map(|b| (baseline_label.as_str(), b)),
            );
            Ok(0)
        }
        GkbenchCmd::TraceCheck { trace, problems, master, cases } => {
            let cases = load_cases(&cases)?;
            let problems = load_problems(&problems)?;
            let idx = BenchMasterIndex::build(Arc::new(Master::open(&master)?));
            println!("{}", engine_bench::runner::check_local_traces(&idx, &problems, &cases, &trace)?);
            Ok(0)
        }
        GkbenchCmd::ReplayValue { replay, problems, master, step, budget_ms, threads, joint, opening_worlds } => {
            let (idx, loadout, replay) = saved_replay(&replay, &problems, &master)?;
            use engine_bench::policy::replay_check::{price_opening, price_step, solve_step};
            let values = if let Some(worlds) = opening_worlds {
                price_opening(&idx, &loadout, &replay, step, budget_ms, threads, worlds)?
            } else {
                let run = if joint { solve_step } else { price_step };
                run(&idx, &loadout, &replay, step, budget_ms, threads)?
            };
            println!("{values}");
            Ok(0)
        }
        GkbenchCmd::ReplayCheck { replay, problems, master, screen } => {
            let (idx, loadout, replay) = saved_replay(&replay, &problems, &master)?;
            let check = if screen { engine_bench::policy::replay_check::check_screen }
                else { engine_bench::policy::replay_check::check_fast };
            println!("{}", check(&idx, &loadout, &replay)?);
            Ok(0)
        }
        GkbenchCmd::Hosted {
            master,
            base_url,
            mode,
            confirm_formal,
            set,
            label,
            family,
            seeds,
            step_seconds,
            wall_ms,
            max_episodes,
            only,
            resume,
            pimc_mode,
            nn_model,
            nn_val_weight,
            nn_pol_weight,
            budget_ms,
            episode_ms,
            worlds,
            threads,
            level,
            inner,
            out,
        } => {
            let master = Arc::new(Master::open(&master)?);
            let idx = BenchMasterIndex::build(master);
            let nn = nn_model.as_deref().map(|p| NnBundle::load(&idx, p)).transpose()?;
            let only_vec: Vec<String> = only
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
            let cfg = HostedConfig {
                base_url,
                mode,
                confirm_formal,
                set,
                label,
                family,
                seeds,
                step_seconds,
                wall_ms,
                max_episodes,
                only: only_vec,
                resume_eval_id: resume,
                pimc: PimcConfig {
                    mode: pimc_mode,
                    budget_ms,
                    episode_ms,
                    worlds,
                    threads,
                    level,
                    inner_iter: inner,
                    nn_val_weight,
                    nn_pol_weight,
                    nn,
                    step_cap_ms: 0,
                },
            };
            cfg.pimc.validate()?;
            let rows = run_hosted_eval(&idx, &cfg, out.as_deref())?;
            print_comparison_report("hosted", &rows, None, None);
            Ok(0)
        }
        GkbenchCmd::GenData {
            problems,
            master,
            seeds,
            seed_offset,
            budget_ms,
            threads,
            noisy_ratio,
            include_core,
            strong_route,
            out,
        } => {
            let master = Arc::new(Master::open(&master)?);
            let idx = BenchMasterIndex::build(master);
            let mut all_probs = Vec::new();
            for p_path in &problems {
                let mut ps = load_problems(p_path)?;
                all_probs.append(&mut ps);
            }
            let cfg = GenDataConfig {
                seeds_per_problem: seeds,
                oracle_budget_ms: budget_ms,
                threads,
                include_core,
                include_suboptimal_value_ratio: noisy_ratio,
                strong_route,
            };
            engine_bench::datagen::generate_training_dataset_from(&idx, &all_probs, &cfg, &out, seed_offset)?;
            Ok(0)
        }
        GkbenchCmd::GenCorpusData {
            corpus,
            master,
            exclude_core,
            budget_ms,
            threads,
            noisy_ratio,
            min_plv,
            min_score,
            min_turns,
            limit,
            out,
        } => {
            let master = Arc::new(Master::open(&master)?);
            let idx = BenchMasterIndex::build(master);
            let mut excl_probs = Vec::new();
            for p_path in &exclude_core {
                let mut ps = load_problems(p_path)?;
                excl_probs.append(&mut ps);
            }
            let cfg = GenDataConfig {
                seeds_per_problem: 1,
                oracle_budget_ms: budget_ms,
                threads,
                include_core: false,
                include_suboptimal_value_ratio: noisy_ratio,
                strong_route: false,
            };
            generate_corpus_training_dataset(
                &idx,
                &corpus,
                &excl_probs,
                &cfg,
                min_plv,
                min_score,
                min_turns,
                limit,
                &out,
            )?;
            Ok(0)
        }
        GkbenchCmd::GenAdvData {
            problems,
            master,
            seeds,
            worlds,
            ms_per_slice,
            nn_model,
            ismcts_ms,
            threads,
            out,
        } => {
            let master = Arc::new(Master::open(&master)?);
            let idx = BenchMasterIndex::build(master);
            let mut all_probs = Vec::new();
            for p_path in &problems {
                let mut ps = load_problems(p_path)?;
                all_probs.append(&mut ps);
            }
            generate_adv_training_dataset(
                &idx,
                &all_probs,
                seeds,
                worlds,
                ms_per_slice,
                threads,
                nn_model.as_deref(),
                ismcts_ms,
                &out,
            )?;
            Ok(0)
        }
        GkbenchCmd::NnParity {
            master,
            model,
            ref_json,
            data,
        } => {
            let master = Arc::new(Master::open(&master)?);
            let vocab = engine_core::nn::NnVocab::from_master(&master);
            let net = engine_core::nn::GkNet::load(&model, Some(vocab.vocab_hash))?;
            let ref_text = fs::read_to_string(&ref_json)
                .map_err(|e| format!("read {}: {e}", ref_json.display()))?;
            let ref_rows: Vec<ParityReference> =
                serde_json::from_str(&ref_text).map_err(|e| format!("parse ref_json: {e}"))?;
            let samples = engine_core::nn::read_gkds_samples(&data, ref_rows.len())?;
            let diffs = compare_parity(samples.iter().map(|st| net.forward_v2(st)), &ref_rows, net.has_adv_head)?;
            println!(
                "PyTorch <-> Rust GKNet parity ({} samples, has_adv={}): max_val={:.2e} | max_logit={:.2e} | max_adv={:.2e} -> {}",
                samples.len(),
                net.has_adv_head,
                diffs.value,
                diffs.logits,
                diffs.advs,
                if diffs.matches() { "EXACT PASS" } else { "MISMATCH" }
            );
            Ok(if diffs.matches() { 0 } else { 1 })
        }
    }
}

fn finish_openings<W: Write>(enc: zstd::stream::Encoder<'_, BufWriter<W>>) -> R<()> {
    let mut writer = enc.finish().map_err(|e| format!("finish zstd: {e}"))?;
    writer.flush().map_err(|e| format!("flush openings: {e}"))
}

#[derive(serde::Deserialize)]
struct ParityReference {
    value: f32,
    logits: Vec<f32>,
    advs: Option<Vec<f32>>,
}

#[derive(Default)]
struct ParityDiff {
    value: f64,
    logits: f64,
    advs: f64,
}
impl ParityDiff {
    fn matches(&self) -> bool {
        self.value < 1e-4 && self.logits < 1e-4 && self.advs < 1e-4
    }
}

fn compare_parity(
    outputs: impl ExactSizeIterator<Item = (Vec<f32>, Vec<f32>, f32)>,
    references: &[ParityReference],
    has_adv: bool,
) -> R<ParityDiff> {
    if references.is_empty() || outputs.len() != references.len() {
        return Err(format!("parity requires matching nonempty samples: rust={}, reference={}",
            outputs.len(), references.len()));
    }
    let mut diffs = ParityDiff::default();
    for (i, ((logits, advs, value), reference)) in outputs.zip(references).enumerate() {
        let difference = |a: f32, b: f32| -> R<f64> {
            if !a.is_finite() || !b.is_finite() {
                return Err(format!("sample {i}: parity output must be finite"));
            }
            Ok((f64::from(a) - f64::from(b)).abs())
        };
        diffs.value = diffs.value.max(difference(value, reference.value)?);
        let compare_head = |name: &str, actual: &[f32], expected: &[f32]| -> R<f64> {
            if actual.len() != expected.len() {
                return Err(format!("sample {i}: {name} len mismatch rust={} py={}", actual.len(), expected.len()));
            }
            actual.iter().zip(expected).try_fold(0.0_f64, |max, (&a, &b)| Ok(max.max(difference(a, b)?)))
        };
        diffs.logits = diffs.logits.max(compare_head("logits", &logits, &reference.logits)?);
        match &reference.advs {
            Some(expected) => diffs.advs = diffs.advs.max(compare_head("advs", &advs, expected)?),
            None if has_adv => return Err(format!("sample {i}: missing advs for advantage-head model")),
            None => {}
        }
    }
    Ok(diffs)
}

fn load_opening_input(input: &Path, id: Option<&str>, master: &Master) -> R<engine_core::Cell> {
    if input.is_dir() {
        let bundle = engine_corpus::pack::read_capture_dir(input)?;
        return extract_clean_opening(&bundle, master);
    }
    if input.extension().and_then(|e| e.to_str()) == Some("gkc") {
        let arc = GkcArchive::open(input)?;
        let cap_id = id
            .or_else(|| arc.entries.first().map(|e| e.id.as_str()))
            .ok_or("empty archive")?;
        let bundle = arc.read_bundle(cap_id)?;
        return extract_clean_opening(&bundle, master);
    }
    let bytes = fs::read(input).map_err(|e| format!("read {}: {e}", input.display()))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("parse opening JSON: {e}"))
}

fn run_bench(
    input: &Path,
    master_path: &Path,
    num_openings: usize,
    reps: usize,
    threads_csv: &str,
) -> R<()> {
    let master = Arc::new(Master::open(master_path)?);
    let mut boards: Vec<engine_core::sim::FastEngine> = Vec::new();
    if input.is_file() && input.extension().and_then(|e| e.to_str()) == Some("gkc") {
        let arc = GkcArchive::open(input)?;
        for entry in arc.entries.iter().take(num_openings) {
            let bundle = arc.read_bundle(&entry.id)?;
            if let Ok(cell) = extract_clean_opening(&bundle, &master) {
                if let Ok(b) = engine_core::sim::FastEngine::from_opening_cell(
                    Arc::clone(&master),
                    cell,
                ) {
                    boards.push(b);
                }
            }
        }
    } else {
        let dirs = engine_corpus::pack::list_capture_dirs(input)?;
        for d in dirs.into_iter().take(num_openings) {
            let bundle = engine_corpus::pack::read_capture_dir(&d)?;
            if let Ok(cell) = extract_clean_opening(&bundle, &master) {
                if let Ok(b) = engine_core::sim::FastEngine::from_opening_cell(
                    Arc::clone(&master),
                    cell,
                ) {
                    boards.push(b);
                }
            }
        }
    }
    if boards.is_empty() {
        return Err("no valid openings loaded for benchmark".into());
    }

    // Build deterministic greedy reference lines + parent states per opening on SimCore.
    let mut lines: Vec<Vec<i32>> = Vec::with_capacity(boards.len());
    let mut positions: Vec<(engine_core::sim::FastEngine, i32)> = Vec::new();
    let mut expected_scores: Vec<i32> = Vec::with_capacity(boards.len());
    for root in &boards {
        let mut b = root.clone();
        let mut line = Vec::new();
        while !b.is_finished() && line.len() < 120 {
            let mut chosen = -1;
            for idx in 0..b.hand_len() {
                if b.can_play_card(idx) {
                    chosen = idx as i32;
                    break;
                }
            }
            positions.push((b.clone(), chosen));
            if b.step(chosen).is_err() {
                break;
            }
            line.push(chosen);
        }
        expected_scores.push(b.score_of());
        lines.push(line);
    }
    let total_actions_per_rep: usize = lines.iter().map(Vec::len).sum();
    let thread_counts: Vec<usize> = threads_csv
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .filter(|&n| n >= 1)
        .collect();
    println!(
        "Bench (SimCore): {} openings, {} actions/rep, {} reps ({} actions/run)",
        boards.len(),
        total_actions_per_rep,
        reps,
        total_actions_per_rep * reps
    );
    println!("threads | fork+step (act/s) | fork+line (act/s)");
    println!("--------+-------------------+------------------");
    for &t in &thread_counts {
        // 1. fork+step (zero-alloc reset_from + step)
        let t0 = Instant::now();
        std::thread::scope(|s| {
            let chunk = (reps + t - 1) / t;
            for tid in 0..t {
                let start = tid * chunk;
                let end = ((tid + 1) * chunk).min(reps);
                let pos_ref = &positions;
                s.spawn(move || {
                    let mut sum = 0i64;
                    if let Some((first, _)) = pos_ref.first() {
                        let mut scratch = first.clone();
                        for _ in start..end {
                            for (parent, act) in pos_ref {
                                scratch.reset_from(parent);
                                let _ = scratch.step(*act);
                                sum += scratch.score_of() as i64;
                            }
                        }
                    }
                    std::hint::black_box(sum);
                });
            }
        });
        let step_s = t0.elapsed().as_secs_f64();
        let step_rate = (positions.len() * reps) as f64 / step_s;

        // 2. fork+line (zero-alloc reset_from + full line)
        let t1 = Instant::now();
        std::thread::scope(|s| {
            let chunk = (reps + t - 1) / t;
            for tid in 0..t {
                let start = tid * chunk;
                let end = ((tid + 1) * chunk).min(reps);
                let boards_ref = &boards;
                let lines_ref = &lines;
                let exp_ref = &expected_scores;
                s.spawn(move || {
                    let mut scratch = boards_ref[0].clone();
                    for _ in start..end {
                        for ((root, line), &exp) in
                            boards_ref.iter().zip(lines_ref.iter()).zip(exp_ref.iter())
                        {
                            scratch.reset_from(root);
                            for &act in line {
                                let _ = scratch.step(act);
                            }
                            debug_assert_eq!(scratch.score_of(), exp);
                        }
                    }
                });
            }
        });
        let line_s = t1.elapsed().as_secs_f64();
        let line_rate = (total_actions_per_rep * reps) as f64 / line_s;
        println!("{t:>7} | {step_rate:>17.0} | {line_rate:>16.0}");
    }
    Ok(())
}

fn main() {
    match run() {
        // Return through the C runtime on success. On Windows, process::exit
        // calls ExitProcess directly, skipping LLVM's profile flush at exit.
        Ok(0) => (),
        Ok(code) => std::process::exit(code),
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_hosted_defaults_use_the_seed_family_and_preserve_explicit_budgets() {
        let args = ["gakumas", "gkbench", "hosted", "-m", "master.gkmp"];
        for (mode, want) in [("seedlock-fast", "gakumas-engine-seedlock"), ("ismcts", "gakumas-engine-pimc")] {
            let cli = Cli::try_parse_from(args.into_iter().chain(["--pimc-mode", mode])).unwrap();
            let Commands::Gkbench { action: GkbenchCmd::Hosted {
                family, episode_ms, budget_ms, wall_ms, threads, seeds, label, ..
            }, .. } = cli.command
                else { panic!("unexpected subcommand") };
            assert_eq!(family, want);
            assert_eq!(episode_ms, 5000);
            if mode == "seedlock-fast" {
                assert_eq!((budget_ms, wall_ms, threads, seeds), (500, 0, 24, 2));
                assert_eq!(label, "gakumas-engine-seedlock-v21");
            } else {
                assert_eq!((budget_ms, wall_ms, threads, seeds), (3000, 0, 16, 8));
                assert_eq!(label, "gakumas-engine-pimc-v1");
            }
        }
        let cli = Cli::try_parse_from(args.into_iter().chain([
            "--pimc-mode", "seedlock-fast", "--episode-ms", "4000", "--wall-ms", "5000"
        ])).unwrap();
        assert!(matches!(cli.command, Commands::Gkbench {
            action: GkbenchCmd::Hosted { episode_ms: 4000, wall_ms: 5000, .. }, ..
        }));
        let cli = Cli::try_parse_from(args.into_iter().chain([
            "--pimc-mode", "seedlock-fast", "--episode-ms", "10000", "--wall-ms", "0",
            "-j", "8", "--seeds", "1", "--label", "custom"
        ])).unwrap();
        assert!(matches!(cli.command, Commands::Gkbench {
            action: GkbenchCmd::Hosted {
                episode_ms: 10000, wall_ms: 0, threads: 8, seeds: 1, label, ..
            }, ..
        } if label == "custom"));
    }

    #[test]
    fn opening_prices_cannot_be_mixed_with_locked_search() {
        let args = [
            "gakumas", "gkbench", "replay-value", "episode.json", "-p", "problems.json",
            "-m", "master.gkmp", "--step", "1", "--opening-worlds", "4",
        ];
        let cli = Cli::try_parse_from(args).unwrap();
        assert!(matches!(cli.command, Commands::Gkbench {
            action: GkbenchCmd::ReplayValue { opening_worlds: Some(4), joint: false, .. }, ..
        }));
        let err = Cli::try_parse_from(args.into_iter().chain(["--joint"])).err().unwrap();
        assert_eq!(err.kind(), clap::error::ErrorKind::ArgumentConflict);
    }

    fn reference() -> ParityReference {
        ParityReference { value: 3.0, logits: vec![1.0, 2.0], advs: Some(vec![-0.5, 0.0]) }
    }
    fn output() -> (Vec<f32>, Vec<f32>, f32) {
        (vec![1.0, 2.0], vec![-0.5, 0.0], 3.0)
    }

    #[test]
    fn parity_rejects_empty_and_incomplete_comparisons() {
        assert!(compare_parity(Vec::new().into_iter(), &[], true).is_err());
        assert!(compare_parity(Vec::new().into_iter(), &[reference()], true).is_err());
        assert!(compare_parity(vec![output()].into_iter(), &[reference(), reference()], true).is_err());
        assert!(compare_parity(vec![output(), output()].into_iter(), &[reference()], true).is_err());
    }

    #[test]
    fn parity_requires_complete_heads_and_numeric_fields() {
        let missing = [r#"{"logits":[1,2],"advs":[0,0]}"#, r#"{"value":3,"advs":[0,0]}"#,
            r#"{"value":"3","logits":[1,2],"advs":[0,0]}"#];
        for row in missing { assert!(serde_json::from_str::<ParityReference>(row).is_err()); }
        for field in ["logits", "advs", "missing-advs"] {
            let mut row = reference();
            match field {
                "logits" => row.logits.pop().map(|_| ()).unwrap(),
                "advs" => row.advs = Some(vec![]),
                _ => row.advs = None,
            }
            assert!(compare_parity(vec![output()].into_iter(), &[row], true).is_err());
        }
        let mut row = reference();
        row.advs = None;
        assert!(compare_parity(vec![output()].into_iter(), &[row], false).unwrap().matches());
    }

    #[test]
    fn parity_rejects_nonfinite_values_and_detects_numeric_mismatch() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for head in 0..3 {
                let (mut logits, mut advs, mut value) = output();
                match head { 0 => value = bad, 1 => logits[0] = bad, _ => advs[0] = bad }
                assert!(compare_parity(vec![(logits, advs, value)].into_iter(), &[reference()], true).is_err());
            }
        }
        assert!(compare_parity(vec![output()].into_iter(), &[reference()], true).unwrap().matches());
        let mut wrong = reference();
        wrong.advs.as_mut().unwrap()[1] = 0.25;
        let diffs = compare_parity(vec![output()].into_iter(), &[wrong], true).unwrap();
        assert!(!diffs.matches());
        assert_eq!(diffs.advs, 0.25);
    }

    struct FailingWriter { on_flush: bool }
    impl Write for FailingWriter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if self.on_flush { Ok(bytes.len()) } else { Err(std::io::Error::other("disk full")) }
        }
        fn flush(&mut self) -> std::io::Result<()> { Err(std::io::Error::other("flush failed")) }
    }

    #[test]
    fn openings_propagate_buffered_write_and_flush_failures() {
        for on_flush in [false, true] {
            let writer = BufWriter::with_capacity(1 << 20, FailingWriter { on_flush });
            let mut encoder = zstd::stream::Encoder::new(writer, 1).unwrap();
            encoder.write_all(b"{\"id\":\"capture\",\"opening\":{}}\n").unwrap();
            assert!(finish_openings(encoder).unwrap_err().contains("flush openings"));
        }
    }

    #[test]
    fn openings_finish_produces_a_complete_compressed_stream() {
        let mut bytes = Vec::new();
        let mut encoder = zstd::stream::Encoder::new(BufWriter::new(&mut bytes), 1).unwrap();
        let raw = b"{\"id\":\"capture\",\"opening\":{\"limitTurn\":1}}\n";
        encoder.write_all(raw).unwrap();
        finish_openings(encoder).unwrap();
        assert_eq!(zstd::stream::decode_all(bytes.as_slice()).unwrap(), raw);
    }
}
