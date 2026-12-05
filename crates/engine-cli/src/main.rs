//! `gakumas-engine` unified CLI:
//!   - `master build/info`            Compile raw JSON/YAML master tables -> `.gkmp`
//!   - `corpus pack/unpack/info`      Pack/unpack raw capture dirs <-> single `.gkc` Zstd archive
//!   - `corpus extract-openings`      Extract leak-free solver openings (`.gko` JSONL.zst)
//!   - `audit`                        Pure-Rust strict native audit (`.gkc` or raw dir)
//!   - `solve`                        Open-info multi-threaded GNRPA solver
//!   - `bench`                        Multi-threaded fork+step / fork+line throughput benchmark
use clap::{Parser, Subcommand};
use engine_bench::{
    generate_adv_training_dataset, generate_cases, generate_corpus_training_dataset,
    generate_training_dataset, load_cases, load_jsonl_rows, load_problems,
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
        /// PIMC mode (`hybrid` | `public-tree` | `ismcts` | `seedlock-fast` | `seedlock` | `nn-hybrid` | `nn` | `nn-1step` | `is` | `vote` | `eval`)
        #[arg(long, default_value = "hybrid")]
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
        /// Sampled worlds per step (0 = auto dynamic scaling with budget)
        #[arg(short, long, default_value_t = 0)]
        worlds: usize,
        /// Worker threads per decision
        #[arg(short = 'j', long, default_value_t = 16)]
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
        /// Use v6 checkpoint route repair and verify every command through the local judge.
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
    /// Reprice same-turn edits on completed explicit local route receipts (default: adjacent swap).
    OrderProbe {
        /// JSONL from `oracle --route-repair`, optionally with a frozen public prefix.
        #[arg(required = true)]
        receipts: Vec<PathBuf>,
        #[arg(short, long)]
        problems: PathBuf,
        #[arg(short, long)]
        master: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
        /// Move one existing drink use across or within turns; preserve all other physical commands.
        #[arg(long)]
        charge_retime: bool,
        /// Bounded one-turn rewrites versus replacing just the first command.
        #[arg(long, conflicts_with = "charge_retime")]
        turn_rewrite: bool,
        /// Replay a completed local suffix and emit each screen's funded course length and legal faces, without search.
        #[arg(long, conflicts_with_all = ["charge_retime", "turn_rewrite"])]
        funded_trace: bool,
    },
    /// Rejudge one completed local eval --trace against every recorded public screen.
    TraceCheck {
        trace: PathBuf,
        #[arg(short, long)]
        problems: PathBuf,
        #[arg(short, long)]
        master: PathBuf,
        /// Exactly one locally specified case (id, slot and seed); never a Hosted run.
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
        /// Verify the seedlock-fast public-evidence tracker rather than the legacy seedlock model
        #[arg(long, conflicts_with = "screen")]
        fast: bool,
    },
    /// Price public opening actions offline on hypothetical shuffled worlds, not evidence of a game seed.
    OpeningProbe {
        /// Your saved replay; only earlier observations/actions and the requested public screen are used.
        replay: PathBuf,
        #[arg(short, long)]
        problems: PathBuf,
        #[arg(short, long)]
        master: PathBuf,
        /// Exact zero-based command index, counting Selects. The root itself must not be a Select.
        #[arg(long)]
        at: usize,
        /// Hypothetical deals: 3 for paired probes, 4/6/8 for donor cohorts (default 4), otherwise 2–4 (default 2).
        #[arg(long)]
        worlds: Option<usize>,
        /// Discovery plus confirmation command allowance per method.
        #[arg(long, default_value_t = 16384)]
        transitions: u64,
        /// Extra reference search commands per action and independent validation world.
        #[arg(long, default_value_t = 2048)]
        reference_transitions: u64,
        #[arg(long, default_value_t = 3)]
        tapes: u8,
        /// Price alternative second commands on the same payoff matrix; distinguish visible replies from hindsight.
        #[arg(long)]
        reply_matrix: bool,
        /// Compare transferring the winning arm's preferences vs each arm's own on disjoint hypothetical deals.
        #[arg(long, conflicts_with = "reply_matrix")]
        donor_scope: bool,
        /// Choose among disjoint training donors by the positive keys present in the actual successor menu.
        #[arg(long, conflicts_with_all = ["reply_matrix", "donor_scope"])]
        menu_donor: bool,
        /// Compare common entity draws with sequential and private draws on three hypothetical deals; does not search reference deals.
        #[arg(long, conflicts_with_all = ["reply_matrix", "donor_scope", "menu_donor", "transitions", "reference_transitions"])]
        paired_rollouts: bool,
        /// Match one deep quote to a cheap continuation on the same forced opening; no reference deals.
        #[arg(long, conflicts_with_all = ["reply_matrix", "donor_scope", "menu_donor", "paired_rollouts", "transitions", "reference_transitions"])]
        paired_fidelity: bool,
        /// Cross three local hypothetical deals with their three root Select tapes, pricing only new literal replies.
        #[arg(long, conflicts_with_all = ["reply_matrix", "donor_scope", "menu_donor", "paired_rollouts", "paired_fidelity", "transitions", "reference_transitions"])]
        crossed_prompts: bool,
    },
    /// Compare discovery policies at one certified public replay root. No network or future labels.
    RouteProbe {
        replay: PathBuf,
        #[arg(short, long)]
        problems: PathBuf,
        #[arg(short, long)]
        master: PathBuf,
        /// Exact zero-based decision, counting Selects; default: first certified menu of at least three actions.
        #[arg(long)]
        at: Option<usize>,
        /// Attempted engine commands per search (default 8192), or per repair arm after a timed pilot.
        #[arg(long)]
        transitions: Option<u64>,
        #[arg(long, default_value_t = 3)]
        tapes: u8,
        /// Policy network for teacher methods, passive-market or child-value.
        #[arg(long)]
        nn_model: Option<PathBuf>,
        /// SHA-bound GKCT for routed-teacher, teacher-contrast or policy-switch; requires its matching --nn-model.
        #[arg(long)]
        nn_cascade: Option<PathBuf>,
        /// Prior paths in tape order: one narrow id for teacher-contrast, a full,narrow pair for fixed policy-switch.
        /// With --lane-ms 200, policy-switch must discover both parents from scratch; omit this option.
        #[arg(long, value_delimiter = ',')]
        parent_paths: Vec<usize>,
        /// Fitted public action offsets for corpus-prior (single worker) or corpus-lanes (full team).
        #[arg(long)]
        rollout_prior: Option<PathBuf>,
        /// Price-free ordered commands to replay at a certified unanswered root (--method prefix-inventory, --at, --tapes 2).
        #[arg(long, requires = "nn_model")]
        setup_prefixes: Option<PathBuf>,
        /// One method or paired comparison. rule-sharing times 16 fixed-work lanes; belief-screen-cover audits --at after an issued move.
        /// draw-context compares the two ends of the certified simulated deck against no draw-order signal.
        /// frozen-gradient compares how a winning trajectory updates its policy; fortified-sweep prices each decision's legal alternatives.
        /// signed-batch compares rewarding strong rollouts, penalizing poor ones, and score-blind penalties at fixed command count.
        /// fortified-team compares three complete 16-worker teams at 1,500 ms, including a team fed an early verified top-two sweep.
        /// payout-cut compares three checkpoint turns on the same strictly priced warm route.
        /// policy-space compares root-local teacher readouts and distinct teacher paths; readout-space / unique-space isolate each pair.
        /// bank-strata checks the next actual public hand and a disjoint reference after one issued command (--at child, --tapes 4).
        /// consumable-card compares passing one expendable skill this turn with playing it at its next legal encounter.
        /// prefix-value collects distinct early setups and independently reprices their continuations (--transitions 8192, --tapes 2).
        /// turn-calendar compares inherited per-turn teacher choices with score-blind mutation, independent calendars and noisy restarts (--lane-ms 200).
        /// phase-design covers all pairs of early/middle/late teacher schedules in 36 routes per method (--at, --tapes 3, --nn-model).
        /// turn-beam ranks exact whole-turn prefixes by completed futures and compares full-menu, top-two, and blind retention (--lane-ms 200).
        /// option-frontier keeps two high-price setups and contests the third by real next-turn teacher options (--at, --tapes 3, --lane-ms 200).
        /// teacher-quartet compares scalar and exact four-state FP32 play on 32 named paths by default, or in a 200 ms search with --lane-ms 200.
        /// teacher-coalescence times the same 32 paths by three schedules; add --lane-ms 200 to spend the remaining clock on identical warm repair.
        /// rank-quant audits guarded precision on fixed exact paths, or compares four paid policies with --lane-ms 200.
        #[arg(long)]
        method: Option<String>,
        /// First build a common, verified incumbent with this many separate NRPA commands; compare repair methods on it.
        #[arg(long, default_value_t = 0)]
        warm_transitions: u64,
        /// Wall milliseconds per arm: full team for team probes, one worker for teacher-discrepancy, fortified-sweep, stranded-repair or policy-space (200; omit --transitions).
        #[arg(long, conflicts_with = "warm_transitions")]
        lane_ms: Option<u64>,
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
        #[arg(long, default_value = "gakumas-engine-pimc-v1")]
        label: String,
        /// Leaderboard family grouping
        #[arg(long, default_value = "gakumas-engine-pimc")]
        family: String,
        /// Seeds per problem (`formal` mode)
        #[arg(long, default_value_t = 8)]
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
        /// PIMC search mode (`hybrid` | `public-tree` | `ismcts` | `seedlock-fast` | `seedlock` | `nn-hybrid` | `nn` | `nn-1step` | `is` | `vote` | `eval`)
        #[arg(long, default_value = "hybrid")]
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
        /// Sampled worlds per step (0 = auto dynamic scaling with budget)
        #[arg(short, long, default_value_t = 0)]
        worlds: usize,
        #[arg(short = 'j', long, default_value_t = 16)]
        threads: usize,
        #[arg(long, default_value_t = 2)]
        level: u8,
        #[arg(long, default_value_t = 20)]
        inner: usize,
        /// Optional local JSONL log path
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
        /// Use v0.3.1 strong multi-lane route solver (Chokudai + deferred drinks + ExactTt)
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
        /// Instead of timed GNRPA, label using complete paired public-policy continuations
        /// from this master-matched GKNN0002 model (--ms-per-slice is unused).
        #[arg(long, value_name = "MODEL")]
        nn_model: Option<PathBuf>,
        /// Also write a new, aligned GKAF0001 public afterstate dataset using fresh episode/label streams.
        #[arg(long, requires = "nn_model", value_name = "FILE")]
        afterstates_out: Option<PathBuf>,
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
                enc.finish().map_err(|e| format!("finish zstd: {e}"))?;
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
        Commands::Gkbench { action } => run_gkbench(action),
    }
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
                worlds,
                threads,
                level,
                inner_iter: inner,
                nn_val_weight,
                nn_pol_weight,
                nn,
                step_cap_ms: step_seconds.map_or(0, |s| ((s * 1000.0) - 500.0).clamp(500.0, 6400.0) as u64),
            };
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
            let [c] = cases.as_slice() else { return Err("trace-check needs exactly one explicit local case".into()); };
            let problem = load_problems(&problems)?.into_iter().find(|p| p.id == c.id)
                .ok_or_else(|| format!("unknown local problem {}", c.id))?;
            let idx = BenchMasterIndex::build(Arc::new(Master::open(&master)?));
            println!("{}", engine_bench::runner::check_local_trace(&idx, &problem, c, &trace)?);
            Ok(0)
        }
        GkbenchCmd::OrderProbe { receipts, problems, master, out, charge_retime, turn_rewrite, funded_trace } => {
            use engine_bench::judge::open_route::order::Mode;
            let mode = if funded_trace { Mode::FundedTrace } else if turn_rewrite { Mode::TurnRewrite }
                else if charge_retime { Mode::ChargeRetime } else { Mode::Adjacent };
            let idx = BenchMasterIndex::build(Arc::new(Master::open(&master)?));
            let problems = load_problems(&problems)?.into_iter().map(|p| (p.id.clone(),p)).collect();
            let n = engine_bench::judge::open_route::order::run(&idx,&problems,&receipts,&out,mode)?;
            println!("{n} local order audits -> {}",out.display());
            Ok(0)
        }
        GkbenchCmd::ReplayCheck { replay, problems, master, screen, fast } => {
            let (idx, loadout, replay) = saved_replay(&replay, &problems, &master)?;
            let check = if screen { engine_bench::policy::replay_check::check_screen }
                else if fast { engine_bench::policy::replay_check::check_fast }
                else { engine_bench::policy::replay_check::check };
            println!("{}", check(&idx, &loadout, &replay)?);
            Ok(0)
        }
        GkbenchCmd::OpeningProbe { replay, problems, master, at, worlds, transitions, reference_transitions, tapes, reply_matrix, donor_scope, menu_donor, paired_rollouts, paired_fidelity, crossed_prompts } => {
            let (idx, loadout, replay) = saved_replay(&replay, &problems, &master)?;
            use engine_bench::policy::replay_check::{opening_probe, OpeningMethod, OpeningSearch};
            let fixed = paired_rollouts || paired_fidelity || crossed_prompts;
            let method = if crossed_prompts { OpeningMethod::CrossedPrompts } else if paired_fidelity { OpeningMethod::PairedFidelity } else if paired_rollouts { OpeningMethod::PairedRollouts }
                else if menu_donor { OpeningMethod::MenuDonors } else if donor_scope { OpeningMethod::Donors }
                else if reply_matrix { OpeningMethod::Replies } else { OpeningMethod::Market };
            let sample = opening_probe(&idx, &loadout, &replay, at, &OpeningSearch {
                worlds: worlds.unwrap_or(if fixed { 3 } else if donor_scope || menu_donor { 4 } else { 2 }),
                transitions: if fixed { 0 } else { transitions },
                reference_transitions: if fixed { 0 } else { reference_transitions }, tapes, method,
            })?;
            println!("{sample}");
            Ok(0)
        }
        GkbenchCmd::RouteProbe { replay, problems, master, at, transitions, tapes, nn_model, nn_cascade, parent_paths, rollout_prior, setup_prefixes, method, warm_transitions, lane_ms } => {
            let inventory = method.as_deref() == Some("prefix-inventory");
            if inventory != setup_prefixes.is_some() {
                return Err("--setup-prefixes is required by, and only accepted for, prefix-inventory".into());
            }
            let routed = method.as_deref() == Some("routed-teacher");
            let contrast = method.as_deref() == Some("teacher-contrast");
            let switch = method.as_deref() == Some("policy-switch");
            let bound_teacher = routed || contrast || switch;
            let rank_quant = method.as_deref() == Some("rank-quant");
            if rank_quant && (at.is_none() || nn_model.is_none() || transitions.is_some() || warm_transitions != 0 || !matches!(lane_ms, None | Some(200))) {
                return Err("rank-quant takes --at, --nn-model and optionally --lane-ms 200, without command or warm budgets".into());
            }
            if bound_teacher != nn_cascade.is_some()
                || bound_teacher && (nn_model.is_none() || transitions.is_some() || warm_transitions != 0) {
                return Err("routed-teacher, teacher-contrast and policy-switch take --nn-model and --nn-cascade without command or warm budgets".into());
            }
            if routed && lane_ms != Some(200) { return Err("routed-teacher requires --lane-ms 200".into()); }
            let parent_count = if switch && lane_ms.is_none() { 2 } else { usize::from(contrast) };
            if parent_paths.len() != usize::from(tapes) * parent_count
                || (switch || contrast) && (at.is_none() || tapes == 0)
                || contrast && lane_ms.is_some() || switch && !matches!(lane_ms, None | Some(200)) {
                return Err("specify --at and positive tapes; teacher-contrast needs one path per tape, policy-switch needs full,narrow pairs or --lane-ms 200 without any paths".into());
            }
            let fixed_paths = inventory || matches!(method.as_deref(), Some("teacher-quartet" | "phase-design" | "teacher-coalescence"));
            if fixed_paths && transitions.is_some() {
                return Err("fixed-path teacher probes set their own number of routes; omit --transitions".into());
            }
            if method.as_deref() == Some("bank-strata") && (transitions.is_some() || lane_ms.is_some()) {
                return Err("bank-strata forecasts one issued command; omit --transitions and --lane-ms".into());
            }
            if method.as_deref() == Some("turn-budget") && (transitions.is_some() || lane_ms.is_some()) {
                return Err("turn-budget uses two fixed clock allocations; omit --transitions and --lane-ms".into());
            }
            if method.as_deref() == Some("payout-cut") && (transitions.is_some() || lane_ms.is_some()) {
                return Err("payout-cut uses fixed pilot and worker clocks; omit --transitions and --lane-ms".into());
            }
            if lane_ms.is_some() && transitions.is_some() && !matches!(method.as_deref(), Some("plateau-walk" | "separated-repair")) {
                return Err("only warm-window comparisons take both a timed team and a fixed repair budget".into());
            }
            let transitions = transitions.unwrap_or(if bound_teacher || rank_quant || fixed_paths { 0 } else { 8192 });
            use engine_core::search::route::{CorpusPrior, work_probe::Settings};
            if matches!(method.as_deref(), Some("corpus-prior" | "corpus-lanes")) != rollout_prior.is_some() {
                return Err("exactly the corpus-prior and corpus-lanes methods require --rollout-prior".into());
            }
            if rollout_prior.is_some() && (warm_transitions != 0 || method.as_deref() == Some("corpus-prior") && nn_model.is_some()) {
                return Err("corpus methods require a cold root; only the full team uses --nn-model".into());
            }
            let (idx, loadout, replay) = saved_replay(&replay, &problems, &master)?;
            let net = if inventory { None } else if rank_quant {
                let vocab = engine_core::nn::NnVocab::from_master(&idx.master);
                let mut net = engine_core::nn::GkNet::load(nn_model.as_deref().unwrap(), Some(vocab.vocab_hash))?;
                net.enable_quant_rollout()?;
                Some(Arc::new(NnBundle { net, vocab }))
            } else if let (Some(teacher), Some(compact)) = (nn_model.as_deref(), nn_cascade.as_deref()) {
                let vocab = engine_core::nn::NnVocab::from_master(&idx.master);
                let net = engine_core::nn::GkNet::load_cascade(teacher, compact, vocab.vocab_hash, 0.20, 0.02)?;
                Some(Arc::new(NnBundle { net, vocab }))
            } else {
                nn_model.as_deref().map(|p| NnBundle::load(&idx, p)).transpose()?
            };
            let standalone;
            let prior = if let Some(path) = rollout_prior.as_deref() {
                let vocab = match &net {
                    Some(bundle) => &bundle.vocab,
                    None => { standalone = engine_core::nn::NnVocab::from_master(&idx.master); &standalone }
                };
                Some(CorpusPrior::load(path, vocab)?)
            } else { None };
            let work = Settings { transitions, warm_transitions, method: method.as_deref(), lane_ms, rollout_prior: prior.as_ref(), parent_paths: &parent_paths,
                sharing_pack: (method.as_deref() == Some("rule-sharing")).then_some(master.as_path()) };
            let sample = engine_bench::policy::replay_check::probe(&idx, &loadout, &replay, at, tapes, net.as_deref(), &work,
                setup_prefixes.as_deref().zip(nn_model.as_deref()))?;
            println!("{sample}");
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
            max_episodes,
            only,
            resume,
            pimc_mode,
            nn_model,
            nn_val_weight,
            nn_pol_weight,
            budget_ms,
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
                max_episodes,
                only: only_vec,
                resume_eval_id: resume,
                pimc: PimcConfig {
                    mode: pimc_mode,
                    budget_ms,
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
            let rows = run_hosted_eval(&idx, &cfg, out.as_deref())?;
            print_comparison_report("hosted", &rows, None, None);
            Ok(0)
        }
        GkbenchCmd::GenData {
            problems,
            master,
            seeds,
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
            generate_training_dataset(&idx, &all_probs, &cfg, &out)?;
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
            afterstates_out,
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
                afterstates_out.as_deref(),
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
            let ref_rows: Vec<serde_json::Value> =
                serde_json::from_str(&ref_text).map_err(|e| format!("parse ref_json: {e}"))?;
            let samples = engine_core::nn::read_gkds_samples(&data, ref_rows.len())?;
            let mut max_logit_diff = 0.0f32;
            let mut max_adv_diff = 0.0f32;
            let mut max_val_diff = 0.0f32;
            for (i, (st, rrow)) in samples.iter().zip(ref_rows.iter()).enumerate() {
                let (logits, advs, val) = net.forward_v2(st);
                let py_val = rrow["value"].as_f64().unwrap_or(0.0) as f32;
                max_val_diff = max_val_diff.max((val - py_val).abs());
                let py_logits = rrow["logits"].as_array().ok_or("missing logits")?;
                if py_logits.len() != logits.len() {
                    return Err(format!(
                        "sample {i}: logits len mismatch rust={} py={}",
                        logits.len(),
                        py_logits.len()
                    ));
                }
                for (&rl, plv) in logits.iter().zip(py_logits.iter()) {
                    let pl = plv.as_f64().unwrap_or(0.0) as f32;
                    max_logit_diff = max_logit_diff.max((rl - pl).abs());
                }
                if let Some(py_advs) = rrow.get("advs").and_then(|v| v.as_array()) {
                    for (&ra, pav) in advs.iter().zip(py_advs.iter()) {
                        let pa = pav.as_f64().unwrap_or(0.0) as f32;
                        max_adv_diff = max_adv_diff.max((ra - pa).abs());
                    }
                }
            }
            println!(
                "PyTorch <-> Rust GKNet parity ({} samples, has_adv={}): max_val={:.2e} | max_logit={:.2e} | max_adv={:.2e} -> {}",
                samples.len(),
                net.has_adv_head,
                max_val_diff,
                max_logit_diff,
                max_adv_diff,
                if max_val_diff < 1e-4 && max_logit_diff < 1e-4 && max_adv_diff < 1e-4 {
                    "EXACT PASS"
                } else {
                    "MISMATCH"
                }
            );
            Ok(if max_val_diff < 1e-4 && max_logit_diff < 1e-4 && max_adv_diff < 1e-4 { 0 } else { 1 })
        }
    }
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
    let mut boards: Vec<Engine> = Vec::new();
    if input.is_file() && input.extension().and_then(|e| e.to_str()) == Some("gkc") {
        let arc = GkcArchive::open(input)?;
        for entry in arc.entries.iter().take(num_openings) {
            let bundle = arc.read_bundle(&entry.id)?;
            if let Ok(cell) = extract_clean_opening(&bundle, &master) {
                if let Ok(b) = Engine::new(Arc::clone(&master), cell) {
                    boards.push(b);
                }
            }
        }
    } else {
        let dirs = engine_corpus::pack::list_capture_dirs(input)?;
        for d in dirs.into_iter().take(num_openings) {
            let bundle = engine_corpus::pack::read_capture_dir(&d)?;
            if let Ok(cell) = extract_clean_opening(&bundle, &master) {
                if let Ok(b) = Engine::new(Arc::clone(&master), cell) {
                    boards.push(b);
                }
            }
        }
    }
    if boards.is_empty() {
        return Err("no valid openings loaded for benchmark".into());
    }

    // Build deterministic greedy reference lines + parent states per opening.
    let mut lines: Vec<Vec<i32>> = Vec::with_capacity(boards.len());
    let mut positions: Vec<(Engine, i32)> = Vec::new();
    let mut expected_scores: Vec<i32> = Vec::with_capacity(boards.len());
    for root in &boards {
        let mut b = root.clone();
        let mut line = Vec::new();
        while !b.is_finished() && line.len() < 120 {
            let mut chosen = -1;
            for idx in 0..b.pools.hand.len() {
                if b.can_play_card(idx).unwrap_or(false) {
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
        "Bench: {} openings, {} actions/rep, {} reps ({} actions/run)",
        boards.len(),
        total_actions_per_rep,
        reps,
        total_actions_per_rep * reps
    );
    println!("threads | fork+step (act/s) | fork+line (act/s)");
    println!("--------+-------------------+------------------");
    for &t in &thread_counts {
        // 1. fork+step
        let t0 = Instant::now();
        std::thread::scope(|s| {
            let chunk = (reps + t - 1) / t;
            for tid in 0..t {
                let start = tid * chunk;
                let end = ((tid + 1) * chunk).min(reps);
                let pos_ref = &positions;
                s.spawn(move || {
                    let mut sum = 0i64;
                    for _ in start..end {
                        for (parent, act) in pos_ref {
                            let mut c = parent.clone();
                            let _ = c.step(*act);
                            sum += c.score_of() as i64;
                        }
                    }
                    std::hint::black_box(sum);
                });
            }
        });
        let step_s = t0.elapsed().as_secs_f64();
        let step_rate = (positions.len() * reps) as f64 / step_s;

        // 2. fork+line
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
                    for _ in start..end {
                        for ((root, line), &exp) in
                            boards_ref.iter().zip(lines_ref.iter()).zip(exp_ref.iter())
                        {
                            let mut c = root.clone();
                            for &act in line {
                                let _ = c.step(act);
                            }
                            debug_assert_eq!(c.score_of(), exp);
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
