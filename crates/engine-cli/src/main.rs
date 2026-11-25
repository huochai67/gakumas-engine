//! `gakumas-engine` unified CLI:
//!   - `master build/info`            Compile raw JSON/YAML master tables -> `.gkmp`
//!   - `corpus pack/unpack/info`      Pack/unpack raw capture dirs <-> single `.gkc` Zstd archive
//!   - `corpus extract-openings`      Extract leak-free solver openings (`.gko` JSONL.zst)
//!   - `audit`                        Pure-Rust strict native audit (`.gkc` or raw dir)
//!   - `solve`                        Open-info multi-threaded GNRPA solver
//!   - `bench`                        Multi-threaded fork+step / fork+line throughput benchmark
use clap::{Parser, Subcommand};
use engine_bench::{
    generate_cases, load_cases, load_jsonl_rows, load_problems, print_comparison_report,
    run_hosted_eval, run_offline_eval, run_offline_oracle, BenchMasterIndex, HostedConfig,
    PimcConfig, DEFAULT_BASE_URL,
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
        /// PIMC mode (`hybrid` | `vote` | `eval`)
        #[arg(long, default_value = "hybrid")]
        mode: String,
        /// Think budget per step in milliseconds
        #[arg(short, long, default_value_t = 300)]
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
    /// Generate local open-information GNRPA oracle upper-bound JSONL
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
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long)]
        resume: bool,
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
        /// PIMC search mode (`hybrid` | `is` | `vote` | `eval`)
        #[arg(long, default_value = "hybrid")]
        pimc_mode: String,
        /// Local think budget per step in ms (auto-clamped for RTT headroom)
        #[arg(short, long, default_value_t = 3000)]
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
            budget_ms,
            worlds,
            threads,
            level,
            inner,
            step_seconds,
            out,
            resume,
            oracle,
            baseline,
            label,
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
            let cfg = PimcConfig {
                mode,
                budget_ms,
                worlds,
                threads,
                level,
                inner_iter: inner,
            };
            let rows = run_offline_eval(
                &idx,
                &prob_map,
                &case_list,
                &cfg,
                step_seconds.map(|s| s * 1000.0),
                out.as_deref(),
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
            budget_ms,
            worlds,
            threads,
            level,
            inner,
            out,
        } => {
            let master = Arc::new(Master::open(&master)?);
            let idx = BenchMasterIndex::build(master);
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
                },
            };
            let rows = run_hosted_eval(&idx, &cfg, out.as_deref())?;
            print_comparison_report("hosted", &rows, None, None);
            Ok(0)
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
        Ok(code) => std::process::exit(code),
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    }
}
