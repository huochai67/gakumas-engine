//! Pure-Rust `gakumas-bench` evaluation toolkit:
//!   - Strict blind-play local Judge (`publicObs` isolation with sorted deck)
//!   - Pure-Rust GNRPA + PIMC blind-play policy
//!   - Offline eval / oracle runner & statistical comparator (`geo_vs_oracle ± SE`, W/T/L)
//!   - Online `https://gakumas.wiki` Hosted API client with anti-spam guardrails
pub mod datagen;
pub mod hosted;
pub mod judge;
pub mod policy;
pub mod problem;
pub mod runner;
pub mod seedlock;

pub use datagen::{
    generate_adv_training_dataset, generate_corpus_training_dataset, generate_training_dataset,
    GenDataConfig,
};
pub use hosted::{run_hosted_eval, HostedConfig, DEFAULT_BASE_URL};
pub use judge::LocalJudge;
pub use policy::{decide_action, Decision, NnBundle, ObsTracker, PimcConfig};
pub use problem::{
    build_problem_engine, generate_cases, load_cases, load_problems, BenchCase, BenchMasterIndex,
    BenchProblem,
};
pub use runner::{
    compute_geo, load_jsonl_rows, print_comparison_report, run_offline_eval, run_offline_oracle,
    EpisodeRow, GeoComparison,
};
