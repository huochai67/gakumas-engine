//! High-throughput `.gkc` Zstd capture archive, ProduceHistory protobuf decoder,
//! clean opening extractor, and pure-Rust strict native audit engine.
pub mod audit;
mod audit_json;
pub mod capture;
pub mod history;
pub mod pack;

pub use audit::{audit_archive, audit_bundle, audit_directory, CaptureAuditResult, CorpusAuditReport};
pub use capture::extract_clean_opening;
pub use pack::{pack_directory, ArchiveEntry, CaptureBundle, GkcArchive, PackOptions, PackStats};
