//! `.gkc` (Gakumas Capture Archive v1): single-file Zstd-compressed capture corpus.
//!
//! Eliminates HDD random seeks and NTFS small-file metadata overhead by packing thousands
//! of capture directories into one sequential container with a trailing compressed index.
//!
//! Layout (little-endian):
//!   [0..4]    magic        = b"GKC1"
//!   [4..8]    flags        = u32 (bit 0 = compact JSONL mode)
//!   [8..16]   entry_count  = u64
//!   [16..24]  index_offset = u64
//!   [24..32]  index_len    = u64
//!   [32..index_offset]     sequential Zstd-compressed capture bundle frames
//!   [index_offset..]       Zstd-compressed JSON index of `Vec<ArchiveEntry>`
//!
//! Inside each uncompressed bundle frame:
//!   file_count: u16
//!   repeat file_count:
//!     name_len: u16, name: [u8; name_len], data_len: u32, data: [u8; data_len]
use cap_std::fs::{Dir, OpenOptions};
use crossbeam_channel::bounded;
use engine_core::R;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

pub const GKC_MAGIC: &[u8; 4] = b"GKC1";
pub const GKC_HEADER_LEN: usize = 32;
pub const FLAG_COMPACT: u32 = 1;
// Bound both the compressed index and its decoded JSON independently of file size.
const MAX_INDEX_BYTES: usize = 64 << 20;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EntryMeta {
    pub character_id: String,
    pub limit_turn: i32,
    pub seed: u32,
    pub score: Option<i32>,
    pub has_history: bool,
    pub file_count: u16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchiveEntry {
    pub id: String,
    pub offset: u64,
    pub compressed_len: u32,
    pub raw_len: u32,
    pub sha256: [u8; 32],
    pub meta: EntryMeta,
}

#[derive(Debug, Clone)]
pub struct CaptureBundle {
    pub id: String,
    pub files: Vec<(String, Vec<u8>)>,
}

impl CaptureBundle {
    pub fn file(&self, name: &str) -> Option<&[u8]> {
        self.files
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, d)| d.as_slice())
    }

    pub fn encode(&self) -> R<Vec<u8>> {
        let total: usize = 2
            + self
                .files
                .iter()
                .map(|(n, d)| 2 + n.len() + 4 + d.len())
                .sum::<usize>();
        let mut out = Vec::with_capacity(total);
        let count = u16::try_from(self.files.len())
            .map_err(|_| format!("capture {} has too many files", self.id))?;
        out.extend_from_slice(&count.to_le_bytes());
        for (name, data) in &self.files {
            let nlen = u16::try_from(name.len())
                .map_err(|_| format!("filename too long: {name}"))?;
            let dlen = u32::try_from(data.len())
                .map_err(|_| format!("file {name} exceeds 4 GiB"))?;
            out.extend_from_slice(&nlen.to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&dlen.to_le_bytes());
            out.extend_from_slice(data);
        }
        Ok(out)
    }

    pub fn decode(id: String, bytes: &[u8]) -> R<Self> {
        if bytes.len() < 2 {
            return Err(format!("truncated bundle for {id}"));
        }
        let count = u16::from_le_bytes([bytes[0], bytes[1]]) as usize;
        let mut off = 2usize;
        let mut files = Vec::with_capacity(count);
        for _ in 0..count {
            if off + 2 > bytes.len() {
                return Err(format!("truncated filename len in {id}"));
            }
            let nlen = u16::from_le_bytes([bytes[off], bytes[off + 1]]) as usize;
            off += 2;
            if off + nlen + 4 > bytes.len() {
                return Err(format!("truncated file header in {id}"));
            }
            let name = std::str::from_utf8(&bytes[off..off + nlen])
                .map_err(|e| format!("invalid utf-8 filename in {id}: {e}"))?
                .to_owned();
            off += nlen;
            let dlen = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as usize;
            off += 4;
            if off + dlen > bytes.len() {
                return Err(format!("truncated file payload `{name}` in {id}"));
            }
            files.push((name, bytes[off..off + dlen].to_vec()));
            off += dlen;
        }
        Ok(Self { id, files })
    }
}

#[derive(Debug, Clone)]
pub struct PackOptions {
    pub zstd_level: i32,
    pub workers: usize,
    pub compact: bool,
    pub limit: Option<usize>,
}

impl Default for PackOptions {
    fn default() -> Self {
        Self {
            zstd_level: 3,
            workers: 0,
            compact: false,
            limit: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PackStats {
    pub entries: usize,
    pub raw_bytes: u64,
    pub compressed_bytes: u64,
    pub archive_bytes: u64,
    pub elapsed_ms: u64,
}

fn should_skip_file(name: &str) -> bool {
    name == "audit.json" || name.ends_with(".tmp") || name.ends_with(".bak")
}

/// Optional compact mode: keep every event required for strict native replay/audit while
/// dropping high-volume internal diagnostic checkpoints (PhaseChange, SeparateActivity, etc.).
fn compact_events_jsonl(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() / 2);
    for line in raw.split(|&b| b == b'\n') {
        let trimmed = trim_ascii_whitespace(line);
        if trimmed.is_empty() {
            continue;
        }
        // Fast path: non-checkpoint events are always kept untouched.
        if !contains_bytes(trimmed, b"\"examCheckpoint\"") {
            out.extend_from_slice(trimmed);
            out.push(b'\n');
            continue;
        }
        // Keep MainStart, ExamEnd, post-setup, play-command-post-pop, and command-consumed-callback-pre-pop
        // for UseHand/UsePool/UseDrink/TurnEnd/SupportCardUpgrade/MovePlayCard.
        let keep = contains_bytes(trimmed, b"\"play-command-post-pop\"")
            || contains_bytes(trimmed, b"\"post-setup\"")
            || contains_bytes(trimmed, b"\"exam-end-complete\"")
            || contains_bytes(trimmed, b"\"MainStart\"")
            || contains_bytes(trimmed, b"\"UseHand\"")
            || contains_bytes(trimmed, b"\"UsePool\"")
            || contains_bytes(trimmed, b"\"UseDrink\"")
            || contains_bytes(trimmed, b"\"TurnEnd\"")
            || contains_bytes(trimmed, b"\"SupportCardUpgrade\"")
            || contains_bytes(trimmed, b"\"MovePlayCard\"");
        if keep {
            out.extend_from_slice(trimmed);
            out.push(b'\n');
        }
    }
    out
}

fn trim_ascii_whitespace(mut s: &[u8]) -> &[u8] {
    while let Some((&first, rest)) = s.split_first() {
        if first.is_ascii_whitespace() {
            s = rest;
        } else {
            break;
        }
    }
    while let Some((&last, rest)) = s.split_last() {
        if last.is_ascii_whitespace() {
            s = rest;
        } else {
            break;
        }
    }
    s
}

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .windows(needle.len())
        .any(|w| w == needle)
}

fn parse_meta_from_bundle(bundle: &CaptureBundle) -> EntryMeta {
    let mut meta = EntryMeta {
        has_history: bundle.file("history.pb").is_some(),
        file_count: bundle.files.len() as u16,
        ..Default::default()
    };
    // Parse `<char>_<N>t_<seed>_<hash>` quickly from capture directory ID.
    let parts: Vec<&str> = bundle.id.split('_').collect();
    if parts.len() >= 3 {
        if let Some(turns) = parts[1].strip_suffix('t').and_then(|s| s.parse::<i32>().ok()) {
            if let Ok(seed) = parts[2].parse::<u32>() {
                meta.character_id = parts[0].to_owned();
                meta.limit_turn = turns;
                meta.seed = seed;
            }
        }
    }
    if let Some(res_bytes) = bundle.file("result.json") {
        if let Ok(v) = serde_json::from_slice::<serde_json::Value>(res_bytes) {
            if let Some(s) = v.get("score").and_then(|x| x.as_i64()) {
                meta.score = Some(s as i32);
            }
        }
    }
    if meta.character_id.is_empty() {
        if let Some(inp_bytes) = bundle.file("input.json") {
            if let Ok(v) = serde_json::from_slice::<serde_json::Value>(inp_bytes) {
                let exam = v.get("exam").unwrap_or(&v);
                if let Some(c) = exam.get("characterId").and_then(|x| x.as_str()) {
                    meta.character_id = c.to_owned();
                }
                if let Some(t) = exam.get("limitTurn").and_then(|x| x.as_i64()) {
                    meta.limit_turn = t as i32;
                }
                if let Some(s) = exam.get("seed").and_then(|x| x.as_u64()) {
                    meta.seed = s as u32;
                }
            }
        }
    }
    meta
}

/// Read one capture directory sequentially into an in-memory `CaptureBundle`.
pub fn read_capture_dir(dir: &Path) -> R<CaptureBundle> {
    let id = dir
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("invalid capture dir name: {}", dir.display()))?
        .to_owned();
    let mut entries: Vec<(String, PathBuf)> = Vec::new();
    for entry in fs::read_dir(dir).map_err(|e| format!("readdir {}: {e}", dir.display()))? {
        let entry = entry.map_err(|e| format!("readdir entry {}: {e}", dir.display()))?;
        let ft = entry
            .file_type()
            .map_err(|e| format!("filetype {}: {e}", entry.path().display()))?;
        if !ft.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if should_skip_file(&name) {
            continue;
        }
        entries.push((name, entry.path()));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut files = Vec::with_capacity(entries.len());
    for (name, path) in entries {
        let data = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        files.push((name, data));
    }
    Ok(CaptureBundle { id, files })
}

/// List capture directories under `root` (or `[root]` if `root` itself contains `events.jsonl`).
pub fn list_capture_dirs(root: &Path) -> R<Vec<PathBuf>> {
    if root.join("events.jsonl").is_file() {
        return Ok(vec![root.to_path_buf()]);
    }
    let mut dirs = Vec::new();
    for entry in fs::read_dir(root).map_err(|e| format!("readdir {}: {e}", root.display()))? {
        let entry = entry.map_err(|e| format!("readdir entry: {e}"))?;
        let ft = entry.file_type().map_err(|e| format!("filetype: {e}"))?;
        if ft.is_dir() {
            dirs.push(entry.path());
        }
    }
    dirs.sort();
    Ok(dirs)
}

/// Pack a directory of captures into a single `.gkc` archive using a
/// 1-reader -> N-compressor -> 1-writer pipeline (no HDD thrashing, bounded RAM).
pub fn pack_directory(
    src_root: &Path,
    dst_file: &Path,
    opts: &PackOptions,
    on_progress: impl Fn(usize, usize, u64, u64) + Send + Sync + 'static,
) -> R<PackStats> {
    let t0 = std::time::Instant::now();
    let mut dirs = list_capture_dirs(src_root)?;
    if let Some(lim) = opts.limit {
        dirs.truncate(lim);
    }
    let total = dirs.len();
    if total == 0 {
        return Err(format!("no capture directories found in {}", src_root.display()));
    }
    if let Some(parent) = dst_file.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }

    let workers = if opts.workers == 0 {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
            .clamp(1, 16)
    } else {
        opts.workers
    };
    let zstd_level = opts.zstd_level;
    let compact = opts.compact;
    let on_progress = Arc::new(on_progress);

    // Bounded channels guarantee fixed peak RAM (~100-200 MiB even on 76 GB HDD corpora).
    let (raw_tx, raw_rx) = bounded::<R<CaptureBundle>>(24);
    let (comp_tx, comp_rx) = bounded::<R<(String, EntryMeta, u32, [u8; 32], Vec<u8>)>>(48);

    // 1. Single sequential reader thread (HDD friendly!).
    let reader_handle = thread::spawn(move || {
        for dir in dirs {
            let res = read_capture_dir(&dir);
            if raw_tx.send(res).is_err() {
                break;
            }
        }
    });

    // 2. N parallel compression workers.
    let mut comp_handles = Vec::with_capacity(workers);
    for _ in 0..workers {
        let rx = raw_rx.clone();
        let tx = comp_tx.clone();
        comp_handles.push(thread::spawn(move || {
            let mut compressor = zstd::bulk::Compressor::new(zstd_level)
                .map_err(|e| format!("init zstd compressor: {e}"));
            for item in rx {
                let out = match (&mut compressor, item) {
                    (Err(e), _) => Err(e.clone()),
                    (_, Err(e)) => Err(e),
                    (Ok(comp), Ok(mut bundle)) => {
                        if compact {
                            for (name, data) in &mut bundle.files {
                                if name == "events.jsonl" {
                                    *data = compact_events_jsonl(data);
                                }
                            }
                        }
                        let meta = parse_meta_from_bundle(&bundle);
                        bundle.encode().and_then(|encoded| {
                            let raw_len = u32::try_from(encoded.len())
                                .map_err(|_| format!("bundle too large: {}", bundle.id))?;
                            let sha256: [u8; 32] = Sha256::digest(&encoded).into();
                            let compressed = comp
                                .compress(&encoded)
                                .map_err(|e| format!("zstd compress {}: {e}", bundle.id))?;
                            Ok((bundle.id, meta, raw_len, sha256, compressed))
                        })
                    }
                };
                if tx.send(out).is_err() {
                    break;
                }
            }
        }));
    }
    drop(raw_rx);
    drop(comp_tx);

    // 3. Single sequential writer thread (current thread).
    let file = File::create(dst_file).map_err(|e| format!("create {}: {e}", dst_file.display()))?;
    let mut writer = BufWriter::with_capacity(1 << 20, file);
    writer
        .write_all(&[0u8; GKC_HEADER_LEN])
        .map_err(|e| format!("write header placeholder: {e}"))?;

    let mut offset = GKC_HEADER_LEN as u64;
    let mut entries = Vec::with_capacity(total);
    let mut raw_bytes = 0u64;
    let mut compressed_bytes = 0u64;
    let mut first_err: Option<String> = None;

    for item in comp_rx {
        match item {
            Err(e) => {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
            Ok((id, meta, raw_len, sha256, compressed)) => {
                if first_err.is_some() {
                    continue;
                }
                let clen = match u32::try_from(compressed.len()) {
                    Ok(v) => v,
                    Err(_) => {
                        first_err = Some(format!("compressed frame too large: {id}"));
                        continue;
                    }
                };
                if let Err(e) = writer.write_all(&compressed) {
                    first_err = Some(format!("write frame {id}: {e}"));
                    continue;
                }
                entries.push(ArchiveEntry {
                    id,
                    offset,
                    compressed_len: clen,
                    raw_len,
                    sha256,
                    meta,
                });
                offset += clen as u64;
                raw_bytes += raw_len as u64;
                compressed_bytes += clen as u64;
                if entries.len() % 100 == 0 || entries.len() == total {
                    on_progress(entries.len(), total, raw_bytes, compressed_bytes);
                }
            }
        }
    }

    let _ = reader_handle.join();
    for h in comp_handles {
        let _ = h.join();
    }
    if let Some(e) = first_err {
        let _ = fs::remove_file(dst_file);
        return Err(e);
    }

    // Sort index deterministically by ID (file offsets remain exact for sequential scan!).
    entries.sort_by(|a, b| a.id.cmp(&b.id));

    let index_json =
        serde_json::to_vec(&entries).map_err(|e| format!("serialize index: {e}"))?;
    let index_zst = zstd::bulk::compress(&index_json, zstd_level)
        .map_err(|e| format!("compress index: {e}"))?;
    let index_offset = offset;
    let index_len = index_zst.len() as u64;
    writer
        .write_all(&index_zst)
        .map_err(|e| format!("write index: {e}"))?;
    writer.flush().map_err(|e| format!("flush archive: {e}"))?;

    let mut file = writer
        .into_inner()
        .map_err(|e| format!("finalize writer: {e}"))?;
    file.seek(SeekFrom::Start(0))
        .map_err(|e| format!("seek header: {e}"))?;
    let flags = if compact { FLAG_COMPACT } else { 0 };
    let mut header = [0u8; GKC_HEADER_LEN];
    header[0..4].copy_from_slice(GKC_MAGIC);
    header[4..8].copy_from_slice(&flags.to_le_bytes());
    header[8..16].copy_from_slice(&(entries.len() as u64).to_le_bytes());
    header[16..24].copy_from_slice(&index_offset.to_le_bytes());
    header[24..32].copy_from_slice(&index_len.to_le_bytes());
    file.write_all(&header)
        .map_err(|e| format!("write final header: {e}"))?;
    file.flush().map_err(|e| format!("flush final header: {e}"))?;

    Ok(PackStats {
        entries: entries.len(),
        raw_bytes,
        compressed_bytes,
        archive_bytes: index_offset + index_len,
        elapsed_ms: t0.elapsed().as_millis() as u64,
    })
}

fn decode_index(compressed: impl Read, limit: usize) -> R<Vec<ArchiveEntry>> {
    let decoder = zstd::stream::read::Decoder::new(compressed)
        .map_err(|e| format!("decompress index: {e}"))?;
    let mut json = Vec::new();
    decoder.take(limit as u64 + 1).read_to_end(&mut json)
        .map_err(|e| format!("decompress index: {e}"))?;
    if json.len() > limit {
        return Err(format!("archive index exceeds {limit} decoded bytes"));
    }
    serde_json::from_slice(&json).map_err(|e| format!("parse index: {e}"))
}

fn unpack_name(name: &str) -> R<()> {
    // Archives are portable: reject Windows separators, ADS and device names on Unix too.
    let stem = name.split('.').next().unwrap_or("").to_ascii_uppercase();
    let device = matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$")
        || ["COM", "LPT"].iter().any(|&prefix| stem.strip_prefix(prefix)
            .is_some_and(|n| matches!(n, "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³")));
    if name.is_empty() || name == "." || name == ".."
        || name.contains(['/', '\\', ':', '\0'])
        || name.ends_with(['.', ' ']) || device
    {
        return Err(format!("unsafe archive path component {name:?}"));
    }
    Ok(())
}

fn unpack_file(dir: &Dir, name: &str, data: &[u8]) -> R<()> {
    match dir.symlink_metadata(name) {
        Ok(meta) if !meta.is_file() || meta.file_type().is_symlink() =>
            return Err(format!("refusing non-regular unpack target {name:?}")),
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("inspect unpack target {name:?}: {e}")),
    }
    // Replace the directory entry rather than truncating an existing hard link.
    static NEXT_FILE: AtomicU64 = AtomicU64::new(0);
    let (tmp, mut file) = loop {
        let tmp = format!(".gkc-unpack-{}-{}.tmp", std::process::id(), NEXT_FILE.fetch_add(1, Ordering::Relaxed));
        match dir.open_with(&tmp, OpenOptions::new().write(true).create_new(true)) {
            Ok(file) => break (tmp, file),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("create unpack file {name:?}: {e}")),
        }
    };
    let written = file.write_all(data);
    drop(file);
    let result = written.and_then(|_| dir.rename(&tmp, dir, name));
    if result.is_err() {
        let _ = dir.remove_file(&tmp);
    }
    result.map_err(|e| format!("write unpack file {name:?}: {e}"))
}

/// Reader handle for a `.gkc` archive. Index is loaded once into RAM.
pub struct GkcArchive {
    path: PathBuf,
    pub flags: u32,
    pub entries: Vec<ArchiveEntry>,
    by_id: HashMap<String, usize>,
}

impl GkcArchive {
    pub fn open(path: &Path) -> R<Self> {
        let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut hdr = [0u8; GKC_HEADER_LEN];
        file.read_exact(&mut hdr)
            .map_err(|e| format!("read header {}: {e}", path.display()))?;
        if &hdr[0..4] != GKC_MAGIC {
            return Err(format!("{} is not a GKC1 archive", path.display()));
        }
        let flags = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
        let entry_count = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
        let index_offset = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
        let index_len = u64::from_le_bytes(hdr[24..32].try_into().unwrap());
        let file_len = file.metadata().map_err(|e| format!("archive metadata: {e}"))?.len();
        let index_end = index_offset.checked_add(index_len).ok_or("archive index range overflow")?;
        if index_offset < GKC_HEADER_LEN as u64 || index_len == 0
            || index_len > MAX_INDEX_BYTES as u64 || index_end > file_len
        {
            return Err("archive index is outside file bounds or exceeds the size limit".into());
        }

        file.seek(SeekFrom::Start(index_offset))
            .map_err(|e| format!("seek index: {e}"))?;
        let entries = decode_index(file.take(index_len), MAX_INDEX_BYTES)?;
        if entries.len() as u64 != entry_count {
            return Err(format!(
                "index count mismatch: header={}, index={}",
                entry_count,
                entries.len()
            ));
        }
        let mut by_id = HashMap::with_capacity(entries.len());
        for (i, entry) in entries.iter().enumerate() {
            let end = entry.offset.checked_add(u64::from(entry.compressed_len))
                .ok_or_else(|| format!("frame range overflow for {}", entry.id))?;
            if entry.offset < GKC_HEADER_LEN as u64 || entry.compressed_len == 0
                || end > index_offset || entry.raw_len < 2
            {
                return Err(format!("frame {} is outside archive data bounds", entry.id));
            }
            if by_id.insert(entry.id.clone(), i).is_some() {
                return Err(format!("duplicate capture id {:?}", entry.id));
            }
        }
        Ok(Self {
            path: path.to_path_buf(),
            flags,
            entries,
            by_id,
        })
    }

    pub fn is_compact(&self) -> bool {
        (self.flags & FLAG_COMPACT) != 0
    }

    pub fn entry(&self, id: &str) -> Option<&ArchiveEntry> {
        self.by_id.get(id).map(|&i| &self.entries[i])
    }

    /// Random-access read and SHA-256 verification of one capture by ID.
    pub fn read_bundle(&self, id: &str) -> R<CaptureBundle> {
        let entry = self
            .entry(id)
            .ok_or_else(|| format!("capture `{id}` not found in {}", self.path.display()))?;
        let mut file = File::open(&self.path).map_err(|e| format!("open archive: {e}"))?;
        file.seek(SeekFrom::Start(entry.offset))
            .map_err(|e| format!("seek {id}: {e}"))?;
        let mut comp = vec![0u8; entry.compressed_len as usize];
        file.read_exact(&mut comp)
            .map_err(|e| format!("read frame {id}: {e}"))?;
        decompress_and_verify(entry, &comp)
    }

    /// Strictly sequential streaming reader sorted by physical disk offset.
    /// Calls `worker_fn` in parallel across `workers` threads while a single I/O thread
    /// streams compressed frames linearly off disk!
    pub fn par_for_each<T, F>(&self, workers: usize, filter: Option<&[usize]>, worker_fn: F) -> R<Vec<T>>
    where
        T: Send,
        F: Fn(&ArchiveEntry, CaptureBundle) -> T + Send + Sync,
    {
        let mut order: Vec<usize> = match filter {
            Some(indices) => indices.to_vec(),
            None => (0..self.entries.len()).collect(),
        };
        // Sort by physical file offset so the reader never seeks backwards!
        order.sort_unstable_by_key(|&i| self.entries[i].offset);

        let workers = if workers == 0 {
            thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(8)
        } else {
            workers
        }
        .max(1);

        let (tx, rx) = bounded::<R<(usize, Vec<u8>)>>(workers * 4);
        let path = self.path.clone();
        let entries_ref = &self.entries;
        let reader_entries: Vec<(usize, u64, usize)> = order
            .iter()
            .map(|&idx| (idx, entries_ref[idx].offset, entries_ref[idx].compressed_len as usize))
            .collect();

        let worker_fn_ref = &worker_fn;
        let results: Vec<std::sync::Mutex<Option<T>>> =
            (0..order.len()).map(|_| std::sync::Mutex::new(None)).collect();
        let results_ref = &results;
        let first_err = std::sync::Mutex::new(None::<String>);
        let first_err_ref = &first_err;

        thread::scope(|s| {
            // Single sequential I/O thread.
            s.spawn(move || {
                let file = match File::open(&path) {
                    Ok(f) => f,
                    Err(e) => {
                        let _ = tx.send(Err(format!("open {}: {e}", path.display())));
                        return;
                    }
                };
                let mut reader = BufReader::with_capacity(2 << 20, file);
                let mut cursor = 0u64;
                for (pos, (entry_idx, offset, clen)) in reader_entries.into_iter().enumerate() {
                    if cursor != offset {
                        if let Err(e) = reader.seek(SeekFrom::Start(offset)) {
                            let _ = tx.send(Err(format!("seek entry {entry_idx}: {e}")));
                            return;
                        }
                        cursor = offset;
                    }
                    let mut buf = vec![0u8; clen];
                    if let Err(e) = reader.read_exact(&mut buf) {
                        let _ = tx.send(Err(format!("read entry {entry_idx}: {e}")));
                        return;
                    }
                    cursor += clen as u64;
                    if tx.send(Ok((pos, buf))).is_err() {
                        return;
                    }
                }
            });

            let order_ref = &order;
            for _ in 0..workers {
                let rx = rx.clone();
                s.spawn(move || {
                    for item in rx {
                        match item {
                            Err(e) => {
                                let mut lock = first_err_ref.lock().unwrap();
                                if lock.is_none() {
                                    *lock = Some(e);
                                }
                            }
                            Ok((pos, comp)) => {
                                let entry = &entries_ref[order_ref[pos]];
                                match decompress_and_verify(entry, &comp) {
                                    Ok(bundle) => {
                                        let val = worker_fn_ref(entry, bundle);
                                        *results_ref[pos].lock().unwrap() = Some(val);
                                    }
                                    Err(e) => {
                                        let mut lock = first_err_ref.lock().unwrap();
                                        if lock.is_none() {
                                            *lock = Some(e);
                                        }
                                    }
                                }
                            }
                        }
                    }
                });
            }
            drop(rx);
        });

        if let Some(e) = first_err.into_inner().unwrap() {
            return Err(e);
        }
        Ok(results
            .into_iter()
            .filter_map(|m| m.into_inner().unwrap())
            .collect())
    }

    pub fn unpack(&self, dst_root: &Path, filter_id: Option<&str>, workers: usize) -> R<usize> {
        let indices: Option<Vec<usize>> = if let Some(id) = filter_id {
            let idx = *self
                .by_id
                .get(id)
                .ok_or_else(|| format!("capture `{id}` not found"))?;
            Some(vec![idx])
        } else {
            None
        };
        for &i in indices.as_deref().unwrap_or(&[]) {
            unpack_name(&self.entries[i].id)?;
        }
        if indices.is_none() {
            for entry in &self.entries {
                unpack_name(&entry.id)?;
            }
        }
        fs::create_dir_all(dst_root)
            .map_err(|e| format!("mkdir {}: {e}", dst_root.display()))?;
        // Every subsequent lookup is relative to this directory capability, including
        // through pre-existing symlinks/junctions or paths changed during extraction.
        let root = Dir::open_ambient_dir(dst_root, cap_std::ambient_authority())
            .map_err(|e| format!("open unpack directory {}: {e}", dst_root.display()))?;
        let done = AtomicUsize::new(0);
        let bytes = AtomicU64::new(0);
        let errs = self.par_for_each(workers, indices.as_deref(), |entry, bundle| -> R<()> {
            let mut names = HashSet::with_capacity(bundle.files.len());
            for (name, _) in &bundle.files {
                unpack_name(name)?;
                if !names.insert(name.as_str()) {
                    return Err(format!("duplicate filename {name:?} in {}", entry.id));
                }
            }
            if root.symlink_metadata(&entry.id).is_ok_and(|m| m.file_type().is_symlink()) {
                return Err(format!("refusing linked capture directory {:?}", entry.id));
            }
            root.create_dir_all(&entry.id).map_err(|e| format!("mkdir {}: {e}", entry.id))?;
            let dir = root.open_dir(&entry.id).map_err(|e| format!("open capture {}: {e}", entry.id))?;
            for (name, data) in bundle.files {
                unpack_file(&dir, &name, &data)?;
                bytes.fetch_add(data.len() as u64, Ordering::Relaxed);
            }
            done.fetch_add(1, Ordering::Relaxed);
            Ok(())
        })?;
        for r in errs {
            r?;
        }
        Ok(done.load(Ordering::Relaxed))
    }
}

pub fn decompress_and_verify(entry: &ArchiveEntry, compressed: &[u8]) -> R<CaptureBundle> {
    let raw = zstd::bulk::decompress(compressed, entry.raw_len as usize)
        .map_err(|e| format!("zstd decompress {}: {e}", entry.id))?;
    if raw.len() != entry.raw_len as usize {
        return Err(format!(
            "raw len mismatch for {}: got {}, expected {}",
            entry.id,
            raw.len(),
            entry.raw_len
        ));
    }
    let actual: [u8; 32] = Sha256::digest(&raw).into();
    if actual != entry.sha256 {
        return Err(format!("sha256 mismatch for {}", entry.id));
    }
    CaptureBundle::decode(entry.id.clone(), &raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Scratch(PathBuf);
    impl Scratch {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!("gkc_edges_{}_{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
    }
    fn archive_fixture(path: &Path, bundle: &CaptureBundle, alter: impl FnOnce(&mut Vec<ArchiveEntry>)) {
        let raw = bundle.encode().unwrap();
        let compressed = zstd::bulk::compress(&raw, 1).unwrap();
        let mut entries = vec![ArchiveEntry {
            id: bundle.id.clone(), offset: GKC_HEADER_LEN as u64,
            compressed_len: compressed.len() as u32, raw_len: raw.len() as u32,
            sha256: Sha256::digest(&raw).into(), meta: EntryMeta::default(),
        }];
        alter(&mut entries);
        let index = zstd::bulk::compress(&serde_json::to_vec(&entries).unwrap(), 1).unwrap();
        let mut bytes = Vec::from(*GKC_MAGIC);
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&(GKC_HEADER_LEN as u64 + compressed.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&(index.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&compressed);
        bytes.extend_from_slice(&index);
        fs::write(path, bytes).unwrap();
    }
    fn bundle(id: &str, name: &str) -> CaptureBundle {
        CaptureBundle { id: id.into(), files: vec![(name.into(), b"new".to_vec())] }
    }

    #[test]
    fn unpack_rejects_path_escape_and_windows_aliases() {
        let temp = Scratch::new();
        let archive = temp.0.join("input.gkc");
        let out = temp.0.join("out");
        let sentinel = temp.0.join("sentinel");
        fs::write(&sentinel, b"original").unwrap();
        let absolute = sentinel.to_str().unwrap();
        for bad in ["..", "../sentinel", "..\\sentinel", "/sentinel", "C:\\sentinel",
            "C:sentinel", "\\\\host\\share", "file:stream", "NUL", "COM1.txt", "name.", absolute]
        {
            archive_fixture(&archive, &bundle(bad, "file"), |_| {});
            assert!(GkcArchive::open(&archive).unwrap().unpack(&out, None, 1).is_err(), "id={bad}");
            archive_fixture(&archive, &bundle("capture", bad), |_| {});
            assert!(GkcArchive::open(&archive).unwrap().unpack(&out, None, 1).is_err(), "file={bad}");
            assert_eq!(fs::read(&sentinel).unwrap(), b"original");
        }
    }

    #[test]
    fn unpack_replaces_regular_files_without_writing_through_hard_links() {
        let temp = Scratch::new();
        let archive = temp.0.join("input.gkc");
        let out = temp.0.join("out");
        fs::create_dir_all(out.join("capture")).unwrap();
        let external = temp.0.join("external");
        fs::write(&external, b"original").unwrap();
        fs::hard_link(&external, out.join("capture/file")).unwrap();
        archive_fixture(&archive, &bundle("capture", "file"), |_| {});
        let arc = GkcArchive::open(&archive).unwrap();
        assert_eq!(arc.unpack(&out, None, 1).unwrap(), 1);
        assert_eq!(fs::read(&external).unwrap(), b"original");
        assert_eq!(fs::read(out.join("capture/file")).unwrap(), b"new");
        assert_eq!(arc.unpack(&out, None, 1).unwrap(), 1);
        assert_eq!(fs::read_dir(out.join("capture")).unwrap().count(), 1);
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn unpack_refuses_existing_linked_directories() {
        let temp = Scratch::new();
        let out = temp.0.join("out");
        let external = temp.0.join("external");
        fs::create_dir(&out).unwrap();
        fs::create_dir(&external).unwrap();
        fs::write(external.join("file"), b"original").unwrap();
        let link = out.join("capture");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&external, &link).unwrap();
        #[cfg(windows)]
        {
            let result = std::process::Command::new("cmd").args(["/C", "mklink", "/J"])
                .arg(&link).arg(&external).output().unwrap();
            assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        }
        let archive = temp.0.join("input.gkc");
        archive_fixture(&archive, &bundle("capture", "file"), |_| {});
        assert!(GkcArchive::open(&archive).unwrap().unpack(&out, None, 1).is_err());
        assert_eq!(fs::read(external.join("file")).unwrap(), b"original");
        #[cfg(windows)]
        fs::remove_dir(&link).unwrap();
        #[cfg(unix)]
        fs::remove_file(&link).unwrap();
    }

    #[test]
    fn archive_rejects_invalid_index_and_frame_ranges() {
        let temp = Scratch::new();
        let path = temp.0.join("input.gkc");
        archive_fixture(&path, &bundle("capture", "file"), |_| {});
        let valid = fs::read(&path).unwrap();
        for (offset, len) in [(u64::MAX, 1), (32, u64::MAX), (0, 1),
            (valid.len() as u64, 1), (32, MAX_INDEX_BYTES as u64 + 1), (32, 0)]
        {
            let mut bad = valid.clone();
            bad[16..24].copy_from_slice(&offset.to_le_bytes());
            bad[24..32].copy_from_slice(&len.to_le_bytes());
            fs::write(&path, bad).unwrap();
            assert!(GkcArchive::open(&path).is_err(), "offset={offset}, len={len}");
        }
        for (offset, len) in [(0, 1), (u64::MAX, 1), (32, u32::MAX), (32, 0)] {
            archive_fixture(&path, &bundle("capture", "file"), |entries| {
                entries[0].offset = offset;
                entries[0].compressed_len = len;
            });
            assert!(GkcArchive::open(&path).is_err(), "frame {offset}+{len}");
        }
        archive_fixture(&path, &bundle("capture", "file"), |entries| entries.push(entries[0].clone()));
        assert!(GkcArchive::open(&path).is_err());
    }

    #[test]
    fn decoded_index_limit_is_enforced_at_the_boundary() {
        let entries = vec![ArchiveEntry { id: "capture".into(), offset: 32, compressed_len: 10,
            raw_len: 20, sha256: [0; 32], meta: EntryMeta::default() }];
        let raw = serde_json::to_vec(&entries).unwrap();
        let compressed = zstd::bulk::compress(&raw, 1).unwrap();
        assert_eq!(decode_index(compressed.as_slice(), raw.len()).unwrap()[0].id, "capture");
        assert!(decode_index(compressed.as_slice(), raw.len() - 1).unwrap_err().contains("exceeds"));
    }

    #[test]
    fn pack_open_and_unpack_roundtrip_is_byte_exact() {
        let base = std::env::temp_dir().join(format!("gkc_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let src = base.join("src");
        let cap1 = src.join("amao_12t_12345_deadbeef");
        let cap2 = src.join("hski_10t_67890_cafebabe");
        fs::create_dir_all(&cap1).unwrap();
        fs::create_dir_all(&cap2).unwrap();
        let ev1 = b"{\"kind\":\"examInput\"}\n{\"kind\":\"examCheckpoint\",\"phase\":\"play-command-post-pop\"}\n";
        let hist1 = b"\x08\x01\x12\x02hi";
        fs::write(cap1.join("events.jsonl"), ev1).unwrap();
        fs::write(cap1.join("history.pb"), hist1).unwrap();
        fs::write(cap1.join("result.json"), b"{\"score\":42000}").unwrap();
        fs::write(cap1.join("audit.json"), b"{\"skip\":true}").unwrap();
        fs::write(cap2.join("events.jsonl"), b"{\"kind\":\"examInput\"}\n").unwrap();

        let arc_path = base.join("out.gkc");
        let stats = pack_directory(&src, &arc_path, &PackOptions::default(), |_, _, _, _| {}).unwrap();
        assert_eq!(stats.entries, 2);

        let arc = GkcArchive::open(&arc_path).unwrap();
        assert_eq!(arc.entries.len(), 2);
        let e1 = arc.entry("amao_12t_12345_deadbeef").unwrap();
        assert_eq!(e1.meta.character_id, "amao");
        assert_eq!(e1.meta.limit_turn, 12);
        assert_eq!(e1.meta.seed, 12345);
        assert_eq!(e1.meta.score, Some(42000));
        assert!(e1.meta.has_history);

        let b1 = arc.read_bundle("amao_12t_12345_deadbeef").unwrap();
        assert_eq!(b1.file("events.jsonl").unwrap(), ev1);
        assert_eq!(b1.file("history.pb").unwrap(), hist1);
        assert!(b1.file("audit.json").is_none());

        let unpack_dir = base.join("unpacked");
        let count = arc.unpack(&unpack_dir, None, 2).unwrap();
        assert_eq!(count, 2);
        assert_eq!(fs::read(unpack_dir.join("amao_12t_12345_deadbeef/events.jsonl")).unwrap(), ev1);
        assert_eq!(fs::read(unpack_dir.join("amao_12t_12345_deadbeef/history.pb")).unwrap(), hist1);

        let _ = fs::remove_dir_all(&base);
    }
}
