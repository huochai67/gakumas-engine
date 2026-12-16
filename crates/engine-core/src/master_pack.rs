//! Native MasterPack v2 (`.gkmp`): compile raw game master dumps (JSON or YAML)
//! into a single Zstd-compressed, SHA-256-verified binary pack directly in Rust.
//!
//! File layout (little-endian):
//!   [0..4]   magic            = b"GKMP"
//!   [4..8]   version          = 2u32
//!   [8..12]  flags            = 1u32 (bit 0 = zstd compressed)
//!   [12..16] uncompressed_len = u32
//!   [16..48] sha256           = [u8; 32] of uncompressed payload
//!   [48..]   payload          = zstd-compressed UTF-8 JSON object
use crate::{Master, R};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;

pub const MASTER_PACK_MAGIC: &[u8; 4] = b"GKMP";
pub const MASTER_PACK_VERSION: u32 = 2;
pub const FLAG_ZSTD: u32 = 1;
const HEADER_LEN: usize = 48;

pub const REQUIRED_TABLES: &[&str] = &[
    "ExamSetting",
    "ProduceCard",
    "ProduceExamEffect",
    "ProduceExamTrigger",
    "ProduceExamStatusEnchant",
    "ProduceCardStatusEnchant",
    "ProduceCardGrowEffect",
    "ProduceCardCustomize",
    "ProduceCardSearch",
    "ProduceCardPool",
    "ProduceItem",
    "ProduceItemEffect",
    "ProduceDrink",
    "ProduceDrinkEffect",
    "ProduceExamGimmickEffectGroup",
    "EffectGroup",
    "ProduceEffect",
    "ProduceExamAutoCardSelectEvaluation",
    "ProduceExamAutoTriggerEvaluation",
    "ProduceExamAutoPlayProduceCardEvaluation",
];

pub const OPTIONAL_TABLES: &[&str] = &[
    "ProduceExamAutoEvaluation",
    "ProduceExamAutoGrowEffectEvaluation",
    "ProduceExamAutoResourceEvaluation",
    "ProduceCustomizeItem",
    "Produce",
    "IdolCard",
    "SupportCard",
    "MemoryAbility",
    "ProduceSkill",
    "ProduceStepAuditionDifficulty",
    "ProduceExamBattleNpcGroup",
];

#[derive(Debug, Clone)]
pub struct MasterPackHeader {
    pub version: u32,
    pub flags: u32,
    pub uncompressed_len: u32,
    pub compressed_len: usize,
    pub sha256: [u8; 32],
}

impl MasterPackHeader {
    pub fn sha256_hex(&self) -> String {
        let mut out = String::with_capacity(64);
        for b in self.sha256 {
            use std::fmt::Write;
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }
}

pub fn default_rules_json() -> Value {
    let mut m = Map::with_capacity(52);
    for (k, v) in [
        ("turnStartDistribute", 3i64),
        ("examTurnEndRecoveryStamina", 2),
        ("examParameterBuffPermil", 1500),
        ("examParameterBuffMultiplePerTurnPermil", 100),
        ("examBlockAddDownPermil", 667),
        ("examConcentrationLessonValueMultiplePermil", 2000),
        ("examFullPowerLessonValueMultiplePermil", 3000),
        ("examConcentrationLessonValueMultiplePermil1", 2000),
        ("examConcentrationLessonValueMultiplePermil2", 2500),
        ("examPreservationLessonValueMultiplePermil1", 500),
        ("examPreservationLessonValueMultiplePermil2", 250),
        ("examOverPreservationLessonValueMultiplePermil", 0),
        ("overPreservationReleasePlayableValueAdd", 1),
        ("overPreservationReleaseBlockAdd", 5),
        ("overPreservationReleaseEnthusiastic", 10),
        ("fullPowerConsumeOnLeave", 10),
        ("fullPowerAutoEntry", 10),
        ("preservationReleasePlayableValueAdd1", 1),
        ("preservationReleasePlayableValueAdd2", 1),
        ("preservationReleaseBlockAdd1", 0),
        ("preservationReleaseBlockAdd2", 5),
        ("preservationReleaseEnthusiastic1", 5),
        ("preservationReleaseEnthusiastic2", 8),
        ("fullPowerPlayableValueAdd", 1),
        ("examStaminaConsumptionDownPermil", 500),
        ("examStaminaConsumptionAddPermil", 1000),
        ("examStaminaConsumptionDownAddPermil", 600),
        ("handLimit", 5),
        ("holdLimit", 2),
        ("examStaminaConsumptionAddDownPermil", 1250),
        ("examBuffConsumptionDownPermil", 500),
        ("examBuffConsumptionAddPermil", 1000),
        ("examConcentrationStaminaMultiplePermil1", 2000),
        ("examConcentrationStaminaMultiplePermil2", 2000),
        ("examPreservationStaminaMultiplePermil1", 500),
        ("examPreservationStaminaMultiplePermil2", 250),
        ("examOverPreservationStaminaMultiplePermil", 0),
        ("examStaminaReduceChange", 1),
        ("examGimmickParameterDebuffPermil", 667),
        ("examMetamorphoseBeforeTurnPermil", 500),
        ("examMetamorphoseBeforeBuffValueAdd", 1),
        ("examMetamorphoseBeforeParameterDownPermil", 250),
        ("examMetamorphoseAfterBuffValueReduce", 1),
        ("examMetamorphoseAfterParameterUpPermil", 250),
        ("examLessonValueMultipleDependReviewOrAggressiveMultiplePermil", 20),
        ("examLessonValueMultipleDependReviewOrAggressiveMaxPermil", 500),
    ] {
        m.insert(k.to_owned(), Value::from(v));
    }
    m.insert("examFullPowerPointReduceCancelDisable".into(), Value::Bool(true));
    m.insert("graveRecycle".into(), Value::Bool(true));
    m.insert("blockResetAtTurnEnd".into(), Value::Bool(false));
    m.insert("aggressiveResetAtTurnEnd".into(), Value::Bool(false));
    Value::Object(m)
}

fn is_description_key(key: &str) -> bool {
    let base = key.strip_suffix('_').unwrap_or(key);
    matches!(
        base,
        "description"
            | "Description"
            | "produceDescriptions"
            | "ProduceDescriptions"
            | "customizeProduceDescriptions"
            | "CustomizeProduceDescriptions"
            | "playProduceDescriptions"
            | "PlayProduceDescriptions"
            | "playEffectProduceDescriptions"
            | "PlayEffectProduceDescriptions"
            | "examMissionProduceDescriptions"
            | "ExamMissionProduceDescriptions"
    )
}

fn camel_alias(key: &str) -> Option<String> {
    if key.starts_with('_') {
        return None;
    }
    let raw = key.strip_suffix('_').unwrap_or(key);
    if raw.is_empty() {
        return None;
    }
    let mut chars = raw.chars();
    let first = chars.next()?;
    if first.is_ascii_uppercase() {
        let mut s = String::with_capacity(raw.len());
        s.push(first.to_ascii_lowercase());
        s.push_str(chars.as_str());
        Some(s)
    } else if raw.len() != key.len() {
        Some(raw.to_owned())
    } else {
        None
    }
}

fn effect_type_prefix(table: &str) -> Option<&'static str> {
    match table {
        "ProduceExamEffect" => Some("ProduceExamEffectType_"),
        "ProduceCardGrowEffect" => Some("ProduceCardGrowEffectType_"),
        "ProduceItemEffect" => Some("ProduceItemEffectType_"),
        "ProduceEffect" => Some("ProduceEffectType_"),
        _ => None,
    }
}

fn enum_prefix_for(key: &str) -> Option<&'static str> {
    match key {
        "phaseTypes" => Some("ProduceExamPhaseType_"),
        "lessonType" => Some("ProduceStepLessonType_"),
        "fieldStatusTypes" => Some("ProduceExamFieldStatusType_"),
        "fieldStatusCheckTypes" => Some("ProduceExamTriggerCheckType_"),
        _ => None,
    }
}

fn prefix_enum_value(v: &mut Value, prefix: &str) {
    match v {
        Value::String(s) => {
            if !s.is_empty() && !s.starts_with(prefix) {
                *s = format!("{prefix}{s}");
            }
        }
        Value::Array(items) => {
            for item in items {
                prefix_enum_value(item, prefix);
            }
        }
        _ => {}
    }
}

fn normalize_value(val: &mut Value, effect_prefix: Option<&str>) {
    match val {
        Value::Array(items) => {
            for item in items {
                normalize_value(item, effect_prefix);
            }
        }
        Value::Object(map) => {
            // Normalize children first.
            for child in map.values_mut() {
                normalize_value(child, effect_prefix);
            }
            // Allocate aliases only for fields that actually need them.
            let aliases: Vec<_> = map.iter().filter_map(|(key, child)| {
                let alias = camel_alias(key)?;
                (!map.contains_key(&alias) || map.get(&alias) == Some(&Value::Null))
                    .then(|| (alias, child.clone()))
            }).collect();
            map.extend(aliases);
            for (key, value) in map.iter_mut() {
                let prefix = if key == "effectType" { effect_prefix } else { enum_prefix_for(key) };
                if let Some(prefix) = prefix {
                    prefix_enum_value(value, prefix);
                }
            }
        }
        _ => {}
    }
}


fn prune_row(row: &mut Value, is_enchant: bool) {
    let Some(map) = row.as_object_mut() else {
        return;
    };
    let keys: Vec<String> = map
        .keys()
        .filter(|k| is_description_key(k))
        .cloned()
        .collect();
    for key in keys {
        if is_enchant && key == "produceDescriptions" {
            if let Some(Value::Array(items)) = map.get(&key) {
                let compact: Vec<Value> = items
                    .iter()
                    .filter_map(|d| {
                        d.get("text")
                            .and_then(Value::as_str)
                            .map(|t| serde_json::json!({ "text": t }))
                    })
                    .collect();
                map.insert(key, Value::Array(compact));
                continue;
            }
        }
        map.remove(&key);
    }
}

/// Detect whether `dir` contains a complete single-format (`yaml` or `json`) master set.
pub fn detect_source_format(dir: &Path) -> R<&'static str> {
    for fmt in ["yaml", "json"] {
        if REQUIRED_TABLES
            .iter()
            .all(|name| dir.join(format!("{name}.{fmt}")).is_file())
        {
            return Ok(fmt);
        }
    }
    let missing_yaml: Vec<&str> = REQUIRED_TABLES
        .iter()
        .copied()
        .filter(|n| !dir.join(format!("{n}.yaml")).is_file())
        .collect();
    let missing_json: Vec<&str> = REQUIRED_TABLES
        .iter()
        .copied()
        .filter(|n| !dir.join(format!("{n}.json")).is_file())
        .collect();
    Err(format!(
        "incomplete master source {}: missing yaml [{}]; missing json [{}]",
        dir.display(),
        missing_yaml.join(", "),
        missing_json.join(", ")
    ))
}

// A reference to a card has neither its lottery weight nor its upgrade level.
// Reject legacy bridge dumps instead of compiling an empty random search.
fn validate_card_pool(row: &Value) -> R<()> {
    let id = row["id"].as_str().unwrap_or("?");
    let entries = row["produceCardRatios"].as_array()
        .ok_or_else(|| format!("ProduceCardPool {id}: missing produceCardRatios"))?;
    for (i, ticket) in entries.iter().enumerate() {
        if ticket["ratio"].as_u64().is_none()
            || !["id", "produceCardId"].iter().any(|&key| {
                ticket[key].as_str().is_some_and(|s| !s.is_empty())
            })
        {
            return Err(format!("ProduceCardPool {id} ticket {i}: missing card ID or ratio; re-export master data"));
        }
    }
    Ok(())
}

fn load_table_file(
    dir: &Path,
    name: &str,
    fmt: &str,
    expected_version: &mut Option<String>,
) -> R<Vec<Value>> {
    let path = dir.join(format!("{name}.{fmt}"));
    let raw = fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut rows: Vec<Value> = if fmt == "yaml" {
        let parsed: Value =
            serde_yaml_ng::from_str(&raw).map_err(|e| format!("yaml {}: {e}", path.display()))?;
        match parsed {
            Value::Array(a) => a,
            Value::Null => Vec::new(),
            _ => return Err(format!("master table {name} must be a YAML sequence")),
        }
    } else {
        let doc: Value =
            serde_json::from_str(&raw).map_err(|e| format!("json {}: {e}", path.display()))?;
        match doc {
            Value::Array(a) => a,
            Value::Object(mut obj) => {
                if obj.get("error").is_some_and(|v| !v.is_null()) {
                    return Err(format!("master table {name} has dump error"));
                }
                let ver = obj
                    .get("masterHash")
                    .or_else(|| obj.get("masterVersion"))
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                if let Some(v) = ver {
                    if let Some(prev) = expected_version.as_deref() {
                        if prev != v {
                            return Err(format!(
                                "master table {name} revision {v} != expected {prev}"
                            ));
                        }
                    } else {
                        *expected_version = Some(v);
                    }
                }
                let count = obj.get("count").and_then(Value::as_u64);
                let data = obj
                    .remove("data")
                    .ok_or_else(|| format!("master table {name} object missing `data`"))?;
                let Value::Array(arr) = data else {
                    return Err(format!("master table {name}.data must be an array"));
                };
                if let Some(c) = count {
                    if c as usize != arr.len() {
                        return Err(format!(
                            "incomplete master table {name}: count={c}, actual={}",
                            arr.len()
                        ));
                    }
                }
                arr
            }
            _ => return Err(format!("master table {name} must be an array or dump object")),
        }
    };

    let ep = effect_type_prefix(name);
    let is_enchant = name == "ProduceExamStatusEnchant" || name == "ProduceCardStatusEnchant";
    for row in &mut rows {
        normalize_value(row, ep);
        if name == "ProduceCardPool" {
            validate_card_pool(row)?;
        }
        prune_row(row, is_enchant);
    }
    Ok(rows)
}

/// Compile a raw master directory (`gakumas-master/*.json` or `gakumasu-diff/*.yaml`)
/// into a `.gkmp` binary buffer (Zstd-compressed + SHA-256 verified).
pub fn build_pack_bytes(src_dir: &Path, zstd_level: i32) -> R<(Vec<u8>, MasterPackHeader)> {
    let fmt = detect_source_format(src_dir)?;
    let mut master_version: Option<String> = None;
    if fmt == "json" {
        let manifest_path = src_dir.join("manifest.json");
        if manifest_path.is_file() {
            let text = fs::read_to_string(&manifest_path)
                .map_err(|e| format!("read manifest.json: {e}"))?;
            let m: Value = serde_json::from_str(&text)
                .map_err(|e| format!("parse manifest.json: {e}"))?;
            master_version = m
                .get("masterHash")
                .or_else(|| m.get("masterVersion"))
                .and_then(Value::as_str)
                .map(str::to_owned);
            if let Some(files) = m.get("files").and_then(Value::as_array) {
                for entry in files {
                    let tbl = entry.get("table").and_then(Value::as_str).unwrap_or("");
                    if REQUIRED_TABLES.contains(&tbl)
                        && entry.get("error").is_some_and(|v| !v.is_null())
                    {
                        return Err(format!("manifest reports error for required table {tbl}"));
                    }
                }
            }
        }
    }

    let mut tables = Map::with_capacity(REQUIRED_TABLES.len() + OPTIONAL_TABLES.len());
    for &name in REQUIRED_TABLES {
        let rows = load_table_file(src_dir, name, fmt, &mut master_version)?;
        tables.insert(name.to_owned(), Value::Array(rows));
    }
    for &name in OPTIONAL_TABLES {
        if src_dir.join(format!("{name}.{fmt}")).is_file() {
            let rows = load_table_file(src_dir, name, fmt, &mut master_version)?;
            tables.insert(name.to_owned(), Value::Array(rows));
        }
    }

    let doc = serde_json::json!({
        "version": MASTER_PACK_VERSION,
        "masterVersion": master_version,
        "sourceFormat": fmt,
        "rules": default_rules_json(),
        "tables": Value::Object(tables),
    });
    let raw = serde_json::to_vec(&doc).map_err(|e| format!("serialize master pack: {e}"))?;
    let uncompressed_len = u32::try_from(raw.len())
        .map_err(|_| "master pack exceeds 4 GiB".to_owned())?;
    let sha256: [u8; 32] = Sha256::digest(&raw).into();
    let compressed = zstd::bulk::compress(&raw, zstd_level)
        .map_err(|e| format!("zstd compress master pack: {e}"))?;

    let mut out = Vec::with_capacity(HEADER_LEN + compressed.len());
    out.extend_from_slice(MASTER_PACK_MAGIC);
    out.extend_from_slice(&MASTER_PACK_VERSION.to_le_bytes());
    out.extend_from_slice(&FLAG_ZSTD.to_le_bytes());
    out.extend_from_slice(&uncompressed_len.to_le_bytes());
    out.extend_from_slice(&sha256);
    out.extend_from_slice(&compressed);

    let header = MasterPackHeader {
        version: MASTER_PACK_VERSION,
        flags: FLAG_ZSTD,
        uncompressed_len,
        compressed_len: compressed.len(),
        sha256,
    };
    Ok((out, header))
}

pub fn build_pack_file(src_dir: &Path, dst_path: &Path, zstd_level: i32) -> R<MasterPackHeader> {
    let (bytes, header) = build_pack_bytes(src_dir, zstd_level)?;
    // Validate the built pack actually loads cleanly into Master before writing.
    let _ = Master::from_bytes(&bytes)?;
    if let Some(parent) = dst_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    fs::write(dst_path, &bytes).map_err(|e| format!("write {}: {e}", dst_path.display()))?;
    Ok(header)
}

pub fn inspect_header(bytes: &[u8]) -> R<MasterPackHeader> {
    if bytes.len() < HEADER_LEN || &bytes[0..4] != MASTER_PACK_MAGIC {
        return Err("not a GKMP master pack".into());
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    let flags = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let uncompressed_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let mut sha256 = [0u8; 32];
    sha256.copy_from_slice(&bytes[16..48]);
    Ok(MasterPackHeader {
        version,
        flags,
        uncompressed_len,
        compressed_len: bytes.len() - HEADER_LEN,
        sha256,
    })
}

pub fn decode_pack_bytes(bytes: &[u8]) -> R<Vec<u8>> {
    let hdr = inspect_header(bytes)?;
    if hdr.version != MASTER_PACK_VERSION {
        return Err(format!("unsupported GKMP version {}", hdr.version));
    }
    let payload = &bytes[HEADER_LEN..];
    let raw = if (hdr.flags & FLAG_ZSTD) != 0 {
        zstd::bulk::decompress(payload, hdr.uncompressed_len as usize)
            .map_err(|e| format!("zstd decompress GKMP: {e}"))?
    } else {
        payload.to_vec()
    };
    if raw.len() != hdr.uncompressed_len as usize {
        return Err(format!(
            "GKMP length mismatch: got {}, expected {}",
            raw.len(),
            hdr.uncompressed_len
        ));
    }
    let actual: [u8; 32] = Sha256::digest(&raw).into();
    if actual != hdr.sha256 {
        return Err("GKMP sha256 checksum mismatch".into());
    }
    Ok(raw)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{data, Engine};
    use std::sync::{atomic::{AtomicUsize, Ordering}, Arc};

    #[test]
    fn pool_dump_requires_weighted_forms_not_card_refs() {
        let mut pool = serde_json::json!({
            "Id": "ssr", "ProduceCardRatios": [{"__ref":"skill"}]
        });
        normalize_value(&mut pool, None);
        assert!(validate_card_pool(&pool).unwrap_err().contains("ssr"));
        let mut pool = serde_json::json!({
            "Id": "ssr", "ProduceCardRatios": [
                {"Id":"skill","UpgradeCount":1,"Ratio":2},
                {"Id":"base","Ratio":25}
            ]
        });
        normalize_value(&mut pool, None);
        validate_card_pool(&pool).unwrap();
        assert_eq!(pool["produceCardRatios"][0]["upgradeCount"], 1);
        assert_eq!(pool["produceCardRatios"][1]["ratio"], 25);
    }

    #[test]
    fn source_spellings_preserve_negated_trigger_semantics() {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        struct Scratch(std::path::PathBuf);
        impl Drop for Scratch {
            fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
        }
        let dir = Scratch(std::env::temp_dir().join(format!("gkmp_enums_{}_{}",
            std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed))));
        fs::create_dir(&dir.0).unwrap();
        for &table in REQUIRED_TABLES {
            fs::write(dir.0.join(format!("{table}.json")), b"[]").unwrap();
        }
        let variants = [
            serde_json::json!({"id":"negated","phaseTypes":["ExamStartTurn"],"lessonType":"LessonVocal",
                "fieldStatusTypes":["Stamina"],"fieldStatusValues":[10],"fieldStatusCheckTypes":["Not"]}),
            serde_json::json!({"Id":"negated","PhaseTypes":["ExamStartTurn"],"LessonType":"LessonVocal",
                "FieldStatusTypes":["Stamina"],"FieldStatusValues":[10],"FieldStatusCheckTypes":["Not"]}),
            serde_json::json!({"id":"negated","phaseTypes":["ProduceExamPhaseType_ExamStartTurn"],
                "lessonType":"ProduceStepLessonType_LessonVocal","fieldStatusTypes":["ProduceExamFieldStatusType_Stamina"],
                "fieldStatusValues":[10],"fieldStatusCheckTypes":["ProduceExamTriggerCheckType_Not"]}),
        ];
        for row in variants {
            fs::write(dir.0.join("ProduceExamTrigger.json"), serde_json::to_vec(&vec![row]).unwrap()).unwrap();
            let (bytes, _) = build_pack_bytes(&dir.0, 1).unwrap();
            let master = Arc::new(Master::from_bytes(&bytes).unwrap());
            let trigger = master.trigger("negated").clone();
            let mut engine = Engine::empty(master, &mut data!({}));
            engine.stamina = 5;
            assert_eq!(engine.trigger_condition_met(&trigger, None), Ok(true));
            engine.stamina = 20;
            assert_eq!(engine.trigger_condition_met(&trigger, None), Ok(false));
        }
    }
}
