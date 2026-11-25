//! Pure-Rust ProduceHistory protobuf decoder (`history.pb`).
//! Decodes only the wire fields on the path to `ExamContestPlayer.ExamActions`.
use engine_core::R;
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistoryAction {
    pub action_type: i32,
    pub indexes: Vec<usize>,
}

enum FieldVal<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
}

fn read_varint(buf: &[u8], off: &mut usize) -> R<u64> {
    let mut val = 0u64;
    for shift in (0..70).step_by(7) {
        if *off >= buf.len() {
            return Err("truncated replay protobuf varint".into());
        }
        let byte = buf[*off];
        *off += 1;
        val |= u64::from(byte & 0x7f) << shift;
        if (byte & 0x80) == 0 {
            return Ok(val);
        }
    }
    Err("invalid replay protobuf varint".into())
}

fn decode_fields(buf: &[u8]) -> R<HashMap<u32, Vec<FieldVal<'_>>>> {
    let mut out: HashMap<u32, Vec<FieldVal<'_>>> = HashMap::new();
    let mut off = 0usize;
    while off < buf.len() {
        let tag = read_varint(buf, &mut off)?;
        let number = (tag >> 3) as u32;
        let wire = (tag & 7) as u8;
        if number == 0 {
            return Err("invalid replay protobuf field number 0".into());
        }
        match wire {
            0 => {
                let v = read_varint(buf, &mut off)?;
                out.entry(number).or_default().push(FieldVal::Varint(v));
            }
            2 => {
                let len = read_varint(buf, &mut off)? as usize;
                let end = off.checked_add(len).ok_or("protobuf length overflow")?;
                if end > buf.len() {
                    return Err("truncated replay protobuf field".into());
                }
                out.entry(number)
                    .or_default()
                    .push(FieldVal::Bytes(&buf[off..end]));
                off = end;
            }
            1 => {
                off = off.checked_add(8).ok_or("protobuf fixed64 overflow")?;
                if off > buf.len() {
                    return Err("truncated replay protobuf fixed64".into());
                }
            }
            5 => {
                off = off.checked_add(4).ok_or("protobuf fixed32 overflow")?;
                if off > buf.len() {
                    return Err("truncated replay protobuf fixed32".into());
                }
            }
            _ => return Err(format!("unsupported replay protobuf wire type {wire}")),
        }
    }
    Ok(out)
}

fn first_varint(map: &HashMap<u32, Vec<FieldVal<'_>>>, field: u32) -> Option<u64> {
    map.get(&field)?.first().and_then(|v| match v {
        FieldVal::Varint(n) => Some(*n),
        _ => None,
    })
}

fn first_bytes<'a>(map: &'a HashMap<u32, Vec<FieldVal<'a>>>, field: u32) -> Option<&'a [u8]> {
    map.get(&field)?.first().and_then(|v| match v {
        FieldVal::Bytes(b) => Some(*b),
        _ => None,
    })
}

fn decode_indexes(vals: Option<&Vec<FieldVal<'_>>>) -> R<Vec<usize>> {
    let mut out = Vec::new();
    let Some(vals) = vals else {
        return Ok(out);
    };
    for v in vals {
        match v {
            FieldVal::Varint(n) => out.push(*n as usize),
            FieldVal::Bytes(packed) => {
                let mut off = 0usize;
                while off < packed.len() {
                    out.push(read_varint(packed, &mut off)? as usize);
                }
            }
        }
    }
    Ok(out)
}

/// Decode `ExamContestPlayer.ExamActions` from `history.pb` + `source.json` audition index.
pub fn decode_history_actions(
    history_pb: &[u8],
    audition_index: usize,
    limit_turn: i32,
    seed: u32,
    character_id: &str,
) -> R<Vec<HistoryAction>> {
    let history = decode_fields(history_pb)?;
    let auditions = history
        .get(&12)
        .ok_or("replay history has no auditions (field 12)")?;
    let FieldVal::Bytes(audition_bytes) = auditions
        .get(audition_index)
        .ok_or("replay history audition index out of bounds")?
    else {
        return Err("replay history audition is not length-delimited".into());
    };
    let audition = decode_fields(audition_bytes)?;
    let situation_bytes =
        first_bytes(&audition, 99).ok_or("replay history has no contest situation (field 99)")?;
    let situation = decode_fields(situation_bytes)?;

    let mut matching = Vec::new();
    if let Some(stages) = situation.get(&14) {
        for stage in stages {
            let FieldVal::Bytes(stage_bytes) = stage else {
                continue;
            };
            let stage_map = decode_fields(stage_bytes)?;
            let Some(sections) = stage_map.get(&10) else {
                continue;
            };
            for section in sections {
                let FieldVal::Bytes(section_bytes) = section else {
                    continue;
                };
                let sec = decode_fields(section_bytes)?;
                let Some(player_bytes) = first_bytes(&sec, 3) else {
                    continue;
                };
                if first_varint(&sec, 1).unwrap_or(0) as i32 != limit_turn {
                    continue;
                }
                let player = decode_fields(player_bytes)?;
                let p_seed = first_varint(&player, 1).unwrap_or(0) as u32;
                let p_char = first_bytes(&player, 10)
                    .and_then(|b| std::str::from_utf8(b).ok())
                    .unwrap_or("");
                if p_seed != seed || p_char != character_id {
                    continue;
                }
                let mut actions = Vec::new();
                if let Some(raw_actions) = player.get(&100) {
                    for raw_a in raw_actions {
                        let FieldVal::Bytes(ab) = raw_a else {
                            continue;
                        };
                        let amap = decode_fields(ab)?;
                        let action_type = first_varint(&amap, 1).unwrap_or(0) as i32;
                        let indexes = decode_indexes(amap.get(&2))?;
                        actions.push(HistoryAction {
                            action_type,
                            indexes,
                        });
                    }
                }
                matching.push(actions);
            }
        }
    }
    if matching.len() != 1 {
        return Err(format!(
            "replay history matched {} exam action lists (expected 1)",
            matching.len()
        ));
    }
    Ok(matching.pop().unwrap())
}
