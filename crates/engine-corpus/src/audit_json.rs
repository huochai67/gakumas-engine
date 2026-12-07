//! Intern repeated top-level checkpoint fields while decoding an audit. Adjacent native commands
//! usually report byte-identical card pools and status lists. Keep *every* checkpoint, including
//! diagnostic phases: they carry opening chronology and can be the first sighting of a new GUID.
use engine_core::R;
use serde::de::IgnoredAny;
use serde_json::Value;

const FIELDS: [&str; 6] = ["hand", "deck", "grave", "lost", "hold", "statusEffects"];

// Private representation: these six fields (even nulls and ill-typed values) are indices only
// in checkpoint objects returned by parse(). Other events and the public capture API are ordinary
// serde_json Values. No capture-supplied integer is ever interpreted as an unchecked handle.
pub(crate) struct CheckpointFields(Vec<Value>);

impl CheckpointFields {
    pub(crate) const PLAIN: Self = Self(Vec::new());

    pub(crate) fn get<'a>(&'a self, cp: &'a Value, field: &str) -> Option<&'a Value> {
        let value = cp.get(field)?;
        Some(if self.0.is_empty() { value } else { &self.0[value.as_u64().unwrap() as usize] })
    }
}

#[derive(Default)]
struct Decoder<'a> {
    // Only compare with the most recent spelling of each field: bounded lookup, no hashing of
    // megabytes, and a byte-for-byte comparison (not a digest) before reusing a validated value.
    last: [Option<(&'a str, usize)>; FIELDS.len()],
    values: Vec<Value>,
    scratch: String,
}

// Locate top-level fields; serde_json, not a substring search, determines JSON token boundaries.
// Defer uncommon shapes (escaped keys, duplicate pool fields, non-objects) to the normal parser.
// Only a complete, previously validated object/array can be substituted. ALL other bytes go
// through Value deserialization at their original nesting depth, including unknown fields.
#[derive(Default)]
struct Projection<'a> {
    raw: [Option<&'a str>; FIELDS.len()],
    shared: [Option<usize>; FIELDS.len()],
}

fn whitespace(s: &str) -> &str {
    s.trim_start_matches([' ', '\t', '\n', '\r'])
}

impl<'a> Decoder<'a> {
    fn project(&mut self, line: &'a str) -> Option<Projection<'a>> {
        let mut rest = whitespace(line.strip_prefix('{')?);
        let mut projection = Projection::default();
        let mut tail = line;
        self.scratch.clear();
        while !rest.starts_with('}') {
            // The ordinary parser handles escaped keys. Plain keys can be borrowed directly;
            // they stay in its validating input, including any illegal control characters.
            let (name, after) = rest.strip_prefix('"')?.split_once('"')?;
            if name.contains('\\') {
                return None;
            }
            let slot = FIELDS.iter().position(|&field| field == name);
            rest = whitespace(whitespace(after).strip_prefix(':')?);
            let mut hit = None;
            if let Some(i) = slot {
                if projection.raw[i].is_some() {
                    return None;
                }
                hit = self.last[i].filter(|(raw, _)| rest.starts_with(raw));
            }
            let len = if let Some((raw, id)) = hit {
                self.scratch.push_str(&tail[..tail.len() - rest.len()]);
                self.scratch.push_str("null");
                tail = &rest[raw.len()..];
                projection.shared[slot?] = Some(id);
                raw.len()
            } else {
                let mut value = serde_json::Deserializer::from_str(rest).into_iter::<IgnoredAny>();
                value.next()?.ok()?;
                value.byte_offset()
            };
            if let Some(i) = slot {
                projection.raw[i] = Some(&rest[..len]);
            }
            rest = whitespace(&rest[len..]);
            if rest.starts_with('}') {
                break;
            }
            rest = whitespace(rest.strip_prefix(',')?);
        }
        if !self.scratch.is_empty() {
            self.scratch.push_str(tail);
        }
        Some(projection)
    }

    fn event(&mut self, line: &'a str) -> serde_json::Result<Value> {
        let p = self.project(line);
        let mut event: Value = if p.is_some() && !self.scratch.is_empty() {
            // On failure, diagnose the original line, preserving public error positions.
            serde_json::from_str(&self.scratch).or_else(|_| serde_json::from_str(line))?
        } else {
            serde_json::from_str(line)?
        };
        let checkpoint = event.get("kind").and_then(Value::as_str) == Some("examCheckpoint");
        if checkpoint || p.as_ref().is_some_and(|p| p.shared.iter().any(Option::is_some)) {
            for (i, name) in FIELDS.iter().enumerate() {
                let Some(value) = event.get_mut(*name) else { continue };
                let shared = p.as_ref().and_then(|p| p.shared[i]);
                if checkpoint {
                    let index = shared.unwrap_or_else(|| {
                        let index = self.values.len();
                        self.values.push(value.take());
                        if let Some(raw) = p.as_ref().and_then(|p| p.raw[i])
                            .filter(|r| r.starts_with(['[', '{']))
                        {
                            self.last[i] = Some((raw, index));
                        }
                        index
                    });
                    *value = Value::from(index);
                } else if let Some(index) = shared {
                    *value = self.values[index].clone();
                }
            }
        }
        Ok(event)
    }
}

pub(crate) fn parse(bytes: &[u8]) -> R<(Vec<Value>, CheckpointFields)> {
    let mut decoder = Decoder::default();
    let events = crate::capture::parse_lines(bytes, |line| decoder.event(line))?;
    Ok((events, CheckpointFields(decoder.values)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::{native_created_with, parse_events_jsonl, take_exams};

    #[test]
    fn shared_checkpoint_fields_preserve_all_events_and_last_keys() {
        let input = br#"
{"kind":"examCheckpoint","deck":[{"id":"x","guid":"a"}],"phase":"post-setup","lost":null}
{"deck":[{"id":"x","guid":"a"}],"phase":"diagnostic","kind":"examCheckpoint","lost":42,"hand":[1],"h\u0061nd":false}
{"kind":"battleLog","deck":[{"id":"x","guid":"a"}],"statusEffects":{"unknown":[{}]}}
{"kind":"battleLog","kind":"examCheckpoint","deck":[{"id":"y","guid":"a"}],"isReplay":false}
null
[]
"#;
        let expected = parse_events_jsonl(input).unwrap();
        let (mut actual, fields) = parse(input).unwrap();
        for event in &mut actual {
            if event.get("kind").and_then(Value::as_str) == Some("examCheckpoint") {
                for name in FIELDS {
                    if let Some(v) = fields.get(event, name).cloned() {
                        event[name] = v;
                    }
                }
            }
        }
        assert_eq!(actual, expected);
    }

    #[test]
    fn native_identity_in_diagnostic_checkpoint_is_not_skipped() {
        let mut lines = String::from(
            r#"{"kind":"examInput","examId":"e","exam":{"deck":[]}}
{"kind":"setUpExam","examId":"e","sequenceId":"s"}
{"kind":"examCheckpoint","examId":"e","sequenceId":"s","seq":1,"currentTurn":1,"statePhase":"MainStart","deck":[]}
{"kind":"examCheckpoint","examId":"e","sequenceId":"s","seq":2,"phase":"diagnostic","deck":[{"id":"x","guid":"created","upgradeCount":2}]}
{"kind":"examCheckpoint","examId":"e","sequenceId":"s","seq":3,"phase":"play-command-post-pop","deck":[{"id":"x","guid":"created","upgradeCount":2}]}
"#,
        );
        let identities = |text: &str| {
            let (events, fields) = parse(text.as_bytes())?;
            native_created_with(&take_exams(events)[0], "s", &fields)
        };
        assert_eq!(identities(&lines).unwrap(), vec![
            serde_json::json!({"id":"x","guid":"created","firstSeq":2,"upgradeCount":2}),
        ]);
        lines.push_str(r#"{"kind":"examCheckpoint","examId":"e","sequenceId":"s","seq":4,"phase":"diagnostic","deck":[{"id":"y","guid":"created"}]}"#);
        assert_eq!(identities(&lines).unwrap_err(), "native-created identity conflict on GUID created: x vs y");
    }

    #[test]
    fn shared_checkpoint_fields_reject_corrupt_or_too_deep_evidence() {
        let deep = format!("{{\"hand\":{}0{}}}", "[".repeat(127), "]".repeat(127));
        for bad in [
            r#"{"kind":"examCheckpoint","statusEffects":["\uDEAD"]}"#,
            r#"{"kind":"ignored","lost":[1e999],"lost":[]}"#,
            r#"{"deck":[{},]}"#,
            r#"{"hand":[]} garbage"#,
            deep.as_str(),
        ] {
            let input = format!("{{\"kind\":\"examCheckpoint\",\"hand\":[]}}\n\n{bad}");
            let expected = parse_events_jsonl(input.as_bytes()).unwrap_err();
            assert_eq!(parse(input.as_bytes()).err().unwrap(), expected);
        }
    }
}
