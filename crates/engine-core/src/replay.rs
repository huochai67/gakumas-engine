use crate::context::MoveTargets;
use crate::*;
use std::collections::HashMap;
use std::fmt;

// An action owns only a tag and an end offset; all recorded Select indexes
// live in one buffer. Forking a replay copies the cursor, never the recording.
#[derive(Clone, Default)]
pub(crate) enum History {
    #[default]
    Absent,
    NotAnArray,
    Actions(Arc<Actions>),
}
pub(crate) struct Actions {
    rows: Box<[(Tag, usize)]>,
    indexes: Box<[usize]>,
}
enum Tag {
    Number(i64),
    Other(Cell),
}
impl fmt::Display for Tag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Number(i) => i.fmt(f),
            Self::Other(v) => v.fmt(f),
        }
    }
}
impl History {
    pub(crate) fn capture(input: &Cell) -> Self {
        let Some(actions) = input.as_array() else {
            return if input.is_null() {
                Self::Absent
            } else {
                Self::NotAnArray
            };
        };
        let mut indexes = Vec::new();
        let rows = actions
            .iter()
            .map(|action| {
                let ty = &action["type"];
                let tag = ty
                    .as_i64()
                    .map_or_else(|| Tag::Other(ty.clone()), Tag::Number);
                indexes.extend(
                    arr(&action["indexes"])
                        .iter()
                        // Preserve malformed indexes as out-of-range entries so
                        // Select validation rejects them instead of dropping them.
                        .map(|v| v.as_u64().and_then(|n| usize::try_from(n).ok()).unwrap_or(usize::MAX)),
                );
                (tag, indexes.len())
            })
            .collect();
        Self::Actions(Arc::new(Actions {
            rows,
            indexes: indexes.into_boxed_slice(),
        }))
    }
    pub(crate) fn is_null(&self) -> bool {
        matches!(self, Self::Absent)
    }
    pub(crate) fn recorded(&self) -> bool {
        matches!(self, Self::Actions(_))
    }
    pub(crate) fn get_row(&self, cursor: usize) -> Option<(Option<i64>, &[usize])> {
        match self {
            Self::Actions(actions) => actions.rows.get(cursor).map(|(tag, end)| {
                let start = cursor.checked_sub(1).map_or(0, |i| actions.rows[i].1);
                let num = match tag {
                    Tag::Number(n) => Some(*n),
                    Tag::Other(_) => None,
                };
                (num, &actions.indexes[start..*end])
            }),
            _ => None,
        }
    }
    pub(crate) fn tag_display(&self, cursor: usize) -> String {
        match self {
            Self::Actions(actions) => actions
                .rows
                .get(cursor)
                .map_or_else(|| "null".to_owned(), |(tag, _)| tag.to_string()),
            _ => "null".to_owned(),
        }
    }
}
impl Engine {
    pub(crate) fn consume_history(&mut self, expected: i32) -> R<&[usize]> {
        let cursor = self.x.native_history_cursor as usize;
        let row = match &self.x.history_actions {
            History::Actions(actions) => actions.rows.get(cursor).map(|(tag, end)| {
                let start = cursor.checked_sub(1).map_or(0, |i| actions.rows[i].1);
                (tag, &actions.indexes[start..*end])
            }),
            _ => None,
        };
        if !self.x.native_history_ended {
            if let Some((Tag::Number(n), indexes)) = row {
                if *n == i64::from(expected) {
                    self.x.native_history_cursor = self.x.native_history_cursor.wrapping_add(1);
                    return Ok(indexes);
                }
            }
        }
        self.x.native_history_ended = true;
        if expected == 4 {
            return Ok(&[]);
        }
        let actual = row.map_or_else(|| "null".to_owned(), |(tag, _)| tag.to_string());
        Err(format!(
            "native replay action {cursor}: expected {expected}, got {actual}"
        ))
    }
}

// A command can supply a new table. Absence disables overrides; a missing
// ordinal in a supplied table means an explicitly empty selection.
#[derive(Clone, Default)]
pub(crate) struct ChoicesByPlay(Option<Arc<HashMap<(i32, usize), Option<MoveTargets>>>>);
impl ChoicesByPlay {
    pub(crate) fn capture(input: &Cell) -> Self {
        Self(input.as_object().map(|fields| {
            Arc::new(
                fields
                    .iter()
                    .filter_map(|(key, value)| {
                        let (t, i) = key.split_once(':')?;
                        let turn = t.parse::<i32>().ok()?;
                        let ordinal = i.parse::<usize>().ok()?;
                        (key == format!("{turn}:{ordinal}"))
                            .then(|| ((turn, ordinal), MoveTargets::capture(value)))
                    })
                    .collect(),
            )
        }))
    }
    pub(crate) fn enabled(&self) -> bool {
        self.0.is_some()
    }
    pub(crate) fn targets(&self, turn: i32, ordinal: usize) -> Option<MoveTargets> {
        self.0
            .as_ref()?
            .get(&(turn, ordinal))
            .cloned()
            .unwrap_or_else(|| Some(MoveTargets::default()))
    }
}

/// Keep malformed-command diagnostics on the wire boundary. Successful commands
/// decode indexes without a serialize/parse round trip or copying the input tree.
pub(crate) fn selects(input: &Cell) -> R<Vec<Vec<usize>>> {
    #[cold]
    fn invalid(input: &Cell, index: bool) -> String {
        use serde::de::Unexpected;
        let actual = match input {
            Cell::Null => Unexpected::Other("null"),
            Cell::Bool(b) => Unexpected::Bool(*b),
            Cell::String(s) => Unexpected::Str(s),
            Cell::Object(_) => Unexpected::Map,
            Cell::Array(_) => Unexpected::Seq,
            Cell::Number(n) => {
                if let Some(u) = n.as_u64() {
                    Unexpected::Unsigned(u)
                } else if let Some(i) = n.as_i64() {
                    Unexpected::Signed(i)
                } else {
                    Unexpected::Float(n.as_f64().unwrap())
                }
            }
        };
        let reason = if index && matches!(actual, Unexpected::Unsigned(_) | Unexpected::Signed(_)) {
            "value"
        } else {
            "type"
        };
        let expected = if index { "usize" } else { "a sequence" };
        format!("invalid selects: invalid {reason}: {actual}, expected {expected}")
    }
    let rows = input.as_array().ok_or_else(|| invalid(input, false))?;
    rows.iter()
        .map(|row| {
            let indexes = row.as_array().ok_or_else(|| invalid(row, false))?;
            indexes
                .iter()
                .map(|v| {
                    v.as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .ok_or_else(|| invalid(v, true))
                })
                .collect()
        })
        .collect()
}
