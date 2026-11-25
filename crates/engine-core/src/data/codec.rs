use super::{Cell, Fields, LayoutPool, LiteralLayout};
use serde::de::{DeserializeSeed, Error, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::borrow::Cow;
use std::fmt;

impl Serialize for Fields {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_map(self)
    }
}
impl Serialize for Cell {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Null => serializer.serialize_unit(),
            Self::Bool(b) => serializer.serialize_bool(*b),
            Self::Number(n) => n.serialize(serializer),
            Self::String(s) => serializer.serialize_str(s),
            Self::Array(a) => a.as_slice().serialize(serializer),
            Self::Object(o) => o.serialize(serializer),
        }
    }
}

// The wire may be reordered, contain duplicate properties, or escape a key.
// Borrow names directly from the input where possible. Recycle scratch by depth
// and remember the placement of the previous row; homogeneous tables need no
// per-row key allocations, sorting, layout hashing, or schema registry locks.
#[derive(Default)]
struct MapScratch<'de> {
    fields: Vec<(Cow<'de, str>, Cell)>,
    last: Option<LiteralLayout>,
}
#[derive(Default)]
struct Decoder<'de> {
    shapes: LayoutPool,
    scratch: Vec<MapScratch<'de>>,
}
struct ReadCell<'a, 'de> {
    decoder: &'a mut Decoder<'de>,
    depth: usize,
}
impl<'de> DeserializeSeed<'de> for ReadCell<'_, 'de> {
    type Value = Cell;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Cell, D::Error> {
        d.deserialize_any(self)
    }
}
impl<'de> Visitor<'de> for ReadCell<'_, 'de> {
    type Value = Cell;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON scalar, array or object")
    }
    fn visit_unit<E: Error>(self) -> Result<Cell, E> {
        Ok(Cell::Null)
    }
    fn visit_none<E: Error>(self) -> Result<Cell, E> {
        Ok(Cell::Null)
    }
    fn visit_bool<E: Error>(self, b: bool) -> Result<Cell, E> {
        Ok(Cell::Bool(b))
    }
    fn visit_i64<E: Error>(self, i: i64) -> Result<Cell, E> {
        Ok(Cell::from(i))
    }
    fn visit_u64<E: Error>(self, i: u64) -> Result<Cell, E> {
        Ok(Cell::from(i))
    }
    fn visit_f64<E: Error>(self, f: f64) -> Result<Cell, E> {
        Ok(serde_json::Number::from_f64(f).map_or(Cell::Null, Cell::Number))
    }
    fn visit_str<E: Error>(self, s: &str) -> Result<Cell, E> {
        Ok(Cell::from(s))
    }
    fn visit_string<E: Error>(self, s: String) -> Result<Cell, E> {
        Ok(Cell::from(s))
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Cell, A::Error> {
        let mut values = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(4096));
        while let Some(v) = seq.next_element_seed(ReadCell {
            decoder: self.decoder,
            depth: self.depth,
        })? {
            values.push(v);
        }
        Ok(Cell::array(values))
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Cell, A::Error> {
        if self.depth == self.decoder.scratch.len() {
            self.decoder.scratch.push(MapScratch::default());
        }
        let mut scratch = std::mem::take(&mut self.decoder.scratch[self.depth]);
        while let Some(key) = map.next_key_seed(ReadKey)? {
            let value = map.next_value_seed(ReadCell {
                decoder: self.decoder,
                depth: self.depth + 1,
            })?;
            scratch.fields.push((key, value));
        }
        let entries = &mut scratch.fields;
        let row = if entries.is_empty() {
            Fields::new()
        } else {
            let same = scratch.last.as_ref().is_some_and(|last| {
                last.source.len() == entries.len()
                    && last
                        .layout
                        .0
                        .iter()
                        .zip(&last.source)
                        .all(|(key, &i)| key.as_ref() == entries[i].0.as_ref())
            });
            if !same {
                scratch.last = Some(LiteralLayout::new(
                    entries.len(),
                    |i| entries[i].0.as_ref(),
                    Some(&mut self.decoder.shapes),
                ));
            }
            let row = scratch.last.as_ref().unwrap().row(|i| entries[i].1.take());
            // A duplicate discards a source slot. Such a plan must not index a
            // later (shorter) row as though it had one input per retained slot.
            if row.len() != entries.len() {
                scratch.last = None;
            }
            entries.clear();
            row
        };
        self.decoder.scratch[self.depth] = scratch;
        Ok(Cell::Object(row))
    }
}
struct ReadKey;
impl<'de> DeserializeSeed<'de> for ReadKey {
    type Value = Cow<'de, str>;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_str(self)
    }
}
impl<'de> Visitor<'de> for ReadKey {
    type Value = Cow<'de, str>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an object key")
    }
    fn visit_borrowed_str<E: Error>(self, s: &'de str) -> Result<Self::Value, E> {
        Ok(Cow::Borrowed(s))
    }
    fn visit_str<E: Error>(self, s: &str) -> Result<Self::Value, E> {
        Ok(Cow::Owned(s.into()))
    }
    fn visit_string<E: Error>(self, s: String) -> Result<Self::Value, E> {
        Ok(Cow::Owned(s))
    }
}
impl<'de> Deserialize<'de> for Cell {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        ReadCell {
            decoder: &mut Decoder::default(),
            depth: 0,
        }
        .deserialize(d)
    }
}
impl<'de> Deserialize<'de> for Fields {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        match d.deserialize_map(ReadCell {
            decoder: &mut Decoder::default(),
            depth: 0,
        })? {
            Cell::Object(fields) => Ok(fields),
            _ => Err(D::Error::custom("expected an object")),
        }
    }
}
