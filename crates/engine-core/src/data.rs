//! Lossless heterogeneous operands and wire records. A row owns slots, not keys;
//! branches share the entire row until a write. Object order is lexical, including
//! after insertion/removal, so equality, hashing and wire order agree across layouts.
use serde_json::Number;
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::ops::{Index, IndexMut};
use std::sync::{Arc, LazyLock, Weak};

mod codec;

#[derive(Clone, Default, Debug, Eq, PartialEq, Hash)]
pub enum Cell {
    #[default]
    Null,
    Bool(bool),
    Number(Number),
    String(Arc<str>),
    Array(Arc<Vec<Cell>>),
    Object(Fields),
}

#[derive(Debug, Eq)]
struct Layout(Box<[Arc<str>]>, Box<[u8]>);

// The index is derived. Object identity and hashes depend only on the ordered names.
impl PartialEq for Layout {
    fn eq(&self, other: &Self) -> bool { self.0 == other.0 }
}
impl Hash for Layout {
    fn hash<H: Hasher>(&self, state: &mut H) { self.0.hash(state); }
}

impl Layout {
    fn new(keys: Box<[Arc<str>]>) -> Self {
        if !(8..=253).contains(&keys.len()) { return Self(keys, Box::default()); }
        let longest = keys.iter().map(|k| k.len()).max().unwrap();
        if longest > 63 || keys.len() + longest + 2 > 255 { return Self(keys, Box::default()); }

        // One array per shared shape. First come absolute bucket boundaries, then
        // lexical slot numbers; the first boundary is also the size of the header.
        let header = longest + 2;
        let mut index = vec![0u8; header + keys.len()].into_boxed_slice();
        let mut next = [0u8; 64];
        for k in &keys { next[k.len()] += 1; }
        let mut at = header as u8;
        for len in 0..=longest {
            let count = next[len];
            index[len] = at;
            next[len] = at;
            at += count;
        }
        index[longest + 1] = at;
        for (slot, k) in keys.iter().enumerate() {
            let cursor = &mut next[k.len()];
            index[usize::from(*cursor)] = slot as u8;
            *cursor += 1;
        }
        Self(keys, index)
    }

    #[inline]
    fn read_slot(&self, key: &str) -> Option<usize> {
        let Some(&header) = self.1.first() else { return self.find(key).ok(); };
        let len = key.len();
        if len >= usize::from(header) - 1 { return None; }
        let start = usize::from(self.1[len]);
        let end = usize::from(self.1[len + 1]);
        if end - start > 4 { return self.find(key).ok(); }
        self.1[start..end].iter().copied().map(usize::from).find(|&i| self.0[i].as_ref() == key)
    }

    #[inline]
    fn find(&self, key: &str) -> Result<usize, usize> {
        self.0.binary_search_by(|k| k.as_ref().cmp(key))
    }
}

type LayoutPool = HashMap<u64, Vec<Weak<Layout>>>;

// Don't keep caller-supplied field names alive. Decoders also have an index scoped
// to a single document; that index isn't evicted halfway through large master packs.
thread_local! {
    static RECENT: RefCell<HashMap<u64, Weak<Layout>>> = RefCell::new(HashMap::new());
}

fn intern<'a>(
    keys: impl Iterator<Item = &'a str> + Clone,
    local: Option<&mut LayoutPool>,
    make_keys: impl FnOnce() -> Box<[Arc<str>]>,
) -> Arc<Layout> {
    fn find<'a>(
        bucket: &[Weak<Layout>],
        keys: impl Iterator<Item = &'a str> + Clone,
    ) -> Option<Arc<Layout>> {
        bucket
            .iter()
            .filter_map(Weak::upgrade)
            .find(|layout| layout.0.iter().map(AsRef::as_ref).eq(keys.clone()))
    }
    let mut hash = DefaultHasher::new();
    for k in keys.clone() {
        k.hash(&mut hash);
    }
    let hash = hash.finish();
    if let Some(bucket) = local.as_deref().and_then(|p| p.get(&hash)) {
        if let Some(layout) = find(bucket, keys.clone()) {
            return layout;
        }
    }
    let layout = RECENT.with(|pool| {
        let mut pool = pool.borrow_mut();
        if let Some(shape) = pool.get(&hash).and_then(Weak::upgrade) {
            if shape.0.iter().map(AsRef::as_ref).eq(keys.clone()) {
                return shape;
            }
        }
        if pool.len() >= 256 {
            pool.clear();
        }
        let shape = Arc::new(Layout::new(make_keys()));
        // One candidate per fingerprint here is enough; the scoped decoder index
        // handles collisions fully. Even deliberately colliding inputs stay bounded.
        pool.insert(hash, Arc::downgrade(&shape));
        shape
    });
    if let Some(local) = local {
        local.entry(hash).or_default().push(Arc::downgrade(&layout));
    }
    layout
}

/// A cached placement plan for one literal site (or a run of like-shaped wire rows).
#[doc(hidden)]
pub struct LiteralLayout {
    layout: Arc<Layout>,
    // Canonical slot -> source index. For repeated names only the LAST source wins.
    source: Box<[usize]>,
}

impl LiteralLayout {
    fn new<'a>(len: usize, key: impl Fn(usize) -> &'a str, pool: Option<&mut LayoutPool>) -> Self {
        let mut source: Vec<usize> = (0..len).collect();
        source.sort_unstable_by(|&a, &b| key(a).cmp(key(b)).then(b.cmp(&a)));
        source.dedup_by(|a, b| key(*a) == key(*b));
        let names = source.iter().map(|&i| key(i));
        let layout = intern(names.clone(), pool, || names.map(Arc::from).collect());
        Self {
            layout,
            source: source.into_boxed_slice(),
        }
    }

    #[doc(hidden)]
    pub fn for_keys(keys: &[&'static str]) -> Self {
        Self::new(keys.len(), |i| keys[i], None)
    }

    fn row(&self, mut take: impl FnMut(usize) -> Cell) -> Fields {
        Fields(Arc::new(Row {
            layout: self.layout.clone(),
            slots: self.source.iter().map(|&i| take(i)).collect(),
        }))
    }
}

#[derive(Debug, Clone, Eq, PartialEq, Hash)]
struct Row {
    layout: Arc<Layout>,
    slots: Vec<Cell>,
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct Fields(Arc<Row>);

static EMPTY_FIELDS: LazyLock<Fields> = LazyLock::new(|| {
    Fields(Arc::new(Row {
        layout: Arc::new(Layout::new(Box::default())),
        slots: Vec::new(),
    }))
});
static EMPTY_ARRAY: LazyLock<Arc<Vec<Cell>>> = LazyLock::new(|| Arc::new(Vec::new()));

impl Default for Fields {
    fn default() -> Self {
        Self::new()
    }
}

impl Fields {
    pub fn new() -> Self {
        EMPTY_FIELDS.clone()
    }
    /// Bulk construction for typed wire projections. Sorts keys in place and
    /// takes every value. Stable ordering lets the last duplicate win.
    pub fn from_entries<K: AsRef<str>>(entries: &mut [(K, Cell)]) -> Self {
        if entries.is_empty() {
            return Self::new();
        }
        entries.sort_by(|a, b| a.0.as_ref().cmp(b.0.as_ref()));
        let unique = (0..entries.len())
            .filter(|&i| i == 0 || entries[i - 1].0.as_ref() != entries[i].0.as_ref());
        let keys = unique.map(|i| entries[i].0.as_ref());
        let layout = intern(keys.clone(), None, || keys.map(Arc::from).collect());
        let mut slots = Vec::with_capacity(layout.0.len());
        for i in 0..entries.len() {
            let v = entries[i].1.take();
            if i + 1 == entries.len() || entries[i].0.as_ref() != entries[i + 1].0.as_ref() {
                slots.push(v);
            }
        }
        Self(Arc::new(Row { layout, slots }))
    }
    pub fn len(&self) -> usize {
        self.0.slots.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.slots.is_empty()
    }
    pub fn contains_key(&self, key: &str) -> bool {
        self.0.layout.read_slot(key).is_some()
    }
    pub fn get(&self, key: &str) -> Option<&Cell> {
        self.0.layout.read_slot(key).map(|i| &self.0.slots[i])
    }
    pub fn get_mut(&mut self, key: &str) -> Option<&mut Cell> {
        let index = self.0.layout.read_slot(key)?;
        Some(&mut Arc::make_mut(&mut self.0).slots[index])
    }
    fn insert_at(&mut self, i: usize, key: &str, value: Cell) -> &mut Cell {
        let row = Arc::make_mut(&mut self.0);
        let (left, right) = row.layout.0.split_at(i);
        row.layout = intern(
            left.iter()
                .map(AsRef::as_ref)
                .chain(std::iter::once(key))
                .chain(right.iter().map(AsRef::as_ref)),
            None,
            || {
                left.iter()
                    .cloned()
                    .chain(std::iter::once(Arc::from(key)))
                    .chain(right.iter().cloned())
                    .collect()
            },
        );
        row.slots.insert(i, value);
        &mut row.slots[i]
    }
    pub(crate) fn entry(&mut self, key: &str) -> &mut Cell {
        match self.0.layout.find(key) {
            Ok(i) => &mut Arc::make_mut(&mut self.0).slots[i],
            Err(i) => self.insert_at(i, key, Cell::Null),
        }
    }
    pub fn insert(&mut self, key: String, value: Cell) -> Option<Cell> {
        match self.0.layout.find(&key) {
            Ok(i) => Some(std::mem::replace(
                &mut Arc::make_mut(&mut self.0).slots[i],
                value,
            )),
            Err(i) => {
                self.insert_at(i, &key, value);
                None
            }
        }
    }
    pub fn remove(&mut self, key: &str) -> Option<Cell> {
        let i = self.0.layout.read_slot(key)?;
        let row = Arc::make_mut(&mut self.0);
        let (left, rest) = row.layout.0.split_at(i);
        row.layout = if left.is_empty() && rest.len() == 1 {
            EMPTY_FIELDS.0.layout.clone()
        } else {
            intern(
                left.iter().chain(&rest[1..]).map(AsRef::as_ref),
                None,
                || left.iter().chain(&rest[1..]).cloned().collect(),
            )
        };
        Some(row.slots.remove(i))
    }
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&str, &Cell)> {
        self.into_iter()
    }
    pub fn iter_mut(&mut self) -> impl ExactSizeIterator<Item = (&str, &mut Cell)> {
        let row = Arc::make_mut(&mut self.0);
        row.layout.0.iter().map(AsRef::as_ref).zip(&mut row.slots)
    }
}

impl<'a> IntoIterator for &'a Fields {
    type Item = (&'a str, &'a Cell);
    type IntoIter = std::iter::Zip<
        std::iter::Map<std::slice::Iter<'a, Arc<str>>, fn(&'a Arc<str>) -> &'a str>,
        std::slice::Iter<'a, Cell>,
    >;
    fn into_iter(self) -> Self::IntoIter {
        self.0
            .layout
            .0
            .iter()
            .map(AsRef::as_ref as fn(&Arc<str>) -> &str)
            .zip(&self.0.slots)
    }
}

pub struct OwnedFields {
    layout: Arc<Layout>,
    slots: std::iter::Enumerate<std::vec::IntoIter<Cell>>,
}
impl Iterator for OwnedFields {
    type Item = (String, Cell);
    fn next(&mut self) -> Option<Self::Item> {
        self.slots
            .next()
            .map(|(i, v)| (self.layout.0[i].to_string(), v))
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.slots.size_hint()
    }
}
impl ExactSizeIterator for OwnedFields {}
impl IntoIterator for Fields {
    type Item = (String, Cell);
    type IntoIter = OwnedFields;
    fn into_iter(self) -> OwnedFields {
        let Row { layout, slots } = Arc::unwrap_or_clone(self.0);
        OwnedFields {
            layout,
            slots: slots.into_iter().enumerate(),
        }
    }
}
impl FromIterator<(String, Cell)> for Fields {
    fn from_iter<I: IntoIterator<Item = (String, Cell)>>(items: I) -> Self {
        let mut entries: Vec<_> = items.into_iter().collect();
        Self::from_entries(&mut entries)
    }
}
impl Extend<(String, Cell)> for Fields {
    fn extend<I: IntoIterator<Item = (String, Cell)>>(&mut self, items: I) {
        if self.is_empty() {
            *self = items.into_iter().collect();
        } else {
            for (key, value) in items {
                self.insert(key, value);
            }
        }
    }
}

impl Cell {
    pub fn array(values: Vec<Self>) -> Self {
        Self::Array(if values.is_empty() && values.capacity() == 0 {
            EMPTY_ARRAY.clone()
        } else {
            Arc::new(values)
        })
    }
    pub fn into_array(self) -> Option<Vec<Self>> {
        if let Self::Array(v) = self {
            Some(Arc::unwrap_or_clone(v))
        } else {
            None
        }
    }
    pub fn as_array(&self) -> Option<&Vec<Self>> {
        if let Self::Array(v) = self {
            Some(v)
        } else {
            None
        }
    }
    pub fn as_array_mut(&mut self) -> Option<&mut Vec<Self>> {
        if let Self::Array(v) = self {
            Some(Arc::make_mut(v))
        } else {
            None
        }
    }
    pub fn as_object(&self) -> Option<&Fields> {
        if let Self::Object(v) = self {
            Some(v)
        } else {
            None
        }
    }
    pub fn as_object_mut(&mut self) -> Option<&mut Fields> {
        if let Self::Object(v) = self {
            Some(v)
        } else {
            None
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Self::String(v) = self {
            Some(v)
        } else {
            None
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        if let Self::Bool(v) = self {
            Some(*v)
        } else {
            None
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        if let Self::Number(v) = self {
            v.as_i64()
        } else {
            None
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        if let Self::Number(v) = self {
            v.as_u64()
        } else {
            None
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        if let Self::Number(v) = self {
            v.as_f64()
        } else {
            None
        }
    }
    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }
    pub fn is_object(&self) -> bool {
        matches!(self, Self::Object(_))
    }
    pub fn is_array(&self) -> bool {
        matches!(self, Self::Array(_))
    }
    pub fn is_string(&self) -> bool {
        matches!(self, Self::String(_))
    }
    pub fn is_number(&self) -> bool {
        matches!(self, Self::Number(_))
    }
    pub fn take(&mut self) -> Self {
        std::mem::take(self)
    }
    pub fn get<I: CellIndex>(&self, index: I) -> Option<&Self> {
        index.lookup(self)
    }
    pub fn get_mut<I: CellIndex>(&mut self, index: I) -> Option<&mut Self> {
        index.lookup_mut(self)
    }
    #[doc(hidden)]
    pub fn capture<T: ToCell + ?Sized>(value: &T) -> Self {
        value.to_cell()
    }
    #[doc(hidden)]
    pub fn literal<const N: usize>(layout: &LiteralLayout, mut values: [Cell; N]) -> Self {
        Self::Object(layout.row(|i| values[i].take()))
    }
}

pub trait CellIndex {
    fn lookup<'a>(&self, value: &'a Cell) -> Option<&'a Cell>;
    fn lookup_mut<'a>(&self, value: &'a mut Cell) -> Option<&'a mut Cell>;
    fn slot<'a>(&self, value: &'a mut Cell) -> &'a mut Cell;
}
impl CellIndex for usize {
    fn lookup<'a>(&self, v: &'a Cell) -> Option<&'a Cell> {
        v.as_array()?.get(*self)
    }
    fn lookup_mut<'a>(&self, v: &'a mut Cell) -> Option<&'a mut Cell> {
        if *self >= v.as_array()?.len() {
            return None;
        }
        v.as_array_mut()?.get_mut(*self)
    }
    fn slot<'a>(&self, v: &'a mut Cell) -> &'a mut Cell {
        self.lookup_mut(v)
            .expect("array index out of bounds or not an array")
    }
}
impl CellIndex for str {
    fn lookup<'a>(&self, v: &'a Cell) -> Option<&'a Cell> {
        v.as_object()?.get(self)
    }
    fn lookup_mut<'a>(&self, v: &'a mut Cell) -> Option<&'a mut Cell> {
        v.as_object_mut()?.get_mut(self)
    }
    fn slot<'a>(&self, v: &'a mut Cell) -> &'a mut Cell {
        if v.is_null() {
            *v = Cell::Object(Fields::new());
        }
        v.as_object_mut()
            .expect("cannot assign a property to a non-object")
            .entry(self)
    }
}
impl CellIndex for String {
    fn lookup<'a>(&self, v: &'a Cell) -> Option<&'a Cell> {
        self.as_str().lookup(v)
    }
    fn lookup_mut<'a>(&self, v: &'a mut Cell) -> Option<&'a mut Cell> {
        self.as_str().lookup_mut(v)
    }
    fn slot<'a>(&self, v: &'a mut Cell) -> &'a mut Cell {
        self.as_str().slot(v)
    }
}
impl<I: CellIndex + ?Sized> CellIndex for &I {
    fn lookup<'a>(&self, v: &'a Cell) -> Option<&'a Cell> {
        (**self).lookup(v)
    }
    fn lookup_mut<'a>(&self, v: &'a mut Cell) -> Option<&'a mut Cell> {
        (**self).lookup_mut(v)
    }
    fn slot<'a>(&self, v: &'a mut Cell) -> &'a mut Cell {
        (**self).slot(v)
    }
}
impl<I: CellIndex> Index<I> for Cell {
    type Output = Cell;
    #[inline]
    fn index(&self, i: I) -> &Cell {
        i.lookup(self).unwrap_or(&Cell::Null)
    }
}
impl<I: CellIndex> IndexMut<I> for Cell {
    #[inline]
    fn index_mut(&mut self, i: I) -> &mut Cell {
        i.slot(self)
    }
}
impl PartialEq<&str> for Cell {
    fn eq(&self, value: &&str) -> bool {
        self.as_str() == Some(*value)
    }
}
impl PartialEq<bool> for Cell {
    fn eq(&self, value: &bool) -> bool {
        self.as_bool() == Some(*value)
    }
}
impl PartialEq<i32> for Cell {
    fn eq(&self, value: &i32) -> bool {
        self.as_i64() == Some(i64::from(*value))
    }
}

impl fmt::Display for Cell {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        struct Writer<'a, 'b>(&'a mut fmt::Formatter<'b>);
        impl std::io::Write for Writer<'_, '_> {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                let text = std::str::from_utf8(bytes).map_err(std::io::Error::other)?;
                self.0.write_str(text).map_err(std::io::Error::other)?;
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        if f.alternate() {
            serde_json::to_writer_pretty(Writer(f), self)
        } else {
            serde_json::to_writer(Writer(f), self)
        }
        .map_err(|_| fmt::Error)
    }
}

/// Native borrowed literal conversion; in particular, embedding an existing row
/// only shares its storage, rather than walking it through a generic serializer.
pub trait ToCell {
    fn to_cell(&self) -> Cell;
}
impl ToCell for Cell {
    fn to_cell(&self) -> Cell {
        self.clone()
    }
}
impl ToCell for Fields {
    fn to_cell(&self) -> Cell {
        Cell::Object(self.clone())
    }
}
impl From<Fields> for Cell {
    fn from(v: Fields) -> Self {
        Self::Object(v)
    }
}
impl From<Vec<Cell>> for Cell {
    fn from(v: Vec<Cell>) -> Self {
        Self::array(v)
    }
}
impl From<String> for Cell {
    fn from(v: String) -> Self {
        Self::String(v.into())
    }
}
impl From<&str> for Cell {
    fn from(v: &str) -> Self {
        Self::String(v.into())
    }
}
impl From<bool> for Cell {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}
impl ToCell for str {
    fn to_cell(&self) -> Cell {
        Cell::from(self)
    }
}
impl ToCell for String {
    fn to_cell(&self) -> Cell {
        self.as_str().to_cell()
    }
}
impl ToCell for Cow<'_, str> {
    fn to_cell(&self) -> Cell {
        self.as_ref().to_cell()
    }
}
impl<T: ToCell + ?Sized> ToCell for &T {
    fn to_cell(&self) -> Cell {
        (**self).to_cell()
    }
}
impl<T: ToCell + ?Sized> ToCell for &mut T {
    fn to_cell(&self) -> Cell {
        (**self).to_cell()
    }
}
impl ToCell for Arc<Cell> {
    fn to_cell(&self) -> Cell {
        (**self).clone()
    }
}
impl ToCell for Arc<Vec<Cell>> {
    fn to_cell(&self) -> Cell {
        Cell::Array(self.clone())
    }
}
impl ToCell for Arc<str> {
    fn to_cell(&self) -> Cell {
        Cell::String(self.clone())
    }
}
impl<T: ToCell> ToCell for Option<T> {
    fn to_cell(&self) -> Cell {
        self.as_ref().map_or(Cell::Null, ToCell::to_cell)
    }
}
impl<T: ToCell> ToCell for [T] {
    fn to_cell(&self) -> Cell {
        Cell::array(self.iter().map(ToCell::to_cell).collect())
    }
}
impl<T: ToCell> ToCell for Vec<T> {
    fn to_cell(&self) -> Cell {
        self.as_slice().to_cell()
    }
}
impl<T: ToCell, const N: usize> ToCell for [T; N] {
    fn to_cell(&self) -> Cell {
        self.as_slice().to_cell()
    }
}
impl ToCell for bool {
    fn to_cell(&self) -> Cell {
        Cell::Bool(*self)
    }
}
macro_rules! integers {
    ($($ty:ty),+) => {$(
        impl From<$ty> for Cell { fn from(v: $ty) -> Self { Cell::Number(Number::from(v)) } }
        impl ToCell for $ty { fn to_cell(&self) -> Cell { Cell::from(*self) } }
    )+};
}
integers!(u8, u16, u32, u64, usize, i8, i16, i32, i64, isize);
impl ToCell for f64 {
    fn to_cell(&self) -> Cell {
        Number::from_f64(*self).map_or(Cell::Null, Cell::Number)
    }
}
impl ToCell for f32 {
    fn to_cell(&self) -> Cell {
        f64::from(*self).to_cell()
    }
}

/// Constructs native cells from literal objects, arrays, null and Rust expressions.
/// Expression operands are borrowed, so indexing a row or embedding a vector
/// does not move it out of the owner.
#[macro_export]
macro_rules! data {
    (null) => { $crate::Cell::Null };
    ({}) => { $crate::Cell::Object($crate::Fields::new()) };
    ({$($items:tt)+}) => { $crate::data!(@object [] [] ; $($items)+ ,) };
    ([$($items:tt)*]) => { $crate::data!(@array [] ; $($items)* ,) };
    (@object [$($key:literal,)*] [$($value:expr,)*] ; $(,)?) => {{
        static PLACEMENT: ::std::sync::LazyLock<$crate::data::LiteralLayout> =
            ::std::sync::LazyLock::new(|| $crate::data::LiteralLayout::for_keys(&[$($key),*]));
        $crate::Cell::literal(&PLACEMENT, [$($value),*])
    }};
    (@object [$($k:tt)*] [$($v:tt)*] ; $key:literal : {$($obj:tt)*}, $($rest:tt)*) => {
        $crate::data!(@object [$($k)* $key,] [$($v)* $crate::data!({$($obj)*}),] ; $($rest)*)
    };
    (@object [$($k:tt)*] [$($v:tt)*] ; $key:literal : [$($arr:tt)*], $($rest:tt)*) => {
        $crate::data!(@object [$($k)* $key,] [$($v)* $crate::data!([$($arr)*]),] ; $($rest)*)
    };
    (@object [$($k:tt)*] [$($v:tt)*] ; $key:literal : null, $($rest:tt)*) => {
        $crate::data!(@object [$($k)* $key,] [$($v)* $crate::Cell::Null,] ; $($rest)*)
    };
    (@object [$($k:tt)*] [$($v:tt)*] ; $key:literal : $value:expr, $($rest:tt)*) => {
        $crate::data!(@object [$($k)* $key,] [$($v)* $crate::Cell::capture(&($value)),] ; $($rest)*)
    };
    (@array [$($value:expr,)*] ; $(,)?) => { $crate::Cell::array(::std::vec![$($value),*]) };
    (@array [$($v:tt)*] ; {$($obj:tt)*}, $($rest:tt)*) => {
        $crate::data!(@array [$($v)* $crate::data!({$($obj)*}),] ; $($rest)*)
    };
    (@array [$($v:tt)*] ; [$($arr:tt)*], $($rest:tt)*) => {
        $crate::data!(@array [$($v)* $crate::data!([$($arr)*]),] ; $($rest)*)
    };
    (@array [$($v:tt)*] ; null, $($rest:tt)*) => {
        $crate::data!(@array [$($v)* $crate::Cell::Null,] ; $($rest)*)
    };
    (@array [$($v:tt)*] ; $value:expr, $($rest:tt)*) => {
        $crate::data!(@array [$($v)* $crate::Cell::capture(&($value)),] ; $($rest)*)
    };
    ($value:expr) => { $crate::Cell::capture(&($value)) };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn same_shape(a: &Cell, b: &Cell) -> bool {
        Arc::ptr_eq(
            &a.as_object().unwrap().0.layout,
            &b.as_object().unwrap().0.layout,
        )
    }
    fn hash(v: &Cell) -> u64 {
        let mut h = DefaultHasher::new();
        v.hash(&mut h);
        h.finish()
    }

    #[test]
    fn stream_and_literals_share_canonical_layouts() {
        let rows: Cell = serde_json::from_str(
            r#"[{"z":2,"a":null},{"z":0,"z":2,"a":null},{"\u0061":null,"z":2}]"#,
        )
        .unwrap();
        let ordered = data!({"a":null, "z":2});
        for row in rows.as_array().unwrap() {
            assert!(same_shape(row, &rows[0]));
            assert_eq!(row, &ordered);
            assert_eq!(hash(row), hash(&ordered));
            assert_eq!(row.to_string(), r#"{"a":null,"z":2}"#);
            assert!(row.get("a").unwrap().is_null());
            assert!(row.get("absent").is_none());
        }
        assert!(same_shape(&ordered, &rows[0]));
        let duplicate = data!({"z":1, "a":false, "z":2, "a":null,});
        assert_eq!(ordered, duplicate);
        assert!(same_shape(&ordered, &duplicate));
        let built = [("z".to_owned(), data!(2)), ("a".to_owned(), Cell::Null)]
            .into_iter()
            .collect::<Fields>();
        assert!(same_shape(&ordered, &Cell::from(built)));
    }

    #[test]
    fn same_length_unicode_and_missing_fields_remain_distinct_after_fork() {
        let original = data!({"":null,"甲":11,"乙":12,"tag":13,"a1":1,"a2":2,"a3":3,"a4":4,"a5":5,"longer-field":9});
        let mut fork = original.clone();
        let f = fork.as_object_mut().unwrap();
        assert_eq!(f.get(""), Some(&Cell::Null));
        for missing in ["a0", "丙", "bad", "longer-fields"] { assert!(!f.contains_key(missing)); }
        *f.get_mut("a4").unwrap() = data!(44);
        assert_eq!(f.remove("乙"), Some(data!(12)));
        f.insert("丙".into(), data!(14));
        assert_eq!((&fork["甲"], &fork["丙"], &fork["a4"]), (&data!(11), &data!(14), &data!(44)));
        assert!(fork.get("乙").is_none() && original.get("丙").is_none());
        assert_eq!((&original["乙"], &original["a4"]), (&data!(12), &data!(4)));
        let decoded: Cell = serde_json::from_str(&fork.to_string()).unwrap();
        assert_eq!(decoded, fork);
        assert_eq!(hash(&decoded), hash(&fork));
    }

    #[test]
    fn layout_survives_decoder_cache_churn() {
        let mut input = String::from(r#"[{"base":1}"#);
        for i in 0..300 {
            use std::fmt::Write;
            write!(input, ",{{\"k{i}\":null}}").unwrap();
        }
        input.push_str(r#",{"base":2}]"#);
        let rows: Cell = serde_json::from_slice(input.as_bytes()).unwrap();
        assert!(same_shape(&rows[0], &rows[301]));
    }

    #[test]
    fn fork_detaches_only_the_written_path() {
        fn send_sync<T: Send + Sync>() {}
        send_sync::<Cell>();
        assert!(std::mem::size_of::<Cell>() <= 24);
        assert_eq!(std::mem::size_of::<Fields>(), std::mem::size_of::<usize>());
        let original = data!({"child":{"array":[0, 1]}, "text":"青"});
        let mut fork = original.clone();
        assert!(Arc::ptr_eq(
            &fork.as_object().unwrap().0,
            &original.as_object().unwrap().0
        ));
        fork["child"]["array"][0] = data!(3);
        assert_eq!(original["child"]["array"][0], 0);
        assert_eq!(fork["child"]["array"][0], 3);
        assert!(same_shape(&original, &fork));
        let (Cell::String(a), Cell::String(b)) = (&original["text"], &fork["text"]) else {
            panic!()
        };
        assert!(Arc::ptr_eq(a, b));
        let key = String::from("x");
        fork[&key]["record"] = data!([]);
        assert!(!same_shape(&fork, &original));
        assert!(fork.as_object_mut().unwrap().remove(&key).is_some());
        assert!(same_shape(&fork, &original));
        let mut fields = fork.as_object().unwrap().clone();
        assert_eq!(
            fields.insert("text".into(), data!(false)),
            Some(data!("青"))
        );
        for (key, value) in fields.iter_mut() {
            if key == "text" {
                assert_eq!(value.take(), data!(false));
            }
        }
        assert_eq!(fields.get("text"), Some(&Cell::Null));
        assert_eq!(fork["text"], "青");
    }

    #[test]
    fn nested_expression_literals_and_numeric_edges() {
        let numbers = vec![1i32, 2];
        let opt = Some(numbers.as_slice());
        let v =
            data!([opt, {"copy":numbers, "expr":if numbers.len() == 2 { 7 } else { 8 }}, null,]);
        assert_eq!(v.to_string(), r#"[[1,2],{"copy":[1,2],"expr":7},null]"#);
        assert_eq!(numbers, [1, 2]);
        let numbers: Cell =
            serde_json::from_str("[-9223372036854775808,18446744073709551615,1.0,-0.0,0.0]")
                .unwrap();
        assert_eq!(numbers[0].as_i64(), Some(i64::MIN));
        assert_eq!(numbers[1].as_u64(), Some(u64::MAX));
        assert_eq!(numbers[1].as_i64(), None);
        assert_ne!(numbers[2], data!(1));
        assert_eq!(numbers[3], numbers[4]);
        assert_eq!(hash(&numbers[3]), hash(&numbers[4]));
        assert!(data!(f64::INFINITY).is_null());
        assert!(serde_json::from_str::<Fields>("[]").is_err());
    }
}
