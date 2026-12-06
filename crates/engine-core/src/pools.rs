use crate::*;

const PILES: [&str; 5] = ["hand", "deck", "grave", "lost", "hold"];

fn has_text(value: &str, part: &str) -> bool {
    value
        .as_bytes()
        .windows(part.len())
        .any(|v| v.eq_ignore_ascii_case(part.as_bytes()))
}
fn ends(value: &str, part: &str) -> bool {
    value
        .as_bytes()
        .get(value.len().saturating_sub(part.len())..)
        .is_some_and(|v| v.eq_ignore_ascii_case(part.as_bytes()))
}
fn norm(value: &str) -> impl DoubleEndedIterator<Item = u8> + '_ {
    value
        .bytes()
        .filter(u8::is_ascii_alphanumeric)
        .map(|v| v.to_ascii_uppercase())
}
fn norm_ends(value: &str, suffix: &[u8]) -> bool {
    norm(value)
        .rev()
        .take(suffix.len())
        .eq(suffix.iter().rev().copied())
}
fn scalar(v: &Cell) -> std::borrow::Cow<'_, str> {
    use std::borrow::Cow;
    match v {
        Cell::String(v) => Cow::Borrowed(v),
        Cell::Number(v) => Cow::Owned(v.to_string()),
        Cell::Bool(v) => Cow::Borrowed(if *v { "true" } else { "false" }),
        _ => Cow::Borrowed(""),
    }
}
fn norm_eq(a: &Cell, b: &Cell) -> bool {
    if a == b {
        return true;
    }
    if let (Some(a), Some(b)) = (a.as_str(), b.as_str()) {
        return norm(a).eq(norm(b));
    }
    norm(&scalar(a)).eq(norm(&scalar(b)))
}
fn unset(v: &Cell) -> bool {
    !b(v) || has_text(s(v), "Unknown")
}
fn ratio_id(r: &Cell) -> Option<&Arc<str>> {
    if let Cell::String(id) = r {
        return Some(id);
    }
    if let Cell::String(id) = &r["id"] {
        if !id.is_empty() {
            return Some(id);
        }
    }
    if let Cell::String(id) = &r["produceCardId"] {
        Some(id)
    } else {
        None
    }
}
fn initial(master: &Master, id: &str, up: i32, physical: Option<&Card>) -> R<bool> {
    let row = master.card(id, up);
    if row.is_null() {
        return Err(format!("opening card {id} not in master data"));
    }
    if b(&row["isInitial"]) {
        return Ok(true);
    }
    let Some(card) = physical else {
        return Ok(false);
    };
    let is_initial = |g: &Cell| {
        let v = if b(&g["growType"]) {
            s(&g["growType"])
        } else {
            s(&g["effectType"])
        };
        v == "InitialAdd" || v.ends_with("_InitialAdd")
    };
    if card.added_grows().iter().any(is_initial)
        || card
            .dynamic_ids()
            .iter()
            .any(|id| is_initial(master.grow(s(id))))
    {
        return Ok(true);
    }
    if let Some(ids) = card.captured_ids() {
        return Ok(ids.iter().any(|id| is_initial(master.grow(s(id)))));
    }
    let count = card.customize_count();
    if count == 0 {
        return Ok(false);
    }
    let custom = master.customization(id, up, count, card.customize_path(true));
    if b(&custom["ambiguous"]) {
        return Err(format!(
            "ambiguous opening customization for {id}; supply a MainStart capture or grow IDs"
        ));
    }
    Ok(arr(&custom["modifiers"]).iter().any(is_initial))
}

/// Compile which tests an immutable rule imposes, not its answer for a card:
/// the requested upgrade, customization and growth can differ per physical copy.
#[derive(Clone, Copy)]
pub(crate) struct CardFilter(u16);

impl CardFilter {
    pub(crate) const ANY: Self = Self(0);
    const TAG: u16 = 1 << 0;
    const IDS: u16 = 1 << 1;
    const UPGRADES: u16 = 1 << 2;
    const PLAN: u16 = 1 << 3;
    const CATEGORIES: u16 = 1 << 4;
    const COST: u16 = 1 << 5;
    const STATUS: u16 = 1 << 6;
    const EFFECT: u16 = 1 << 7;
    const GROUPS: u16 = 1 << 8;
    const RARITIES: u16 = 1 << 9;
    const CUSTOMIZED: u16 = 1 << 10;
    const DIRECT_POS: u16 = 1 << 11;
    const MATCH_MASK: u16 = (1 << 11) - 1;

    pub(crate) fn compile(row: &Cell) -> Self {
        let specified = |field: &Cell, unknown: &[u8]| {
            let v = scalar(field);
            !v.is_empty() && !norm(&v).eq(unknown.iter().copied())
        };
        let mut bits = 0;
        for (bit, present) in [
            (Self::TAG, !s(&row["cardSearchTag"]).trim().is_empty()),
            (Self::IDS, !arr(&row["produceCardIds"]).is_empty()),
            (Self::UPGRADES, !arr(&row["upgradeCounts"]).is_empty()),
            (Self::PLAN, !unset(&row["planType"])),
            (Self::CATEGORIES, !arr(&row["cardCategories"]).is_empty()),
            (Self::COST, specified(&row["staminaMinMaxType"], b"CONDITIONMINMAXTYPEUNKNOWN")),
            (Self::STATUS, specified(&row["cardStatusType"], b"PRODUCECARDSEARCHSTATUSTYPEUNKNOWN")),
            (Self::EFFECT, !unset(&row["examEffectType"])),
            (Self::GROUPS, !arr(&row["effectGroupIds"]).is_empty()),
            (Self::RARITIES, !arr(&row["cardRarities"]).is_empty()),
            (Self::CUSTOMIZED, b(&row["isCustomized"])),
            (Self::DIRECT_POS, {
                let pos = s(&row["cardPositionType"]);
                ["Target", "Self", "Playing"].iter().any(|v| has_text(pos, v))
            }),
        ] {
            if present { bits |= bit; }
        }
        Self(bits)
    }
    pub(crate) fn bind(self, row: &Cell) -> SearchView<'_> {
        SearchView { row, filter: self }
    }
    fn has(self, bit: u16) -> bool {
        self.0 & bit != 0
    }
    #[inline]
    pub(crate) fn bits(self) -> u16 {
        self.0
    }
}

#[derive(Clone, Copy)]
pub(crate) struct SearchView<'a> {
    pub(crate) row: &'a Cell,
    filter: CardFilter,
}
impl<'a> SearchView<'a> {
    // A caller may edit a cloned Master row without changing its ID.
    fn raw(row: &'a Cell) -> Self {
        CardFilter::compile(row).bind(row)
    }
    pub(crate) fn matches(self, master: &Master, card: &Card) -> R<bool> {
        matches_form(master, self, card.id(), card.upgrade_count(), Some(card))
    }
}

// Lottery tickets have only a master id and level until materialization. Evaluating a
// ticket must not allocate a physical card, consume a UID or detach the live arena.
struct FormMatchCacheEntry {
    master_id: u64,
    search_idx: u32,
    upgrade: i32,
    cust_gt0: bool,
    card_id: Arc<str>,
    captured: Option<Arc<Vec<Cell>>>,
    matched: bool,
}

const FORM_MATCH_CACHE_SIZE: usize = 512;
thread_local! {
    static FORM_MATCH_CACHE: std::cell::RefCell<Box<[Option<FormMatchCacheEntry>]>> =
        std::cell::RefCell::new(
            (0..FORM_MATCH_CACHE_SIZE)
                .map(|_| None)
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        );
}

#[inline]
fn str_hash_fnv(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

pub(crate) fn matches_form_pure(
    master: &Master,
    search: SearchView<'_>,
    id: &str,
    upgrade: i32,
) -> bool {
    let SearchView { row, filter } = search;
    let pure_filter = CardFilter(filter.0 & !CardFilter::CUSTOMIZED);
    matches_form_uncached(master, SearchView { row, filter: pure_filter }, id, upgrade, None)
        .unwrap_or(false)
}

fn matches_form(
    master: &Master,
    search: SearchView<'_>,
    id: &str,
    upgrade: i32,
    physical: Option<&Card>,
) -> R<bool> {
    native_span!(CardFilter);
    let SearchView { row, filter } = search;
    if (filter.0 & CardFilter::MATCH_MASK) == 0 {
        return Ok(true);
    }
    if filter.has(CardFilter::CUSTOMIZED) && !physical.is_some_and(|c| c.customize_count() > 0) {
        return Ok(false);
    }
    if let Some(sidx) = master.search_row_index(row) {
        let dyn_empty = physical.is_none_or(|c| c.dynamic_ids().is_empty());
        let has_cap_or_added = physical.is_some_and(|c| {
            c.customize_count() > 0
                || !c.added_grows().is_empty()
                || c.captured_ids().is_some_and(|a| !a.is_empty())
        });
        let pure_ok = dyn_empty
            && (!filter.has(CardFilter::EFFECT | CardFilter::GROUPS | CardFilter::STATUS)
                || !has_cap_or_added);
        if pure_ok {
            let fidx = physical
                .and_then(|c| master.form_of(c))
                .or_else(|| master.form_index_of(id, upgrade));
            if let Some(fi) = fidx {
                if !filter.has(CardFilter::UPGRADES) || master.form_upgrade_at(fi) == upgrade {
                    return Ok(master.search_form_matches(sidx, fi));
                }
            }
        }
        // Fallback TLS cache only for customized cards with EFFECT/GROUPS checks.
        let status_safe = !filter.has(CardFilter::STATUS) || !has_cap_or_added;
        if dyn_empty && status_safe {
            let cust_gt0 = filter.has(CardFilter::CUSTOMIZED)
                && physical.is_some_and(|c| c.customize_count() > 0);
            let cap_arc = if filter.has(CardFilter::EFFECT | CardFilter::GROUPS) {
                physical.and_then(|c| c.captured_arc()).filter(|a| !a.is_empty())
            } else {
                None
            };
            let id_hash = physical.map_or_else(|| str_hash_fnv(id), Card::id_hash);
            let cap_ptr = cap_arc.map_or(0usize, |a| Arc::as_ptr(a) as usize);
            let slot = (master.cache_id.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ (sidx as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
                ^ id_hash
                ^ ((upgrade as u64) << 10)
                ^ ((cust_gt0 as u64) << 15)
                ^ (cap_ptr as u64)) as usize
                & (FORM_MATCH_CACHE_SIZE - 1);
            let hit = FORM_MATCH_CACHE.with(|cache| {
                let borrow = cache.borrow();
                borrow[slot].as_ref().and_then(|e| {
                    let cap_eq = match (&e.captured, cap_arc) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                        _ => false,
                    };
                    (e.master_id == master.cache_id
                        && e.search_idx == sidx as u32
                        && e.upgrade == upgrade
                        && e.cust_gt0 == cust_gt0
                        && cap_eq
                        && e.card_id.as_ref() == id)
                        .then_some(e.matched)
                })
            });
            if let Some(m) = hit {
                return Ok(m);
            }
            let res = matches_form_uncached(master, search, id, upgrade, physical)?;
            let id_arc = physical
                .and_then(|c| c.id_arc().cloned())
                .unwrap_or_else(|| Arc::from(id));
            FORM_MATCH_CACHE.with(|cache| {
                cache.borrow_mut()[slot] = Some(FormMatchCacheEntry {
                    master_id: master.cache_id,
                    search_idx: sidx as u32,
                    upgrade,
                    cust_gt0,
                    card_id: id_arc,
                    captured: cap_arc.cloned(),
                    matched: res,
                });
            });
            return Ok(res);
        }
    }
    matches_form_uncached(master, search, id, upgrade, physical)
}

fn matches_form_uncached(
    master: &Master,
    search: SearchView<'_>,
    id: &str,
    upgrade: i32,
    physical: Option<&Card>,
) -> R<bool> {
    let SearchView { row, filter } = search;
    let m = master.card(id, upgrade);
    if m.is_null() {
        return Ok(true);
    }
    if filter.has(CardFilter::TAG) && !norm_eq(&row["cardSearchTag"], &m["searchTag"]) {
        return Ok(false);
    }
    if filter.has(CardFilter::IDS) && !arr(&row["produceCardIds"]).contains(&m["id"])
        || filter.has(CardFilter::UPGRADES)
            && !arr(&row["upgradeCounts"]).iter().any(|v| v.as_i64() == Some(i64::from(upgrade)))
    {
        return Ok(false);
    }
    if filter.has(CardFilter::PLAN) && !norm_eq(&row["planType"], &m["planType"]) {
        return Ok(false);
    }
    if filter.has(CardFilter::CATEGORIES)
        && !arr(&row["cardCategories"]).iter().any(|v| norm_eq(v, &m["category"]))
    {
        return Ok(false);
    }
    if filter.has(CardFilter::COST) {
        let mm = scalar(&row["staminaMinMaxType"]);
        if !norm_eq(&row["costType"], &m["costType"]) {
            return Ok(false);
        }
        let cost = n(&m[if unset(&row["costType"]) {
            "stamina"
        } else {
            "costValue"
        }]);
        let min = n(&row["staminaMin"]);
        let max = n(&row["staminaMax"]);
        if norm_ends(&mm, b"MINMAX") {
            if cost < min || cost > max {
                return Ok(false);
            }
        } else if norm_ends(&mm, b"MIN") && cost < min || norm_ends(&mm, b"MAX") && cost > max {
            return Ok(false);
        }
    }
    if filter.has(CardFilter::STATUS) {
        let status = scalar(&row["cardStatusType"]);
        let pm = scalar(&m["playMovePositionType"]);
        let ok = if norm_ends(&status, b"LOSTPLAY") {
            norm_ends(&pm, b"LOST") || norm_ends(&pm, b"6")
        } else if norm_ends(&status, b"GRAVEPLAY") {
            norm_ends(&pm, b"GRAVE") || norm_ends(&pm, b"5")
        } else if norm_ends(&status, b"INITIAL") {
            initial(master, id, upgrade, physical)?
        } else {
            norm_ends(&status, b"RESTRICT") && b(&m["isRestrict"])
        };
        if !ok {
            return Ok(false);
        }
    }
    let mut need_ty = filter.has(CardFilter::EFFECT);
    let mut need_group = filter.has(CardFilter::GROUPS);
    if need_ty || need_group {
        let groups = arr(&row["effectGroupIds"]);
        let group_matches = |v: &Cell| {
            arr(&v["effectGroupIds"])
                .iter()
                .any(|eg| groups.iter().any(|g| norm_eq(eg, g)))
        };
        let mut check = |eff: &Cell, need_group: &mut bool| {
            if eff.is_null() {
                return;
            }
            if need_ty && norm_eq(&eff["effectType"], &row["examEffectType"]) {
                need_ty = false;
            }
            if *need_group && group_matches(eff) {
                *need_group = false;
            }
        };
        for pe in arr(&m["playEffects"]) {
            check(
                master.effect(s(&pe["produceExamEffectId"])),
                &mut need_group,
            );
        }
        for gid in physical.into_iter().flat_map(|c| {
            c.captured_ids()
                .unwrap_or_default()
                .iter()
                .chain(c.dynamic_ids())
        }) {
            let g = master.row("ProduceCardGrowEffect", s(gid));
            if need_group && group_matches(g) {
                need_group = false;
            }
            if b(&g["playProduceExamEffectId"]) {
                check(
                    master.effect(s(&g["playProduceExamEffectId"])),
                    &mut need_group,
                );
            }
        }
        if need_ty || need_group {
            return Ok(false);
        }
    }
    Ok((!filter.has(CardFilter::RARITIES)
        || arr(&row["cardRarities"]).iter().any(|r| norm_eq(r, &m["rarity"])))
        && (!filter.has(CardFilter::CUSTOMIZED) || physical.is_some_and(|c| c.customize_count() > 0)))
}

/// Static-only form filter check (TAG, IDS, PLAN, CATEGORIES, COST, RARITIES),
/// independent of upgrade-count list, dynamic status/effects/groups, or customize count.
pub(crate) fn matches_form_static(
    master: &Master,
    search: SearchView<'_>,
    id: &str,
    upgrade: i32,
) -> bool {
    let SearchView { row, filter } = search;
    let m = master.card(id, upgrade);
    if m.is_null() {
        return true;
    }
    if filter.has(CardFilter::TAG) && !norm_eq(&row["cardSearchTag"], &m["searchTag"]) {
        return false;
    }
    if filter.has(CardFilter::IDS) && !arr(&row["produceCardIds"]).contains(&m["id"]) {
        return false;
    }
    if filter.has(CardFilter::PLAN) && !norm_eq(&row["planType"], &m["planType"]) {
        return false;
    }
    if filter.has(CardFilter::CATEGORIES)
        && !arr(&row["cardCategories"]).iter().any(|v| norm_eq(v, &m["category"]))
    {
        return false;
    }
    if filter.has(CardFilter::COST) {
        let mm = scalar(&row["staminaMinMaxType"]);
        if !norm_eq(&row["costType"], &m["costType"]) {
            return false;
        }
        let cost = n(&m[if unset(&row["costType"]) {
            "stamina"
        } else {
            "costValue"
        }]);
        let min = n(&row["staminaMin"]);
        let max = n(&row["staminaMax"]);
        if norm_ends(&mm, b"MINMAX") {
            if cost < min || cost > max {
                return false;
            }
        } else if norm_ends(&mm, b"MIN") && cost < min || norm_ends(&mm, b"MAX") && cost > max {
            return false;
        }
    }
    !filter.has(CardFilter::RARITIES)
        || arr(&row["cardRarities"]).iter().any(|r| norm_eq(r, &m["rarity"]))
}

// Weighted entries refer to immutable master ratios until actually returned. In particular
// a random search doesn't allocate an arena card for each discarded lottery ticket.
#[derive(Clone, Copy)]
enum Candidate<'m> {
    Live(C),
    Fresh { id: &'m Arc<str>, up: i32 },
}
impl Candidate<'_> {
    fn materialize(self, engine: &mut Engine) -> C {
        match self {
            Self::Live(c) => c,
            Self::Fresh { id, up } => engine.add_physical_card(Card::fresh(Arc::clone(id), up)),
        }
    }
    fn shape<'a>(&'a self, engine: &'a Engine) -> (&'a str, i32) {
        match self {
            Self::Live(c) => (engine.card(*c).id(), engine.card(*c).upgrade_count()),
            Self::Fresh { id, up } => (id, *up),
        }
    }
}

impl Engine {
    /// ExamExtensions.IsSearchTarget for an arbitrary caller-supplied search row.
    pub fn search_matches(&self, row: &Cell, c: C) -> R<bool> {
        SearchView::raw(row).matches(&self.master, self.card(c))
    }
    pub fn is_initial_card(&self, c: C) -> R<bool> {
        let card = self.card(c);
        initial(&self.master, card.id(), card.upgrade_count(), Some(card))
    }

    fn can_temporarily_upgrade(&self, card: &Card) -> bool {
        let raw = card
            .base_upgrade_count()
            .map_or_else(|| card.upgrade_count(), |base| base + card.effect_levels());
        raw == 0 && self.master.card_can_upgrade(card.id(), 0) == Some(true)
    }
    fn ordered_random<T: Copy>(&mut self, hits: &mut [T]) {
        let mut keyed: Vec<_> = hits
            .iter()
            .enumerate()
            .map(|(i, &v)| (self.next_key() as i32, i, v))
            .collect();
        keyed.sort_unstable_by_key(|&(k, i, _)| (k, i));
        for (hit, (_, _, v)) in hits.iter_mut().zip(keyed) {
            *hit = v;
        }
    }
    fn order_search<T: Copy>(&mut self, hits: &mut [T], row: &Cell) {
        let order = s(&row["orderType"]);
        if ends(order, "Last") {
            hits.reverse();
        } else if ends(order, "Random") {
            self.ordered_random(hits);
        }
    }
    fn visit_candidates<'m>(
        &mut self,
        master: &'m Master,
        search: SearchView<'_>,
        range: &str,
        upgrade_only: bool,
        mut visit: impl FnMut(Candidate<'m>, usize),
    ) -> R<bool> {
        native_span!(Candidates);
        let row = search.row;
        let position = row["cardPositionType"]
            .as_str()
            .filter(|s| !s.is_empty())
            .unwrap_or("ProduceCardPositionType_DeckAll");
        let id = row["produceCardRandomPoolId"]
            .as_str()
            .filter(|s| !s.is_empty())
            .unwrap_or(s(&row["produceCardPoolId"]));
        let fresh = !id.is_empty() || has_text(position, "RandomPool");
        if fresh {
            let plan = self.config.plan_type.trim_start_matches("ProducePlanType_");
            if plan.is_empty() || plan == "Unknown" {
                return Err("Random card pool requires the exam planType input".into());
            }
            let pool_row = master.row("ProduceCardPool", id);
            let ratios = arr(&pool_row["produceCardRatios"]);
            let is_select = range.ends_with("Select");
            use std::cell::RefCell;
            use std::collections::HashMap;
            use std::rc::Rc;
            type Key = (u64, u64, usize, usize, bool, bool);
            thread_local! {
                static FRESH_POOL_CACHE: RefCell<HashMap<Key, Rc<[(usize, i32, usize)]>>> =
                    RefCell::new(HashMap::new());
            }
            let key: Key = (
                master.cache_id,
                self.config.cache_id,
                pool_row as *const Cell as usize,
                search.row as *const Cell as usize,
                is_select,
                upgrade_only,
            );
            let cached = FRESH_POOL_CACHE.with_borrow(|m| m.get(&key).cloned());
            let entries: Rc<[(usize, i32, usize)]> = if let Some(hit) = cached {
                hit
            } else {
                let mut built = Vec::new();
                for (ri, ratio) in ratios.iter().enumerate() {
                    let Some(id) = ratio_id(ratio).filter(|id| !id.is_empty()) else {
                        continue;
                    };
                    let cid = id.as_ref();
                    let copies = if is_select {
                        1
                    } else {
                        n(&ratio["ratio"]).max(0) as usize
                    };
                    if copies == 0 {
                        continue;
                    }
                    let up = n(&ratio["upgradeCount"]);
                    let cp = s(&master.card(cid, up)["planType"])
                        .trim_start_matches("ProducePlanType_");
                    if (cp != "Common" && cp != plan && !self.config.plan_whitelist.contains(cid))
                        || self.config.card_blacklist.contains(cid)
                    {
                        continue;
                    }
                    if matches_form(master, search, cid, up, None)?
                        && (!upgrade_only
                            || up == 0 && master.card_can_upgrade(cid, 0) == Some(true))
                    {
                        built.push((ri, up, copies));
                    }
                }
                let rc: Rc<[(usize, i32, usize)]> = Rc::from(built);
                FRESH_POOL_CACHE.with_borrow_mut(|m| {
                    if m.len() >= 512 {
                        m.clear();
                    }
                    m.insert(key, Rc::clone(&rc));
                });
                rc
            };
            for &(ri, up, copies) in entries.iter() {
                let id = ratio_id(&ratios[ri]).unwrap();
                visit(Candidate::Fresh { id, up }, copies);
            }
            return Ok(true);
        } else {
            let target = has_text(position, "Target")
                || has_text(position, "Self")
                || has_text(position, "Playing");
            let all = has_text(position, "DeckAll");
            let not_lost = has_text(position, "NotLost");
            let piles: &[&str] = if has_text(position, "PlayHand") {
                &["hand"]
            } else if target {
                &[]
            } else if has_text(position, "Hold") {
                &["hold"]
            } else if not_lost {
                &["hand", "deck", "grave", "hold"]
            } else if has_text(position, "Hand") {
                &["hand"]
            } else if has_text(position, "DeckGrave") {
                &["deck", "grave"]
            } else if has_text(position, "Grave") {
                &["grave"]
            } else if has_text(position, "Lost") {
                &["lost"]
            } else if all {
                &PILES
            } else {
                &["deck"]
            };
            if piles.contains(&"deck") {
                self.x.deck_audit |= crate::DECK_AUDIT_NONTOP;
            }
            if (self.x.deck_audit & crate::DECK_AUDIT_DREW) != 0 && piles.contains(&"hand") {
                self.x.deck_audit |= crate::DECK_AUDIT_HAND_AFTER_DRAW;
            }
            let playing = self
                .x
                .playing
                .filter(|&c| target || (all || not_lost) && self.card(c).id_truthy());
            let iter = piles
                .iter()
                .flat_map(|p| self.pools.get(p).iter().copied())
                .chain(playing);
            for c in iter {
                if search.matches(master, self.card(c))?
                    && (!upgrade_only || self.can_temporarily_upgrade(self.card(c)))
                {
                    visit(Candidate::Live(c), 1);
                }
            }
        }
        Ok(fresh)
    }
    fn gather<'m>(
        &mut self,
        master: &'m Master,
        search: SearchView<'_>,
        skip_order: bool,
        range: &str,
        upgrade_only: bool,
    ) -> R<Vec<Candidate<'m>>> {
        let mut hits = Vec::new();
        let fresh = self.visit_candidates(master, search, range, upgrade_only, |c, n| {
            hits.resize(hits.len() + n, c)
        })?;
        if !skip_order {
            self.order_search(&mut hits, search.row);
            let limit = n(&search.row["limitCount"]);
            if !fresh && limit > 0 {
                hits.truncate(limit as usize);
            }
        }
        Ok(hits)
    }
    pub fn candidates_for(&mut self, row: &Cell) -> R<Vec<C>> {
        self.candidates_in(SearchView::raw(row))
    }
    pub(crate) fn candidates_in(&mut self, search: SearchView<'_>) -> R<Vec<C>> {
        let master = self.pin_master();
        Ok(self
            .gather(&master, search, false, "", false)?
            .into_iter()
            .map(|h| h.materialize(self))
            .collect())
    }
    pub fn search_count(&mut self, id: &str) -> R<i32> {
        let master = self.pin_master();
        let search = master.search_view(id);
        let row = search.row;
        let mut size = 0;
        let fresh = self.visit_candidates(&master, search, "", false, |_, n| size += n)?;
        if ends(s(&row["orderType"]), "Random") {
            for _ in 0..size {
                self.next_key();
            }
        }
        let limit = n(&row["limitCount"]);
        Ok(if !fresh && limit > 0 {
            (size as i32).min(limit)
        } else {
            size as i32
        })
    }
    #[inline]
    pub(crate) fn matches_search_idx(&mut self, c: C, sidx: usize) -> R<bool> {
        let search = self.master.search_view_at(sidx);
        if search.filter.has(CardFilter::DIRECT_POS) {
            return search.matches(&self.master, self.card(c));
        }
        let master = self.pin_master();
        let search = master.search_view_at(sidx);
        let row = search.row;
        if n(&row["limitCount"]) <= 0 {
            let mut found = false;
            let mut size = 0;
            self.visit_candidates(&master, search, "", false, |h, n| {
                size += n;
                found |= matches!(h, Candidate::Live(v) if v == c);
            })?;
            if ends(s(&row["orderType"]), "Random") {
                for _ in 0..size {
                    self.next_key();
                }
            }
            return Ok(found);
        }
        Ok(self
            .gather(&master, search, false, "", false)?
            .iter()
            .any(|h| matches!(h, Candidate::Live(v) if *v == c)))
    }
    pub fn matches_search(&mut self, c: C, id: &str) -> R<bool> {
        if id.is_empty() {
            return Ok(true);
        }
        if let Some(sidx) = self.master.search_index(id) {
            return self.matches_search_idx(c, sidx);
        }
        let master = self.pin_master();
        let search = master.search_view(id);
        let row = search.row;
        if row.is_null() {
            let Some(group) = id.strip_prefix("p_card_search-target-") else {
                return Ok(false);
            };
            let group = group.strip_prefix("effect_group-").unwrap_or(group);
            let card = self.card(c);
            return Ok(!group.is_empty()
                && arr(&master.card_of(card)["effectGroupIds"])
                    .iter()
                    .any(|v| s(v) == group || s(v).strip_prefix("effect_group-") == Some(group)));
        }
        if search.filter.has(CardFilter::DIRECT_POS) {
            return search.matches(&master, self.card(c));
        }
        if n(&row["limitCount"]) <= 0 {
            let mut found = false;
            let mut size = 0;
            self.visit_candidates(&master, search, "", false, |h, n| {
                size += n;
                found |= matches!(h,Candidate::Live(v) if v == c);
            })?;
            if ends(s(&row["orderType"]), "Random") {
                for _ in 0..size {
                    self.next_key();
                }
            }
            return Ok(found);
        }
        Ok(self
            .gather(&master, search, false, "", false)?
            .iter()
            .any(|h| matches!(h,Candidate::Live(v) if *v == c)))
    }
    fn pick_bounds(&mut self, effect: &Cell) -> R<(i32, i32)> {
        let mut min = n(&effect["pickCountMin"]);
        let mut max = n(&effect["pickCountMax"]);
        if max == 0 {
            max = min;
        }
        if ends(s(&effect["pickCountType"]), "Shortage") {
            let id = s(&effect["pickCountReferenceProduceCardSearchId"]);
            let found = if id.is_empty() {
                0
            } else {
                self.search_count(id)?
            };
            min = (min - found).max(0);
            max = (max - found).max(0);
        }
        Ok((min, max))
    }
    pub fn pick_cards(&mut self, id: &str, count: i32, effect: &Cell) -> R<Vec<C>> {
        self.pick_filtered(id, count, effect, false)
    }
    fn pick_filtered(
        &mut self,
        id: &str,
        count: i32,
        effect: &Cell,
        upgrade_only: bool,
    ) -> R<Vec<C>> {
        let master = self.pin_master();
        let search = master.search_view(id);
        let row = search.row;
        if s(&effect["effectType"]).ends_with("ExamCardMove")
            && s(&effect["movePositionType"]).ends_with("MovePositionType_Hand")
            && self.pools.hand.len() as i32 >= self.config.settings.hand_limit
        {
            let pos = s(&row["cardPositionType"]);
            let range = s(&effect["pickRangeType"]);
            let includes_hand = [
                "PositionType_Hand",
                "PositionType_NotLost",
                "PositionType_DeckAll",
            ]
            .iter()
            .any(|s| pos.ends_with(s));
            if includes_hand || range.ends_with("Select") {
                let before = self.rng;
                let result = self.pick_impl(&master, search, count, effect, upgrade_only);
                if includes_hand
                    && result
                        .as_ref()
                        .is_ok_and(|cards| cards.iter().any(|c| self.pools.hand.contains(c)))
                {
                    return result;
                }
                self.rng = before;
                result?;
            }
            if s(&row["orderType"]).ends_with("Random") {
                let mut len = 0;
                self.visit_candidates(&master, search, range, upgrade_only, |_, n| len += n)?;
                for _ in 0..len {
                    self.next_key();
                }
            }
            return Ok(Vec::new());
        }
        self.pick_impl(&master, search, count, effect, upgrade_only)
    }
    fn pick_impl(
        &mut self,
        master: &Master,
        search: SearchView<'_>,
        count: i32,
        effect: &Cell,
        upgrade_only: bool,
    ) -> R<Vec<C>> {
        let row = search.row;
        let effect_range = s(&effect["pickRangeType"]);
        let select = has_text(effect_range, "Select");
        let hooked = select && self.has_selector();
        let shortage = if ends(s(&effect["pickCountType"]), "Shortage") {
            Some(self.pick_bounds(effect)?)
        } else {
            None
        };
        if shortage.is_some_and(|(_, max)| max <= 0) && !hooked {
            if has_text(s(&row["orderType"]), "Random") {
                let mut len = 0;
                self.visit_candidates(master, search, effect_range, upgrade_only, |_, n| len += n)?;
                for _ in 0..len {
                    self.next_key();
                }
            }
            return Ok(Vec::new());
        }
        let order = s(&row["orderType"]);
        let random = has_text(order, "Random");
        let mut hits = self.gather(master, search, random, effect_range, upgrade_only)?;
        let limit = n(&row["limitCount"]);
        let mut ordered = false;
        if hooked {
            if random && !hits.is_empty() {
                for _ in 0..hits.len() {
                    self.next_key();
                }
                self.order_search(&mut hits, row);
                ordered = true;
            }
            if limit > 0 {
                hits.truncate(limit as usize);
            }
            let pool: Vec<_> = hits.iter().map(|&h| h.materialize(self)).collect();
            let mut min = n(&effect["pickCountMin"]).max(0);
            let mut max = n(&effect["pickCountMax"]).max(min);
            // Native history carries authoritative indexes, not interactive count
            // bounds. Only the external selector runs choiceBounds at Select time.
            if self.x.history_actions.is_null() && s(&effect["pickCountType"]).ends_with("Shortage")
            {
                let reference =
                    self.search_count(s(&effect["pickCountReferenceProduceCardSearchId"]))?;
                min = (min - reference).max(0);
                max = (max - reference).max(0);
            }
            if let Some(mut indexes) = self.select_indexes(
                &pool,
                min.min(pool.len() as i32),
                max.min(pool.len() as i32),
                effect,
            )? {
                // Validation has rejected duplicate/out-of-range indexes. Preserve
                // native candidate order without silently discarding bad indexes.
                indexes.sort_unstable();
                return Ok(indexes.into_iter().map(|i| pool[i]).collect());
            }
        }
        if hits.is_empty() {
            return Ok(Vec::new());
        }
        let range = if effect_range.is_empty() {
            s(&row["pickRangeType"])
        } else {
            effect_range
        };
        if select
            && self
                .x
                .move_targets
                .as_ref()
                .is_some_and(|v| !v.as_slice().is_empty())
        {
            let take = if count > 0 {
                count as usize
            } else {
                usize::MAX
            };
            let mut picked: Vec<C> = Vec::new();
            let mut chosen = Vec::new();
            let len = self
                .x
                .move_targets
                .as_ref()
                .unwrap()
                .as_slice()
                .len()
                .min(take);
            for i in 0..len {
                let target = &self.x.move_targets.as_ref().unwrap().as_slice()[i];
                let mut candidates = Vec::new();
                let mut exact = false;
                for (index, h) in hits.iter().enumerate() {
                    if chosen.contains(&index)
                        || matches!(h,Candidate::Live(c) if picked.contains(c))
                    {
                        continue;
                    }
                    let (id, up) = h.shape(self);
                    if id != target.id.as_ref() {
                        continue;
                    }
                    let matching = up == target.subscription;
                    if matching && !exact {
                        candidates.clear();
                        exact = true;
                    }
                    if !exact || matching {
                        candidates.push(index);
                    }
                }
                let Some(&first) = candidates.first() else {
                    break;
                };
                let mut index = first;
                let mut c = hits[first].materialize(self);
                if self.config.auto_select && candidates.len() > 1 {
                    let mut best = self.evaluate_card_select(c)?;
                    for &alt in &candidates[1..] {
                        let other = hits[alt].materialize(self);
                        let score = self.evaluate_card_select(other)?;
                        if score > best {
                            best = score;
                            index = alt;
                            c = other;
                        }
                    }
                }
                chosen.push(index);
                picked.push(c);
            }
            if !picked.is_empty() {
                self.x.move_targets.as_mut().unwrap().consume(picked.len());
                if random && !ordered {
                    for _ in 0..hits.len() * 2 {
                        self.next_key();
                    }
                }
                return Ok(picked);
            }
        }
        if !has_text(range, "Random") {
            if random && !ordered {
                for _ in 0..hits.len() {
                    self.next_key();
                }
                self.order_search(&mut hits, row);
            }
            if self.x.move_targets.is_some()
                && has_text(range, "Select")
                && !effect.is_null()
                && n(&effect["pickCountMin"]) == 0
            {
                return Ok(Vec::new());
            }
            let desired = shortage.map_or_else(
                || {
                    if count > 0 {
                        count as usize
                    } else {
                        hits.len()
                    }
                },
                |(_, max)| max.max(0) as usize,
            );
            let take = desired
                .min(if limit > 0 {
                    limit as usize
                } else {
                    hits.len()
                })
                .min(hits.len());
            let start = if has_text(range, "Select")
                && has_text(s(&row["cardPositionType"]), "Hand")
                && !ends(s(&effect["movePositionType"]), "MovePositionType_Hand")
            {
                hits.len() - take
            } else {
                0
            };
            return Ok(hits[start..start + take]
                .iter()
                .map(|&h| h.materialize(self))
                .collect());
        }
        let len = hits.len();
        let last = has_text(order, "Last");
        let mut ranked: Vec<_> = hits
            .into_iter()
            .enumerate()
            .map(|(i, h)| (h, if last { len - i - 1 } else { i }))
            .collect();
        if random && !ordered {
            for _ in 0..len {
                self.next_key();
            }
            self.order_search(&mut ranked, row);
        }
        if limit > 0 {
            ranked.truncate(limit as usize);
        }
        let (min, max) = if let Some(v) = shortage {
            v
        } else {
            self.pick_bounds(effect)?
        };
        let sampled = self
            .next_rand((max.wrapping_add(1).wrapping_sub(min)) as u32)
            .wrapping_add(min as u32);
        self.ordered_random(&mut ranked);
        ranked.truncate(sampled as usize);
        if ranked.len() > 1 {
            for (hit, rank) in &mut ranked {
                if let Candidate::Live(c) = hit {
                    if let Some(i) = PILES
                        .iter()
                        .rev()
                        .find_map(|p| self.pools.get(p).iter().rposition(|v| v == c))
                    {
                        *rank = i;
                    }
                }
            }
            ranked.sort_by_key(|&(_, rank)| rank);
        }
        Ok(ranked
            .into_iter()
            .map(|(h, _)| h.materialize(self))
            .collect())
    }
}

impl Engine {
    fn stamp_card(&mut self, c: C) {
        if !self.card(c).has_uid() {
            let uid = self.x.next_uid.max(1);
            self.card_mut(c).set_uid(uid);
            self.x.next_uid = uid + 1;
        }
    }
    /// Restamp once on capture import. Moves never change an instance's UID, and forks
    /// inherit the same arena handles and UID counter; a new card gets a new identity.
    pub fn stamp_cards(&mut self) {
        let mut seen = std::collections::HashSet::new();
        let mut uid = 1;
        let mut visit = |c: C, uid: &mut i32| {
            if seen.insert(c) {
                let old = *uid;
                *uid += 1;
                Some(old)
            } else {
                None
            }
        };
        for p in PILES {
            for i in 0..self.pools.get(p).len() {
                let c = self.pools.get(p)[i];
                if let Some(k) = visit(c, &mut uid) {
                    self.card_mut(c).set_uid(k);
                }
            }
        }
        for l in 0..self.future_deck.len() {
            for i in 0..self.future_deck[l].len() {
                let c = self.future_deck[l][i];
                if let Some(k) = visit(c, &mut uid) {
                    self.card_mut(c).set_uid(k);
                }
            }
        }
        for i in 0..self.x.pending_hand_arrivals.len() {
            let c = self.x.pending_hand_arrivals[i];
            if let Some(k) = visit(c, &mut uid) {
                self.card_mut(c).set_uid(k);
            }
        }
        for row in Arc::make_mut(&mut self.x.native_created_cards) {
            if row.is_object() {
                row["_uid"] = uid.into();
                uid += 1;
            }
        }
        for i in 0..self.x.pending_force_plays.len() {
            let c = self.x.pending_force_plays[i].card;
            if let Some(k) = visit(c, &mut uid) {
                self.card_mut(c).set_uid(k);
            }
        }
        if let Some(c) = self.x.playing {
            if let Some(k) = visit(c, &mut uid) {
                self.card_mut(c).set_uid(k);
            }
        }
        self.x.next_uid = uid;
    }
    fn can_roll_arrival_support_upgrades(&self) -> bool {
        self.x.active_enchant.is_none()
            && !self.x.in_turn_start
            && !self.x.in_gimmick
            && (!self.x.in_scheduled || self.x.scheduled_source.as_deref() != Some("item"))
    }
    fn hand_slots(&self) -> usize {
        (self.config.settings.hand_limit.max(0) as usize).saturating_sub(self.pools.hand.len())
    }
    pub fn refill_from_future(&mut self) {
        while self.pools.deck.is_empty() && !self.future_deck.is_empty() {
            self.x.deck_audit |= crate::DECK_AUDIT_NONTOP;
            let mut layer = self.future_deck.remove(0);
            self.shuffle(&mut layer);
            self.pools.deck = layer;
        }
    }
    fn shuffle_deck(&mut self) {
        self.x.deck_audit |= crate::DECK_AUDIT_NONTOP;
        let mut deck = std::mem::take(&mut self.pools.deck);
        self.shuffle(&mut deck);
        self.pools.deck = deck;
    }
    pub fn shuffle_grave_into_deck(&mut self) -> R {
        self.pools.deck.append(&mut self.pools.grave);
        self.shuffle_deck();
        Ok(())
    }
    pub fn shuffle_lost_into_deck(&mut self) -> R {
        self.pools.deck.append(&mut self.pools.lost);
        self.shuffle_deck();
        Ok(())
    }
    pub fn recycle_grave(&mut self) -> R<bool> {
        if !self.config.grave_recycle || self.pools.grave.is_empty() {
            return Ok(false);
        }
        self.shuffle_grave_into_deck()?;
        Ok(true)
    }
    pub fn draw(&mut self, count: i32, opts: &Cell) -> R {
        native_span!(Deal);
        let requested = (count.max(0) as usize).min(self.hand_slots());
        if requested == 0 {
            return Ok(());
        }
        let mut stack_buf = [0usize; 16];
        let mut heap_buf = Vec::new();
        let mut drawn_len = 0usize;
        while drawn_len < requested {
            if self.pools.deck.is_empty() {
                self.refill_from_future();
            }
            if self.pools.deck.is_empty() && !self.recycle_grave()? {
                break;
            }
            let take = (requested - drawn_len).min(self.pools.deck.len());
            if requested <= 16 {
                for c in self.pools.deck.drain(..take) {
                    stack_buf[drawn_len] = c;
                    drawn_len += 1;
                }
            } else {
                heap_buf.extend(self.pools.deck.drain(..take));
                drawn_len = heap_buf.len();
            }
        }
        let drawn: &[C] = if requested <= 16 {
            &stack_buf[..drawn_len]
        } else {
            &heap_buf[..]
        };
        if !drawn.is_empty() {
            self.x.deck_audit |= crate::DECK_AUDIT_DREW;
        }
        self.pools.hand.extend_from_slice(drawn);
        if self.can_roll_arrival_support_upgrades() {
            self.check_support_card_upgrades(drawn)?;
        }
        let defer = b(&opts["isTurnStartDraw"]);
        for &c in drawn {
            self.apply_card_move_trigger_code(c, crate::master::MOVE_TRIG_HAND, defer)?;
        }
        Ok(())
    }
    pub fn release_held_cards_after_turn_start(&mut self) -> R<Vec<C>> {
        let released = std::mem::take(&mut self.pools.hold);
        self.pools.hand.extend_from_slice(&released);
        for &c in &released {
            self.apply_card_move_trigger(c, "Hand", true)?;
        }
        Ok(released)
    }
    pub fn drain_pending_force_plays(&mut self) -> R {
        let mut i = 0;
        while !self.is_finished() && i < self.x.pending_force_plays.len() {
            if self.x.pending_force_plays[i].command_owned {
                i += 1;
                continue;
            }
            let entry = self.x.pending_force_plays.remove(i).unwrap();
            self.force_play_card(entry.card, entry.free)?;
        }
        Ok(())
    }
    pub fn drain_pending_hand_moves(&mut self) -> R {
        for c in std::mem::take(&mut self.x.pending_hand_arrivals) {
            self.apply_card_move_trigger(c, "Hand", false)?;
        }
        Ok(())
    }
    fn apply_card_move_trigger(&mut self, c: C, trigger_type: &str, defer: bool) -> R {
        self.apply_card_move_trigger_code(c, crate::master::parse_move_trigger_type(trigger_type), defer)
    }
    fn apply_card_move_trigger_code(&mut self, c: C, want_trig: u8, defer: bool) -> R {
        let card = self.card(c);
        if card.move_effect_used_turn() == Some(self.turn.into()) {
            return Ok(());
        }
        let (trig_ty, entries) = self.master.move_trigger_of(card);
        if trig_ty != want_trig || entries.is_empty() {
            return Ok(());
        }
        let master = self.pin_master();
        let (_, entries) = master.move_trigger_of(self.card(c));
        let mut pending = [0usize; 8];
        let mut pending_len = 0usize;
        let mut pending_heap = Vec::new();
        for &(eidx, tidx) in entries {
            if let Some(ti) = tidx {
                if !self.check_compiled_trigger(ti, crate::enchants::Gate::Captured(&Cell::Null))? {
                    continue;
                }
            }
            if pending_len < 8 {
                pending[pending_len] = eidx;
                pending_len += 1;
            } else {
                if pending_heap.is_empty() {
                    pending_heap.extend_from_slice(&pending);
                }
                pending_heap.push(eidx);
            }
        }
        if pending_len == 0 {
            return Ok(());
        }
        if want_trig == crate::master::MOVE_TRIG_HAND && (self.x.deck_audit & crate::DECK_AUDIT_DREW) != 0 {
            self.x.deck_audit |= crate::DECK_AUDIT_HAND_AFTER_DRAW;
        }
        if want_trig == crate::master::MOVE_TRIG_HAND && defer {
            if !self.x.pending_hand_arrivals.contains(&c) {
                self.x.pending_hand_arrivals.push(c);
            }
            return Ok(());
        }
        let turn = self.turn;
        self.card_mut(c).set_move_effect_used_turn(turn);
        let phase = self.x.trigger_phase.replace("enter");
        let enchant = self.x.active_enchant.take();
        let scheduled = std::mem::take(&mut self.x.in_scheduled);
        let current = self.x.scheduled_source.take();
        let effs: &[usize] = if pending_heap.is_empty() {
            &pending[..pending_len]
        } else {
            &pending_heap[..]
        };
        let result = effs
            .iter()
            .try_for_each(|&eidx| self.apply_effect(master.effect_at(eidx), Some(c), None));
        self.x.trigger_phase = phase;
        self.x.active_enchant = enchant;
        self.x.in_scheduled = scheduled;
        self.x.scheduled_source = current;
        result?;
        self.flush_aggressive_hooks()?;
        if want_trig == crate::master::MOVE_TRIG_HAND {
            self.drain_pending_force_plays()?;
        }
        Ok(())
    }
    pub fn revert_support_upgrades(&mut self, c: C) -> R {
        let card = self.card(c);
        let prior = card.upgrade_count();
        // A relocation of an already normalized form need not detach its COW record.
        if card.support_normalized() {
            return Ok(());
        }
        let new = card
            .base_upgrade_count()
            .map_or(prior, |base| base + card.effect_levels());
        self.card_mut(c).clear_support_upgrades(new);
        let master = self.pin_master();
        self.card_mut(c).bind_form(&master);
        if prior != new {
            self.arm_card_growth(&[c])?;
        }
        Ok(())
    }
    pub fn check_support_card_upgrades(&mut self, cards: &[C]) -> R {
        if cards.is_empty() || self.config.support_cards.is_empty() {
            return Ok(());
        }
        let cfg = self.pin_config();
        let supports = cfg.support_cards.as_ref();
        for &c in cards {
            if self.card(c).has_support_upgrades() {
                self.revert_support_upgrades(c)?;
            }
        }
        let mut eligible = [0usize; 16];
        let mut eligible_heap = Vec::new();
        for &c in cards {
            let card = self.card(c);
            if self.master.card_can_upgrade_of(card) != Some(true) {
                continue;
            }
            let target = self.current_target_parameter().unwrap_or("");
            let mut elig_len = 0usize;
            eligible_heap.clear();
            // Filter the entire support list against the original form before granting levels.
            for (si, sc) in supports.iter().enumerate() {
                let param = s(&sc["filterParameterType"]);
                if !param.is_empty()
                    && !["Unknown", "None", "0", target]
                        .iter()
                        .any(|v| param.eq_ignore_ascii_case(v))
                {
                    continue;
                }
                if self
                    .x
                    .turn_used_support_cards
                    .contains(&sc["supportCardId"])
                {
                    continue;
                }
                let search = self.master.search_view(s(&sc["cardSearchId"]));
                if search.matches(&self.master, self.card(c))? {
                    if elig_len < 16 {
                        eligible[elig_len] = si;
                        elig_len += 1;
                    } else {
                        if eligible_heap.is_empty() {
                            eligible_heap.extend_from_slice(&eligible);
                        }
                        eligible_heap.push(si);
                    }
                }
            }
            let elig_slice: &[usize] = if eligible_heap.is_empty() {
                &eligible[..elig_len]
            } else {
                &eligible_heap[..]
            };
            for &si in elig_slice {
                let sc = &supports[si];
                let prev_sup = self.x.in_support_upgrade_roll;
                self.x.in_support_upgrade_roll = true;
                let roll = self.next_rand(1000) as i32;
                self.x.in_support_upgrade_roll = prev_sup;
                if roll >= n(&sc["produceCardUpgradePermil"]) {
                    continue;
                }
                let sid = &sc["supportCardId"];
                if !self.x.turn_used_support_cards.contains(sid) {
                    self.x.turn_used_support_cards.push(sid.clone());
                }
                let card = self.card(c);
                let up = card.upgrade_count();
                if self.master.card_can_upgrade_of(card) != Some(true) {
                    continue;
                }
                let master = self.pin_master();
                let card = self.card_mut(c);
                if card.base_upgrade_count().is_none() {
                    card.set_base_upgrade_count(up - card.effect_levels());
                }
                card.set_upgrade_count(up + 1);
                card.bind_form(&master);
                card.push_support(sid.clone());
            }
        }
        self.arm_card_growth(cards)
    }
    pub fn upgrade_hand(&mut self, search: &str, effect: &Cell) -> R {
        if (self.x.deck_audit & crate::DECK_AUDIT_DREW) != 0 {
            self.x.deck_audit |= crate::DECK_AUDIT_HAND_AFTER_DRAW;
        }
        let cards = if search.is_empty() {
            self.pools
                .hand
                .iter()
                .copied()
                .filter(|&c| self.can_temporarily_upgrade(self.card(c)))
                .collect()
        } else {
            self.pick_filtered(search, 0, effect, true)?
        };
        let master = self.pin_master();
        for &c in &cards {
            let card = self.card(c);
            let up = card.upgrade_count();
            let can = master.card_can_upgrade_of(card) == Some(true);
            let card = self.card_mut(c);
            if can {
                card.set_upgrade_count(up + 1);
                card.bind_form(&master);
            } else {
                card.pop_support();
            }
            card.finish_upgrade();
        }
        self.arm_card_growth(&cards)?;
        Ok(())
    }
    fn insert_deck_random(&mut self, cards: &[C]) {
        if !cards.is_empty() {
            self.x.deck_audit |= crate::DECK_AUDIT_NONTOP;
        }
        let bound = self.pools.deck.len() as u32;
        if let &[c] = cards {
            let i = self.next_rand(bound) as usize;
            self.pools.deck.insert(i, c);
            return;
        }
        let mut keyed: Vec<_> = cards
            .iter()
            .enumerate()
            .map(|(ordinal, &c)| (self.next_rand(bound) as usize, ordinal, c))
            .collect();
        keyed.sort_unstable_by_key(|&(i, ordinal, _)| (i, ordinal));
        self.pools.deck.reserve(cards.len());
        for (i, _, c) in keyed {
            self.pools.deck.insert(i, c);
        }
    }
    fn append_hold(&mut self, cards: &[C]) -> R {
        self.pools.hold.extend_from_slice(cards);
        let overflow = self
            .pools
            .hold
            .len()
            .saturating_sub(self.config.settings.hold_limit.max(0) as usize);
        self.pools.grave.extend(self.pools.hold.drain(..overflow));
        for &c in cards {
            self.apply_card_move_trigger(c, "Hold", false)?;
        }
        Ok(())
    }
    fn fire_lost(&mut self, cards: &[C]) -> R {
        for &c in cards {
            self.fire_phase(
                &["ProduceExamPhaseType_ExamCardMoveLost"],
                crate::enchants::PhaseEvent {
                    card: Some(c),
                    ..Default::default()
                },
            )?;
        }
        Ok(())
    }
    pub fn move_cards(&mut self, cards: &[C], position: &str, opts: &Cell) -> R {
        native_span!(Move);
        if cards.is_empty() {
            return Ok(());
        }
        // Most commands already supply a unique, source-grouped slice. Reuse it; only
        // normalize an actual interleave or duplicate. There are five piles + detached.
        let source = |c| {
            PILES
                .iter()
                .position(|p| self.pools.get(p).contains(&c))
                .unwrap_or(5)
        };
        let mut rank = [usize::MAX; 6];
        let mut groups = 0;
        let mut previous = 0;
        let mut normalize = false;
        if cards.len() > 1 {
            for (i, &c) in cards.iter().enumerate() {
                let k = source(c);
                if rank[k] == usize::MAX {
                    rank[k] = groups;
                    groups += 1;
                }
                normalize |= previous > rank[k] || cards[..i].contains(&c);
                previous = rank[k];
            }
        }
        let mut grouped;
        let selected = if normalize {
            grouped = Vec::with_capacity(cards.len());
            for r in 0..groups {
                for &c in cards {
                    if rank[source(c)] == r && !grouped.contains(&c) {
                        grouped.push(c);
                    }
                }
            }
            &grouped[..]
        } else {
            cards
        };
        let deck_before = self.pools.deck.len();
        let hand_before = self.pools.hand.len();
        for p in PILES {
            self.pools.get_mut(p).retain(|c| !selected.contains(c));
        }
        if self.pools.deck.len() != deck_before {
            self.x.deck_audit |= crate::DECK_AUDIT_NONTOP;
        }
        if (self.x.deck_audit & crate::DECK_AUDIT_DREW) != 0 && self.pools.hand.len() != hand_before {
            self.x.deck_audit |= crate::DECK_AUDIT_HAND_AFTER_DRAW;
        }
        for &c in selected {
            self.revert_support_upgrades(c)?;
        }
        let is_hand = has_text(position, "Hand");
        let is_hold = !is_hand && has_text(position, "Hold");
        let selected = if is_hand {
            let n = self.hand_slots().min(selected.len());
            if n < selected.len() {
                self.x.deck_audit |= crate::DECK_AUDIT_NONTOP;
            }
            self.pools.deck.splice(..0, selected[n..].iter().copied());
            &selected[..n]
        } else {
            selected
        };
        if is_hold {
            return self.append_hold(selected);
        }
        if is_hand
            && b(&opts["rollUpgrades"])
            && self.can_roll_arrival_support_upgrades()
        {
            self.check_support_card_upgrades(selected)?;
        }
        for &c in selected {
            if self.card(c).has_hold_release() {
                self.card_mut(c).clear_hold_release();
            }
        }
        if is_hand {
            self.pools.hand.extend_from_slice(selected);
            for &c in selected {
                self.apply_card_move_trigger_code(c, crate::master::MOVE_TRIG_HAND, false)?;
            }
        } else if has_text(position, "Grave") {
            self.pools.grave.extend_from_slice(selected);
        } else if has_text(position, "Lost") {
            self.pools.lost.extend_from_slice(selected);
            self.fire_lost(selected)?;
        } else if has_text(position, "DeckRandom") {
            self.insert_deck_random(selected);
        } else if has_text(position, "DeckTop") || has_text(position, "DeckFirst") {
            if !selected.is_empty() {
                self.x.deck_audit |= crate::DECK_AUDIT_NONTOP;
            }
            self.pools.deck.splice(..0, selected.iter().copied());
        } else {
            if !selected.is_empty() {
                self.x.deck_audit |= crate::DECK_AUDIT_NONTOP;
            }
            self.pools.deck.extend_from_slice(selected);
        }
        Ok(())
    }
    pub fn move_card(&mut self, c: C, position: &str, _from: Option<&str>) -> R {
        self.move_cards(&[c], position, &Cell::Null)
    }
    pub fn move_played_card(&mut self, position: &str) -> R {
        if let Some(c) = self.x.playing {
            self.move_card(c, position, None)?;
        }
        Ok(())
    }
    pub fn hand_to_grave_and_draw(&mut self) -> R {
        let moved = std::mem::take(&mut self.pools.hand);
        self.move_cards(&moved, "ProduceCardMovePositionType_Grave", &Cell::Null)?;
        self.draw(moved.len() as i32, &Cell::Null)
    }
}

impl Engine {
    fn note_missing_identity(&mut self, id: &str, up: i32, pos: &str) {
        self.x.native_created_applied = false;
        self.x
            .native_created_missing
            .push(data!({"id":id,"upgradeCount":up,"position":pos}));
    }
    fn consume_identities(&mut self, count: usize) {
        self.x.native_created_cursor += count;
        self.x.native_created_used += count;
    }
    fn take_created_guid(&mut self, id: &str, up: i32, position: &str) -> R<Option<Cell>> {
        let source = self
            .x
            .native_created_cards
            .get(self.x.native_created_cursor)
            .unwrap_or(&Cell::Null);
        if source.is_null() || s(&source["id"]) != id || n(&source["upgradeCount"]) != up {
            self.note_missing_identity(id, up, position);
            if self.x.require_native_created_identity {
                return Err(format!(
                    "missing native created-card identity for {id}#{up}"
                ));
            }
            return Ok(None);
        }
        let guid = b(&source["guid"]).then(|| source["guid"].clone());
        self.consume_identities(1);
        Ok(guid)
    }
    pub fn finalize_native_created_identity(&mut self) -> bool {
        let applied = self.x.native_created_missing.is_empty()
            && self.x.native_created_cursor >= self.x.native_created_cards.len();
        self.x.native_created_applied = applied;
        applied
    }
    // All indices in one AddCardImpl are sampled against the original deck size.
    // Hand overflow is similarly split as a batch before any arrival may run.
    fn place_created(&mut self, cards: &[C], position: &str) -> usize {
        if has_text(position, "DeckRandom") {
            self.insert_deck_random(cards);
        } else if has_text(position, "Hand") {
            let fit = self.hand_slots().min(cards.len());
            if fit < cards.len() {
                self.x.deck_audit |= crate::DECK_AUDIT_NONTOP;
            }
            self.pools.deck.splice(..0, cards[fit..].iter().copied());
            self.pools.hand.extend_from_slice(&cards[..fit]);
            return fit;
        } else if has_text(position, "DeckFirst") || has_text(position, "DeckTop") {
            if !cards.is_empty() {
                self.x.deck_audit |= crate::DECK_AUDIT_NONTOP;
            }
            self.pools.deck.splice(..0, cards.iter().copied());
        } else if has_text(position, "Grave") {
            self.pools.grave.extend_from_slice(cards);
        } else if has_text(position, "Lost") {
            self.pools.lost.extend_from_slice(cards);
        } else if has_text(position, "Hold") {
            self.pools.hold.extend_from_slice(cards);
        } else {
            if !cards.is_empty() {
                self.x.deck_audit |= crate::DECK_AUDIT_NONTOP;
            }
            self.pools.deck.extend_from_slice(cards);
        }
        0
    }
    fn created_arrivals(&mut self, cards: &[C]) -> R {
        if self.can_roll_arrival_support_upgrades() {
            self.check_support_card_upgrades(cards)?;
        }
        for &c in cards {
            self.apply_card_move_trigger(c, "Hand", false)?;
        }
        Ok(())
    }
    pub fn create_card_by_id(&mut self, id: &str, position: &str, up: i32) -> R<Option<C>> {
        if id.is_empty() {
            return Ok(None);
        }
        let pos = if has_text(position, "Hand") && self.hand_slots() == 0 {
            "ProduceCardMovePositionType_DeckFirst"
        } else {
            position
        };
        let master = self.pin_master();
        let row = master.card(id, up.max(0));
        let up = if row.is_null() { 0 } else { up.max(0) };
        let guid = self.take_created_guid(id, up, pos)?;
        let mut new = Card::created(id, up, row);
        if let Some(guid) = guid {
            new.set_guid(guid);
        }
        let c = self.add_physical_card(new);
        self.stamp_card(c);
        if self.place_created(&[c], pos) != 0 {
            self.created_arrivals(&[c])?;
        }
        Ok(Some(c))
    }
    pub fn create_cards_by_id(&mut self, effect: &Cell) -> R {
        let id = s(&effect["targetProduceCardId"]);
        let pos = effect["movePositionType"]
            .as_str()
            .filter(|s| !s.is_empty())
            .unwrap_or("ProduceCardMovePositionType_DeckRandom");
        let up = n(&effect["targetUpgradeCount"]).max(0);
        let (min, max) = self.pick_bounds(effect)?;
        let count = if min == max {
            min
        } else {
            self.next_rand(max.wrapping_sub(min) as u32)
                .wrapping_add(min as u32) as i32
        };
        if count <= 0 {
            return Ok(());
        }
        if count == 1 {
            self.create_card_by_id(id, pos, up)?;
            return Ok(());
        }
        let master = self.pin_master();
        let row = master.card(id, up);
        if row.is_null() {
            return Err(format!("Cannot create card without master row: {id}#{up}"));
        }
        let count = count as usize;
        let cursor = self.x.native_created_cursor;
        let batch = self
            .x
            .native_created_cards
            .get(cursor..cursor + count)
            .is_some_and(|rows| {
                rows.iter().all(|r| {
                    s(&r["id"]) == id
                        && n(&r["upgradeCount"]) == up
                        && r["firstSeq"] == rows[0]["firstSeq"]
                })
            });
        if self.x.require_native_created_identity && !batch {
            return Err(format!(
                "missing native created-card identity batch for {id}#{up} x{count}"
            ));
        }
        let template = Card::created(id, up, row);
        let cards: Vec<_> = (0..count)
            .map(|_| {
                let c = self.add_physical_card(template.clone());
                self.stamp_card(c);
                c
            })
            .collect();
        let arrivals = self.place_created(&cards, pos);
        if batch {
            // Native evidence lists indistinguishable creation GUIDs in pool encounter order,
            // not allocation order. Bind only after placement; identities cannot affect RNG.
            let mut next = cursor;
            for pile in PILES {
                for i in 0..self.pools.get(pile).len() {
                    let c = self.pools.get(pile)[i];
                    if c < cards[0] || c > cards[count - 1] {
                        continue;
                    }
                    let guid = &self.x.native_created_cards[next]["guid"];
                    if b(guid) {
                        let guid = guid.clone();
                        self.card_mut(c).set_guid(guid);
                    }
                    next += 1;
                }
            }
            self.consume_identities(count);
        } else {
            for _ in &cards {
                self.note_missing_identity(id, up, pos);
            }
        }
        self.created_arrivals(&cards[..arrivals])?;
        Ok(())
    }
    pub fn create_copies(&mut self, search: &str, count: i32, effect: &Cell) -> R {
        let mut copies = self.pick_cards(search, count, effect)?;
        let pos = effect["movePositionType"]
            .as_str()
            .filter(|s| !s.is_empty() && !ends(s, "Unknown"))
            .unwrap_or("ProduceCardMovePositionType_Hand");
        for c in &mut copies {
            let new = self.card(*c).duplicate();
            let dest = self.add_physical_card(new);
            *c = dest;
            if self.card(dest).has_support_upgrades() {
                self.revert_support_upgrades(dest)?;
            }
            let master = self.pin_master();
            let card = self.card_mut(dest);
            let up = card.upgrade_count();
            let row = master.card(card.id(), up);
            card.fill_copy_defaults(row);
            let id = card.shared_id();
            if let Some(guid) = self.take_created_guid(id.as_deref().unwrap_or(""), up, "copy")? {
                self.card_mut(dest).set_guid(guid);
            }
            self.stamp_card(dest);
        }
        if copies.is_empty() {
            return Ok(());
        }
        if has_text(pos, "Hold") {
            self.append_hold(&copies)?;
        } else {
            let fit = self.place_created(&copies, pos);
            if has_text(pos, "Hand") {
                self.created_arrivals(&copies[..fit])?;
            } else if has_text(pos, "Lost") {
                self.fire_lost(&copies)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod filter_tests {
    use super::*;

    fn master(searches: Cell) -> Master {
        let mut tables = data!({});
        for &key in crate::master_pack::REQUIRED_TABLES { tables[key] = data!([]); }
        tables["ProduceCardSearch"] = searches;
        tables["ProduceCard"] = data!([{"id":"x","upgradeCount":0,"searchTag":"a-B","planType":"Free",
            "category":"Act","costType":"HP","costValue":4,"rarity":2,"playMovePositionType":6}]);
        tables["ProduceExamEffect"] = data!([{"id":"effect","effectType":"ExamBlock"}]);
        tables["ProduceCardGrowEffect"] = data!([{"id":"grow","effectType":"InitialAdd",
            "effectGroupIds":["new-group"],"playProduceExamEffectId":"effect"}]);
        Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap()
    }

    #[test]
    fn compound_pile_names_move_the_physical_card_in_order() {
        let mut b = Engine::empty(Arc::new(master(data!([]))), &mut data!({}));
        let a = b.add_physical_card(Card::fresh("x".into(), 0));
        let other = b.add_physical_card(Card::fresh("x".into(), 0));
        b.pools.deck.extend([other, a]);
        b.move_card(a, "ProduceCardMovePositionType_custom_gRaVe_mode", None).unwrap();
        assert_eq!(b.pools.grave.as_slice(), &[a]);
        b.move_card(a, "Custom_deCKtOP_v2", None).unwrap();
        assert!(b.pools.grave.is_empty());
        assert_eq!(b.pools.deck.as_slice(), &[a, other]);
    }

    #[test]
    fn deck_all_membership_uses_handles_and_preserves_other_card_errors() {
        let m = master(data!([
            {"id":"all","cardPositionType":"ProduceCardPositionType_DeckAll","produceCardIds":["x"]},
            {"id":"last","cardPositionType":"DeckAll","orderType":"Last","limitCount":1},
            {"id":"initial","cardPositionType":"DeckAll","cardStatusType":"Initial"}
        ]));
        let mut b = Engine::empty(Arc::new(m), &mut data!({}));
        let hand = b.add_physical_card(Card::fresh("x".into(), 0));
        let detached = b.add_physical_card(Card::fresh("x".into(), 0));
        let lost = b.add_card(data!({"id":"x","customizeCount":1}));
        b.pools.hand.push(hand);
        b.pools.lost.push(lost);
        assert!(!b.matches_search(detached, "all").unwrap());
        assert!(b.matches_search(lost, "all").unwrap());
        assert!(!b.matches_search(hand, "last").unwrap());
        b.x.playing = Some(detached);
        assert!(b.matches_search(detached, "all").unwrap());
        assert!(b.matches_search(detached, "last").unwrap());
        assert!(b.matches_search(hand, "initial").unwrap_err().contains("ambiguous"));
    }

    #[test]
    fn edited_search_uses_its_own_fields_and_requested_upgrade() {
        let m = master(data!([{"id":"allow"},{"id":"limit","produceCardIds":["x"],"upgradeCounts":[2],
            "cardSearchTag":"A B","planType":"free","cardCategories":["ACT"],"staminaMinMaxType":"MinMax",
            "costType":"hp","staminaMin":4,"staminaMax":4,"cardStatusType":"LostPlay","cardRarities":["2"]}]));
        let card = Card::from_cell(data!({"id":"x","upgradeCount":2}));
        assert_eq!(m.search_view("limit").matches(&m, &card), Ok(true));
        assert_eq!(m.search_view("limit").matches(&m, &Card::fresh("x".into(), 0)), Ok(false));
        assert_eq!(m.search_view("limit").matches(&m, &Card::fresh("missing".into(), 0)), Ok(true));
        for (key, value) in [
            ("cardSearchTag", data!("C")), ("produceCardIds", data!(["y"])), ("upgradeCounts", data!(["2"])),
            ("planType", data!("sense")), ("cardCategories", data!(["other"])), ("cardStatusType", data!("GravePlay")),
            ("cardRarities", data!([3])), ("isCustomized", data!(true)),
        ] {
            let mut edited = m.search("allow").clone();
            edited[key] = value;
            assert_eq!(SearchView::raw(&edited).matches(&m, &card), Ok(false), "{key}");
        }
        let mut costly = m.search("limit").clone();
        costly["staminaMin"] = 5.into();
        assert_eq!(SearchView::raw(&costly).matches(&m, &card), Ok(false));
        costly["staminaMinMaxType"] = "ConditionMinMaxType_Unknown".into();
        assert_eq!(SearchView::raw(&costly).matches(&m, &card), Ok(true));
    }

    #[test]
    fn tickets_and_physical_copies_disagree_after_growth() {
        let m = master(data!([{"id":"extra","effectGroupIds":["NEW GROUP"],"examEffectType":"ProduceExamEffectType_ExamBlock"},
            {"id":"initial","cardStatusType":"Initial"},{"id":"excluded","produceCardIds":["y"],"cardStatusType":"Initial"}]));
        for id in ["extra", "initial"] {
            let view = m.search_view(id);
            assert_eq!(matches_form(&m, view, "x", 0, None), Ok(false));
            assert_eq!(view.matches(&m, &Card::fresh("x".into(), 0)), Ok(false));
            for field in ["customizeGrowEffectIds", "dynamicGrowEffectIds"] {
                let mut copy = data!({"id":"x","customizeCount":1});
                copy[field] = data!(["grow"]);
                let card = Card::from_cell(copy);
                assert_eq!(view.matches(&m, &card), Ok(true));
                assert_eq!(SearchView::raw(view.row).matches(&m, &card), Ok(true));
            }
        }
        let unresolved = Card::from_cell(data!({"id":"x","customizeCount":1}));
        assert!(m.search_view("initial").matches(&m, &unresolved).unwrap_err().contains("ambiguous"));
        assert_eq!(m.search_view("excluded").matches(&m, &unresolved), Ok(false));
    }

    #[test]
    fn added_initial_growth_does_not_poison_form_cache_or_tickets() {
        for grown_first in [false, true] {
            // A dedicated thread owns and drops the cache, including on assertion
            // failure; this regression cannot seed another test's TLS cache.
            std::thread::spawn(move || {
                let m = master(data!([
                    {"id":"initial","cardStatusType":"Initial"},
                    {"id":"ordinary","produceCardIds":["x"]}
                ]));
                let plain = Card::fresh("x".into(), 0);
                let grown = Card::from_cell(data!({"id":"x","addedGrows":[{"growType":"InitialAdd"}]}));
                let copies = if grown_first { [(&grown, true), (&plain, false)] }
                    else { [(&plain, false), (&grown, true)] };
                for _ in 0..2 {
                    for (card, expected) in copies {
                        assert_eq!(m.search_view("initial").matches(&m, card), Ok(expected));
                        assert_eq!(matches_form(&m, m.search_view("initial"), "x", 0, None), Ok(false));
                        assert_eq!(m.search_view("ordinary").matches(&m, card), Ok(true));
                        assert_eq!(matches_form(&m, m.search_view("ordinary"), "x", 0, None), Ok(true));
                    }
                }
            }).join().unwrap();
        }
    }

    fn selection_board() -> Engine {
        let mut board = Engine::empty(Arc::new(master(data!([
            {"id":"deck","cardPositionType":"Deck"},
            {"id":"hand","cardPositionType":"Hand"}
        ]))), &mut data!({}));
        for _ in 0..3 {
            let card = board.add_physical_card(Card::fresh("x".into(), 0));
            board.pools.deck.push(card);
        }
        for _ in 0..2 {
            let card = board.add_physical_card(Card::fresh("x".into(), 0));
            board.pools.hand.push(card);
        }
        board
    }

    fn install_selection(board: &mut Engine, recorded: bool, indexes: Vec<usize>) {
        if recorded {
            board.x.history_actions = crate::replay::History::capture(&data!([{"type":4,"indexes":indexes}]));
        } else {
            board.set_choices(vec![indexes]);
        }
    }

    #[test]
    fn recorded_select_preserves_native_counts_and_candidate_order() {
        let effect = data!({"pickRangeType":"Select","pickCountMin":2,"pickCountMax":2});
        // Replay payloads are authoritative, including explicit empty and short
        // selections; the native simulator does not re-run interactive bounds.
        for indexes in [vec![], vec![2], vec![2, 0], vec![2, 0, 1]] {
            let mut board = selection_board();
            let mut expected = indexes.iter().map(|&i| board.pools.deck[i]).collect::<Vec<_>>();
            expected.sort_unstable();
            install_selection(&mut board, true, indexes);
            assert_eq!(board.pick_cards("deck", 2, &effect).unwrap(), expected);
            assert_eq!(board.x.native_history_cursor, 1);
        }
    }

    #[test]
    fn recorded_and_explicit_select_reject_duplicate_and_out_of_range_indexes() {
        let effect = data!({"pickRangeType":"Select","pickCountMin":0,"pickCountMax":3});
        for recorded in [false, true] {
            for indexes in [vec![0, 0], vec![3], vec![0, usize::MAX]] {
                let mut board = selection_board();
                install_selection(&mut board, recorded, indexes);
                assert!(board.pick_cards("deck", 3, &effect).unwrap_err().contains("invalid Select"));
            }
        }
        for indexes in [data!([-1, 0]), data!([0.5]), data!(["0"])] {
            let mut board = selection_board();
            board.x.history_actions = crate::replay::History::capture(&data!([{"type":4,"indexes":indexes}]));
            assert!(board.pick_cards("deck", 3, &effect).unwrap_err().contains("invalid Select"));
        }
    }

    #[test]
    fn explicit_select_enforces_minimum_and_maximum() {
        let effect = data!({"pickRangeType":"Select","pickCountMin":2,"pickCountMax":2});
        for indexes in [vec![], vec![1], vec![2, 0, 1]] {
            let mut board = selection_board();
            install_selection(&mut board, false, indexes);
            assert!(board.pick_cards("deck", 2, &effect).unwrap_err().contains("invalid Select"));
        }
        let mut board = selection_board();
        let expected = vec![board.pools.deck[0], board.pools.deck[2]];
        install_selection(&mut board, false, vec![2, 0]);
        assert_eq!(board.pick_cards("deck", 2, &effect).unwrap(), expected);
    }

    #[test]
    fn shortage_select_distinguishes_recorded_indexes_from_interactive_bounds() {
        for wanted in [2, 3, 4] {
            let effect = data!({"pickRangeType":"Select","pickCountType":"Shortage",
                "pickCountMin":wanted,"pickCountMax":wanted,"pickCountReferenceProduceCardSearchId":"hand"});
            let needed = (wanted - 2) as usize;
            for recorded in [false, true] {
                let mut board = selection_board();
                let expected = board.pools.deck[..needed].to_vec();
                install_selection(&mut board, recorded, (0..needed).collect());
                assert_eq!(board.pick_cards("deck", wanted, &effect).unwrap(), expected);
            }
            let mut board = selection_board();
            let expected = board.pools.deck.clone();
            install_selection(&mut board, true, vec![2, 0, 1]);
            assert_eq!(board.pick_cards("deck", wanted, &effect).unwrap(), expected);
            let mut board = selection_board();
            install_selection(&mut board, false, vec![2, 0, 1]);
            assert!(board.pick_cards("deck", wanted, &effect).unwrap_err().contains("invalid Select"));
        }
    }

    #[test]
    fn ended_recorded_history_keeps_empty_select_without_consuming_next_action() {
        let effect = data!({"pickRangeType":"Select","pickCountMin":2,"pickCountMax":2});
        for actions in [data!([]), data!([{"type":1},{"type":4,"indexes":[0,1]}])] {
            let mut board = selection_board();
            board.x.history_actions = crate::replay::History::capture(&actions);
            assert_eq!(board.pick_cards("deck", 2, &effect).unwrap(), Vec::<C>::new());
            assert!(board.x.native_history_ended);
            assert_eq!(board.x.native_history_cursor, 0);
            assert_eq!(board.pick_cards("deck", 2, &effect).unwrap(), Vec::<C>::new());
            assert_eq!(board.x.native_history_cursor, 0);
        }
    }
}
