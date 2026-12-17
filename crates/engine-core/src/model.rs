use crate::*;

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Stance {
    pub ty: i32,
    pub step: i32,
}
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Attr {
    pub vocal: i32,
    pub dance: i32,
    pub visual: i32,
}
impl Attr {
    pub fn get(&self, attr: &str) -> i32 {
        match attr {
            "vocal" => self.vocal,
            "dance" => self.dance,
            "visual" => self.visual,
            _ => 0,
        }
    }
    pub fn add(&mut self, attr: &str, n: i32) {
        match attr {
            "vocal" => self.vocal += n,
            "dance" => self.dance += n,
            "visual" => self.visual += n,
            _ => {}
        }
    }
    fn to_cell(&self) -> Cell {
        data!({"vocal":self.vocal,"dance":self.dance,"visual":self.visual})
    }
}
#[derive(Clone, Default)]
pub struct Pools {
    pub hand: Vec<C>,
    pub deck: Vec<C>,
    pub grave: Vec<C>,
    pub lost: Vec<C>,
    pub hold: Vec<C>,
}
impl Pools {
    pub fn get(&self, pool: &str) -> &Vec<C> {
        match pool {
            "hand" => &self.hand,
            "deck" => &self.deck,
            "grave" => &self.grave,
            "lost" => &self.lost,
            "hold" => &self.hold,
            _ => panic!("unknown pool: {pool}"),
        }
    }
    pub(crate) fn get_mut(&mut self, pool: &str) -> &mut Vec<C> {
        match pool {
            "hand" => &mut self.hand,
            "deck" => &mut self.deck,
            "grave" => &mut self.grave,
            "lost" => &mut self.lost,
            "hold" => &mut self.hold,
            _ => panic!("unknown pool: {pool}"),
        }
    }
}

#[inline]
fn advance(state: &mut u32) {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
}
/// Lemire scaling uses the old state; even a guaranteed result consumes the draw.
#[inline]
pub(crate) fn next_rand(state: &mut u32, bound: u32) -> u32 {
    let result = ((*state as u64 * bound as u64) >> 32) as u32;
    advance(state);
    result
}

/// Counts are integers in the simulator. Preserve noncanonical capture values and
/// extra keys for observation until the corresponding counter is first updated.
#[derive(Clone, Default)]
pub struct StanceCounts {
    values: [i32; 6],
    wire_extras: Fields,
}
impl StanceCounts {
    #[inline]
    fn slot(key: &str) -> Option<usize> {
        match key {
            "concentration" => Some(0),
            "preservation" => Some(1),
            "fullPower" => Some(2),
            "overPreservation" => Some(3),
            "total" => Some(4),
            "cardDriven" => Some(5),
            _ => None,
        }
    }
    pub(crate) fn load(input: &Cell, stance: i32) -> Self {
        let mut counts = Self::default();
        if let Some(fields) = input.as_object() {
            for (key, value) in fields {
                if let Some(i) = Self::slot(key) {
                    counts.values[i] = n(value);
                    if value == &Cell::from(counts.values[i]) {
                        continue;
                    }
                }
                counts.wire_extras.insert(key.to_owned(), value.clone());
            }
        } else if input.is_number() {
            counts.values[4] = n(input);
            if counts.values[4] == 1 {
                match stance {
                    1 => counts.values[0] = 1,
                    2 | 4 => counts.values[1] = 1,
                    3 => counts.values[2] = 1,
                    _ => (),
                }
            }
        }
        counts
    }
    #[inline]
    pub fn get(&self, key: &str) -> i32 {
        Self::slot(key).map_or_else(
            || self.wire_extras.get(key).map_or(0, n),
            |i| self.values[i],
        )
    }
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn exact_values(&self) -> Option<&[i32; 6]> {
        self.wire_extras.is_empty().then_some(&self.values)
    }
    pub(crate) fn sync_from_array(&mut self, next: [i32; 6]) {
        const KEYS: [&str; 6] = [
            "concentration",
            "preservation",
            "fullPower",
            "overPreservation",
            "total",
            "cardDriven",
        ];
        for i in 0..6 {
            if self.values[i] != next[i] {
                self.values[i] = next[i];
                self.wire_extras.remove(KEYS[i]);
            }
        }
    }
    fn to_cell(&self) -> Cell {
        let mut out = data!({"concentration":self.values[0], "preservation":self.values[1], "fullPower":self.values[2],
            "overPreservation":self.values[3], "total":self.values[4], "cardDriven":self.values[5]});
        for (key, v) in &self.wire_extras {
            out[key] = v.clone();
        }
        out
    }
}

#[derive(Clone, Debug)]
pub struct Played {
    pub turn: i32,
    /// The physical identity is stable; the level at play can differ after a support reversion.
    pub card: C,
    pub upgrade_count: i32,
    pub stamina_cost: i32,
    pub review_cost: i32,
    pub free: bool,
    pub forced: bool,
}
impl Played {
    pub fn key(&self, board: &Engine) -> String {
        format!("{}#{}", board.card(self.card).id(), self.upgrade_count)
    }
    fn to_cell(&self, board: &Engine) -> Cell {
        data!({"turn":self.turn, "key":self.key(board), "staminaCost":self.stamina_cost,
            "reviewCost":self.review_cost, "free":self.free, "forced":self.forced})
    }
}

#[derive(Clone)]
pub struct Drink {
    id: Option<Arc<str>>,
    id_hash: u64,
    pub uses: i32,
    pub(crate) timing_class: u8,
    extras: Fields,
}
impl Drink {
    pub(crate) fn new(row: Cell) -> R<Self> {
        let (id, extras) = match row {
            Cell::String(id) => (Some(id), Fields::new()),
            Cell::Object(mut fields) => {
                fields.remove("uses");
                let id = if matches!(fields.get("id"), Some(Cell::String(_))) {
                    match fields.remove("id") {
                        Some(Cell::String(id)) => Some(id),
                        _ => unreachable!(),
                    }
                } else {
                    None
                };
                (id, fields)
            }
            Cell::Null => (None, Fields::new()),
            _ => return Err("drink inventory entry must be an object or an ID".into()),
        };
        let mut h: u64 = 0xcbf29ce484222325 ^ 0x9999_aaaa_bbbb_cccc;
        for &b in id.as_deref().unwrap_or("").as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        Ok(Self {
            id,
            id_hash: h,
            extras,
            uses: 1,
            timing_class: 0,
        })
    }
    #[inline]
    pub fn id(&self) -> &str {
        self.id.as_deref().unwrap_or("")
    }
    #[inline]
    pub(crate) fn id_hash(&self) -> u64 {
        self.id_hash
    }
    pub(crate) fn detach_for_thread(&self) -> Self {
        Self {
            id: self.id.as_deref().map(Arc::from),
            id_hash: self.id_hash,
            uses: self.uses,
            timing_class: self.timing_class,
            extras: self.extras.clone(),
        }
    }
}
impl data::ToCell for Drink {
    fn to_cell(&self) -> Cell {
        let mut row = Cell::Object(self.extras.clone());
        if let Some(id) = &self.id {
            row["id"] = Cell::String(Arc::clone(id));
        }
        row["uses"] = self.uses.into();
        row
    }
}

pub const DECK_AUDIT_NONTOP: u8 = 1;
pub const DECK_AUDIT_RNG: u8 = 2;
pub const DECK_AUDIT_DREW: u8 = 4;
pub const DECK_AUDIT_HAND_AFTER_DRAW: u8 = 8;

#[derive(Clone)]
pub struct Engine {
    pub(crate) projection: Arc<WireOverlay>,
    pub(crate) sim: Option<Result<Arc<crate::wire::WireSim>, Arc<str>>>,
}

impl std::ops::Deref for Engine {
    type Target = WireOverlay;

    fn deref(&self) -> &WireOverlay {
        &self.projection
    }
}

impl std::ops::DerefMut for Engine {
    fn deref_mut(&mut self) -> &mut WireOverlay {
        // A caller may mutate any public field (including through a nested mutable borrow).
        // Only the wire projection is authoritative until the next successful import.
        self.sim = None;
        Arc::make_mut(&mut self.projection)
    }
}

/// Lossless wire projection. Kept outside the compact simulation state and shared by
/// forks until changed, including card/status residuals and capture-only diagnostics.
#[derive(Clone)]
pub struct WireOverlay {
    pub master: Arc<Master>,
    pub config: Arc<Config>,
    pub turn: i32,
    pub limit_turn: i32,
    pub limit_border: i32,
    pub play_count: i32,
    pub play_per_turn: i32,
    pub draw_per_turn: i32,
    pub max_stamina: i32,
    pub stamina: i32,
    pub block: i32,
    pub judge_parameter: i32,
    pub turn_score: i32,
    pub full_power_point: i32,
    pub full_power_point_sum: i32,
    pub total_consume_stamina: i32,
    pub block_consumption_sum: i32,
    pub review_consumption_sum: i32,
    pub concentration_consumption_sum: i32,
    pub gimmick_enthusiastic: i32,
    pub gimmick_zeal: i32,
    pub base_plays_spent: i32,
    pub boundary_card_score: i32,
    pub strict: bool,
    pub auto_end_turn: bool,
    pub rng: u32,
    pub stance: Stance,
    pub stance_change_count: StanceCounts,
    pub parameter: Attr,
    pub score_by_attr: Attr,
    pub pools: Pools,
    pub future_deck: Vec<Vec<C>>,
    pub(crate) panic_costs: Vec<(u16, i32)>,
    // Moving a card only moves an index. Sibling branches initially share the physical
    // card records; only a growth/upgrade to that specific copy detaches its record.
    pub(crate) cards: Vec<Arc<Card>>,
    pub statuses: StatusList,
    pub enchantments: Enchantments,
    pub scheduled: Vec<crate::enchant_state::Scheduled>,
    pub drinks: Vec<Drink>,
    pub played: Vec<Played>,
    pub(crate) x: crate::context::Context,
    pub unsupported: Vec<String>,
    pub(crate) audit: bool,
    pub(crate) probes: Vec<Cell>,
    pub(crate) audit_log: Vec<Cell>,
    selectors: Option<Vec<Vec<usize>>>,
}
impl Engine {
    pub(crate) fn empty(master: Arc<Master>, opts: &mut Cell) -> Self {
        let audit = b(&opts["audit"]);
        let mut x = crate::context::Context::default();
        if audit {
            x.history_actions = crate::replay::History::capture(&opts["historyActions"]);
            x.native_history_cursor = n(&opts["historyCursor"]);
            x.choices_by_play = crate::replay::ChoicesByPlay::capture(&opts["choicesByPlay"]);
        }
        let config = Arc::new(Config::new(&master.rules, opts));
        let projection = WireOverlay {
            master,
            config,
            turn: 0,
            limit_turn: 0,
            limit_border: 0,
            play_count: 0,
            play_per_turn: 0,
            draw_per_turn: 0,
            max_stamina: 0,
            stamina: 0,
            block: 0,
            judge_parameter: 0,
            turn_score: 0,
            full_power_point: 0,
            full_power_point_sum: 0,
            total_consume_stamina: 0,
            block_consumption_sum: 0,
            review_consumption_sum: 0,
            concentration_consumption_sum: 0,
            gimmick_enthusiastic: 0,
            gimmick_zeal: 0,
            base_plays_spent: 0,
            boundary_card_score: 0,
            strict: false,
            auto_end_turn: false,
            rng: 0,
            stance: Stance::default(),
            stance_change_count: StanceCounts::default(),
            parameter: Attr::default(),
            score_by_attr: Attr::default(),
            pools: Pools::default(),
            future_deck: Vec::new(),
            panic_costs: Vec::new(),
            cards: Vec::new(),
            statuses: StatusList::default(),
            enchantments: Enchantments::default(),
            scheduled: Vec::new(),
            drinks: Vec::new(),
            played: Vec::new(),
            x,
            unsupported: Vec::new(),
            audit,
            probes: Vec::new(),
            audit_log: Vec::new(),
            selectors: None,
        };
        Self { projection: Arc::new(projection), sim: None }
    }
    /// Return a thread-local non-atomic `Rc` handle pinning `self.master` without touching
    /// the shared `Arc<Master>` atomic refcount across worker threads.
    #[inline]
    pub(crate) fn pin_master(&self) -> std::rc::Rc<Arc<Master>> {
        thread_local! {
            static TLS_MASTER: std::cell::RefCell<Option<std::rc::Rc<Arc<Master>>>> = const { std::cell::RefCell::new(None) };
        }
        TLS_MASTER.with(|cell| {
            let mut slot = cell.borrow_mut();
            if let Some(ref cached) = *slot {
                if Arc::ptr_eq(cached, &self.master) {
                    return std::rc::Rc::clone(cached);
                }
            }
            let fresh = std::rc::Rc::new(Arc::clone(&self.master));
            *slot = Some(std::rc::Rc::clone(&fresh));
            fresh
        })
    }
    /// Deep-clone shared `Arc` wrappers (cards, enchantments, statuses, config, drinks) once per
    /// worker thread so 24-thread playout cloning never contends on shared atomic refcount cache lines.
    pub fn detach_for_thread(&self) -> Self {
        let mut copy = self.clone();
        copy.config = Arc::new((*self.config).clone());
        copy.cards = self.cards.iter().map(|c| Arc::new((**c).clone())).collect();
        copy.statuses = self.statuses.detach_for_thread();
        copy.enchantments = self.enchantments.detach_for_thread();
        copy.drinks = self.drinks.iter().map(Drink::detach_for_thread).collect();
        copy.x.native_created_cards = Arc::new((*self.x.native_created_cards).clone());
        copy.sim.clone_from(&self.sim);
        copy
    }
    /// Reset the authoritative simulation and its matching wire projection together.
    pub fn reset_from(&mut self, src: &Self) {
        self.sim.clone_from(&src.sim);
        if let Some(dst) = Arc::get_mut(&mut self.projection) {
            dst.reset_from(&src.projection);
        } else {
            self.projection = Arc::clone(&src.projection);
        }
    }
}

impl WireOverlay {
    #[inline]
    pub(crate) fn card_mut(&mut self, c: C) -> &mut Card {
        Arc::make_mut(&mut self.cards[c])
    }
    fn reset_from(&mut self, src: &Self) {
        if !Arc::ptr_eq(&self.master, &src.master) {
            self.master = Arc::clone(&src.master);
        }
        if !Arc::ptr_eq(&self.config, &src.config) {
            self.config = Arc::clone(&src.config);
        }
        self.turn = src.turn;
        self.limit_turn = src.limit_turn;
        self.limit_border = src.limit_border;
        self.play_count = src.play_count;
        self.play_per_turn = src.play_per_turn;
        self.draw_per_turn = src.draw_per_turn;
        self.max_stamina = src.max_stamina;
        self.stamina = src.stamina;
        self.block = src.block;
        self.judge_parameter = src.judge_parameter;
        self.turn_score = src.turn_score;
        self.full_power_point = src.full_power_point;
        self.full_power_point_sum = src.full_power_point_sum;
        self.total_consume_stamina = src.total_consume_stamina;
        self.block_consumption_sum = src.block_consumption_sum;
        self.review_consumption_sum = src.review_consumption_sum;
        self.concentration_consumption_sum = src.concentration_consumption_sum;
        self.gimmick_enthusiastic = src.gimmick_enthusiastic;
        self.gimmick_zeal = src.gimmick_zeal;
        self.base_plays_spent = src.base_plays_spent;
        self.boundary_card_score = src.boundary_card_score;
        self.strict = src.strict;
        self.auto_end_turn = src.auto_end_turn;
        self.rng = src.rng;
        self.stance = src.stance;
        self.stance_change_count.values = src.stance_change_count.values;
        if !(self.stance_change_count.wire_extras.is_empty() && src.stance_change_count.wire_extras.is_empty()) {
            self.stance_change_count.wire_extras.clone_from(&src.stance_change_count.wire_extras);
        }
        self.parameter = src.parameter;
        self.score_by_attr = src.score_by_attr;
        self.pools.hand.clone_from(&src.pools.hand);
        self.pools.deck.clone_from(&src.pools.deck);
        self.pools.grave.clone_from(&src.pools.grave);
        self.pools.lost.clone_from(&src.pools.lost);
        self.pools.hold.clone_from(&src.pools.hold);
        self.future_deck.clone_from(&src.future_deck);
        self.panic_costs.clone_from(&src.panic_costs);
        let common_cards = self.cards.len().min(src.cards.len());
        for i in 0..common_cards {
            if !Arc::ptr_eq(&self.cards[i], &src.cards[i]) {
                self.cards[i] = Arc::clone(&src.cards[i]);
            }
        }
        if src.cards.len() > common_cards {
            self.cards.extend(src.cards[common_cards..].iter().cloned());
        } else {
            self.cards.truncate(common_cards);
        }
        self.statuses.reset_from(&src.statuses);
        self.enchantments.reset_from(&src.enchantments);
        self.scheduled.clone_from(&src.scheduled);
        self.drinks.clone_from(&src.drinks);
        self.played.clone_from(&src.played);
        self.x.reset_from(&src.x);
        self.unsupported.clone_from(&src.unsupported);
        self.audit = src.audit;
        self.probes.clone_from(&src.probes);
        self.audit_log.clone_from(&src.audit_log);
        self.selectors.clone_from(&src.selectors);
    }
}

impl Engine {
    pub(crate) fn cached_wire_sim(&self) -> Option<&crate::wire::WireSim> {
        self.sim.as_ref()?.as_ref().ok().map(Arc::as_ref)
    }

    #[inline]
    pub fn setting(&self, key: &str) -> i32 {
        self.config.settings.get(key)
    }
    #[inline]
    pub fn card(&self, c: C) -> &Card {
        &self.cards[c]
    }
    pub(crate) fn add_card(&mut self, row: Cell) -> C {
        self.add_physical_card(Card::from_cell(row))
    }
    pub(crate) fn add_physical_card(&mut self, mut card: Card) -> C {
        card.bind_form(&self.master);
        let id = self.cards.len();
        self.cards.push(Arc::new(card));
        self.x.growth_armed = false;
        id
    }
    #[inline]
    pub fn clear_deck_audit(&mut self) {
        Arc::make_mut(&mut self.projection).x.deck_audit = 0;
        if let Some(Ok(sim)) = &mut self.sim {
            Arc::make_mut(sim).observer.deck_audit = 0;
        }
    }
    #[inline]
    pub fn deck_audit_flags(&self) -> u8 {
        self.x.deck_audit
    }
    #[inline]
    pub fn has_support_upgrade_cards(&self) -> bool {
        !self.config.support_cards.is_empty()
    }
    pub fn plan_type(&self) -> &str {
        &self.config.plan_type
    }
    #[inline]
    pub(crate) fn next_key(&mut self) -> u32 {
        if !self.x.in_support_upgrade_roll {
            self.x.deck_audit |= DECK_AUDIT_RNG;
        }
        let r = self.rng ^ 0x8000_0000;
        advance(&mut self.rng);
        r
    }
    pub(crate) fn unmodeled(&mut self, what: &str) -> R {
        self.unsupported.push(what.to_owned());
        if self.strict {
            Err(what.to_owned())
        } else {
            Ok(())
        }
    }
    /// Install a strict caller-supplied Select prefix. Missing choices return the ordered
    /// candidates and legal bounds. Retry on a fresh fork, never on a half-executed branch.
    pub fn set_choices(&mut self, choices: Vec<Vec<usize>>) {
        Arc::make_mut(&mut self.projection).selectors = Some(choices);
    }
    pub(crate) fn has_selector(&self) -> bool {
        self.selectors.is_some() || self.x.history_actions.recorded()
    }
    pub(crate) fn take_selectors(&mut self) -> Option<Vec<Vec<usize>>> {
        if self.selectors.is_some() {
            Arc::make_mut(&mut self.projection).selectors.take()
        } else {
            None
        }
    }
    pub(crate) fn verify_strict_warnings(&self) -> R {
        if self.strict && !self.audit {
            for (key, values) in [
                ("unsupportedGrows", &self.x.unsupported_grows),
                ("unsupportedItems", &self.x.unsupported_items),
                ("unsupportedDrinks", &self.x.unsupported_drinks),
                ("customizationWarnings", &self.x.customization_warnings),
            ] {
                if !values.is_empty() {
                    return Err(format!("{key}: {}", data!(values)));
                }
            }
        }
        Ok(())
    }
    /// Return a serializable view on demand, never required for a solver transition.
    pub fn snapshot(&self, full: bool) -> Cell {
        let mut state = data!({
            "turn":self.turn, "limitTurn":self.limit_turn, "playCount":self.play_count,
            "block":self.block, "stamina":self.stamina, "maxStamina":self.max_stamina,
            "score":self.score_of(), "judgeParameter":self.judge_parameter, "scoreByAttr":self.score_by_attr.to_cell(),
            "finished":self.is_finished(), "rng":{"state":self.rng}, "stance":{"type":self.stance.ty,"step":self.stance.step},
            "stanceChangeCount":self.stance_change_count.to_cell(), "fullPowerPoint":self.full_power_point,
            "fullPowerPointSum":self.full_power_point_sum, "gimmickEnthusiastic":self.gimmick_enthusiastic,
            "statuses":self.statuses.to_cell(), "status":{
                "enthusiastic":self.status_value("enthusiastic"), "review":self.status_value("review"),
                "concentration":self.status_value("concentration"), "playableValueAdd":self.status_value("playableValueAdd"),
                "parameterBuff":self.status_turns("parameterBuff"), "parameterBuffPerTurn":self.status_turns("parameterBuffPerTurn"),
                "staminaConsumptionDown":self.status_turns("staminaConsumptionDown")
            }, "parameterMultiplier":self.parameter_multiplier(), "boundaryCardScore":self.boundary_card_score
        });
        if full {
            state["unsupported"] = data!(self.unsupported);
            state["played"] = Cell::array(self.played.iter().map(|p| p.to_cell(self)).collect());
            state["_nativeHistoryCursor"] = data!(self.x.native_history_cursor);
            state["nativeCreatedApplied"] = self.x.native_created_applied.into();
            state["_nativeCreatedMissing"] = data!(self.x.native_created_missing);
            let pool = |ids: &[C]| {
                Cell::array(
                    ids.iter()
                        .map(|&i| {
                            let card = self.card(i);
                            if self.audit {
                                card.audit_cell()
                            } else {
                                card.to_cell()
                            }
                        })
                        .collect(),
                )
            };
            state["pools"] = data!({"hand":pool(&self.pools.hand), "deck":pool(&self.pools.deck),
                "grave":pool(&self.pools.grave), "lost":pool(&self.pools.lost), "hold":pool(&self.pools.hold)});
            state["drinks"] = data!(self.drinks);
        }
        state
    }
    /// Fast solver command; no JSON request or full-board observation. Discard the
    /// branch on error: a nested effect or Select can fail after payment.
    pub fn take_probes(&mut self) -> Vec<Cell> {
        std::mem::take(&mut Arc::make_mut(&mut self.projection).probes)
    }
    pub fn native_history_cursor(&self) -> i32 {
        self.x.native_history_cursor
    }
    pub fn native_created_applied(&self) -> bool {
        self.x.native_created_applied
    }
    pub fn native_created_missing(&self) -> &[Cell] {
        &self.x.native_created_missing
    }
    pub fn card_at(&self, handle: C) -> &Card {
        &self.cards[handle]
    }
    pub fn status_value_by_kind(&self, kind: &str) -> i32 {
        self.status_value(kind)
    }
    pub fn next_rand_u32(state: &mut u32, bound: u32) -> u32 {
        next_rand(state, bound)
    }
    pub fn remaining_plays(&self) -> i32 {
        let base_left = (self.play_per_turn - self.base_plays_spent).max(0);
        let extra = self.status_value("playableValueAdd").max(0);
        base_left + extra
    }
    /// Run audition exam-entry pipeline: ExamStartExam enchants -> Initial-aware opening deal
    /// -> support-card upgrades -> ExamStartTurn / ExamTurnTimer / StartExamPlay enchants.
    pub fn fire_opening_audition_entry(&mut self) -> R {
        crate::wire::exec_fire_opening_via_sim(self)
    }
    /// Execute a command with explicit `Select` choices (`selects: []` probes whether a Select
    /// prompt is required, returning `Err("SELECT_REQUIRED {...}")`).
    pub fn step_with_selects(&mut self, action: i32, selects: Vec<Vec<usize>>) -> R {
        self.set_choices(selects);
        self.step(action)
    }
    pub fn step(&mut self, action: i32) -> R {
        crate::wire::exec_step_via_sim(self, action)
    }

    pub fn apply_command(&mut self, command: &Cell) -> R {
        crate::wire::exec_apply_command_via_sim(self, command)
    }
}
