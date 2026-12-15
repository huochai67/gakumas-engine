//! Public coordinates, counters and card faces. Visible positions matter for
//! hands and drinks. Hidden piles are compared as multisets of visible faces.
use engine_core::Engine;
use serde_json::Value;

/// Correct the gauges whose totals are public. Never rebuild the locked board from an
/// unordered handout: card identities, RNG, grant provenance and item counters carry history.
pub(crate) fn correct_public_gauges(locked: &mut Engine, public: &Engine, hosted_clock: bool) -> bool {
    let mut changed = locked.full_power_point != public.full_power_point;
    if changed {
        locked.full_power_point = public.full_power_point;
        locked.full_power_point_sum = locked.full_power_point_sum.max(public.full_power_point);
    }
    let stock = public.debuff_blocks();
    if locked.debuff_blocks() != stock {
        changed = true;
        let shield = |s: &engine_core::Status| s.is_kind("antiDebuff");
        if locked.count_statuses("antiDebuff") == 1 && public.count_statuses("antiDebuff") == 1 {
            locked.statuses.iter_mut().find(|s| shield(s)).unwrap().set_uses(stock);
        } else {
            // The screen gives inventory, not which of several grants changed.
            locked.statuses.retain(|s| !shield(s));
            locked.statuses.extend(public.statuses.iter().filter(|s| shield(s)).cloned());
        }
    }
    for (kind, timed) in [
        ("concentration", false), ("review", false), ("enthusiastic", false),
        ("parameterBuff", true), ("parameterBuffPerTurn", true),
    ] {
        let total = |e: &Engine| if timed { crate::policy::scalar_clock::turns(e, kind, hosted_clock) } else { e.status_value(kind) };
        let (forecast, observed) = (total(locked), total(public));
        if forecast == observed { continue; }
        changed = true;
        if locked.count_statuses(kind) == 1 && public.count_statuses(kind) == 1 {
            // Preserve when/how the status was granted; only its quantity was contradicted.
            if timed {
                // The native grant may skip its first tick. Only the difference
                // in displayed boundaries is an error, not that implicit tick.
                let native = observed - (forecast - locked.status_turns(kind));
                if native > 0 { locked.set_status_turns(kind, native); continue; }
            } else if let Some(row) = locked.statuses.iter_mut().find(|s| s.is_kind(kind)) {
                row.set_value(observed);
                continue;
            }
        }
        // Changed stack shape, or a one-boundary observation that the old grant
        // clock cannot represent. Install only the public rows for this kind.
        locked.statuses.retain(|s| !s.is_kind(kind));
        locked.statuses.extend(public.statuses.iter().filter(|s| s.is_kind(kind)).cloned());
    }
    // Anomaly zeal (`熱意`) splits across turn-local `gimmick_zeal` and multi-turn `zeal`
    // statuses; compare the combined active total so turn-local zeal is never double-counted
    // or turned into a permanent status.
    let locked_zeal = locked.status_value("zeal") + locked.gimmick_zeal;
    let public_zeal = public.status_value("zeal") + public.gimmick_zeal;
    if locked_zeal != public_zeal {
        changed = true;
        locked.gimmick_zeal = public.gimmick_zeal;
        locked.statuses.retain(|s| !s.is_kind("zeal"));
        locked.statuses.extend(public.statuses.iter().filter(|s| s.is_kind("zeal")).cloned());
        locked.gimmick_enthusiastic = locked.gimmick_zeal + locked.status_value("zeal");
    }
    changed
}

/// Map an `Engine` action code (using `eng.drinks` indices) back to a legal `UIObs` action value.
pub fn locked_code_to_obs_action(
    eng: &Engine,
    code: i32,
    obs: &Value,
    legal: &[Value],
) -> Option<Value> {
    let want = if code == -1 {
        serde_json::json!(["end"])
    } else if code >= 0 {
        serde_json::json!(["play", code])
    } else {
        let di = (-2_i64 - code as i64) as usize;
        let drink = eng.drinks.get(di).filter(|d| d.uses > 0)?;
        let occurrence: usize = eng.drinks[..di].iter().filter(|d| d.id() == drink.id())
            .map(|d| d.uses.max(0) as usize).sum();
        let slot = obs.get("drinks")?.as_array()?.iter().enumerate()
            .filter(|(_, v)| v.as_str() == Some(drink.id())).nth(occurrence)?.0;
        serde_json::json!(["drink", slot])
    };
    legal.iter().find(|a| **a == want).cloned()
}

/// The wire expands remaining uses into bottle slots; a replay command indexes
/// the engine's persistent inventory. Preserve the occurrence among identical IDs.
pub(super) fn replay_drink_slot<'a>(visible: &[Value], slot: usize, stock: impl Iterator<Item = (&'a str, i32)>) -> Option<i32> {
    let id = visible.get(slot)?.as_str()?;
    let mut occurrence = visible[..slot].iter().filter(|v| v.as_str() == Some(id)).count();
    for (di, (name, uses)) in stock.enumerate() {
        if name != id { continue; }
        let n = uses.max(0) as usize;
        if occurrence < n { return Some(-2 - di as i32); }
        occurrence -= n;
    }
    None
}

/// Map a `UIObs` action value to the exact `Engine` action code using the fixed `ref_eng.drinks` layout.
pub(crate) fn obs_action_to_engine_code(ref_eng: &Engine, obs: &Value, action: &Value) -> Option<i32> {
    let op = action.get(0).and_then(Value::as_str)?;
    match op {
        "end" => Some(-1),
        "play" => action.get(1).and_then(Value::as_i64).map(|x| x as i32),
        "drink" => {
            let slot = action.get(1).and_then(Value::as_u64)? as usize;
            replay_drink_slot(obs.get("drinks")?.as_array()?, slot,
                ref_eng.drinks.iter().map(|d| (d.id(), d.uses)))
        }
        _ => None,
    }
}

pub(crate) fn public_root_codes(eng: &Engine, obs: &Value, legal: &[Value]) -> Vec<i32> {
    let mut codes = Vec::with_capacity(legal.len());
    for a in legal {
        if let Some(c) = obs_action_to_engine_code(eng, obs, a) {
            if !codes.contains(&c) { codes.push(c); }
        }
    }
    codes
}


/// The values used to price a replay must come from the wire, not a hydrated
/// approximation. Keep positional hands, but only multisets for the other piles.
#[derive(Clone, Eq, PartialEq, Ord, PartialOrd)]
pub(super) struct ReplayFace {
    pub(super) id: Box<str>,
    pub(super) up: i32,
    pub(super) custom: Vec<(Box<str>, i32)>,
    pub(super) grows: Vec<Box<str>>,
}

impl ReplayFace {
    pub(super) fn read(v: &Value) -> Option<Self> {
        let custom = match v.get("c") {
            None => Vec::new(),
            Some(c) => c.as_array()?.iter().map(|pair| {
                Some((pair.get(0)?.as_str()?.into(), i32::try_from(pair.get(1)?.as_i64()?).ok()?))
            }).collect::<Option<_>>()?,
        };
        let grows = match v.get("g") {
            None => Vec::new(),
            Some(g) => g.as_array()?.iter().map(|v| v.as_str().map(Into::into)).collect::<Option<_>>()?,
        };
        Some(Self { id: v.get("id")?.as_str()?.into(),
            up: match v.get("u") { Some(u) => i32::try_from(u.as_i64()?).ok()?, None => 0 }, custom, grows })
    }

    pub(super) fn matches(&self, card: &engine_core::Card, master: &engine_core::Master) -> bool {
        self.id.as_ref() == card.id() && self.up == card.upgrade_count()
            && self.custom.len() == card.bench_customizes().len()
            && self.custom.iter().zip(card.bench_customizes()).all(|((id,n), pair)| {
                let p = engine_core::arr(pair);
                p.first().and_then(|c| c.as_str()) == Some(id.as_ref())
                    && p.get(1).and_then(|c| c.as_i64()) == Some(i64::from(*n))
            })
            && (self.grows.iter().map(AsRef::as_ref).eq(card.visible_grow_ids())
                || self.same_additions(card.visible_grow_ids(), master))
    }

    // Hosted and native trigger batches can report simultaneous lesson gains in
    // different order. Accept a permutation only within a contiguous run of
    // positive LessonAdd grants. Preserve every other position and multiplicity.
    #[cold]
    pub(super) fn same_additions<'a>(&self, actual: impl Iterator<Item = &'a str>, master: &engine_core::Master) -> bool {
        let mut actual: Vec<_> = actual.collect();
        if self.grows.len() != actual.len() { return false; }
        let addition = |id: &str| {
            let row = master.grow(id);
            engine_core::s(&row["growType"]).rsplit('_').next() == Some("LessonAdd")
                && engine_core::n(&row["value"]) > 0
        };
        for (i, want) in self.grows.iter().enumerate() {
            if actual[i] == want.as_ref() { continue; }
            if !addition(want) { return false; }
            let Some(j) = actual[i..].iter().take_while(|id| addition(id))
                .position(|&id| id == want.as_ref()) else { return false; };
            actual.swap(i, i + j);
        }
        true
    }
}

/// First face mismatch in an offline one-step forecast. For unordered piles identify
/// the missing public face and potential alternatives, never dump a hidden deck order.
pub(crate) fn public_face_difference(e: &Engine, obs: &Value) -> Option<Value> {
    for (name, pile) in [("hand",&e.pools.hand), ("deck",&e.pools.deck), ("grave",&e.pools.grave),
                         ("lost",&e.pools.lost), ("hold",&e.pools.hold)] {
        let wire = obs.get(name)?.as_array()?;
        if wire.len() != pile.len() {
            return Some(serde_json::json!({"pile":name,"modelCount":pile.len(),"wireCount":wire.len()}));
        }
        let mut used = vec![false; pile.len()];
        for (pos, raw) in wire.iter().enumerate() {
            let want = ReplayFace::read(raw)?;
            let hit = if name == "hand" {
                want.matches(e.card(pile[pos]), &e.master).then_some(pos)
            } else {
                pile.iter().enumerate().position(|(i,&c)| !used[i] && want.matches(e.card(c), &e.master))
            };
            if let Some(i) = hit { used[i] = true; continue; }
            let alternatives: Vec<_> = pile.iter().map(|&c| e.card(c)).filter(|c| c.id() == want.id.as_ref())
                .map(|c| serde_json::json!({"u":c.upgrade_count(),"c":c.bench_customizes(),
                    "g":c.visible_grow_ids().collect::<Vec<_>>()})).collect();
            return Some(serde_json::json!({"pile":name,"wire":raw,"modelFacesWithId":alternatives}));
        }
    }
    None
}

#[derive(Clone, PartialEq, Eq)]
pub(super) struct ReplayScreen {
    pub(super) turn: i32,
    pub(super) counters: [i32; 5],
    pub(super) hand: Vec<ReplayFace>,
    // Sorted by face, independent of any engine positions or hidden order.
    pub(super) piles: [Vec<ReplayFace>; 4],
    pub(super) drinks: Vec<Box<str>>,
}

pub(super) struct SimScreenCheck {
    turn: i32,
    counters: [i32; 5],
    hand: Vec<(u64, i32)>,
    hold: Vec<(u64, i32)>,
    pile_lens: [usize; 4],
    drinks_rem: i32,
}

pub(super) type ReplaySim = engine_core::sim::SimCore<
    engine_core::sim::NoopObserver,
    engine_core::sim::ExplicitQueueSelect,
>;

impl SimScreenCheck {
    pub(super) fn hand_len(&self) -> usize { self.hand.len() }

    pub(super) fn from_screen(s: &ReplayScreen) -> Self {
        let face = |f: &ReplayFace| {
            let mut h: u64 = 0xcbf29ce484222325;
            for &byte in f.id.as_bytes() {
                h ^= byte as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            (h, f.up)
        };
        Self {
            turn: s.turn,
            counters: s.counters,
            hand: s.hand.iter().map(face).collect(),
            hold: s.piles[2].iter().map(face).collect(),
            pile_lens: [s.piles[0].len(), s.piles[1].len(), s.piles[2].len(), s.piles[3].len()],
            drinks_rem: s.drinks.len() as i32,
        }
    }

    #[inline]
    pub(super) fn matches(&self, sim: &ReplaySim) -> bool {
        if sim.turn() != self.turn
            || sim.score_of() != self.counters[0]
            || sim.stamina() != self.counters[1]
            || sim.block() != self.counters[2]
            || sim.play_count() != self.counters[3]
            || sim.remaining_plays() != self.counters[4]
            || sim.hand_len() != self.hand.len()
            || sim.deck_len() != self.pile_lens[0]
            || sim.grave_len() != self.pile_lens[1]
            || sim.hold_len() != self.pile_lens[2]
            || sim.lost_len() != self.pile_lens[3]
            || sim.drinks_remaining() != self.drinks_rem
        {
            return false;
        }
        for (i, &(want_hash, want_up)) in self.hand.iter().enumerate() {
            let Some((_, h, up, _, _)) = sim.hand_card_info(i) else { return false; };
            if h != want_hash || i32::from(up) != want_up {
                return false;
            }
        }
        // Hold order is not public. Compare counts of each distinct face
        // without sorting or copying the entire simulated card pool.
        self.hold.iter().enumerate().all(|(i, &face)| {
            self.hold[..i].contains(&face) ||
                (0..sim.hold_len()).filter(|&slot| sim.held_card_face(slot) == Some(face)).count()
                    == self.hold[i..].iter().filter(|&&f| f == face).count()
        })
    }

    /// A drink can tutor a card or a play can move it to Hold. Audit the
    /// missing answer in the simulator, independently of its predicted
    /// ranking. None keeps this seed for the full audit. Only a uniquely
    /// matching physical branch may be used to filter later draws.
    pub(super) fn try_transfer(&self, sim: &mut ReplaySim, action: i32) -> Option<bool> {
        use engine_core::sim::FastErr;
        let parent = sim.clone();
        sim.selector_mut().set_choices(Vec::new());
        match sim.step(action) {
            Ok(()) | Err(FastErr::ScoreLimit) => {
                return (sim.unmodeled_len() == 0).then(|| self.matches(sim));
            }
            Err(FastErr::SelectRequired) if sim.unmodeled_len() == 0 => {}
            Err(_) => return None,
        }
        let count = sim.selector().pending_single_count()?;
        if !(1..=64).contains(&count) { return None; }
        let mut hit = None;
        for index in 0..count {
            sim.reset_state_from(&parent);
            sim.step_with_selects(action, vec![vec![index]]).ok()?;
            if sim.unmodeled_len() != 0 { return None; }
            if self.matches(sim) {
                if hit.is_some() { return None; }
                hit = Some(sim.clone());
            }
        }
        if let Some(next) = hit {
            *sim = next;
            Some(true)
        } else {
            Some(false)
        }
    }
}

impl ReplayScreen {
    pub(super) fn read(obs: &Value) -> Option<Self> {
        let pool = |key: &str| obs.get(key)?.as_array()?.iter().map(ReplayFace::read).collect::<Option<Vec<_>>>();
        let num = |k: &str| i32::try_from(obs.get("num")?.get(k)?.as_i64()?).ok();
        let mut piles = [pool("deck")?, pool("grave")?, pool("hold")?, pool("lost")?];
        for pile in &mut piles { pile.sort_unstable(); }
        let mut drinks = obs.get("drinks")?.as_array()?.iter().map(|d| d.as_str().map(Box::<str>::from))
            .collect::<Option<Vec<_>>>()?;
        drinks.sort_unstable();
        Some(Self {
            turn: i32::try_from(obs.pointer("/exam/turn")?.as_i64()?).ok()?,
            counters: [num("score")?, num("stamina")?, num("block")?, num("plays")?, num("playable")?],
            hand: pool("hand")?, piles, drinks,
        })
    }

    pub(super) fn matches(&self, e: &Engine) -> bool {
        if self.turn != e.turn || self.counters != [e.score_of(), e.stamina, e.block, e.play_count, e.remaining_plays()]
            || self.hand.len() != e.pools.hand.len()
            || !self.hand.iter().zip(&e.pools.hand).all(|(f,&c)| f.matches(e.card(c), &e.master))
            || self.drinks.len() != e.drinks.iter().map(|d| d.uses.max(0) as usize).sum::<usize>()
            || !self.drinks.chunk_by(|a,b| a == b).all(|stock| {
                e.drinks.iter().filter(|d| d.id() == stock[0].as_ref()).map(|d| d.uses.max(0) as usize).sum::<usize>() == stock.len()
            }) { return false; }
        self.piles.iter().zip([&e.pools.deck, &e.pools.grave, &e.pools.hold, &e.pools.lost]).all(|(faces, pile)| {
            if faces.len() != pile.len() { return false; }
            // Piles usually fit in a word. Matching consumes one observed copy
            // per physical card, including equal IDs with different modifiers.
            let mut used = 0u128;
            if faces.len() <= 128 {
                pile.iter().all(|&c| {
                    let card = e.card(c);
                    let lo = faces.partition_point(|f| f.id.as_ref() < card.id());
                    for (i, f) in faces.iter().enumerate().skip(lo).take_while(|(_,f)| f.id.as_ref() == card.id()) {
                        let bit = 1u128 << i;
                        if used & bit == 0 && f.matches(card, &e.master) { used |= bit; return true; }
                    }
                    false
                })
            } else {
                faces.chunk_by(|a,b| a == b).all(|group| {
                    pile.iter().filter(|&&c| group[0].matches(e.card(c), &e.master)).count() == group.len()
                })
            }
        })
    }
}
