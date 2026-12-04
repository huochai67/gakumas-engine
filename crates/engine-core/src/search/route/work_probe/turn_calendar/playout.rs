use super::*;

// SplitMix64 finalizer. All addresses are local to the planner; none use the engine RNG.
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

struct Events { turn: i32, base: u64, ordinal: u64 }

impl Events {
    fn new(turn: i32, gene: &impl Fn(i32) -> u64) -> Self {
        Self { turn, base: mix(gene(turn) ^ (u64::from(turn as u32) << 32)), ordinal: 0 }
    }

    // Exactly once per native command, even if forced. A new actual turn starts at zero,
    // whether we arrived by playing a card, ending a turn, or restoring its checkpoint.
    fn next(&mut self, turn: i32, gene: &impl Fn(i32) -> u64) -> u64 {
        if self.turn != turn { *self = Self::new(turn, gene); }
        let event = mix(self.base.wrapping_add(self.ordinal));
        self.ordinal += 1;
        event
    }
}

fn face(b: &Engine, action: i32) -> u64 {
    match action {
        -1 => u64::MAX,
        // Native drink commands name persistent slots, even for two copies of one drink.
        a if a < -1 => (1 << 63) | (-2 - i64::from(a)) as u64,
        a => move_key(b, a, 0), // low 50 face bits (id, upgrade, customization), no hand slot
    }
}

fn pair_tokens(b: &Engine, pair: [i32; 2]) -> [u64; 2] {
    let tokens = pair.map(|a| face(b, a));
    if tokens[0] != tokens[1] { return tokens; }
    // Only two cards can share a face in a native pair. Different physical handles
    // must get different races; the handle is never a stand-in for a hand position.
    pair.map(|a| mix(tokens[0] ^ mix(b.pools.hand[a as usize] as u64) ^ 0x7477_696e))
}

fn top_pair(actions: &[i32], bids: &[f32]) -> [i32; 2] {
    // Same strict comparisons and native-menu tie order as sample_teacher.
    let (mut first, mut second) = if bids[1] > bids[0] { (1, 0) } else { (0, 1) };
    for i in 2..bids.len() {
        if bids[i] > bids[first] { second = first; first = i; }
        else if bids[i] > bids[second] { second = i; }
    }
    [actions[first], actions[second]]
}

fn open_unit(bits: u64) -> f64 {
    // The midpoint is exactly representable at both ends (52 bits, not 53).
    ((bits >> 12) as f64 + 0.5) * (1.0 / (1u64 << 52) as f64)
}

fn race(event: u64, tokens: [u64; 2]) -> usize {
    let [first, second] = tokens.map(|token| open_unit(mix(event ^ token)));
    usize::from(first < second.powi(5)) // ties stay with the first bid
}

fn select_seed(event: u64, token: u64) -> u32 {
    (mix(event ^ token ^ 0x7365_6c65_6374) >> 32) as u32
}

fn live_command(b: &mut Engine, action: i32, seed: u32) -> Option<RecordedCommand> {
    // The native selector consumes this command's stream in prompt order. Clearing
    // hints also leaves fixed hosted choices to the existing hosted implementation.
    reset_picks(seed);
    let ok = b.step(action).is_ok();
    let selects = if std::mem::take(&mut b.select_fired) {
        PICKS.with_borrow_mut(|p| std::mem::take(&mut p.actual))
    } else { Vec::new() };
    (ok && b.unsupported.is_empty()).then_some(RecordedCommand { action, selects })
}

#[derive(Default)]
pub(super) struct Leaf {
    pub(super) commands: Vec<RecordedCommand>,
    pub(super) choice_turns: Vec<i32>,
    menu: Vec<i32>,
    ws: crate::nn::PolicyWorkspace,
}

impl Leaf {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn play(&mut self, start: &Engine, root_mask: Option<&[i32]>, prefix_len: usize,
                       nn: &NnGuidance<'_>, gene: impl Fn(i32) -> u64, bound: impl NrpaBound,
                       stats: &mut SearchStats) -> Option<LineRank> {
        self.commands.clear();
        self.choice_turns.clear();
        stats.rollouts += 1;
        if prefix_len >= 120 || start.is_finished() || !start.unsupported.is_empty() || bound.expired(stats) { return None; }
        let mut b = DirectPath.start(start);
        let mut events = Events::new(b.turn, &gene);
        let mut mask = root_mask;
        for _ in prefix_len..120 {
            if bound.expired(stats) || !legal_menu(&mut b, &mut self.menu).1 || !b.unsupported.is_empty() { return None; }
            if let Some(legal) = mask.take() { self.menu.retain(|a| legal.contains(a)); }
            let event = events.next(b.turn, &gene);
            let (action, token) = match self.menu.as_slice() {
                [] => return None,
                &[only] => (only, face(&b, only)),
                actions => {
                    let bids = teacher_bids(nn, &mut b, actions, &mut self.ws)?;
                    let pair = top_pair(actions, bids);
                    let tokens = pair_tokens(&b, pair);
                    let i = race(event, tokens);
                    if self.choice_turns.last() != Some(&b.turn) { self.choice_turns.push(b.turn); }
                    (pair[i], tokens[i])
                }
            };
            if !b.unsupported.is_empty() || bound.expired(stats) { return None; }
            stats.steps += 1;
            self.commands.push(live_command(&mut b, action, select_seed(event, token))?);
            if b.is_finished() {
                let rank = LineRank::of(&b);
                return (!bound.expired(stats)).then_some(rank);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::route::tests::juice_root;

    #[test]
    fn turn_change_resets_address_after_different_prefix_lengths() {
        let gene = |t: i32| u64::from(t as u32) * 97;
        let mut short = Events::new(4, &gene);
        let mut long = Events::new(4, &gene);
        let first = short.next(4, &gene);
        assert_eq!(long.next(4, &gene), first);
        assert_ne!(long.next(4, &gene), first);
        long.next(4, &gene);
        let mut restored = Events::new(5, &gene);
        for _ in 0..3 {
            let event = short.next(5, &gene);
            assert_eq!(long.next(5, &gene), event);
            assert_eq!(restored.next(5, &gene), event);
        }
    }

    #[test]
    fn native_pair_uses_face_not_hand_slot_and_splits_only_twins() {
        let mut b = juice_root();
        let a = b.add_card(data!({"id":"a"}));
        let twin = b.add_card(data!({"id":"a"}));
        let upgraded = b.add_card(data!({"id":"a","upgradeCount":1}));
        b.pools.hand = vec![a, twin, upgraded];
        let different = pair_tokens(&b, [0, 2]);
        let same = pair_tokens(&b, [0, 1]);
        assert_ne!(different[0], different[1]);
        assert_ne!(same[0], same[1]);
        assert_eq!(pair_tokens(&b, [1, 2]), different);
        b.pools.hand.rotate_right(1);
        assert_eq!(pair_tokens(&b, [1, 0]), different);
        assert_eq!(pair_tokens(&b, [2, 1]), [same[1], same[0]]);
        b.drinks.push(Drink::new(data!("juice")).unwrap());
        let [d0, d1] = pair_tokens(&b, [-2, -3]);
        assert_ne!(d0, d1);
        assert_ne!(d0, face(&b, -1));
        assert_ne!(d1, different[0]);
        assert_eq!(top_pair(&[9, 3, 7, -1], &[0.0, 2.0, 2.0, 1.0]), [3, 7]);
        assert_eq!(top_pair(&[2, 4, -1], &[0.0, -0.0, 1.0]), [-1, 2]);
    }

    #[test]
    fn race_uses_open_unit_bounds_and_independent_select_address() {
        assert!(open_unit(0) > 0.0 && open_unit(u64::MAX) < 1.0);
        let tokens = [19, 31];
        let seconds: usize = (0..6000).map(|event| race(event, tokens)).sum();
        assert!((850..1150).contains(&seconds));
        assert_ne!(select_seed(7, 19), select_seed(7, 31));
        assert_ne!(select_seed(7, 19), select_seed(8, 19));
        assert_ne!(select_seed(7, 19), (mix(7 ^ 19) >> 32) as u32);
    }

    #[test]
    fn native_empty_prompt_is_not_a_command_without_prompts() {
        let _hold = AutoDeckHoldGuard::set(None);
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceDrink"] = data!([{"id":"hold","produceDrinkEffectIds":["hold"]}]);
        tables["ProduceExamEffect"] = data!([{"id":"hold","effectType":"ExamCardMove","produceCardSearchId":"deck",
            "pickRangeType":"Select","pickCountMin":0,"pickCountMax":1,
            "movePositionType":"ProduceCardMovePositionType_Hold","effectCount":1}]);
        tables["ProduceCardSearch"] = data!([{"id":"deck","cardPositionType":"ProduceCardPositionType_Deck"}]);
        tables["ProduceCard"] = data!([{"id":"a","upgradeCount":0}]);
        let master = Master::from_pack(data!({"version":2,"rules":{"holdLimit":1},"tables":tables})).unwrap();
        let mut root = Engine::empty(Arc::new(master), &mut data!({}));
        root.turn = 1;
        root.limit_turn = 1;
        root.drinks.push(Drink::new(data!("hold")).unwrap());
        let c = root.add_card(data!({"id":"a"}));
        root.pools.deck.push(c);

        let mut b = DirectPath.start(&root);
        let drink = live_command(&mut b, -2, 1).unwrap(); // first native subset draw chooses zero
        let end = live_command(&mut b, -1, 1).unwrap();
        assert_eq!(drink.selects.as_slice(), &[Vec::<usize>::new()]);
        assert!(end.selects.is_empty());
        assert_eq!(Guide::follow(&root, &[drink, end], |_| ()), Some(LineRank::of(&b)));
    }
}
