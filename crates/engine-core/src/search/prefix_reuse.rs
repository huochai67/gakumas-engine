//! Invocation-local command trie for the cold fixed-work comparison only.
use super::*;

const MAX_NODES: usize = 96;

#[derive(Default)]
pub(super) struct ReuseStats {
    /// Charged commands whose exact post-state was already retained.
    pub(super) hits: u64,
    /// Retained states, including the root and terminal children.
    pub(super) nodes: usize,
    /// Commands executed from a retained parent that actually fired a Select,
    /// including forced/hosted Selects and commands that subsequently failed.
    pub(super) barriers: u64,
    /// Categorical draws on an exact menu with a locally evaluated action prior.
    pub(super) advised_draws: u64,
}

struct Menu {
    actions: Vec<i32>,
    // In sampler order, independent of the evolving policy and its tape.
    options: Vec<(u64, f32)>,
    advised: bool,
}

impl Menu {
    fn new<const PHASE: bool>(b: &Engine, actions: Vec<i32>, has_card: bool, extra: &impl Fn(&Engine, i32) -> f32,
                              advise: &mut impl FnMut(&Engine, &[i32], &mut [(u64, f32)]) -> bool) -> Self {
        let mut options: Vec<_> = if actions.len() > 1 { action_options::<PHASE>(b, &actions, has_card, extra).collect() } else { Vec::new() };
        let advised = !options.is_empty() && advise(b, &actions, &mut options);
        Self { actions, options, advised }
    }
    fn draw(&self, policy: &PolicyMap, prng: &mut u32, inv_temp: f32) -> Option<i32> {
        draw_action(&self.actions, || self.options.iter().copied(), policy, prng, inv_temp)
    }
}

struct Node {
    // For an open node this includes any mutations from the admission predicates
    // that produced the menu. A terminal snapshot has no menu and is untouched.
    board: Engine,
    menu: Option<Menu>,
    edges: Vec<(i32, usize)>,
}

enum Position {
    Saved(usize),
    // A new prompt-free child is only promoted when it actually needs a menu:
    // never inspect one speculatively at the fixed-work cutoff.
    Live(Engine, Option<(usize, i32)>),
}

struct Trie<F, const TRACK_ADVICE: bool> {
    nodes: Vec<Node>,
    growth_left: usize,
    hits: u64,
    barriers: u64,
    advise: F,
    advised_draws: u64,
}

impl<F, const TRACK_ADVICE: bool> Trie<F, TRACK_ADVICE> {
    fn save(&mut self, (parent, action): (usize, i32), board: Engine, menu: Option<Menu>) -> usize {
        let idx = self.nodes.len();
        self.nodes[parent].edges.push((action, idx));
        self.nodes.push(Node { board, menu, edges: Vec::new() });
        self.growth_left -= 1;
        idx
    }
}

impl<F: FnMut(&Engine, &[i32], &mut [(u64, f32)]) -> bool, const TRACK_ADVICE: bool> RolloutPath for Trie<F, TRACK_ADVICE> {
    type Position = Position;

    fn start(&mut self, _: &Engine) -> Position {
        // Don't spend the cache on one long first line. Grow down repeated
        // prefixes, retaining some breadth for competing early actions.
        self.growth_left = 2;
        Position::Saved(0)
    }
    fn board<'a>(&'a self, pos: &'a Position) -> &'a Engine {
        match pos { Position::Saved(i) => &self.nodes[*i].board, Position::Live(b, _) => b }
    }
    fn finished(&self, pos: &Position) -> bool {
        match pos { Position::Saved(i) => self.nodes[*i].menu.is_none(), Position::Live(b, _) => b.is_finished() }
    }
    fn choose<const PHASE: bool>(
        &mut self, pos: &mut Position, actions: &mut Vec<i32>, filter: Option<&[i32]>,
        policy: &PolicyMap, prng: &mut u32, inv_temp: f32, extra: &impl Fn(&Engine, i32) -> f32,
    ) -> Option<i32> {
        let Position::Live(b, pending) = pos else {
            let Position::Saved(i) = pos else { unreachable!() };
            let menu = self.nodes[*i].menu.as_ref()?;
            if TRACK_ADVICE && menu.advised { self.advised_draws += 1; }
            return menu.draw(policy, prng, inv_temp);
        };
        let Some(edge) = pending.take() else {
            return choose_direct::<PHASE>(b, actions, filter, policy, prng, inv_temp, extra);
        };
        let has_card = action_menu(b, actions, filter);
        if b.select_fired || b.unsupported.len() != self.nodes[0].board.unsupported.len() {
            // Even a side effect of inspecting admissions must stay on this
            // particular rollout; don't repeat that inspection or its draw.
            return draw_action(actions, || action_options::<PHASE>(b, actions, has_card, extra), policy, prng, inv_temp);
        }
        let menu = Menu::new::<PHASE>(b, std::mem::take(actions), has_card, extra, &mut self.advise);
        if TRACK_ADVICE && menu.advised { self.advised_draws += 1; }
        let chosen = menu.draw(policy, prng, inv_temp);
        let Position::Live(b, _) = std::mem::replace(pos, Position::Saved(self.nodes.len())) else { unreachable!() };
        self.save(edge, b, Some(menu));
        chosen
    }
    fn step(&mut self, pos: &mut Position, action: i32) -> R<Vec<Vec<usize>>> {
        let parent = match pos {
            Position::Live(b, _) => return DirectPath.step(b, action),
            Position::Saved(i) => *i,
        };
        let node = &self.nodes[parent];
        if let Some(&(_, child)) = node.edges.iter().find(|&&(a, _)| a == action) {
            self.hits += 1;
            *pos = Position::Saved(child);
            return Ok(Vec::new());
        }

        let mut b = node.board.clone();
        let result = b.step(action);
        let prompt = b.select_fired;
        self.barriers += u64::from(prompt);
        result?;
        let selects = recorded_selects(&mut b);
        let keep = !prompt && self.growth_left != 0 && self.nodes.len() < MAX_NODES
            && b.unsupported.len() == self.nodes[0].board.unsupported.len();
        let edge = (parent, action);
        *pos = if keep && b.is_finished() {
            Position::Saved(self.save(edge, b, None))
        } else {
            Position::Live(b, keep.then_some(edge))
        };
        Ok(selects)
    }
}

pub(super) fn fixed_reused(root: &Engine, legal: &[i32], limit: u64, tape: u32) -> (BestLine, SearchStats, ReuseStats) {
    fixed_with_advice::<false>(root, legal, limit, tape, |_, _, _| false)
}

pub(super) fn fixed_with_advice<const TRACK_ADVICE: bool>(root: &Engine, legal: &[i32], limit: u64, tape: u32,
    mut advise: impl FnMut(&Engine, &[i32], &mut [(u64, f32)]) -> bool) -> (BestLine, SearchStats, ReuseStats) {
    if root.is_finished() || legal.is_empty() || limit == 0 {
        let (line, stats) = fixed_gnrpa(root, legal, limit, tape, false);
        return (line, stats, ReuseStats::default());
    }
    let mut board = root.clone();
    board.select_live = false;
    if board.has_selector() {
        // A caller-installed choice list or recorded history bypasses the live
        // Select hook. Without that barrier signal no edge may be reused.
        let (line, stats) = fixed_fine(root, legal, limit, tape, None);
        return (line, stats, ReuseStats::default());
    }
    board.select_live = true;
    board.select_fired = false;
    let menu = Menu::new::<false>(&board, legal.to_vec(), legal.iter().any(|&a| a >= 0), &|_, _| 0.0, &mut advise);
    let mut trie = Trie::<_, TRACK_ADVICE> { nodes: Vec::with_capacity(MAX_NODES), growth_left: 0,
        hits: 0, barriers: 0, advise, advised_draws: 0 };
    trie.nodes.push(Node { board, menu: Some(menu), edges: Vec::new() });
    let (line, stats) = fixed_fine_path(root, legal, limit, tape, None, &mut trie);
    (line, stats, ReuseStats { hits: trie.hits, nodes: trie.nodes.len(), barriers: trie.barriers, advised_draws: trie.advised_draws })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compare(root: &Engine, legal: &[i32], cap: u64, tape: u32) -> ReuseStats {
        let (plain, p) = fixed_gnrpa(root, legal, cap, tape, false);
        let (reused, r, reuse) = fixed_reused(root, legal, cap, tape);
        assert_eq!((plain.first_action, plain.rank, p.steps, p.rollouts), (reused.first_action, reused.rank, r.steps, r.rollouts));
        assert_eq!(plain.commands.len(), reused.commands.len());
        for (a, b) in plain.commands.iter().zip(&reused.commands) {
            assert_eq!((a.action, &a.selects), (b.action, &b.selects));
        }
        assert_eq!(plain.seq.options, reused.seq.options);
        assert_eq!(plain.seq.ends, reused.seq.ends);
        if reused.rank != LineRank::MIN {
            let mut replay = root.clone();
            for cmd in reused.commands { replay.step_with_selects(cmd.action, cmd.selects).unwrap(); }
            assert!(replay.is_finished());
            assert_eq!(LineRank::of(&replay), reused.rank);
        }
        reuse
    }

    #[test]
    fn repeated_prompt_free_prefix_obeys_tape_and_cutoff() {
        let root = score_drink_test_root();
        for tape in [0, 9, 0x1234_5678] {
            for cap in [0, 1, 2, 3, 11, 41, 800] {
                compare(&root, &[-2, -1], cap, tape);
            }
        }
        let counts = compare(&root, &[-2], 9, 7);
        assert_eq!((counts.nodes, counts.hits, counts.barriers), (3, 7, 0));
        let invalid = compare(&root, &[-3], 9, 7);
        assert_eq!((invalid.nodes, invalid.hits), (1, 0));
        let mut explicit = root.clone();
        explicit.set_choices(Vec::new());
        assert_eq!(compare(&explicit, &[-2], 9, 7).nodes, 0);
    }

    #[test]
    fn sampled_and_hosted_selects_are_never_retained() {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceDrink"] = data!([{"id":"hold","produceDrinkEffectIds":["hold"]}]);
        tables["ProduceExamEffect"] = data!([{"id":"hold","effectType":"ExamCardMove","produceCardSearchId":"deck",
            "pickRangeType":"Select","pickCountMin":0,"pickCountMax":1,"movePositionType":"ProduceCardMovePositionType_Hold","effectCount":1}]);
        tables["ProduceCardSearch"] = data!([{"id":"deck","cardPositionType":"ProduceCardPositionType_Deck"}]);
        tables["ProduceCard"] = data!([{"id":"a","upgradeCount":0},{"id":"a","upgradeCount":1}]);
        let master = Master::from_pack(data!({"version":2,"rules":{"holdLimit":1},"tables":tables})).unwrap();
        let mut root = Engine::empty(Arc::new(master), &mut data!({}));
        root.turn = 1;
        root.limit_turn = 1;
        root.drinks.push(Drink::new(data!("hold")).unwrap());
        for up in [0, 1] {
            let c = root.add_card(data!({"id":"a","upgradeCount":up}));
            root.pools.deck.push(c);
        }
        for auto in [None, Some(2)] {
            let _guard = AutoDeckHoldGuard::set(auto);
            let counts = compare(&root, &[-2], 13, 7);
            assert_eq!((counts.nodes, counts.hits, counts.barriers), (1, 0, 7));
        }
    }
}
