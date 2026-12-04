use super::super::*;
use std::collections::VecDeque;

#[derive(Default, Debug, Clone, Copy, Eq, PartialEq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Work {
    pub(super) physical_steps: u64,
    pub(super) physical_scalar_menus: u64,
    pub(super) physical_fused_menus: u64,
    pub(super) prompt_barriers: u64,
    pub(super) prompt_replays: u64,
}

// Groups only split; no state comparison or hash can ever merge two worlds.
// Within one group every member has the same physical prefix and command ordinal.
const _: () = assert!(PATHS == u32::BITS as usize);
struct Group {
    ids: u32,
    board: Box<Engine>,
    menu: Vec<i32>,
    hash: Option<Sha256>,
}

fn members(mut mask: u32) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 { return None; }
        let id = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(id)
    })
}

impl Group {
    // Share a single pristine parent across both action branches AND across all
    // Select replays. The final known-singleton step can consume that parent.
    fn child(parent: &mut Option<Self>, ids: u32, consume: bool, reuse_menu: bool) -> Self {
        if consume {
            let mut child = parent.take().unwrap();
            child.ids = ids;
            return child;
        }
        let parent = parent.as_mut().unwrap();
        Self { ids, board: parent.board.clone(), hash: parent.hash.clone(),
            menu: if reuse_menu { std::mem::take(&mut parent.menu) } else { Vec::new() } }
    }
}

struct Frontier<'a> {
    paths: [Path; PATHS], // one append-only literal command ledger per named participant
    seeds: [u32; PATHS], // Select address for the command currently being partitioned
    pending: VecDeque<Group>,
    ready: Vec<Group>,
    book: &'a mut Book,
    work: Work,
}

impl<'a> Frontier<'a> {
    fn start(root: &Engine, tape: u32, opening: [i32; 2], prefix: &Option<Sha256>, book: &'a mut Book) -> R<Self> {
        if !book.fixed || book.until.is_some() { return Err("grouped frontier requires fixed named paths".into()); }
        let paths = std::array::from_fn(|id| {
            let mut path = Path::default();
            path.begin(id, tape, &None);
            path
        });
        let mut f = Self { paths, seeds: [0; PATHS], pending: VecDeque::with_capacity(PATHS),
            ready: Vec::with_capacity(WIDTH), book, work: Work::default() };
        f.advance(Group { ids: u32::MAX, board: Box::new(DirectPath.start(root)), menu: Vec::new(), hash: prefix.clone() }, opening)?;
        Ok(f)
    }

    fn error(&self, ids: u32, reason: &str) -> String {
        let id = ids.trailing_zeros() as usize;
        format!("quartet path {id} command {}: {reason}", self.paths[id].commands.len())
    }

    fn step(&mut self, child: &mut Group, id: usize, action: i32) -> R<(RecordedCommand, bool)> {
        self.work.physical_steps += 1;
        live_command_fired(&mut child.board, action, self.seeds[id]).map_err(|e| self.error(1 << id, &e))
    }

    fn record(&mut self, mut child: Group, command: RecordedCommand) -> R {
        if let Some(h) = &mut child.hash { hash_command(h, &command); }
        let first = child.ids.trailing_zeros() as usize;
        let others = child.ids & (child.ids - 1);
        // Multi-member commands are prompt-free; these clones allocate no Select
        // storage. Never clone an existing route to carry it across a split.
        for id in members(others) { self.paths[id].commands.push(command.clone()); }
        self.paths[first].commands.push(command);
        if child.board.is_finished() {
            let rank = LineRank::of(&child.board);
            for id in members(child.ids) {
                let p = &mut self.paths[id];
                p.open = false;
                p.hash.clone_from(&child.hash);
                self.book.pay(p, rank);
            }
        } else if self.paths[first].commands.len() >= LIMIT {
            return Err(self.error(child.ids, "did not reach terminal within the native teacher horizon"));
        } else {
            self.pending.push_back(child);
        }
        Ok(())
    }

    fn branch(&mut self, parent: &mut Option<Group>, ids: u32, action: i32, last: bool) -> R {
        let first = ids.trailing_zeros() as usize;
        let others = ids & (ids - 1);
        let mut child = Group::child(parent, ids, last && others == 0, last);
        let (command, fired) = self.step(&mut child, first, action)?;
        if !fired || others == 0 { return self.record(child, command); }

        // Even a fixed Hold or an empty answer is a barrier. Keep the actual
        // representative step; every other participant starts from BEFORE it.
        self.work.prompt_barriers += 1;
        child.ids = 1 << first;
        self.record(child, command)?;
        let mut remaining = others;
        while remaining != 0 {
            let id = remaining.trailing_zeros() as usize;
            remaining &= remaining - 1;
            let mut replay = Group::child(parent, 1 << id, last && remaining == 0, false);
            self.work.prompt_replays += 1;
            let (own_command, _) = self.step(&mut replay, id, action)?;
            self.record(replay, own_command)?;
        }
        Ok(())
    }

    // Native admissions and feature extraction inspect a mutable board. A
    // Select outside a seeded command has no shareable recorded provenance.
    fn check_position(&self, g: &Group) -> R {
        if !g.board.unsupported.is_empty() { return Err(self.error(g.ids, "unsupported teacher position")); }
        if g.board.select_fired && !g.ids.is_power_of_two() {
            return Err(self.error(g.ids, "unaccounted Select while inspecting shared position"));
        }
        Ok(())
    }

    fn advance(&mut self, group: Group, pair: [i32; 2]) -> R {
        self.check_position(&group)?;
        let ids = group.ids;
        let ordinal = self.paths[ids.trailing_zeros() as usize].commands.len();
        self.book.steps += u64::from(ids.count_ones());
        if ordinal == 0 { self.book.rollouts += u64::from(ids.count_ones()); }
        let mut second = 0;
        for id in members(ids) {
            let (draw, seed) = event(self.paths[id].key, ordinal);
            self.seeds[id] = seed;
            if pick(id, draw, pair) != pair[0] { second |= 1 << id; }
        }
        let mut parent = Some(group);
        let first = ids ^ second;
        if first != 0 { self.branch(&mut parent, first, pair[0], second == 0)?; }
        if second != 0 { self.branch(&mut parent, second, pair[1], true)?; }
        Ok(())
    }

    // A forced transition is real work (including its own event address), not
    // a teacher menu. Drain until four distinct boards are ready or none remain.
    fn fill_ready(&mut self) -> R {
        while self.ready.len() < WIDTH {
            let Some(mut g) = self.pending.pop_front() else { break; };
            if !legal_menu(&mut g.board, &mut g.menu).1 {
                return Err(self.error(g.ids, "incomplete native menu"));
            }
            self.check_position(&g)?;
            match g.menu.as_slice() {
                [] => return Err(self.error(g.ids, "empty native menu")),
                &[a] => self.advance(g, [a; 2])?,
                _ => self.ready.push(g),
            }
        }
        Ok(())
    }
}

pub(super) fn play(root: &Engine, tape: u32, nn: &NnGuidance<'_>, opening: [i32; 2], prefix: &Option<Sha256>,
                   ws: &mut [PolicyWorkspace; WIDTH], book: &mut Book) -> R<Work> {
    let mut f = Frontier::start(root, tape, opening, prefix, book)?;
    loop {
        f.fill_ready()?;
        if let [a, b, c, d] = f.ready.as_mut_slice() {
            let bids = nn.net.action_scores_four(nn.vocab, [&mut a.board, &mut b.board, &mut c.board, &mut d.board],
                [&a.menu, &b.menu, &c.menu, &d.menu], 1.0, 0.1, ws).ok_or("teacher rejected four real ready menus")?;
            f.work.physical_fused_menus += WIDTH as u64;
            let mut pairs = [[0; 2]; WIDTH];
            for ((pair, g), bids) in pairs.iter_mut().zip(&mut f.ready).zip(bids) {
                f.book.fused += u64::from(g.ids.count_ones());
                *pair = price(&g.menu, bids, &mut g.hash)?;
            }
            for pair in pairs.into_iter().rev() {
                let g = f.ready.pop().unwrap();
                f.advance(g, pair)?;
            }
        } else if let Some(mut g) = f.ready.pop() {
            let lane = g.ids.trailing_zeros() as usize % WIDTH;
            let pair = scalar(nn, &mut g.board, &g.menu, &mut ws[lane], &mut g.hash)?;
            f.work.physical_scalar_menus += 1;
            f.book.scalar += u64::from(g.ids.count_ones());
            f.advance(g, pair)?;
        } else { return Ok(f.work); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // After drinking the first juice every participant sees the same REAL
    // [-3, -1] menu. Drinking -3 fires one fixed Hold or two ordered Selects;
    // passing ends immediately. No placeholder menus or teacher weights needed.
    fn prompt_root(fixed: bool) -> Engine {
        let mut tables = data!({});
        for &n in crate::master_pack::REQUIRED_TABLES { tables[n] = data!([]); }
        let effects = if fixed { data!(["hold"]) } else { data!(["hold","discard"]) };
        tables["ProduceDrink"] = data!([{"id":"juice","produceDrinkEffectIds":["gain"]},
            {"id":"pick","produceDrinkEffectIds":effects}]);
        tables["ProduceCardSearch"] = data!([{"id":"d","cardPositionType":"ProduceCardPositionType_Deck"}]);
        tables["ProduceExamEffect"] = data!([
            {"id":"gain","effectType":"ExamAggressive","effectValue1":75,"effectCount":1},
            {"id":"hold","effectType":"ExamCardMove","produceCardSearchId":"d","movePositionType":"ProduceCardMovePositionType_Hold","pickRangeType":"Select","pickCountMin":0,"pickCountMax":1,"effectCount":1},
            {"id":"discard","effectType":"ExamCardMove","produceCardSearchId":"d","movePositionType":"ProduceCardMovePositionType_Lost","pickRangeType":"Select","pickCountMin":1,"pickCountMax":1,"effectCount":1}]);
        tables["ProduceCard"] = data!([{"id":"blank"}]);
        let master = Master::from_pack(data!({"version":2,"rules":{"holdLimit":1},"tables":tables})).unwrap();
        let mut root = Engine::empty(Arc::new(master), &mut data!({}));
        root.turn = 1; root.limit_turn = 1;
        for id in ["juice", "pick"] { root.drinks.push(Drink::new(data!(id)).unwrap()); }
        for _ in 0..4 { let c = root.add_card(data!({"id":"blank"})); root.pools.deck.push(c); }
        root
    }

    fn compare(fixed: bool) {
        let root = prompt_root(fixed);
        let _hold = AutoDeckHoldGuard::set(fixed.then_some(4));
        let tape = 19;
        let prefix = Some(Sha256::new()); // masked root contains only -2
        let mut grouped = Book::new(None);
        let mut f = Frontier::start(&root, tape, [-2; 2], &prefix, &mut grouped).unwrap();
        f.fill_ready().unwrap();
        assert_eq!(f.ready.len(), 1);
        let mut g = f.ready.pop().unwrap();
        assert_eq!((g.ids, g.menu.as_slice()), (u32::MAX, [-3, -1].as_slice()));
        let bids = [1., -0.];
        let pair = price(&g.menu, &bids, &mut g.hash).unwrap();
        f.advance(g, pair).unwrap();
        f.fill_ready().unwrap();
        assert!(f.ready.is_empty());
        let work = f.work;
        drop(f);

        let mut serial = Book::new(None);
        for id in 0..PATHS {
            let mut b = DirectPath.start(&root);
            let mut p = Path::default();
            p.begin(id, tape, &prefix);
            p.step(&mut b, [-2; 2], &mut serial).unwrap();
            p.drain(&mut b, &mut serial).unwrap();
            assert_eq!(p.menu, [-3, -1]);
            let pair = price(&p.menu, &bids, &mut p.hash).unwrap();
            p.step(&mut b, pair, &mut serial).unwrap();
            p.drain(&mut b, &mut serial).unwrap();
            assert!(!p.open);
        }
        assert_eq!((grouped.steps, grouped.rollouts, grouped.completed), (serial.steps, serial.rollouts, PATHS as u64));
        grouped.lines.sort_by_key(|line| line.id);
        assert_eq!(grouped.lines.len(), serial.lines.len());
        for (a, b) in grouped.lines.iter().zip(&serial.lines) {
            assert_eq!((a.id, a.rank, &a.digest), (b.id, b.rank, &b.digest));
            assert!(a.digest.is_some());
            assert_eq!(a.commands.len(), b.commands.len());
            for (ca, cb) in a.commands.iter().zip(&b.commands) {
                assert_eq!((ca.action, &ca.selects), (cb.action, &cb.selects));
            }
            audit(&root, &[-2], a, None).unwrap();
        }
        let picks: Vec<_> = grouped.lines.iter().filter(|l| l.commands[1].action == -3).map(|l| &l.commands[1].selects).collect();
        assert!(picks.len() > 1 && picks.len() < PATHS);
        assert_eq!((work.prompt_barriers, work.prompt_replays), (1, picks.len() as u64 - 1));
        // One shared juice, one shared pass, a drink and a forced end for each picker.
        assert_eq!(work.physical_steps, 2 + 2 * picks.len() as u64);
        if fixed {
            assert!(picks.iter().all(|s| s.len() == 1 && *s == picks[0]));
        } else {
            assert!(picks.iter().all(|s| s.len() == 2));
            assert!(picks.iter().any(|s| s[0].is_empty()));
            assert!(picks.iter().any(|s| *s != picks[0]));
        }
    }

    #[test]
    fn ordered_and_empty_selects_use_each_paths_own_event_and_hash() { compare(false); }

    #[test]
    fn even_identical_fixed_holds_are_replayed_from_the_pristine_parent() { compare(true); }

    #[test]
    fn select_outside_a_command_refuses_shared_admission_or_quote() {
        let root = prompt_root(false);
        for at_quote in [false, true] {
            let mut book = Book::new(None);
            let mut f = Frontier::start(&root, 19, [-2; 2], &None, &mut book).unwrap();
            // Run a real Select without collecting it as a seeded branch
            // command: the inspected board now carries unaccounted prompt state.
            let err = if at_quote {
                f.fill_ready().unwrap();
                let mut g = f.ready.pop().unwrap();
                g.board.step(-3).unwrap();
                f.advance(g, [-1; 2]).unwrap_err()
            } else {
                f.pending.front_mut().unwrap().board.step(-3).unwrap();
                f.fill_ready().unwrap_err()
            };
            assert!(err.contains("unaccounted Select"));
            assert_eq!(f.work.physical_steps, 1);
            assert_eq!(f.book.completed, 0);
        }
    }
}
