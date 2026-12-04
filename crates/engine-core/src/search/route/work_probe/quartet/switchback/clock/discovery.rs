use super::*;

#[derive(Clone, Copy, Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Counts {
    pub(super) attempted: u64,
    pub(super) completed: u64,
    pub(super) steps: u64,
    pub(super) menus: u64,
    pub(super) root_menus: u64,
    pub(super) failed: u64,
}

struct Teacher {
    opening: [i32; 2],
    ws: PolicyWorkspace,
    book: Book,
    root_menus: u64,
    failed: u64,
}

impl Teacher {
    fn new(until: Instant) -> Self {
        Self { opening: [0; 2], ws: PolicyWorkspace::default(), book: Book::new(Some(until)), root_menus: 0, failed: 0 }
    }

    fn bid(&mut self, nn: &NnGuidance<'_>, b: &mut Engine, menu: &[i32], narrow: bool) -> R<[i32; 2]> {
        self.book.scalar += 1;
        if narrow {
            let bids = nn.net.probe_cascade_scores(nn.vocab, b, menu, false, &mut self.ws)
                .ok_or("bound compact teacher did not return native bids")?;
            price(menu, bids, &mut None)
        } else {
            scalar(nn, b, menu, &mut self.ws, &mut None)
        }
    }

    fn begin(&mut self, path: &mut Path, tape: u32, until: Instant) {
        path.begin(self.book.rollouts as usize, tape, &None);
        self.book.rollouts += 1; // A failed or interrupted attempt still spends its own id.
        self.book.until = Some(until);
    }

    fn finish(&mut self, path: &mut Path, rank: LineRank) -> bool {
        let old = self.book.completed;
        self.book.pay(path, rank);
        self.book.completed != old
    }

    fn counts(&self) -> Counts {
        Counts { attempted: self.book.rollouts, completed: self.book.completed, steps: self.book.steps,
            menus: self.book.scalar, root_menus: self.root_menus, failed: self.failed }
    }
}

pub(super) struct Discovery {
    teachers: [Teacher; 2],
    path: Path,
}

impl Discovery {
    pub(super) fn new(root: &Engine, legal: &[i32], nn: &NnGuidance<'_>, until: Instant) -> R<Self> {
        if legal.is_empty() || root.is_finished() || !root.unsupported.is_empty() {
            return Err("invalid masked discovery root".into());
        }
        let mut teachers = std::array::from_fn(|_| Teacher::new(until));
        for (role, teacher) in teachers.iter_mut().enumerate() {
            if Instant::now() >= until { return Err("discovery root pricing out of time".into()); }
            teacher.opening = if let &[only] = legal { [only; 2] } else {
                let mut b = DirectPath.start(root);
                let pair = teacher.bid(nn, &mut b, legal, role == 1)?;
                if !b.unsupported.is_empty() { return Err("unsupported masked discovery price".into()); }
                teacher.root_menus += 1;
                pair
            };
        }
        if Instant::now() >= until { return Err("discovery root pricing out of time".into()); }
        Ok(Self { teachers, path: Path::default() })
    }

    pub(super) fn one(&mut self, root: &Engine, nn: &NnGuidance<'_>, tape: u32, narrow: bool, until: Instant) -> R<bool> {
        if Instant::now() >= until { return Ok(false); }
        let teacher = &mut self.teachers[usize::from(narrow)];
        let path = &mut self.path;
        teacher.begin(path, tape, until);
        let mut b = DirectPath.start(root);
        let rank = loop {
            if Instant::now() >= until { return Ok(false); }
            let ordinal = path.commands.len();
            let pair = if ordinal == 0 { teacher.opening } else {
                if !legal_menu(&mut b, &mut path.menu).1 || !b.unsupported.is_empty() { break None; }
                match path.menu.as_slice() {
                    [] => break None,
                    &[only] => [only; 2],
                    menu => {
                        if Instant::now() >= until { return Ok(false); }
                        let pair = teacher.bid(nn, &mut b, menu, narrow)?;
                        if !b.unsupported.is_empty() { break None; }
                        pair
                    }
                }
            };
            if Instant::now() >= until { return Ok(false); }
            let (draw, seed) = event(path.key, ordinal);
            teacher.book.steps += 1;
            let Ok(command) = live_command(&mut b, pick(path.id, draw, pair), seed) else { break None; };
            path.commands.push(command);
            if b.is_finished() { break Some(LineRank::of(&b)); }
            if path.commands.len() == LIMIT { break None; }
        };
        drop(b);
        match rank {
            Some(rank) => Ok(teacher.finish(path, rank)),
            None => { teacher.failed += 1; Ok(false) }
        }
    }

    pub(super) fn best(&self, narrow: bool) -> R<&Terminal> {
        self.teachers[usize::from(narrow)].book.lines.first().ok_or_else(|| "no completed discovery line".into())
    }

    pub(super) fn work(&self) -> [Counts; 2] { self.teachers.each_ref().map(Teacher::counts) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_teachers_spend_independent_ids_and_late_rank_cannot_displace_a_winner() {
        let until = Instant::now() + Duration::from_secs(60);
        let mut d = Discovery { teachers: [Teacher::new(until), Teacher::new(until)], path: Path::default() };
        let rank = LineRank { score: 1, drinks_remaining: 0, stamina: 1, neg_turn: -1 };
        for (role, expected_id) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
            let t = &mut d.teachers[role];
            t.begin(&mut d.path, 37, until);
            assert_eq!((d.path.id, d.path.key), (expected_id, path_key(37, expected_id)));
            d.path.commands.push(RecordedCommand { action: -1, selects: vec![] });
            assert!(t.finish(&mut d.path, rank));
        }
        let t = &mut d.teachers[1];
        t.begin(&mut d.path, 37, Instant::now());
        assert!(!t.finish(&mut d.path, LineRank { score: 2, ..rank }));
        assert_eq!(d.work().map(|c| (c.attempted, c.completed, c.failed)), [(2, 2, 0), (3, 2, 0)]);
        let winner = d.best(true).unwrap();
        assert_eq!((winner.id, winner.rank, winner.commands.len()), (0, rank, 1));
    }
}
