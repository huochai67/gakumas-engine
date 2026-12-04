//! Pay for a common pilot, then search either side of its first irreversible command.
//! Each arm keeps the pilot's verified terminal rank, not a heuristic child value.
use super::*;

pub(super) struct Advice {
    pub picks: PolicyMap,
    pub menu: PolicyMap,
    pub fits: usize,
    pub extra_ms: f64,
}

impl Advice {
    fn from_suffix(picks: PolicyMap, seq: &PolicySequence, root_had_choice: bool) -> Self {
        let start = Instant::now();
        let mut menu = picks.clone();
        let mut fits = 0;
        // Sampling stores action menus and Select menus in the same stream. Only action
        // keys have bit 63 clear. A forced first command has no menu to skip.
        let suffix = seq.menus().filter(|(arms, _)| arms[0].0 >> 63 == 0)
            .skip(usize::from(root_had_choice)).inspect(|_| fits += 1);
        adapt_menus(&mut menu, suffix, 1.0);
        Self { picks, menu, fits, extra_ms: start.elapsed().as_secs_f64() * 1000.0 }
    }
}

pub(super) struct Pilot {
    pub rank: LineRank,
    pub first: RecordedCommand,
    pub second: Option<RecordedCommand>,
    pub setup: Setup,
    pub advice: Option<Advice>,
    rollouts: u64,
    after: Option<(Engine, Vec<i32>)>,
}

impl Pilot {
    pub fn run(root: &Engine, legal: &[i32], limit: u64, tape: u32, learn_suffix: bool) -> R<Self> {
        let start = Instant::now();
        let (line, stats) = fixed_gnrpa(root, legal, limit / 2, tape, false);
        Self::from_line(root, legal, line, stats, limit, start, learn_suffix, Advice::from_suffix)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_line(root: &Engine, legal: &[i32], line: BestLine, stats: SearchStats, limit: u64,
        start: Instant, learn_suffix: bool, advice: impl FnOnce(PolicyMap, &PolicySequence, bool) -> Advice) -> R<Self> {
        if !line.commands.first().is_some_and(|c| legal.contains(&c.action)) || line.rank == LineRank::MIN {
            return Err("choice-budget pilot found no legal terminal route".into());
        }
        if line.commands.len() as u64 >= limit.saturating_sub(stats.steps) {
            return Err("choice-budget leaves no work after verifying the pilot".into());
        }
        let mut verify = 0usize;
        let mut after = None;
        let mut picks = learn_suffix.then(PolicyMap::default);
        if Guide::follow(root, &line.commands, |board| {
            if verify == 1 { after = Some(board.clone()); }
            if verify > 0 {
                if let Some(p) = &mut picks { p.insert(move_code(board, line.commands[verify].action), GUIDE_PICK_BIAS); }
            }
            verify += 1;
        }) != Some(line.rank) { return Err("choice-budget pilot failed full replay".into()); }
        let after = if let Some(mut board) = after {
            let mut menu = Vec::new();
            if !legal_menu(&mut board, &mut menu).1 { return Err("incomplete child menu".into()); }
            Some((board, menu))
        } else { None };
        let setup = Setup { score: line.rank.score, transitions: stats.steps, verify_commands: verify, ms: start.elapsed().as_secs_f64() * 1000.0 };
        let advice = picks.map(|p| advice(p, &line.seq, legal.len() > 1));
        let mut commands = line.commands.into_iter();
        Ok(Self { rank: line.rank, first: commands.next().unwrap(), second: commands.next(),
            after, rollouts: stats.rollouts, setup, advice })
    }

    pub fn challenge(&self, root: &Engine, legal: &[i32], limit: u64, tape: u32, commit: bool, prior: Option<&PolicyMap>) -> (BestLine, SearchStats) {
        let spent = self.setup.transitions + self.setup.verify_commands as u64;
        let at = if commit { self.after.as_ref().map(|(board, menu)| (board, menu.as_slice())) } else { Some((root, legal)) };
        let (line, mut stats) = if let Some((board, menu)) = at {
            fixed_fine(board, menu, limit - spent, tape ^ 0xd1b5_4a35, prior)
        } else { (BestLine::empty(-1), SearchStats { steps: 0, rollouts: 0 }) };
        stats.steps += spent;
        stats.rollouts += self.rollouts;
        (line, stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn committed_terminal_pass_cannot_spend_the_drink_on_a_discarded_alternative() {
        let root = super::super::super::tests::juice_root();
        let legal = [-1, -2];
        let cmds = vec![RecordedCommand { action: -1, selects: Vec::new() }];
        let rank = Guide::follow(&root, &cmds, |_| {}).unwrap();
        let pilot = Pilot::from_line(&root, &legal, BestLine { rank, commands: cmds, ..BestLine::empty(-1) },
            SearchStats { steps: 1, rollouts: 1 }, 80, Instant::now(), false, Advice::from_suffix).unwrap();
        let (at_root, _) = pilot.challenge(&root, &legal, 80, 7, false, None);
        let (after_pass, spent) = pilot.challenge(&root, &legal, 80, 7, true, None);
        assert_eq!(at_root.rank.score, 75);
        assert_eq!(at_root.first_action, -2);
        assert_eq!(after_pass.rank, LineRank::MIN);
        assert_eq!(pilot.rank.score, 0);
        assert_eq!(spent.steps, 2); // pilot execution plus verification, no search past the terminal
    }

    #[test]
    fn suffix_advice_does_not_recommend_a_spent_root_action_or_its_select() {
        let mut seq = PolicySequence::default();
        let select = 1 << 63;
        for (menu, pick) in [([(1, 0.), (2, 0.)], 0), ([(select, 0.), (select | 1, 0.)], 1),
                             ([(2, 0.), (3, 0.)], 1)] {
            seq.options.extend(menu); seq.finish_menu(pick);
        }
        let picks = [(3, GUIDE_PICK_BIAS)].into_iter().collect();
        let advice = Advice::from_suffix(picks, &seq, true);
        assert!(!advice.menu.contains_key(&1) && !advice.menu.contains_key(&(select | 1)));
        assert!(advice.menu[&2] < 0.0 && advice.menu[&3] > advice.picks[&3]);
        let forced_root = Advice::from_suffix(PolicyMap::default(), &seq, false);
        assert!(forced_root.menu[&1] > 0.0); // the first stored menu now belongs to the suffix
    }
}
