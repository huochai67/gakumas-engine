// Backward nested improvement. At each visit fix the executed prefix and
// reprice deviations by learning a suffix, allowing the rest of the exam
// to change, including later turns' drink timing and any new prompts.
use super::*;

impl Lane<'_> {
    pub(super) fn refine(&mut self, bank: &Bank, generation: usize) -> Option<Guide> {
        let orig = &bank.0.first()?.1;
        let mut guide = Guide::replay(self.root, self.legal, orig.commands.clone())?;
        let mut replaced = false;
        // Accepted suffix edits leave all earlier checkpoints intact.
        let start = guide.commands.len();
        for pivot in (0..start).rev() {
            if Instant::now() >= self.deadline {
                break;
            }
            let board = &guide.before[pivot];
            if board.limit_turn() - board.turn() < 1 {
                continue;
            }
            if pivot > 0
                && board.turn() == guide.before[pivot - 1].turn()
                && guide.commands[pivot].action >= -1
                && index(&mut self.rng, 4) != 0
            {
                continue;
            }
            self.siblings.clear();
            if pivot == 0 {
                self.siblings.extend_from_slice(self.legal);
            } else {
                self.arena.scratch.work.reset_state_from(board);
                legal_actions_into_sim(&mut self.arena.scratch.work, &mut self.siblings);
            }
            if guide.commands[pivot].selects.is_empty() {
                let old = guide.commands[pivot].action;
                self.siblings.retain(|&a| a != old);
            }
            if self.siblings.is_empty() {
                continue;
            }
            let lvl = 2;
            let policy = &mut self.arena.policies[1 + lvl];
            policy.clear();
            let strength = [1.8, 3.0, 4.5, 6.0][index(&mut self.rng, 4)];
            for (b, c) in guide.before[pivot..].iter().zip(&guide.commands[pivot..]) {
                let code = move_key_sim(b, c.action, move_context_mode::<true>(b));
                policy.set_max(code, strength);
            }
            let dates = if generation % 2 == 1 {
                drink_timing::Timing::new(board).map(|mut dates| {
                    for (b, c) in guide.before[pivot..].iter().zip(&guide.commands[pivot..]) {
                        dates.note(b, c.action)
                    }
                    dates
                })
            } else {
                None
            };
            let scale = [0.55, 0.95, 1.35, 1.82][index(&mut self.rng, 4)];
            let rollout = Rollout {
                deadline: self.deadline,
                prior: Some((&*prior::MODEL, scale)),
                dates,
                zeal: zeal::Timing::new(board, generation),
                tempo: false,
                save_drinks: false,
            };
            let n = self.opts.inner_iter.clamp(1, 8);
            nrpa_portfolio_rec_fast::<true>(
                lvl as u8,
                board,
                &mut self.rng,
                &rollout,
                n,
                1,
                0.95,
                1.0,
                Some(&self.siblings),
                &mut self.stats,
                &mut self.arena,
            );
            let line = &mut self.arena.level_bests[lvl];
            if line.rank > guide.rank {
                let rank = line.rank;
                std::mem::swap(&mut self.winner, &mut line.commands);
                self.improve(&mut guide, pivot, rank);
                replaced |= guide.rank == rank;
            }
        }
        replaced.then_some(guide)
    }
}
