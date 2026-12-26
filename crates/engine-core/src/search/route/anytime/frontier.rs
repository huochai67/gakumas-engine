//! Beam over prefixes with terminal rollouts as the evaluation function.
//! Keep alternatives for several turns before giving the best one to repair.
use super::*;

struct Prefix {
    guide: Guide,
    cut: usize,
}

impl Prefix {
    fn at(guide: Guide, next: i32) -> Self {
        let cut = guide.before.partition_point(|b| b.turn() < next);
        Self { guide, cut }
    }

    fn floor(beam: &[Self], width: usize) -> LineRank {
        if beam.len() == width {
            beam[width - 1].guide.rank
        } else {
            LineRank::MIN
        }
    }

    fn admit(self, beam: &mut Vec<Self>, width: usize) {
        // Histories before the cut, including the choices within a turn,
        // identify the checkpoint. No hidden-state hash or lossy score key.
        if let Some(i) = beam.iter().position(|p| {
            p.cut == self.cut && p.guide.commands[..p.cut] == self.guide.commands[..self.cut]
        }) {
            if self.guide.rank <= beam[i].guide.rank {
                return;
            }
            beam.remove(i);
        }
        let pos = beam.partition_point(|p| p.guide.rank >= self.guide.rank);
        if pos < width {
            beam.insert(pos, self);
            beam.truncate(width);
        }
    }
}

/// A later tie cannot enter a full beam. The inherited floor is different:
/// the tied parent may still be waiting for its turn, so a new line can win
/// that tie. An invalid sample never clears even an empty beam's floor.
fn may_enter(rank: LineRank, current: LineRank, inherited: LineRank) -> bool {
    rank > current && rank >= inherited
}

impl Lane<'_> {
    /// From a real checkpoint, try both the original continuation and fresh
    /// policies. The initial layer is independent of all other threads.
    fn continuation(
        &mut self,
        parent: Option<&Prefix>,
        branch: usize,
        current: LineRank,
        inherited: LineRank,
    ) -> Option<Guide> {
        let pivot = parent.map_or(0, |p| p.cut);
        let board = match parent {
            Some(p) => p.guide.before.get(pivot)?,
            None => self.root,
        };
        self.siblings.clear();
        if pivot == 0 {
            self.siblings.extend_from_slice(self.legal);
        } else {
            self.arena.scratch.work.reset_state_from(board);
            legal_actions_into_sim(&mut self.arena.scratch.work, &mut self.siblings);
        }
        if self.siblings.is_empty() {
            return None;
        }
        let policy = &mut self.arena.policies[2];
        policy.clear();
        if let Some(p) = parent {
            let guide = &p.guide;
            if branch == 1 {
                // A later card may be useful even on a different earlier turn.
                for (b, cmd) in guide.before[pivot..].iter().zip(&guide.commands[pivot..]) {
                    policy.set_max(
                        move_key_sim(b, cmd.action, move_context_mode::<true>(b)),
                        2.0,
                    );
                }
            }
            let old = &guide.commands[pivot];
            if branch != 0 && self.siblings.len() > 1 && old.selects.is_empty() {
                self.siblings.retain(|&a| a != old.action);
            }
        } else if branch % 3 == 2 {
            let a = self.siblings[(branch / 3) % self.siblings.len()];
            self.siblings.clear();
            self.siblings.push(a);
        }
        let scale = [0.85, 1.25, 1.65, 2.0][index(&mut self.rng, 4)];
        let rollout = Rollout {
            deadline: self.deadline,
            prior: Some((&*prior::MODEL, scale)),
            zeal: zeal::Timing::new(board, branch + board.turn().max(0) as usize),
            tempo: false,
            save_drinks: false,
            dates: None,
        };
        nrpa_portfolio_rec_fast::<true>(
            1,
            board,
            &mut self.rng,
            &rollout,
            self.opts.inner_iter.clamp(6, 24),
            1,
            0.95,
            1.0,
            Some(&self.siblings),
            &mut self.stats,
            &mut self.arena,
        );
        let line = &mut self.arena.level_bests[1];
        // Avoid replay, prefix copying and checkpoint allocation only
        // for candidates that cannot enter. Every survivor is still verified.
        if !may_enter(line.rank, current, inherited) {
            return None;
        }
        match parent {
            Some(p) => p
                .guide
                .splice(pivot, self.legal, &mut line.commands, line.rank),
            None => Guide::replay(self.root, self.legal, std::mem::take(&mut line.commands))
                .filter(|g| g.rank == line.rank),
        }
    }

    pub(super) fn frontier(
        &mut self,
        generation: usize,
        publish: impl Fn(&Guide) -> bool,
    ) -> Option<Guide> {
        let width = if generation % 2 == 0 { 5 } else { 8 };
        let mut beam = Vec::with_capacity(width + 1);
        let mut scratch = Vec::with_capacity(width + 1);
        let mut next = self.root.turn() + 1;
        for branch in 0..width * 4 {
            if Instant::now() >= self.deadline {
                break;
            }
            let current = Prefix::floor(&beam, width);
            if let Some(g) = self.continuation(None, branch, current, LineRank::MIN) {
                Prefix::at(g, next).admit(&mut beam, width);
            }
        }
        // Even a truncated pass competes with the entire previous beam.
        // Do not simultaneously move the cut on the unvisited parents.
        while Instant::now() < self.deadline && !beam.is_empty() {
            // Each prefix already owns a complete, replayed continuation.
            // A stop returns that continuation, never a partial beam score.
            if publish(&beam[0].guide) { break; }
            next += 1;
            let mut expanded = false;
            // Every parent is re-admitted below, even after timeout.
            // Distinct command prefixes stay distinct at the next turn.
            // Replacing a duplicate can only increase its rank.
            let inherited = Prefix::floor(&beam, width);
            for p in beam.drain(..) {
                if Instant::now() < self.deadline
                    && p.guide
                        .before
                        .get(p.cut)
                        .is_some_and(|b| b.turn() < b.limit_turn())
                {
                    expanded = true;
                    for branch in 0..3 {
                        if Instant::now() >= self.deadline {
                            break;
                        }
                        let current = Prefix::floor(&scratch, width);
                        if let Some(g) = self.continuation(Some(&p), branch, current, inherited) {
                            Prefix::at(g, next).admit(&mut scratch, width);
                        }
                    }
                }
                Prefix::at(p.guide, next).admit(&mut scratch, width);
            }
            std::mem::swap(&mut beam, &mut scratch);
            if !expanded {
                break;
            }
        }
        beam.into_iter().next().map(|p| p.guide)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rank(score: i32) -> LineRank {
        LineRank::from_metrics(score, 0, 0, 0, -1, [0; 3], SearchObjective::MaxScore)
    }

    // Admission reads only the cut, commands and rank. The second command
    // labels the competing continuations of one prefix.
    fn candidate(key: i32, label: i32, score: i32) -> Prefix {
        let commands = [key, label]
            .into_iter()
            .map(|action| RecordedCommand {
                action,
                selects: Vec::new(),
            })
            .collect();
        Prefix {
            guide: Guide {
                commands,
                rank: rank(score),
                before: Vec::new(),
            },
            cut: 1,
        }
    }

    #[test]
    fn replay_cutoff_preserves_ties_and_all_parents_on_partial_expansion() {
        let mut prior = Vec::new();
        candidate(0, 0, 8).admit(&mut prior, 2);
        candidate(1, 0, 5).admit(&mut prior, 2);
        let inherited = Prefix::floor(&prior, 2);
        assert_eq!(Prefix::floor(&prior[..1], 2), LineRank::MIN);
        assert!(!may_enter(LineRank::MIN, LineRank::MIN, LineRank::MIN));
        assert!(!may_enter(rank(4), LineRank::MIN, inherited));
        assert!(may_enter(rank(5), LineRank::MIN, inherited));
        assert!(!may_enter(rank(5), rank(5), inherited));
        // Enumerate ties, strict improvements and interruptions. On a
        // partial pass the remaining original prefixes must still compete.
        let run = |[a, b, c]: [i32; 3], completed: usize, prune: bool| {
            let mut beam = Vec::new();
            for (i, (key, score)) in [(2, a), (0, b), (3, c)].into_iter().enumerate() {
                if i == 2 {
                    candidate(0, 0, 8).admit(&mut beam, 2);
                }
                let current = Prefix::floor(&beam, 2);
                if i < completed && (!prune || may_enter(rank(score), current, inherited)) {
                    candidate(key, 1, score).admit(&mut beam, 2);
                }
            }
            candidate(1, 0, 5).admit(&mut beam, 2);
            beam.into_iter()
                .map(|p| (p.guide.rank, p.guide.commands))
                .collect::<Vec<_>>()
        };
        for a in 4..=9 {
            for b in 4..=9 {
                for c in 4..=9 {
                    for n in 0..=3 {
                        assert!(run([a, b, c], n, false) == run([a, b, c], n, true));
                    }
                }
            }
        }
    }
}
