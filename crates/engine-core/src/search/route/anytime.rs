//! Open-board search. Each lane runs the same sequence of bounded generations regardless of
//! the requested duration. A longer run continues exploring, never discards its incumbent,
//! and can use a partially completed generation. No independent per-phase clocks.
use super::*;

pub(in crate::search) struct Rollout {
    pub(in crate::search) deadline: Instant,
    tempo: bool,
    save_drinks: bool,
    dates: Option<drink_timing::Timing>,
}

impl Rollout {
    #[inline]
    pub(in crate::search) fn bias(&self, b: &LiveSim, a: i32) -> f32 {
        let tempo = if self.tempo {
            drink_timing::tempo_bias(b, a)
        } else {
            0.0
        };
        let hold = if self.save_drinks && a < -1 {
            match b.limit_turn() - b.turn() {
                5.. => -3.0,
                ..=2 => 0.8,
                _ => 0.0,
            }
        } else {
            0.0
        };
        hold + (tempo + self.dates.as_ref().map_or(0.0, |d| d.bias(b, a)))
    }
}

// One champion per setup, priced at the terminal, not at the cut. A new setup can displace
// the weakest challenger even if its first conversion is poor, but never the champion.
#[derive(Default)]
struct Bank(Vec<(u64, Guide)>);

impl Bank {
    fn admit(&mut self, guide: Guide) {
        let start = &guide.before[0];
        let mid = start.turn() + (start.limit_turn() - start.turn()) / 2;
        let cut = guide.before.partition_point(|b| b.turn() < mid);
        let niche = guide.before[cut.min(guide.before.len() - 1)].waypoints_niche();
        if let Some((_, old)) = self.0.iter_mut().find(|(key, _)| *key == niche) {
            if guide.rank <= old.rank {
                return;
            }
            *old = guide;
        } else {
            if self.0.len() == 4 {
                self.0.pop();
            }
            self.0.push((niche, guide));
        }
        // Retain the first verified incumbent on a tie.
        self.0.sort_by(|a, b| b.1.rank.cmp(&a.1.rank));
    }
}

struct Lane<'a> {
    root: &'a LiveSim,
    legal: &'a [i32],
    opts: SolveOptions,
    deadline: Instant,
    rng: u32,
    arena: NrpaFastArena,
    stats: SearchStats,
    siblings: Vec<i32>,
    actions: Vec<i32>,
    trial: Vec<RecordedCommand>,
    winner: Vec<RecordedCommand>,
    checkpoints: Vec<LiveSim>,
}

impl Lane<'_> {
    // Cold restarts and forced root coverage alternate with warm, off-policy continuations.
    // A parent donates physical checkpoints; a policy only biases legal actions on that board.
    fn discover<const REMAINING: bool>(
        &mut self,
        bank: &Bank,
        generation: usize,
        lane: usize,
    ) -> Option<Guide> {
        let style = generation % 4;
        let parent = if bank.0.is_empty() || style % 2 == 0 {
            None
        } else {
            let slot = if generation % 8 == 1 {
                0
            } else {
                index(&mut self.rng, bank.0.len())
            };
            Some(&bank.0[slot].1)
        };
        let pivot = parent.map_or(0, |g| {
            let i = index(&mut self.rng, g.before.len());
            // Change a whole turn or break a multi-play combo in the middle.
            if index(&mut self.rng, 2) == 0 {
                g.before.partition_point(|b| b.turn() < g.before[i].turn())
            } else {
                i
            }
        });
        let board = parent.map_or(self.root, |g| &g.before[pivot]);
        self.siblings.clear();
        if style == 2 {
            let i = (lane + generation / 4) % self.legal.len();
            self.siblings.push(self.legal[i]);
        } else if pivot == 0 {
            self.siblings.extend_from_slice(self.legal);
        } else {
            self.arena.scratch.work.reset_state_from(board);
            legal_actions_into_sim(&mut self.arena.scratch.work, &mut self.siblings);
        }
        let depth = self.opts.level.min(3);
        let lv = depth as usize;
        let prior = &mut self.arena.policies[lv + 1];
        prior.clear();
        if let Some(g) = parent {
            // Force the first discrepancy, except when the Select itself can be changed.
            let old = &g.commands[pivot];
            if self.siblings.len() > 1 && old.selects.is_empty() {
                self.siblings.retain(|&a| a != old.action);
            }
            for (b, c) in g.before[pivot..].iter().zip(&g.commands[pivot..]) {
                let code = move_key_sim(b, c.action, move_context_mode::<REMAINING>(b));
                prior.set_max(code, GUIDE_PICK_BIAS);
            }
        }
        // Split work across different basins instead of adapting an already saturated
        // policy. At level two, halving the width buys four independent proposals.
        let inner = self.opts.inner_iter.clamp(1, 64);
        let n = match depth {
            // Periodically let a cold policy run to full depth. Stagger the deep batches
            // across workers so a short solve still gets a variety of proposals.
            2 if style == 0 && (generation / 4 + lane) % 4 == 2 => inner,
            2 => inner.div_ceil(if parent.is_some() { 3 } else { 2 }),
            3 => inner.min(6),
            _ => inner,
        };
        let dates = parent.and_then(|g| {
            let mut dates = drink_timing::Timing::new(board)?;
            for (b, cmd) in g.before[pivot..].iter().zip(&g.commands[pivot..]) {
                dates.note(b, cmd.action);
            }
            dates.retime(&mut self.rng);
            if index(&mut self.rng, 2) == 0 {
                dates.bundle(board, &g.before[pivot..], &mut self.rng);
            }
            Some(dates)
        });
        let late = (lane + generation / 2 + generation / 4) % 2 == 1;
        let rollout = Rollout {
            deadline: self.deadline,
            tempo: REMAINING && self.opts.objective.is_max_score(),
            save_drinks: late && dates.is_none(),
            dates,
        };
        let bias = if REMAINING { 1.0 } else { 0.45 };
        nrpa_portfolio_rec_fast::<REMAINING>(
            depth,
            board,
            &mut self.rng,
            &rollout,
            n,
            2,
            0.95,
            bias,
            Some(&self.siblings),
            &mut self.stats,
            &mut self.arena,
        );
        let line = &mut self.arena.level_bests[lv];
        if line.rank == LineRank::MIN {
            return None;
        }
        if let Some(g) = parent {
            g.splice(pivot, self.legal, &mut line.commands, line.rank)
        } else {
            Guide::replay(self.root, self.legal, std::mem::take(&mut line.commands))
                .filter(|g| g.rank == line.rank)
        }
    }

    // A policy restart can destroy an entire combo. Instead, occasionally perturb a short
    // window of the champion and preserve the rest. Price several such neighbors, then
    // polish even the best *losing* one: coordinated improvements can cross a score valley.
    fn perturb(&mut self, g: &Guide) -> Option<Guide> {
        let mut best = LineRank::MIN;
        let mut cut = 0;
        for _ in 0..self.opts.inner_iter.clamp(4, 24) {
            if Instant::now() >= self.deadline {
                break;
            }
            let pivot = index(&mut self.rng, g.commands.len());
            let window = 2 + index(&mut self.rng, 5);
            let Some(rank) = repair_bounded(
                g,
                pivot,
                window,
                None,
                self.legal,
                &mut self.rng,
                &mut self.actions,
                &mut self.trial,
                self.deadline,
                &mut self.stats,
            ) else {
                continue;
            };
            self.stats.rollouts += 1;
            if rank > best {
                best = rank;
                cut = pivot;
                std::mem::swap(&mut self.trial, &mut self.winner);
            }
        }
        if best == LineRank::MIN {
            return None;
        }
        g.splice(cut, self.legal, &mut self.winner, best)
    }

    // Only the challenger is mutable. Stage changed checkpoints separately until the
    // transcript has passed strict replay, then reuse the prefix and both allocations.
    fn improve(&mut self, g: &mut Guide, pivot: usize, rank: LineRank) {
        self.checkpoints.clear();
        if g.verify_suffix(pivot, self.legal, &self.winner, rank, &mut self.checkpoints)
            .is_some()
        {
            g.before.truncate(pivot);
            g.before.append(&mut self.checkpoints);
            g.commands.truncate(pivot);
            g.commands.append(&mut self.winner);
            g.rank = rank;
        }
    }

    // Reverse sweep: replacing a suffix leaves all unvisited checkpoints valid. Try every
    // sibling once, then a wider perturbation. Repair rebinds cards, not hand slots, and
    // records the actual Select transcript even if a mutation changes the set of prompts.
    fn polish(&mut self, g: &mut Guide) {
        for pivot in (0..g.commands.len()).rev() {
            if Instant::now() >= self.deadline {
                return;
            }
            self.arena.scratch.work.reset_state_from(&g.before[pivot]);
            legal_actions_into_sim(&mut self.arena.scratch.work, &mut self.siblings);
            let old = &g.commands[pivot];
            self.siblings.retain(|a| {
                (pivot != 0 || self.legal.contains(a))
                    && (*a != old.action || !old.selects.is_empty())
            });
            if self.siblings.is_empty() {
                continue;
            }
            let mut best = g.rank;
            for first in self.siblings.iter().copied().map(Some).chain([None]) {
                let window = if first.is_some() {
                    1
                } else {
                    2 + index(&mut self.rng, 4)
                };
                let rank = repair_bounded(
                    g,
                    pivot,
                    window,
                    first,
                    self.legal,
                    &mut self.rng,
                    &mut self.actions,
                    &mut self.trial,
                    self.deadline,
                    &mut self.stats,
                );
                if let Some(rank) = rank {
                    self.stats.rollouts += 1;
                    if rank > best {
                        best = rank;
                        std::mem::swap(&mut self.trial, &mut self.winner);
                    }
                } else if Instant::now() >= self.deadline {
                    break;
                }
            }
            if best > g.rank {
                self.improve(g, pivot, best);
            }
        }
    }

    fn finish_tail(&mut self, g: &mut Guide) {
        // A proof here applies only to this prefix. The score-only TT is not valid for
        // TargetScore's resource priorities, even after the target has been reached.
        if !self.opts.objective.is_max_score() || Instant::now() >= self.deadline {
            return;
        }
        let pivot = g.before.partition_point(|b| b.turn() + 1 < b.limit_turn());
        if pivot == 0 || pivot == g.before.len() {
            return;
        }
        let (mut tail, steps, _) =
            endgame::fixed_before_sim(&g.before[pivot], 512, self.deadline, None);
        self.stats.steps += steps;
        if tail.rank > g.rank {
            std::mem::swap(&mut self.winner, &mut tail.commands);
            self.improve(g, pivot, tail.rank);
        }
    }

    fn run(mut self, lane: usize, mut bank: Bank) -> (BestLine, SearchStats) {
        let _objective = ObjectiveGuard::enter(self.opts.objective);
        PICKS.with_borrow_mut(|p| {
            p.rng = sample_u32(&mut self.rng);
            p.actual.clear();
            p.hint.clear();
        });
        let mut generation = 0;
        while Instant::now() < self.deadline {
            let challenger = if generation % 4 == 3 && !bank.0.is_empty() {
                self.perturb(&bank.0[0].1)
            } else if (generation + lane) % 3 == 0 {
                self.discover::<false>(&bank, generation, lane)
            } else {
                self.discover::<true>(&bank, generation, lane)
            };
            if let Some(mut guide) = challenger {
                // Optimize even a losing challenger before admission: a good setup can have
                // a bad first continuation. Only verified improvements may replace it.
                self.polish(&mut guide);
                self.finish_tail(&mut guide);
                bank.admit(guide);
            }
            generation += 1;
        }
        let mut best = BestLine::empty(-1);
        if let Some((_, g)) = bank.0.into_iter().next() {
            best.rank = g.rank;
            best.first_action = g.commands[0].action;
            best.commands = g.commands;
        }
        (best, self.stats)
    }
}

#[cfg(test)]
#[test]
fn cutoff_keeps_only_a_complete_repriced_and_admissible_suffix() {
    let root = crate::sim::FastEngine::try_from_engine(&score_drink_test_root()).unwrap();
    let cmd = |action| RecordedCommand {
        action,
        selects: Vec::new(),
    };
    let opts = SolveOptions {
        objective: SearchObjective::target_score(70),
        ..Default::default()
    };
    let expired = Instant::now();
    let (line, stats) = solve(&root, opts, None, expired, vec![cmd(-2), cmd(-1)]);
    assert_eq!(stats.rollouts, 0);
    assert!(line.rank.achieved);
    assert_eq!((line.rank.score, line.rank.drinks_remaining), (75, 0));
    let (blocked, _) = solve(&root, opts, Some(&[-1]), expired, vec![cmd(-2), cmd(-1)]);
    assert_eq!(blocked.rank, LineRank::MIN);
    let (truncated, _) = solve(&root, opts, None, expired, vec![cmd(-2)]);
    assert_eq!(truncated.rank, LineRank::MIN);
}

pub(in crate::search) fn solve(
    base: &crate::sim::FastEngine,
    opts: SolveOptions,
    root_filter: Option<&[i32]>,
    deadline: Instant,
    incumbent: Vec<RecordedCommand>,
) -> (BestLine, SearchStats) {
    let _objective = ObjectiveGuard::enter(opts.objective);
    let root = base.clone_with_selector(live_selector(false));
    let mut legal = Vec::new();
    legal_actions_into_sim(&mut root.clone(), &mut legal);
    if let Some(filter) = root_filter {
        legal.retain(|a| filter.contains(a));
    }
    if legal.is_empty() || root.is_finished() {
        let mut best = BestLine::empty(-1);
        if root.is_finished() {
            best.rank = LineRank::of_sim(&root);
        }
        return (
            best,
            SearchStats {
                steps: 0,
                rollouts: 0,
            },
        );
    }
    if Instant::now() >= deadline {
        // A just-expired warm solve still reprices the cached commands. No worker
        // or checkpoint allocation is needed when there is no time for repair.
        let mut best = BestLine::empty(-1);
        if let Some(first) = incumbent.first().filter(|c| legal.contains(&c.action)) {
            if let Some(rank) = Guide::follow(&root, &incumbent, |_| ()) {
                best.rank = rank;
                best.first_action = first.action;
                best.commands = incumbent;
            }
        }
        return (best, SearchStats { steps: 0, rollouts: 0 });
    }
    let mut initial = Bank::default();
    if !incumbent.is_empty() {
        // Never carry a stale price across live snapshots. Revalidate on the new root.
        if let Some(g) = Guide::replay(&root, &legal, incumbent) {
            initial.admit(g);
        }
    }
    let hosted = AUTO_DECK_HOLD_INIT_LEN.get();
    let run = |lane: usize, bank| {
        // Live sampling, checkpoint repair, strict replay and exact tail probes
        // all reconstruct selectors on the executing thread.
        let _hold = AutoDeckHoldGuard::set(hosted);
        let arena = NrpaFastArena::new(&root, opts.level.min(3));
        Lane {
            root: &root,
            legal: &legal,
            opts,
            deadline,
            rng: opts
                .seed
                .wrapping_add((lane as u32).wrapping_mul(0x9e37_79b9)),
            arena,
            stats: SearchStats {
                steps: 0,
                rollouts: 0,
            },
            siblings: Vec::new(),
            actions: Vec::new(),
            trial: Vec::new(),
            winner: Vec::new(),
            checkpoints: Vec::new(),
        }
        .run(lane, bank)
    };
    // Private banks avoid both cross-lane collapse and clock-dependent seed/policy changes.
    std::thread::scope(|scope| {
        let workers: Vec<_> = (1..opts.threads.clamp(1, 32))
            .map(|i| scope.spawn(move || run(i, Bank::default())))
            .collect();
        let (mut best, mut stats) = run(0, initial);
        for worker in workers {
            let (line, st) = worker.join().unwrap();
            stats.steps += st.steps;
            stats.rollouts += st.rollouts;
            if line.rank > best.rank {
                best = line;
            }
        }
        (best, stats)
    })
}
