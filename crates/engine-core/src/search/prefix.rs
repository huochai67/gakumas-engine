//! Reuse deterministic prefixes across nested samples of one fixed root.
//! Each edge is an exact action from its parent, never a probabilistic hash.
//! Store the simulation state separately: traversals only need the menu
//! until the first missing edge. The policy and RNG are always resampled.
use super::*;

#[derive(Default)]
pub(super) struct PrefixCache {
    boards: Vec<LiveSim>,
    menus: Vec<Menu>,
    limit: usize,
    used: usize,
}

struct Menu {
    moves: Vec<(i32, usize)>,
    options: Vec<(u64, f32)>,
}

impl PrefixCache {
    /// The root filter, prior, timing bias and action encoding must be
    /// constant within a generation. Only the local policy may change.
    pub(super) fn start(&mut self, limit: usize) {
        self.limit = limit;
        self.used = 0;
    }

    fn insert<const REMAINING: bool>(
        &mut self,
        board: &mut LiveSim,
        filter: Option<&[i32]>,
        bias_scale: f32,
        rollout: &Rollout,
        actions: &mut Vec<i32>,
    ) -> usize {
        let i = self.used;
        self.used += 1;
        if i == self.boards.len() {
            if i == 0 {
                self.boards.reserve_exact(self.limit);
                self.menus.reserve_exact(self.limit);
            }
            self.menus.push(Menu {
                moves: Vec::with_capacity(8),
                options: Vec::with_capacity(8),
            });
        }
        let menu = &mut self.menus[i];
        menu.moves.clear();
        menu.options.clear();
        if !board.is_finished() {
            let has_card = action_menu(board, actions, filter);
            menu.moves.extend(actions.iter().map(|&a| (a, 0)));
            if actions.len() > 1 {
                let quote = menu_logits::<REMAINING>(board, has_card, rollout, bias_scale);
                menu.options.extend(actions.iter().copied().map(quote));
            }
        }
        // Snapshot after the legality probes. The current rollout can use
        // this menu directly, including any unsupported-predicate evidence.
        if i == self.boards.len() {
            self.boards.push(board.clone());
        } else {
            self.boards[i].reset_state_from(board);
        }
        i
    }
}

impl Menu {
    #[inline]
    fn choose(&self, policy: &PortfolioFastPolicy, prng: &mut u32) -> usize {
        if self.moves.len() == 1 {
            sample_u32(prng);
            return 0;
        }
        LIVE_SELECT.with_borrow_mut(|slot| {
            let ctx = slot.as_mut().unwrap();
            let weights = &mut ctx.weights;
            weights.clear();
            let mut max = f32::NEG_INFINITY;
            for &(code, bias) in &self.options {
                let w = policy.get(code) + bias;
                max = max.max(w);
                weights.push(w);
            }
            let i = sample_logits(weights, max, prng);
            let seq = ctx.seq.as_mut().unwrap();
            seq.options.extend_from_slice(&self.options);
            seq.finish_menu(i);
            i
        })
    }
}

impl FastPlayoutScratch {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn fork<const REMAINING: bool>(
        &mut self,
        root: &LiveSim,
        policy: &PortfolioFastPolicy,
        prng: &mut u32,
        filter: Option<&[i32]>,
        bias_scale: f32,
        rollout: &Rollout,
        stats: &mut SearchStats,
    ) -> bool {
        let cache = &mut self.cache;
        if cache.limit == 0 {
            self.work.reset_state_from(root);
            return true;
        }
        let cold = cache.used == 0;
        if cold {
            self.work.reset_state_from(root);
            cache.insert::<REMAINING>(&mut self.work, filter, bias_scale, rollout, &mut self.actions);
        }
        let mut cursor = 0;
        let mut expanded = false;
        loop {
            let menu = &cache.menus[cursor];
            if menu.moves.is_empty() {
                self.work.reset_state_from(&cache.boards[cursor]);
                return self.work.is_finished();
            }
            let chosen = menu.choose(policy, prng);
            let (action, child) = menu.moves[chosen];
            if child != 0 {
                self.commands.push(RecordedCommand {
                    action,
                    selects: Vec::new(),
                });
                cursor = child;
                continue;
            }
            // Only a prefix hit leaves work behind the cursor. New nodes
            // were prepared on the live work board and have no children.
            if !cold && !expanded {
                self.work.reset_state_from(&cache.boards[cursor]);
            }
            stats.steps += 1;
            if !matches!(
                self.work.step(action),
                Ok(()) | Err(crate::sim::FastErr::ScoreLimit)
            ) {
                return false;
            }
            let fired = self.work.selector.select_fired;
            let selects = recorded_selects(&mut self.work);
            self.commands.push(RecordedCommand { action, selects });
            // Even an empty Select can consume a separate policy draw.
            // Never cross a prompt, and add at most one node per sample.
            if expanded || fired || cache.used >= cache.limit || self.commands.len() >= 80 {
                return true;
            }
            let next = cache.insert::<REMAINING>(
                &mut self.work, None, bias_scale, rollout, &mut self.actions,
            );
            cache.menus[cursor].moves[chosen].1 = next;
            if self.work.is_finished() { return true; }
            // Consume the newly quoted menu once instead of enumerating and
            // scoring every option again in the uncached tail.
            cursor = next;
            expanded = true;
        }
    }
}
