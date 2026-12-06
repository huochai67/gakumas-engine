//! Fast rollout inference workspace: streams public pools directly into their
//! reductions and retains only hand encodings (reused by the action head).
use super::*;
mod embeddings;

/// Per-worker activation buffers and cached public-input card embeddings.
#[derive(Default)]
pub struct PolicyWorkspace {
    embeddings: embeddings::Embeddings,
    trunk_input: Vec<f32>,
    hand: Vec<f32>,
    card_input: Vec<f32>,
    card: Vec<f32>,
    drink_input: Vec<f32>,
    trunk: Vec<f32>,
    residual: Vec<f32>,
    residual_out: Vec<f32>,
    state_proj: Vec<f32>,
    action_proj: Vec<f32>,
    scores: Vec<f32>,
}

impl PolicyWorkspace {
    fn size_trunk(&mut self, width: usize) {
        if self.trunk.len() < width {
            self.trunk.resize(width, 0.0);
            self.residual.resize(width, 0.0);
            self.residual_out.resize(width, 0.0);
        }
    }

    fn project_state(&mut self, trunk: &StateTrunk, projection: &LinearLayer) {
        let width = trunk.input.out_dim;
        self.size_trunk(width);
        let h = &mut self.trunk[..width];
        trunk.forward(
            &self.trunk_input,
            h,
            &mut self.residual[..width],
            &mut self.residual_out[..width],
        );
        projection.forward(h, &mut self.state_proj);
    }
}

impl GkNet {
    pub(super) fn encode_drink(
        &self,
        id: u16,
        g: &[f32; GLOBAL_DIM],
        input: &mut [f32],
        out: &mut [f32],
    ) {
        let ed = self.emb_dim;
        let i = (id as usize).min(self.n_drinks - 1) * ed;
        input[..ed].copy_from_slice(&self.emb_drink[i..i + ed]);
        input[ed..].copy_from_slice(&[g[0], g[1], g[13], g[32]]);
        self.drink_enc.forward(input, out);
        silu_inplace(out);
    }

    pub(super) fn policy_outputs(&self, state: &[f32], action: &[f32], tmp: &mut [f32]) -> [f32; 2] {
        self.pol_act.forward(action, tmp);
        for (a, &s) in tmp.iter_mut().zip(state) {
            *a = silu(s + *a);
        }
        let mut out = [0.0; 2];
        self.pol_out.forward(tmp, &mut out[..self.pol_out.out_dim]);
        out
    }

    fn public_pool_mean(
        &self,
        vocab: &NnVocab,
        board: &mut Engine,
        pool: impl Fn(&Pools) -> &[C],
        mean: &mut [f32],
        input: &mut [f32],
        embeddings: &mut embeddings::Embeddings,
    ) {
        let n = pool(&board.pools).len();
        if n == 0 {
            return;
        }
        let inv = 1.0 / n as f32;
        for i in 0..n {
            let c = pool(&board.pools)[i];
            let (id, features) = vocab.card_features(board, c, false);
            let card = embeddings.get(self, id, &features, input);
            for (m, &v) in mean.iter_mut().zip(card.iter()) {
                *m += v * inv;
            }
        }
    }

    fn prepare_public(
        &self,
        vocab: &NnVocab,
        board: &mut Engine,
        legal: &[i32],
        ws: &mut PolicyWorkspace,
    ) -> [f32; GLOBAL_DIM] {
        ws.embeddings.bind(self);
        let ch = self.card_hid;
        let ed = self.emb_dim;
        let global = NnVocab::global_features(board);
        ws.trunk_input.resize(self.trunk.input.in_dim, 0.0);
        let (g, pools) = ws.trunk_input.split_at_mut(GLOBAL_DIM);
        g.copy_from_slice(&global);
        pools.fill(0.0);
        let (mean, rest) = pools.split_at_mut(ch);
        let (max, rest) = rest.split_at_mut(ch);
        let nhand = board.pools.hand.len();
        ws.hand.resize(nhand * ch, 0.0);
        ws.card_input.resize(ed + CARD_FEAT_DIM, 0.0);
        if nhand > 0 {
            max.fill(f32::NEG_INFINITY);
            let inv = 1.0 / nhand as f32;
            for i in 0..nhand {
                let c = board.pools.hand[i];
                let (id, features) = vocab.card_features(board, c, legal.contains(&(i as i32)));
                let h = &mut ws.hand[i * ch..(i + 1) * ch];
                h.copy_from_slice(ws.embeddings.get(self, id, &features, &mut ws.card_input));
                for k in 0..ch {
                    mean[k] += h[k] * inv;
                    if h[k] > max[k] {
                        max[k] = h[k];
                    }
                }
            }
        }
        ws.card.resize(ch, 0.0);
        let (deck, rest) = rest.split_at_mut(ch);
        let (grave, rest) = rest.split_at_mut(ch);
        let (hold, rest) = rest.split_at_mut(ch);
        self.public_pool_mean(vocab, board, |p| &p.deck, deck, &mut ws.card_input, &mut ws.embeddings);
        self.public_pool_mean(vocab, board, |p| &p.grave, grave, &mut ws.card_input, &mut ws.embeddings);
        self.public_pool_mean(vocab, board, |p| &p.hold, hold, &mut ws.card_input, &mut ws.embeddings);
        let (drink, ench) = rest.split_at_mut(ed);
        for d in &board.drinks {
            let i = (vocab.drink_idx(d.id()) as usize).min(self.n_drinks - 1) * ed;
            for _ in 0..d.uses {
                for (sum, &v) in drink.iter_mut().zip(&self.emb_drink[i..i + ed]) {
                    *sum += v;
                }
            }
        }
        let ids = board
            .enchantments
            .iter()
            .map(|e| e.enchant_id())
            .filter(|id| !id.is_empty());
        let n = ids.clone().count();
        if n > 0 {
            let scale = (n as f32).ln_1p() / n as f32;
            for id in ids {
                let i = (vocab.ench_idx(id) as usize).min(self.n_enchs - 1) * ed;
                for (sum, &v) in ench.iter_mut().zip(&self.emb_ench[i..i + ed]) {
                    *sum += v * scale;
                }
            }
        }

        ws.state_proj.resize(self.head_hid, 0.0);
        ws.action_proj.resize(self.head_hid, 0.0);
        ws.drink_input.resize(ed + DRINK_AUX_DIM, 0.0);
        global
    }

    /// Weighted raw logit + advantage in the supplied legal order. Only public
    /// information contributes: non-hand card pools are unordered mean reductions.
    pub fn action_scores<'a>(
        &self,
        vocab: &NnVocab,
        board: &mut Engine,
        legal: &[i32],
        val_weight: f32,
        pol_weight: f32,
        ws: &'a mut PolicyWorkspace,
    ) -> &'a [f32] {
        ws.scores.clear();
        if legal.is_empty() {
            return &ws.scores;
        }
        let global = self.prepare_public(vocab, board, legal, ws);
        ws.scores.reserve(legal.len());
        ws.project_state(&self.trunk, &self.pol_state);
        let ch = self.card_hid;
        for &a in legal {
            let [logit, adv] = if a >= 0 {
                let pos = a as usize;
                let act_vec = if pos < board.pools.hand.len() {
                    &ws.hand[pos * ch..(pos + 1) * ch]
                } else {
                    &self.end_emb
                };
                self.policy_outputs(&ws.state_proj, act_vec, &mut ws.action_proj)
            } else if a < -1 {
                let slot = (-2 - a) as usize;
                let did = board
                    .drinks
                    .get(slot)
                    .map(|d| vocab.drink_idx(d.id()))
                    .unwrap_or(0);
                self.encode_drink(did, &global, &mut ws.drink_input, &mut ws.card);
                self.policy_outputs(&ws.state_proj, &ws.card, &mut ws.action_proj)
            } else {
                self.policy_outputs(&ws.state_proj, &self.end_emb, &mut ws.action_proj)
            };
            let score = pol_weight * logit + if self.has_adv_head { val_weight * adv } else { 0.0 };
            ws.scores.push(score);
        }
        &ws.scores
    }

    fn public_pool_mean_sim<O: crate::fast::SimObserver, S: crate::fast::SelectDriver>(
        &self,
        vocab: &NnVocab,
        board: &mut crate::fast::SimCore<O, S>,
        pi: usize,
        mean: &mut [f32],
        input: &mut [f32],
        embeddings: &mut embeddings::Embeddings,
    ) {
        let n = board.pool_len(pi);
        if n == 0 {
            return;
        }
        let inv = 1.0 / n as f32;
        for i in 0..n {
            let c = board.pool_card_at(pi, i);
            let (id, features) = vocab.card_features_sim(board, c, false);
            let card = embeddings.get(self, id, &features, input);
            for (m, &v) in mean.iter_mut().zip(card.iter()) {
                *m += v * inv;
            }
        }
    }

    fn prepare_public_sim<O: crate::fast::SimObserver, S: crate::fast::SelectDriver>(
        &self,
        vocab: &NnVocab,
        board: &mut crate::fast::SimCore<O, S>,
        legal: &[i32],
        ws: &mut PolicyWorkspace,
    ) -> [f32; GLOBAL_DIM] {
        ws.embeddings.bind(self);
        let ch = self.card_hid;
        let ed = self.emb_dim;
        let global = NnVocab::global_features_sim(board);
        ws.trunk_input.resize(self.trunk.input.in_dim, 0.0);
        let (g, pools) = ws.trunk_input.split_at_mut(GLOBAL_DIM);
        g.copy_from_slice(&global);
        pools.fill(0.0);
        let (mean, rest) = pools.split_at_mut(ch);
        let (max, rest) = rest.split_at_mut(ch);
        let nhand = board.hand_len();
        ws.hand.resize(nhand * ch, 0.0);
        ws.card_input.resize(ed + CARD_FEAT_DIM, 0.0);
        if nhand > 0 {
            max.fill(f32::NEG_INFINITY);
            let inv = 1.0 / nhand as f32;
            for i in 0..nhand {
                let c = board.pool_card_at(0, i);
                let (id, features) = vocab.card_features_sim(board, c, legal.contains(&(i as i32)));
                let h = &mut ws.hand[i * ch..(i + 1) * ch];
                h.copy_from_slice(ws.embeddings.get(self, id, &features, &mut ws.card_input));
                for k in 0..ch {
                    mean[k] += h[k] * inv;
                    if h[k] > max[k] {
                        max[k] = h[k];
                    }
                }
            }
        }
        ws.card.resize(ch, 0.0);
        let (deck, rest) = rest.split_at_mut(ch);
        let (grave, rest) = rest.split_at_mut(ch);
        let (hold, rest) = rest.split_at_mut(ch);
        self.public_pool_mean_sim(vocab, board, 1, deck, &mut ws.card_input, &mut ws.embeddings);
        self.public_pool_mean_sim(vocab, board, 2, grave, &mut ws.card_input, &mut ws.embeddings);
        self.public_pool_mean_sim(vocab, board, 4, hold, &mut ws.card_input, &mut ws.embeddings);
        let (drink, ench) = rest.split_at_mut(ed);
        let nd = board.drinks_len();
        for di in 0..nd {
            let uses = board.drink_uses(di);
            if uses > 0 {
                let i = (vocab.drink_idx(board.drink_id(di)) as usize).min(self.n_drinks - 1) * ed;
                for _ in 0..uses {
                    for (sum, &v) in drink.iter_mut().zip(&self.emb_drink[i..i + ed]) {
                        *sum += v;
                    }
                }
            }
        }
        let ne = board.nn_enchant_count();
        let mut active_n = 0usize;
        for ei in 0..ne {
            if let Some((is_open, def_idx)) = board.nn_enchant_ref(ei) {
                if vocab.ench_vocab_id_sim(board, is_open, def_idx).is_some() {
                    active_n += 1;
                }
            }
        }
        if active_n > 0 {
            let scale = (active_n as f32).ln_1p() / active_n as f32;
            for ei in 0..ne {
                if let Some((is_open, def_idx)) = board.nn_enchant_ref(ei) {
                    if let Some(vid) = vocab.ench_vocab_id_sim(board, is_open, def_idx) {
                        let i = (vid as usize).min(self.n_enchs - 1) * ed;
                        for (sum, &v) in ench.iter_mut().zip(&self.emb_ench[i..i + ed]) {
                            *sum += v * scale;
                        }
                    }
                }
            }
        }

        ws.state_proj.resize(self.head_hid, 0.0);
        ws.action_proj.resize(self.head_hid, 0.0);
        ws.drink_input.resize(ed + DRINK_AUX_DIM, 0.0);
        global
    }

    /// Weighted raw logit + advantage directly from `SimCore` (O(1) dense form/enchant lookup).
    pub fn action_scores_sim<'a, O: crate::fast::SimObserver, S: crate::fast::SelectDriver>(
        &self,
        vocab: &NnVocab,
        board: &mut crate::fast::SimCore<O, S>,
        legal: &[i32],
        val_weight: f32,
        pol_weight: f32,
        ws: &'a mut PolicyWorkspace,
    ) -> &'a [f32] {
        ws.scores.clear();
        if legal.is_empty() {
            return &ws.scores;
        }
        let global = self.prepare_public_sim(vocab, board, legal, ws);
        ws.scores.reserve(legal.len());
        ws.project_state(&self.trunk, &self.pol_state);
        let ch = self.card_hid;
        let nhand = board.hand_len();
        let nd = board.drinks_len();
        for &a in legal {
            let [logit, adv] = if a >= 0 {
                let pos = a as usize;
                let act_vec = if pos < nhand {
                    &ws.hand[pos * ch..(pos + 1) * ch]
                } else {
                    &self.end_emb
                };
                self.policy_outputs(&ws.state_proj, act_vec, &mut ws.action_proj)
            } else if a < -1 {
                let slot = (-2 - a) as usize;
                let did = if slot < nd {
                    vocab.drink_idx(board.drink_id(slot))
                } else {
                    0
                };
                self.encode_drink(did, &global, &mut ws.drink_input, &mut ws.card);
                self.policy_outputs(&ws.state_proj, &ws.card, &mut ws.action_proj)
            } else {
                self.policy_outputs(&ws.state_proj, &self.end_emb, &mut ws.action_proj)
            };
            let score = pol_weight * logit + if self.has_adv_head { val_weight * adv } else { 0.0 };
            ws.scores.push(score);
        }
        &ws.scores
    }
}
