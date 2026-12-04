//! Rollout inference: stream public pools directly into their reductions and retain
//! only the hand encodings (used again by the action head). No value prediction.
use super::*;
use actor::{CrossActor, Heads};
mod embeddings;
mod four;

/// Per-worker activation buffers and exact public-input card embeddings.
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
    quant_input: Vec<i8>,
    action_proj: Vec<f32>,
    legal_proj: Vec<f32>,
    used_teacher: bool,
    switch_conflict: bool,
    switch_used: bool,
    switch_choice: Option<i32>,
    switch_original_raw_choice: Option<i32>,
    scores: Vec<f32>,
    cross_outputs: Vec<[f32; 3]>, // paired inference only: logit, original adv, alternate adv
}

/// Raw rollout picks, in actual legal action codes. A single head is
/// duplicated; gaps are from the approximate bids, not the fallback bids.
#[derive(Clone, Copy, Debug)]
pub struct QuantDecision {
    pub actions: [i32; 2],
    pub gaps: [f32; 2],
    pub deferred: bool,
}

impl PolicyWorkspace {
    /// True only when the last decision required the cascade's full teacher.
    pub fn used_teacher(&self) -> bool { self.used_teacher }
    pub fn switch_conflict(&self) -> bool { self.switch_conflict }
    /// The alternate row was selected on the last menu.
    pub fn switch_used(&self) -> bool { self.switch_used }
    /// Exact normalized direct nomination, which may differ from the raw-bid argmax at a tie.
    pub fn switch_choice(&self) -> Option<i32> { self.switch_choice }
    /// Stable original raw-bid argmax, recorded only on an accepted switch.
    pub fn switch_original_raw_choice(&self) -> Option<i32> { self.switch_original_raw_choice }

    fn clear_route(&mut self) {
        self.used_teacher = false;
        self.switch_conflict = false;
        self.switch_used = false;
        self.switch_choice = None;
        self.switch_original_raw_choice = None;
    }

    fn size_trunk(&mut self, width: usize) {
        // Retain the wider scratch lengths across compact -> teacher transitions.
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
        trunk.forward(&self.trunk_input, h, &mut self.residual[..width], &mut self.residual_out[..width]);
        projection.forward(h, &mut self.state_proj);
    }
}

impl GkNet {
    pub(super) fn encode_drink(&self, id: u16, g: &[f32; GLOBAL_DIM], input: &mut [f32], out: &mut [f32]) {
        let ed = self.emb_dim;
        let i = (id as usize).min(self.n_drinks - 1) * ed;
        input[..ed].copy_from_slice(&self.emb_drink[i..i + ed]);
        input[ed..].copy_from_slice(&[g[0], g[1], g[13], g[32]]);
        self.drink_enc.forward(input, out);
        silu_inplace(out);
    }

    pub(super) fn policy_outputs(&self, state: &[f32], action: &[f32], tmp: &mut [f32]) -> [f32; 2] {
        self.action_hidden(state, action, tmp);
        self.head_outputs(tmp)
    }

    fn action_hidden(&self, state: &[f32], action: &[f32], tmp: &mut [f32]) {
        self.pol_act.forward(action, tmp);
        for (a, &s) in tmp.iter_mut().zip(state) {
            *a = silu(s + *a);
        }
    }

    fn head_outputs(&self, hidden: &[f32]) -> [f32; 2] {
        let mut out = [0.0; 2];
        self.pol_out.forward(hidden, &mut out[..self.pol_out.out_dim]);
        out
    }

    fn projected_outputs(&self, state: &[f32], projected_action: &[f32], tmp: &mut [f32]) -> [f32; 2] {
        Self::projected_hidden(state, projected_action, tmp);
        self.head_outputs(tmp)
    }

    fn projected_hidden(state: &[f32], projected_action: &[f32], tmp: &mut [f32]) {
        for ((dst, &s), &a) in tmp.iter_mut().zip(state).zip(projected_action) {
            *dst = silu(s + a);
        }
    }

    fn public_pool_mean(&self, vocab: &NnVocab, board: &mut Engine, pool: impl Fn(&Pools) -> &[C],
                        mean: &mut [f32], input: &mut [f32], embeddings: &mut embeddings::Embeddings) {
        let n = pool(&board.pools).len();
        if n == 0 { return; }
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

    fn prepare_public(&self, vocab: &NnVocab, board: &mut Engine, legal: &[i32],
                      ws: &mut PolicyWorkspace) -> [f32; GLOBAL_DIM] {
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
                    if h[k] > max[k] { max[k] = h[k]; }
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
        let ids = board.enchantments.iter().map(|e| e.enchant_id()).filter(|id| !id.is_empty());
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

    /// Public teacher input before the trunk or any prediction head, borrowed
    /// until the workspace is reused.
    pub(crate) fn public_trunk_input<'a>(&self, vocab: &NnVocab, board: &mut Engine, legal: &[i32],
                                         ws: &'a mut PolicyWorkspace) -> &'a [f32] {
        self.prepare_public(vocab, board, legal, ws);
        &ws.trunk_input
    }

    /// The full teacher's ln(final score) head, without evaluating an action head.
    pub(crate) fn public_log_value(&self, vocab: &NnVocab, board: &mut Engine, legal: &[i32], ws: &mut PolicyWorkspace) -> f32 {
        self.prepare_public(vocab, board, legal, ws);
        ws.project_state(&self.trunk, &self.val_fc1);
        silu_inplace(&mut ws.state_proj);
        let mut value = [0.0];
        self.val_fc2.forward(&ws.state_proj, &mut value);
        value[0]
    }

    /// Weighted raw logit + advantage in the supplied legal order. Only public
    /// information contributes: non-hand card pools are unordered mean reductions.
    pub fn action_scores<'a>(&self, vocab: &NnVocab, board: &mut Engine, legal: &[i32],
                             val_weight: f32, pol_weight: f32, ws: &'a mut PolicyWorkspace) -> &'a [f32] {
        ws.scores.clear();
        ws.clear_route();
        if legal.is_empty() { return &ws.scores; }
        let global = self.prepare_public(vocab, board, legal, ws);
        ws.scores.reserve(legal.len());
        if let Some(gate) = self.actor_switch.as_deref() {
            if val_weight == cascade::VAL_WEIGHT && pol_weight == cascade::POL_WEIGHT
                && gate.actor.bound_to(self, vocab) && valid_switch_menu(board, legal)
            {
                if legal.len() == 1 {
                    ws.switch_choice = Some(legal[0]); // still compute the actual bid below
                } else {
                    let proposals = gate.actor.menu(self, vocab, board, legal, &global, ws);
                    if let Some(indices) = proposals {
                        let [inc, alt] = indices.map(|i| legal[i]);
                        ws.switch_choice = Some(inc);
                        if inc != alt {
                            ws.switch_conflict = true;
                            let mut x = [0.; actor::SWITCH_INPUT];
                            if let Some(raw_choice) = gate.actor.switch_features(self, vocab, board, legal, indices, &global, ws, &mut x) {
                                if gate.selects_alternate(&x) {
                                    ws.switch_used = true;
                                    ws.switch_choice = Some(alt);
                                    ws.switch_original_raw_choice = Some(raw_choice);
                                }
                            }
                        }
                    }
                    let arm = usize::from(ws.switch_used);
                    ws.scores.extend(ws.cross_outputs.iter().map(|row| raw_bid(row, arm)));
                    return &ws.scores;
                }
            }
        }
        if let Some(c) = self.cascade.as_deref() {
            if val_weight == cascade::VAL_WEIGHT && pol_weight == cascade::POL_WEIGHT
                && valid_switch_menu(board, legal)
            {
                return self.calibrated_cascade_scores(c, vocab, board, legal, &global, None, ws);
            }
            ws.used_teacher = true;
        }
        ws.project_state(&self.trunk, &self.pol_state);
        self.score_legal::<false>(vocab, board, legal, &global, val_weight, pol_weight, ws,
            |ws, _, raw| ws.scores.push(raw));
        &ws.scores
    }

    /// Offline original teacher. The calibrated guard covers first vs second,
    /// not second vs third; the caller decides whether that covers its choice.
    pub(crate) fn probe_rank_quant(&self, vocab: &NnVocab, board: &mut Engine, legal: &[i32],
                                   ws: &mut PolicyWorkspace) -> Option<([i32; 2], bool)> {
        ws.clear_route();
        let quant = self.quant_trunk.as_deref()?;
        if self.cascade.is_some() || self.actor_switch.is_some() || self.vocab_hash != vocab.vocab_hash
            || (self.n_cards, self.n_drinks, self.n_enchs) != (vocab.n_cards, vocab.n_drinks, vocab.n_enchs)
            || legal.len() < 2 || !valid_switch_menu(board, legal)
            || legal.iter().enumerate().any(|(i, a)| legal[..i].contains(a))
        { return None; }

        fn rank(legal: &[i32], mut outputs: impl FnMut(usize, i32) -> [f32; 2]) -> Option<[(f32, i32); 2]> {
            let mut top = [(f32::NEG_INFINITY, 0); 2];
            for (i, &a) in legal.iter().enumerate() {
                let [pol, adv] = outputs(i, a);
                let bid = cascade::POL_WEIGHT * pol + cascade::VAL_WEIGHT * adv;
                if !bid.is_finite() { return None; }
                if bid > top[0].0 {
                    top[1] = top[0];
                    top[0] = (bid, a);
                } else if bid > top[1].0 { top[1] = (bid, a); }
            }
            Some(top)
        }

        let global = self.prepare_public(vocab, board, legal, ws);
        let width = self.trunk_hid;
        ws.size_trunk(width);
        let h = &mut ws.trunk[..width];
        if !quant.forward(&self.trunk, &ws.trunk_input, h, &mut ws.residual[..width],
                          &mut ws.residual_out[..width], &mut ws.quant_input) { return None; }
        self.pol_state.forward(h, &mut ws.state_proj);
        let n = legal.len().checked_mul(self.head_hid)?;
        if ws.legal_proj.len() < n { ws.legal_proj.resize(n, 0.); }
        let approx = rank(legal, |i, a| {
            self.legal_hidden::<true>(vocab, board, a, i, &global, ws);
            self.head_outputs(&ws.action_proj)
        })?;
        let gap = approx[0].0 - approx[1].0;
        if gap.is_finite() && gap > 0.002f32 { return Some((approx.map(|(_, a)| a), false)); }

        ws.project_state(&self.trunk, &self.pol_state);
        let exact = rank(legal, |i, _| {
            let proj = &ws.legal_proj[i * self.head_hid..(i + 1) * self.head_hid];
            self.projected_outputs(&ws.state_proj, proj, &mut ws.action_proj)
        })?;
        Some((exact.map(|(_, a)| a), true))
    }

    /// Offline routing control: always pay for the compact pass, then optionally the full teacher.
    pub(crate) fn probe_cascade_scores<'a>(&self, vocab: &NnVocab, board: &mut Engine, legal: &[i32],
                                           force_full: bool, ws: &'a mut PolicyWorkspace) -> Option<&'a [f32]> {
        ws.scores.clear();
        ws.clear_route();
        let c = self.cascade.as_deref()?;
        if self.vocab_hash != vocab.vocab_hash
            || (self.n_cards, self.n_drinks, self.n_enchs) != (vocab.n_cards, vocab.n_drinks, vocab.n_enchs)
            || legal.is_empty() || !valid_switch_menu(board, legal)
        { return None; }
        let global = self.prepare_public(vocab, board, legal, ws);
        ws.scores.reserve(legal.len());
        Some(self.calibrated_cascade_scores(c, vocab, board, legal, &global, Some(force_full), ws))
    }

    fn calibrated_cascade_scores<'a>(&self, c: &cascade::Cascade, vocab: &NnVocab, board: &Engine,
                                     legal: &[i32], global: &[f32; GLOBAL_DIM], force_full: Option<bool>,
                                     ws: &'a mut PolicyWorkspace) -> &'a [f32] {
        ws.project_state(&c.trunk, &c.pol_state);
        let n_proj = legal.len() * self.head_hid;
        if ws.legal_proj.len() < n_proj { ws.legal_proj.resize(n_proj, 0.0); }
        self.score_legal::<true>(vocab, board, legal, global, cascade::VAL_WEIGHT, cascade::POL_WEIGHT, ws,
            |ws, _, raw| ws.scores.push(raw));
        if force_full.unwrap_or_else(|| !c.accepts(&ws.scores)) {
            ws.used_teacher = true;
            ws.project_state(&self.trunk, &self.pol_state);
            for (s, a) in ws.scores.iter_mut().zip(ws.legal_proj.chunks_exact(self.head_hid)) {
                let [logit, adv] = self.projected_outputs(&ws.state_proj, a, &mut ws.action_proj);
                *s = cascade::POL_WEIGHT * logit + cascade::VAL_WEIGHT * adv;
            }
        }
        &ws.scores
    }

    /// Offline root-local perturbations, expressed in raw teacher bid units.
    pub(crate) fn probe_readout_step(&self, vocab: &NnVocab) -> Option<f32> {
        if !self.supports_actor() || self.actor_switch.is_some() || self.vocab_hash != vocab.vocab_hash
            || (self.n_cards, self.n_drinks, self.n_enchs) != (vocab.n_cards, vocab.n_drinks, vocab.n_enchs)
        { return None; }
        let (policy, advantage) = self.pol_out.weight.split_at(actor::DIM);
        let norm2: f64 = policy.iter().zip(advantage).map(|(&p, &a)| (0.1 * f64::from(p) + f64::from(a)).powi(2)).sum();
        let step = (0.5 * norm2.sqrt() / (actor::DIM as f64).sqrt()) as f32;
        step.is_finite().then_some(step)
    }

    /// Action code and original stable rank bucket (0, 1, or 2 for third or lower).
    /// The caller validates the teacher once with `probe_readout_step`.
    pub(crate) fn probe_readout_pick(&self, vocab: &NnVocab, board: &mut Engine, legal: &[i32],
            ws: &mut PolicyWorkspace, delta: Option<&[f32; actor::DIM]>) -> Option<(i32, usize)> {
        if !valid_switch_menu(board, legal) { return None; }
        let &first = legal.first()?;
        if legal.len() == 1 { return Some((first, 0)); }
        let global = self.prepare_public(vocab, board, legal, ws);
        ws.project_state(&self.trunk, &self.pol_state);
        let mut original = [(f32::NEG_INFINITY, 0); 2];
        let mut best = (f32::NEG_INFINITY, 0);
        for (i, &action) in legal.iter().enumerate() {
            self.legal_hidden::<false>(vocab, board, action, i, &global, ws);
            let [policy, advantage] = self.head_outputs(&ws.action_proj);
            let raw = 0.1 * policy + advantage;
            let bid = delta.map_or(raw, |d| raw + actor::dot(0., d, &ws.action_proj));
            if !bid.is_finite() || !raw.is_finite() { return None; }
            if raw > original[0].0 {
                original[1] = original[0];
                original[0] = (raw, i);
            } else if raw > original[1].0 { original[1] = (raw, i); }
            if bid > best.0 { best = (bid, i); }
        }
        Some((legal[best.1], original.iter().position(|&(_, i)| i == best.1).unwrap_or(2)))
    }

    /// Collect the teacher's final SiLU features for offline actor fitting. Call
    /// `actor_head` first to validate the network and obtain its matching readout.
    pub fn actor_features(&self, vocab: &NnVocab, board: &mut Engine, legal: &[i32],
                          ws: &mut PolicyWorkspace, out: &mut Vec<actor::Basis>) {
        assert!(self.supports_actor(), "actor requires the full GKNN0002 teacher");
        out.clear();
        ws.clear_route();
        if legal.is_empty() { return; }
        let global = self.prepare_public(vocab, board, legal, ws);
        ws.project_state(&self.trunk, &self.pol_state);
        out.reserve(legal.len());
        self.score_legal::<false>(vocab, board, legal, &global, cascade::VAL_WEIGHT, cascade::POL_WEIGHT, ws,
            |ws, logit, raw| out.push(actor::Basis {
                hidden: ws.action_proj.as_slice().try_into().unwrap(), logit, raw,
            }));
    }

    // The ordinary policy never materializes a per-legal-action buffer.
    fn score_legal<const RETAIN: bool>(&self, vocab: &NnVocab, board: &Engine, legal: &[i32],
                                       global: &[f32; GLOBAL_DIM], val_weight: f32, pol_weight: f32,
                                       ws: &mut PolicyWorkspace, mut save: impl FnMut(&mut PolicyWorkspace, f32, f32)) {
        for (i, &a) in legal.iter().enumerate() {
            self.legal_hidden::<RETAIN>(vocab, board, a, i, global, ws);
            let [logit, adv] = self.head_outputs(&ws.action_proj);
            let score = pol_weight * logit + if RETAIN || self.has_adv_head { val_weight * adv } else { 0.0 };
            save(ws, logit, score);
        }
    }

    fn legal_hidden<const RETAIN: bool>(&self, vocab: &NnVocab, board: &Engine, a: i32, i: usize,
                                        global: &[f32; GLOBAL_DIM], ws: &mut PolicyWorkspace) {
        let ch = self.card_hid;
        let action = if a >= 0 {
            // GKDS legal hand positions use the low byte.
            let pos = a as u8 as usize;
            ws.hand.get(pos * ch..(pos + 1) * ch).unwrap_or(&self.end_emb)
        } else if a == -1 {
            &self.end_emb
        } else {
            let slot = (-2_i64 - a as i64) as usize;
            let id = board.drinks.get(slot).map_or(0, |d| vocab.drink_idx(d.id()));
            self.encode_drink(id, global, &mut ws.drink_input, &mut ws.card);
            &ws.card
        };
        if RETAIN {
            let proj = &mut ws.legal_proj[i * self.head_hid..(i + 1) * self.head_hid];
            self.pol_act.forward(action, proj);
            Self::projected_hidden(&ws.state_proj, proj, &mut ws.action_proj);
        } else {
            self.action_hidden(&ws.state_proj, action, &mut ws.action_proj);
        }
    }
}

fn valid_switch_menu(board: &Engine, legal: &[i32]) -> bool {
    legal.iter().all(|&a| match a {
        0.. => (a as usize) < board.pools.hand.len() && a <= u8::MAX as i32,
        -1 => true,
        _ => ((-2_i64 - a as i64) as usize) < board.drinks.len(),
    })
}

#[inline]
fn raw_bid(row: &[f32; 3], arm: usize) -> f32 {
    cascade::POL_WEIGHT * row[0] + cascade::VAL_WEIGHT * row[1 + arm]
}

impl CrossActor {
    fn bound_to(&self, net: &GkNet, vocab: &NnVocab) -> bool {
        self.teacher_epoch == net.cache_epoch && net.vocab_hash == vocab.vocab_hash &&
            net.n_cards == vocab.n_cards && net.n_drinks == vocab.n_drinks && net.n_enchs == vocab.n_enchs
    }

    /// Both standalone `nn` proposals, as action codes (never menu offsets).
    /// The optional public-tree priors instead use the original *raw* blend.
    pub fn roots(&self, net: &GkNet, vocab: &NnVocab, b: &mut Engine, legal: &[i32],
                 ws: &mut PolicyWorkspace, teacher_raw: Option<&mut [f32]>) -> Option<[i32; 2]> {
        ws.clear_route();
        if !self.bound_to(net, vocab) || legal.is_empty() ||
            teacher_raw.as_ref().is_some_and(|out| out.len() != legal.len()) { return None; }
        // Without a raw-score request a forced action needs no inference.
        if legal.len() == 1 && teacher_raw.is_none() { return Some([legal[0]; 2]); }
        let global = net.prepare_public(vocab, b, legal, ws);
        let choices = self.menu(net, vocab, b, legal, &global, ws)?;
        if let Some(out) = teacher_raw {
            for (dst, row) in out.iter_mut().zip(&ws.cross_outputs) { *dst = raw_bid(row, 0); }
        }
        Some(choices.map(|i| legal[i]))
    }

    /// Return the raw policy's choice and the public projection computed for
    /// that very menu. Forced screens have no replanning opportunity.
    #[cfg(test)]
    pub(crate) fn greedy_with_premium_features(&self, which: Heads, net: &GkNet, vocab: &NnVocab, b: &mut Engine,
            legal: &[i32], ws: &mut PolicyWorkspace, out: &mut [f32; search_premium::INPUT]) -> Option<[i32; 2]> {
        if legal.len() < 2 { return None; }
        let choices = self.greedy(which, net, vocab, b, legal, ws)?;
        out[..actor::DIM].copy_from_slice(&ws.state_proj[..actor::DIM]);
        for (dst, i) in out[actor::DIM..].iter_mut().zip(search_premium::GLOBALS) { *dst = ws.trunk_input[i]; }
        out.iter().all(|f| f.is_finite()).then_some(choices)
    }

    /// Nominate with an episode readout and a frozen reference on the exact same
    /// screen. The reference is diagnostic only; all three heads share one trunk.
    pub fn roots_with_reference(&self, reference: &Self, net: &GkNet, vocab: &NnVocab, b: &mut Engine,
                                legal: &[i32], ws: &mut PolicyWorkspace) -> Option<([i32; 2], i32)> {
        ws.clear_route();
        if legal.is_empty() || !self.bound_to(net, vocab) || !reference.bound_to(net, vocab) { return None; }
        if legal.len() == 1 { return Some(([legal[0]; 2], legal[0])); }
        let global = net.prepare_public(vocab, b, legal, ws);
        let (choices, old) = self.scan_menu(net, vocab, b, legal, &global, ws, Some(&reference.alternate))?;
        Some((choices.map(|i| legal[i]), legal[old]))
    }

    /// Run the frozen AG screen. No features are written for agreement.
    pub fn roots_for_switch_label(&self, net: &GkNet, vocab: &NnVocab, b: &mut Engine,
                                  legal: &[i32], ws: &mut PolicyWorkspace,
                                  features: &mut [f32; actor::SWITCH_INPUT]) -> Option<[i32; 2]> {
        ws.clear_route();
        if !self.bound_to(net, vocab) || legal.is_empty() || !valid_switch_menu(b, legal) { return None; }
        if legal.len() == 1 { return Some([legal[0]; 2]); }
        let global = net.prepare_public(vocab, b, legal, ws);
        let indices = self.menu(net, vocab, b, legal, &global, ws)?;
        let codes = indices.map(|i| legal[i]);
        if codes[0] != codes[1] {
            self.switch_features(net, vocab, b, legal, indices, &global, ws, features)?;
        }
        Some(codes)
    }

    fn switch_features(&self, net: &GkNet, vocab: &NnVocab, b: &Engine, legal: &[i32],
                       [inc, alt]: [usize; 2], g: &[f32; GLOBAL_DIM], ws: &mut PolicyWorkspace,
                       x: &mut [f32; actor::SWITCH_INPUT]) -> Option<i32> {
        let mut original_raw_choice = legal[0];
        for arm in 0..2 {
            let mut best = f32::NEG_INFINITY;
            let mut second = best;
            for (&code, row) in legal.iter().zip(&ws.cross_outputs) {
                let score = raw_bid(row, arm);
                if !score.is_finite() { return None; }
                if score > best {
                    second = best;
                    best = score;
                    if arm == 0 { original_raw_choice = code; }
                } else if score > second { second = score; }
            }
            let margin = (raw_bid(&ws.cross_outputs[alt], arm) - raw_bid(&ws.cross_outputs[inc], arm)) / 0.05;
            let gap = (best - second) / 0.05;
            if !margin.is_finite() || !gap.is_finite() { return None; }
            x[64 + arm] = margin.clamp(-4., 4.);
            x[78 + arm] = gap.clamp(0., 4.);
        }
        net.legal_hidden::<false>(vocab, b, legal[inc], inc, g, ws);
        x[..actor::DIM].copy_from_slice(&ws.action_proj);
        net.legal_hidden::<false>(vocab, b, legal[alt], alt, g, ws);
        for (v, &h) in x[..actor::DIM].iter_mut().zip(&ws.action_proj) { *v = h - *v; }
        x[66..74].copy_from_slice(&[g[0], g[1], g[13], g[24], g[18], g[21], g[27], g[32]]);
        for (pair, a) in x[74..78].chunks_exact_mut(2).zip([legal[inc], legal[alt]]) {
            pair[0] = (a >= 0) as u8 as f32;
            pair[1] = (a < -1) as u8 as f32;
        }
        x.iter().all(|v| v.is_finite()).then_some(original_raw_choice)
    }

    fn menu(&self, net: &GkNet, vocab: &NnVocab, b: &Engine, legal: &[i32],
            global: &[f32; GLOBAL_DIM], ws: &mut PolicyWorkspace) -> Option<[usize; 2]> {
        self.scan_menu(net, vocab, b, legal, global, ws, None).map(|(pair, _)| pair)
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_menu(&self, net: &GkNet, vocab: &NnVocab, b: &Engine, legal: &[i32],
                 global: &[f32; GLOBAL_DIM], ws: &mut PolicyWorkspace, reference: Option<&[f32; actor::DIM]>)
                 -> Option<([usize; 2], usize)> {
        if reference.is_some() { ws.scores.clear(); ws.scores.reserve(legal.len()); }
        ws.project_state(&net.trunk, &net.pol_state);
        ws.cross_outputs.clear();
        ws.cross_outputs.reserve(legal.len());
        for (i, &a) in legal.iter().enumerate() {
            net.legal_hidden::<false>(vocab, b, a, i, global, ws);
            let [logit, adv] = net.head_outputs(&ws.action_proj);
            let alt = actor::dot(net.pol_out.bias[1], &self.alternate, &ws.action_proj);
            ws.cross_outputs.push([logit, adv, alt]);
            if let Some(row) = reference { ws.scores.push(actor::dot(net.pol_out.bias[1], row, &ws.action_proj)); }
        }
        // Match forward_v2 + GkNet::log_softmax, including the rounding of
        // `logit - lse` before multiplying by the policy weight.
        let max = ws.cross_outputs.iter().map(|x| x[0]).fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = ws.cross_outputs.iter().map(|x| (x[0] - max).exp()).sum();
        let lse = max + sum.max(1e-20).ln();
        let mut choices = [0; 2];
        let mut best = [f32::NEG_INFINITY; 2];
        let (mut old, mut old_best) = (0, f32::NEG_INFINITY);
        for (i, &[logit, adv, alt]) in ws.cross_outputs.iter().enumerate() {
            let pol = cascade::POL_WEIGHT * (logit - lse);
            if reference.is_some() {
                let score = cascade::VAL_WEIGHT * ws.scores[i] + pol;
                if !score.is_finite() { return None; }
                if score > old_best { old_best = score; old = i; }
            }
            for (arm, advantage) in [adv, alt].into_iter().enumerate() {
                let score = cascade::VAL_WEIGHT * advantage + pol;
                if !score.is_finite() { return None; }
                if score > best[arm] { best[arm] = score; choices[arm] = i; }
            }
        }
        Some((choices, old))
    }

    /// Seven executable instructions for a short synthetic policy. The two
    /// card classes describe base Master profiles, not guaranteed score gains.
    #[cfg(test)]
    pub(crate) fn program_cues(&self, net: &GkNet, vocab: &NnVocab, b: &mut Engine, legal: &[i32],
                               head: usize, ws: &mut PolicyWorkspace) -> Option<[i32; 7]> {
        if head > 1 || legal.is_empty() || !self.bound_to(net, vocab) { return None; }
        if legal.len() == 1 { return Some([legal[0]; 7]); }
        ws.clear_route();
        let global = net.prepare_public(vocab, b, legal, ws);
        ws.project_state(&net.trunk, &net.pol_state);
        let (logits, orig) = net.pol_out.weight.split_at(actor::DIM);
        let rows = [orig, &self.alternate[..]];
        let mut bids = [f32::NEG_INFINITY; 7];
        let mut picks = [legal[0]; 7];
        for (i, &a) in legal.iter().enumerate() {
            net.legal_hidden::<false>(vocab, b, a, i, &global, ws);
            let pol = cascade::POL_WEIGHT * actor::dot(net.pol_out.bias[0], logits, &ws.action_proj);
            let bid = |k: usize| pol + cascade::VAL_WEIGHT * actor::dot(net.pol_out.bias[1], rows[k], &ws.action_proj);
            let value = bid(head);
            let other = bid(1 - head);
            if !value.is_finite() || !other.is_finite() { return None; }
            if value > bids[0] {
                bids[2] = bids[0]; picks[2] = picks[0];
                bids[0] = value; picks[0] = a;
            } else if value > bids[2] { bids[2] = value; picks[2] = a; }
            if other > bids[1] { bids[1] = other; picks[1] = a; }
            let cue = match a {
                -1 => 6, ..=-2 => 5,
                _ => {
                    let c = b.card(*b.pools.hand.get(a as usize)?);
                    let Some(forms) = vocab.card_static.get(c.id()) else { continue; };
                    let at = |u| forms.iter().rev().find(|(level, _)| *level == u);
                    let Some((_, profile)) = at(c.upgrade_count()).or_else(|| at(0)) else { continue; };
                    if profile[7] > 0. { 3 } else { 4 }
                }
            };
            if value > bids[cue] { bids[cue] = value; picks[cue] = a; }
        }
        for k in 2..7 { if !bids[k].is_finite() { picks[k] = picks[0]; } }
        Some(picks)
    }

    /// Stable first maxima of the frozen raw rollout bids. Shared features and
    /// the logit row run once per action; a single-head race skips the other row.
    pub fn greedy(&self, which: Heads, net: &GkNet, vocab: &NnVocab, b: &mut Engine,
                  legal: &[i32], ws: &mut PolicyWorkspace) -> Option<[i32; 2]> {
        ws.clear_route();
        if !self.bound_to(net, vocab) || legal.is_empty() { return None; }
        if legal.len() == 1 { return Some([legal[0]; 2]); }
        let global = net.prepare_public(vocab, b, legal, ws);
        ws.project_state(&net.trunk, &net.pol_state);
        self.raw_menu::<false, false>(which, net, vocab, b, legal, &global, ws).map(|d| d.actions)
    }

    /// Empirically guarded simulation policy. Exact inference uses the same
    /// prepared public input and, after a close race, the same FP32 action
    /// projections. Never resample an inspection just to resolve a near tie.
    #[allow(clippy::too_many_arguments)]
    pub fn quant_greedy(&self, which: Heads, net: &GkNet, vocab: &NnVocab, b: &mut Engine,
                        legal: &[i32], ws: &mut PolicyWorkspace, guard: f32) -> Option<QuantDecision> {
        self.guarded::<false>(which,net,vocab,b,legal,ws,guard)
    }

    /// Price executable single-head schedules without making one schedule's
    /// action depend on whether a sibling also requested the other head.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn quant_scheduled(&self, which: Heads, net: &GkNet, vocab: &NnVocab, b: &mut Engine,
                        legal: &[i32], ws: &mut PolicyWorkspace, guard: f32) -> Option<QuantDecision> {
        self.guarded::<true>(which,net,vocab,b,legal,ws,guard)
    }

    #[allow(clippy::too_many_arguments)]
    fn guarded<const SEPARATE: bool>(&self, which: Heads, net: &GkNet, vocab: &NnVocab, b: &mut Engine,
                        legal: &[i32], ws: &mut PolicyWorkspace, guard: f32) -> Option<QuantDecision> {
        ws.clear_route();
        let quant = net.quant_trunk.as_deref()?;
        if !self.bound_to(net, vocab) || legal.is_empty() || !guard.is_finite() || (guard < 0. && guard != -1.) {
            return None;
        }
        if legal.len() == 1 {
            return Some(QuantDecision { actions: [legal[0]; 2], gaps: [f32::MAX; 2], deferred: false });
        }
        let global = net.prepare_public(vocab, b, legal, ws);
        let width = net.trunk_hid;
        ws.size_trunk(width);
        let h = &mut ws.trunk[..width];
        let approx = if quant.forward(&net.trunk, &ws.trunk_input, h, &mut ws.residual[..width],
                                      &mut ws.residual_out[..width], &mut ws.quant_input) {
            net.pol_state.forward(h, &mut ws.state_proj);
            let n = legal.len().checked_mul(net.head_hid)?;
            if ws.legal_proj.len() < n { ws.legal_proj.resize(n, 0.); }
            self.raw_menu::<true, false>(which, net, vocab, b, legal, &global, ws)
        } else { None };
        let near = approx.map_or([true;2], |d| d.gaps.map(|v| !v.is_finite() || v <= guard));
        if let Some(d) = approx.filter(|_| near==[false;2]) { return Some(d); }
        let needed = match (SEPARATE,which,near) {
            (true, Heads::Both, [true,false]) => Heads::Original,
            (true, Heads::Both, [false,true]) => Heads::Alternate,
            _ => which,
        };
        ws.project_state(&net.trunk, &net.pol_state);
        // Only a completed projection has all the retained FP32 action inputs.
        let mut actions = if approx.is_some() {
            self.raw_menu::<false, true>(needed, net, vocab, b, legal, &global, ws)?
        } else {
            self.raw_menu::<false, false>(needed, net, vocab, b, legal, &global, ws)?
        }.actions;
        if which != needed {
            let unchanged = usize::from(needed == Heads::Original);
            actions[unchanged] = approx?.actions[unchanged];
        }
        let gaps = approx.map_or([0.;2], |d| d.gaps.map(|v| if v.is_finite() {v} else {0.}));
        Some(QuantDecision { actions, gaps, deferred: true })
    }

    #[allow(clippy::too_many_arguments)]
    fn raw_menu<const RANK_AND_SAVE: bool, const REUSE: bool>(&self, which: Heads, net: &GkNet,
                vocab: &NnVocab, b: &Engine, legal: &[i32], global: &[f32; GLOBAL_DIM],
                ws: &mut PolicyWorkspace) -> Option<QuantDecision> {
        let (logit_row, original_row) = net.pol_out.weight.split_at(actor::DIM);
        let row = if which == Heads::Alternate { &self.alternate[..] } else { original_row };
        let mut choices = [legal[0]; 2];
        let mut best = [f32::NEG_INFINITY; 2];
        let mut second = [f32::NEG_INFINITY; 2];
        let mut valid=[true;2];
        for (i, &a) in legal.iter().enumerate() {
            if REUSE {
                GkNet::projected_hidden(&ws.state_proj, &ws.legal_proj[i * net.head_hid..(i + 1) * net.head_hid],
                                        &mut ws.action_proj);
            } else {
                net.legal_hidden::<RANK_AND_SAVE>(vocab, b, a, i, global, ws);
            }
            let pol = cascade::POL_WEIGHT * actor::dot(net.pol_out.bias[0], logit_row, &ws.action_proj);
            let bid = |row: &[f32]| pol + cascade::VAL_WEIGHT * actor::dot(net.pol_out.bias[1], row, &ws.action_proj);
            let score = bid(row);
            if !score.is_finite() { if !RANK_AND_SAVE { return None; } valid[0]=false; }
            if score > best[0] {
                if RANK_AND_SAVE { second[0] = best[0]; }
                best[0] = score; choices[0] = a;
            } else if RANK_AND_SAVE { second[0] = second[0].max(score); }
            if which == Heads::Both {
                let alt = bid(&self.alternate);
                if !alt.is_finite() { if !RANK_AND_SAVE { return None; } valid[1]=false; }
                if alt > best[1] {
                    if RANK_AND_SAVE { second[1] = best[1]; }
                    best[1] = alt; choices[1] = a;
                } else if RANK_AND_SAVE { second[1] = second[1].max(alt); }
            }
        }
        let gap = |i: usize| if valid[i] { best[i] - second[i] } else { f32::NAN };
        let mut gaps = if RANK_AND_SAVE { [gap(0), 0.] } else { [0.; 2] };
        if which == Heads::Both {
            if RANK_AND_SAVE { gaps[1] = gap(1); }
        } else { choices[1] = choices[0]; gaps[1] = gaps[0]; }
        Some(QuantDecision { actions: choices, gaps, deferred: false })
    }
}

#[cfg(test)]
mod tests;
