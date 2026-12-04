//! Quartet inference for four real menus. Only the six packed state affines are
//! shared; public reductions, nonlinearities and action heads remain per board.
use super::*;

const WIDTH: usize = 256;

#[inline]
fn affine(layer: &LinearLayer, lanes: [(&[f32], &mut [f32]); 4]) -> Option<()> {
    packed_avx::write_four(&layer.weight, &layer.bias, lanes)
}

impl GkNet {
    pub(crate) fn supports_four_policy(&self) -> bool {
        packed_avx::four_available() && self.supports_actor() && self.actor_switch.is_none()
            && self.quant_trunk.is_none() && self.emb_dim == 32 && self.card_hid == 64
            && self.trunk.input.in_dim == GLOBAL_DIM + 5 * 64 + 2 * 32
            && self.trunk.input.out_dim == WIDTH
    }

    pub(crate) fn action_scores_four<'a>(&self, vocab: &NnVocab, mut boards: [&mut Engine; 4],
            menus: [&[i32]; 4], val_weight: f32, pol_weight: f32, ws: &'a mut [PolicyWorkspace; 4])
            -> Option<[&'a [f32]; 4]> {
        if !self.supports_four_policy() || self.vocab_hash != vocab.vocab_hash
            || (self.n_cards, self.n_drinks, self.n_enchs) != (vocab.n_cards, vocab.n_drinks, vocab.n_enchs)
            || boards.iter().zip(menus).any(|(board, menu)| {
                menu.len() < 2 || !valid_switch_menu(board, menu) || menu[1..].iter().all(|a| *a == menu[0])
            })
        { return None; }

        let globals: [_; 4] = std::array::from_fn(|i| {
            let w = &mut ws[i];
            w.clear_route();
            w.scores.clear();
            w.scores.reserve(menus[i].len());
            w.size_trunk(WIDTH);
            self.prepare_public(vocab, boards[i], menus[i], w)
        });

        affine(&self.trunk.input, ws.each_mut().map(|w| (&w.trunk_input[..], &mut w.trunk[..WIDTH])))?;
        for w in &mut *ws {
            let h = &mut w.trunk[..WIDTH];
            self.trunk.norm.forward_inplace(h);
            silu_inplace(h);
        }
        for block in &self.trunk.blocks {
            affine(&block.fc1, ws.each_mut().map(|w| (&w.trunk[..WIDTH], &mut w.residual[..WIDTH])))?;
            for w in &mut *ws {
                let r = &mut w.residual[..WIDTH];
                block.ln1.forward_inplace(r);
                silu_inplace(r);
            }
            affine(&block.fc2, ws.each_mut().map(|w| (&w.residual[..WIDTH], &mut w.residual_out[..WIDTH])))?;
            for w in &mut *ws {
                let r = &mut w.residual_out[..WIDTH];
                block.ln2.forward_inplace(r);
                for (x, &v) in w.trunk[..WIDTH].iter_mut().zip(r.iter()) { *x = silu(*x + v); }
            }
        }
        affine(&self.pol_state, ws.each_mut().map(|w| (&w.trunk[..WIDTH], &mut w.state_proj[..])))?;
        for i in 0..4 {
            self.score_legal::<false>(vocab, boards[i], menus[i], &globals[i], val_weight, pol_weight, &mut ws[i],
                |w, _, raw| w.scores.push(raw));
        }
        Some(ws.each_ref().map(|w| w.scores.as_slice()))
    }
}
