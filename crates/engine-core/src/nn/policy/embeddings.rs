//! Exact, per-worker memoization of the card encoder. Only model input enters
//! the cache; a collision evicts, it never substitutes one public face for another.
use super::*;

const SLOTS: usize = 128;

#[derive(Default)]
pub(super) struct Embeddings {
    model: u64,
    tags: Vec<(u32, [f32; CARD_FEAT_DIM])>,
    values: Vec<f32>,
}

impl Embeddings {
    pub(super) fn bind(&mut self, net: &GkNet) {
        if self.model == net.cache_epoch { return; }
        self.model = net.cache_epoch;
        self.tags.clear();
        self.tags.resize(SLOTS, (0, [0.0; CARD_FEAT_DIM]));
        self.values.resize(SLOTS * net.card_hid, 0.0);
    }

    #[inline]
    pub(super) fn get(&mut self, net: &GkNet, id: u16, x: &[f32; CARD_FEAT_DIM], input: &mut [f32]) -> &[f32] {
        // Only the inexpensive index ignores static fields. The full equality
        // check includes all 28 fp32 bit patterns, not just form, cost, or ID.
        let tag = u32::from(id) + 1;
        let mut h = tag.wrapping_mul(0x9e37_79b9);
        for v in &x[CARD_STATIC_DIM..] { h = (h ^ v.to_bits()).rotate_left(7).wrapping_mul(0x85eb_ca6b); }
        let i = ((h ^ (h >> 16)) as usize) & (SLOTS - 1);
        let (cached, features) = &mut self.tags[i];
        let out = &mut self.values[i * net.card_hid..(i + 1) * net.card_hid];
        if *cached != tag || !features.iter().zip(x).all(|(a,b)| a.to_bits() == b.to_bits()) {
            net.encode_card(id, x, input, out);
            *cached = tag;
            *features = *x;
        }
        out
    }
}
