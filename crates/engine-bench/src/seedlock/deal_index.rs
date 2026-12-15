//! First-cycle draw strips are cheap proposal keys, not proof that a command drew from the top.
//! A tutor or a generated card can violate that assumption. Only full action replay accepts a key.
use super::scan::{advance, queue_after_burn};
use super::{opening::Jump, ReplayScreen, SeedTracker};
use rayon::prelude::*;
use std::{sync::Arc, time::Instant};

type Key = (u32, u8);

#[derive(Clone, Copy)]
struct Strip {
    start: usize,
    len: usize,
    ids: [u16; 16],
}

impl Strip {
    fn from_deal(t: &SeedTracker, before: &ReplayScreen, after: &ReplayScreen) -> Option<Self> {
        let pre = before.piles[0].len();
        let post = after.piles[0].len();
        let take = pre.checked_sub(post)?;
        let (faces, start) = if t.topup.is_some() {
            // Post-topup deck length includes the insertions. Mid-turn draws append
            // to a surviving hand; only use its new suffix as a price proposal.
            if !(1..=16).contains(&take) || take > after.hand.len() { return None; }
            if before.turn != after.turn && (after.counters[3] != 0 || take != after.hand.len()) { return None; }
            let start = t.replay_screens.first()?.piles[0].len().checked_sub(pre)?;
            (&after.hand[after.hand.len() - take..], start)
        } else {
            if before.turn >= after.turn || after.counters[3] != 0 || !(2..=16).contains(&take)
                || take != after.hand.len() { return None; }
            (after.hand.as_slice(), t.deck_len.checked_sub(t.draw_cnt)?.checked_sub(pre)?)
        };
        let mut ids = [0; 16];
        for (slot, face) in ids.iter_mut().zip(faces) {
            *slot = match &t.topup {
                Some(topup) => topup.code(&face.id)?,
                None => *t.id_map.get(face.id.as_ref())?,
            };
        }
        Some(Self { start, len: take, ids })
    }

    fn matches(&self, q: &[u16]) -> bool {
        q.get(self.start..self.start + self.len) == Some(&self.ids[..self.len])
    }
}

#[derive(Clone)]
pub(super) struct DealIndex {
    first: Strip,
    burn: u8,
    jump: Arc<Jump>,
    cursor: usize,
    hits: Vec<Key>,
}

impl DealIndex {
    fn windows(t: &SeedTracker) -> impl Iterator<Item = Strip> + '_ {
        t.replay_screens.windows(2)
            .take_while(|p| p[1].piles[0].len() <= p[0].piles[0].len() && !p[0].piles[0].is_empty())
            .filter_map(|p| Strip::from_deal(t, &p[0], &p[1]))
    }

    fn queue(&self, t: &SeedTracker, (seed, burn): Key) -> ([u16; 64], usize) {
        let rng = if burn == self.burn { self.jump.state(seed.max(1)) } else {
            let mut rng = seed.max(1);
            for _ in 0..burn { advance(&mut rng); }
            rng
        };
        if let Some(topup) = &t.topup { return topup.remaining_queue(rng); }
        let (q, n, _) = queue_after_burn(rng, t.deck_len, &t.deck_id_idx, &t.is_init_flags, t.has_any_init, t.draw_cnt);
        (q, n)
    }

    // Advance a disjoint interval, even if later observations have already seen a recycle.
    // The shortlist is bounded and never substituted for the exhaustive certification bank.
    pub(super) fn update(t: &mut SeedTracker, until: Instant) -> Vec<Key> {
        let Some(mut index) = t.deal_index.take().or_else(|| {
            // A lone draw from an Initial-heavy opening may match tens of thousands
            // of tickets. Anchor on a wider strip; use the lone draw to refine it.
            let first = Self::windows(t).find(|s| s.len >= 2)?;
            let burn = t.candidates.first()?.1;
            Some(Self { first, burn, jump: Arc::new(Jump::new(burn as usize)), cursor: 0, hits: Vec::new() })
        }) else { return Vec::new(); };
        while index.cursor < t.candidates.len() && index.hits.len() < 8192 && Instant::now() < until {
            let end = (index.cursor + 65_536).min(t.candidates.len());
            let batch = t.candidates[index.cursor..end].par_iter().with_min_len(1024).copied().filter(|&key| {
                let (q, n) = index.queue(t, key);
                index.first.matches(&q[..n])
            }).collect::<Vec<_>>();
            index.hits.extend(batch.into_iter().take(8192 - index.hits.len()));
            index.cursor = end;
        }
        let other = Self::windows(t).filter(|s| s.start != index.first.start);
        let (expanded, last);
        let extra = if t.topup.is_some() {
            expanded = other.collect::<Vec<_>>();
            expanded.as_slice()
        } else {
            last = other.last();
            last.as_slice()
        };
        let narrow = if extra.is_empty() { Vec::new() } else {
            index.hits.iter().copied().filter(|&k| {
                let (q, n) = index.queue(t, k);
                extra.iter().all(|s| s.matches(&q[..n]))
            }).collect()
        };
        t.deal_index = Some(index);
        narrow
    }

    pub(super) fn hits(&self) -> &[Key] { &self.hits }
}
