use super::{sample_u32, Engine};
use crate::sim::FastEngine;
use crate::C;

// Fisher-Yates over the planner xorshift's nonzero output range. Reject the short
// bucket rather than giving some row orders (or offsets) extra probability.
fn shuffle<T>(xs: &mut [T], rng: &mut u32) {
    for end in (1..xs.len()).rev() {
        let width = (end + 1) as u32;
        let bucket = u32::MAX / width;
        let limit = bucket * width;
        let pick = loop {
            let x = sample_u32(rng) - 1;
            if x < limit { break (x / bucket) as usize; }
        };
        xs.swap(end, pick);
    }
}

/// Sample verified hypotheses without replacement. Only the proposal indices
/// are randomized: each simulator keeps its own deck layers and game RNG.
pub(super) fn candidate_worlds(
    proposals: &[Engine],
    limit: usize,
    rng: &mut u32,
) -> Result<Vec<FastEngine>, String> {
    if proposals.len() < 2 {
        return Ok(Vec::new());
    }
    let mut order: Vec<_> = (0..proposals.len()).collect();
    shuffle(&mut order, rng);
    order.into_iter().take(limit).map(|i| {
        FastEngine::try_from_engine_diag(&proposals[i])
            .map_err(|e| format!("ismcts: candidate {i} import failed: {e}"))
    }).collect()
}

/// Randomized Latin blocks for one fixed public board. Rows in a block (and
/// blocks in a pair cycle) are correlated scenarios, not independent replicas.
/// Position marginals balance per block, not arbitrary multi-card payoffs.
pub(crate) struct DrawStrata {
    labels: Vec<C>,
    rows: Vec<usize>,
    columns: Vec<usize>,
    differences: Vec<usize>,
    row: usize,
    block: usize,
}

impl DrawStrata {
    pub(crate) fn new(n: usize) -> Self {
        assert!(u32::try_from(n).is_ok(), "deck exceeds planner RNG range");
        Self {
            labels: Vec::with_capacity(n), rows: (0..n).collect(),
            columns: (0..n).collect(), differences: (1..n).collect(),
            row: 0, block: 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn world(&mut self, base: &Engine, rng: &mut u32) -> Engine {
        let n = self.rows.len();
        debug_assert_eq!(base.pools.deck.len(), n);
        let mut b = base.clone();
        b.future_deck.clear();
        if n >= 2 {
            if self.row == 0 {
                if self.block == 0 {
                    if self.labels.is_empty() {
                        // Store only copy handles, in a canonical order before the
                        // first shuffle. Neither input order nor future draws seed us.
                        self.labels.extend_from_slice(&base.pools.deck);
                        self.labels.sort_unstable();
                    }
                    shuffle(&mut self.labels, rng);
                    shuffle(&mut self.differences, rng);
                }
                shuffle(&mut self.rows, rng);
                let difference = self.differences[self.block];
                let at = self.columns.iter().position(|&d| d == difference).unwrap();
                self.columns.swap(1, at);
                shuffle(&mut self.columns[2..], rng);
            }
            // Translation by each column offset is bijective, even when n is
            // composite. Traversing all nonzero differences pairs each first
            // label with every other label exactly once per cycle.
            let start = self.rows[self.row];
            let wrap = n - start;
            for (dst, &offset) in b.pools.deck.iter_mut().zip(&self.columns) {
                let i = if offset < wrap { start + offset } else { offset - wrap };
                *dst = self.labels[i];
            }
            self.row += 1;
            if self.row == n {
                self.row = 0;
                self.block += 1;
                if self.block == n - 1 { self.block = 0; }
            }
        }
        b.rng = sample_u32(rng);
        b
    }

    pub(crate) fn world_sim<O: crate::sim::SimObserver + Clone, S: crate::sim::SelectDriver + Clone>(
        &mut self,
        base: &crate::sim::SimCore<O, S>,
        rng: &mut u32,
    ) -> crate::sim::SimCore<O, S> {
        let n = self.rows.len();
        debug_assert_eq!(base.deck_len(), n);
        let mut b = base.clone();
        if n >= 2 {
            if self.row == 0 {
                if self.block == 0 {
                    if self.labels.is_empty() {
                        for i in 0..n {
                            self.labels.push(base.pool_card_at(1, i) as C);
                        }
                        self.labels.sort_unstable();
                    }
                    shuffle(&mut self.labels, rng);
                    shuffle(&mut self.differences, rng);
                }
                shuffle(&mut self.rows, rng);
                let difference = self.differences[self.block];
                let at = self.columns.iter().position(|&d| d == difference).unwrap();
                self.columns.swap(1, at);
                shuffle(&mut self.columns[2..], rng);
            }
            let start = self.rows[self.row];
            let wrap = n - start;
            let mut deck = Vec::with_capacity(n);
            for &offset in &self.columns {
                let i = if offset < wrap { start + offset } else { offset - wrap };
                deck.push(self.labels[i] as u16);
            }
            self.row += 1;
            if self.row == n {
                self.row = 0;
                self.block += 1;
                if self.block == n - 1 { self.block = 0; }
            }
            b.set_deck_order_and_rng(&deck, sample_u32(rng));
        } else {
            b.clear_future_deck_and_set_rng(sample_u32(rng));
        }
        b
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{data, Master};
    use std::sync::Arc;

    fn board(n: usize) -> Engine {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
        let master = Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap();
        let mut b = Engine::empty(Arc::new(master), &mut data!({}));
        for i in 0..n {
            let id = if i % 2 == 0 { "a" } else { "b" };
            let h = b.add_card(data!({"id":id}));
            b.pools.deck.push(h);
        }
        let extra = b.add_card(data!({"id":"future"}));
        b.future_deck.push(vec![extra]);
        b.rng = 0x12345678;
        b
    }

    #[test]
    fn actual_worlds_balance_every_position_and_each_ordered_pair() {
        const N: usize = 6;
        let base = board(N);
        let original = base.pools.deck.clone();
        let future = base.future_deck.clone();
        let mut other = base.clone();
        other.pools.deck.reverse();
        other.future_deck.clear();
        other.rng = 0;
        let (mut s, mut t) = (DrawStrata::new(N), DrawStrata::new(N));
        let (mut rng, mut mirrored) = (17, 17);
        let mut prev_rng = base.rng;
        for _ in 0..2 {
            let mut pairs = [[0; N]; N];
            for _ in 1..N {
                let mut positions = [[0; N]; N];
                for _ in 0..N {
                    let w = s.world(&base, &mut rng);
                    let twin = t.world(&other, &mut mirrored);
                    assert!(w.future_deck.is_empty());
                    assert_eq!(w.rng, twin.rng);
                    assert_ne!(w.rng, prev_rng);
                    prev_rng = w.rng;
                    assert_eq!(w.pools.deck, twin.pools.deck);
                    let mut row = [0; N];
                    for (j, &h) in w.pools.deck.iter().enumerate() {
                        let i = original.iter().position(|&x| x == h).unwrap();
                        positions[j][i] += 1;
                        row[j] = i;
                    }
                    pairs[row[0]][row[1]] += 1;
                    row.sort_unstable();
                    assert_eq!(row, [0, 1, 2, 3, 4, 5]);
                }
                assert_eq!(positions, [[1; N]; N]);
            }
            for (first, counts) in pairs.iter().enumerate() {
                for (second, &k) in counts.iter().enumerate() { assert_eq!(k, i32::from(first != second)); }
            }
        }
        assert_eq!(base.pools.deck, original);
        assert_eq!(base.future_deck, future);
        assert_eq!(base.rng, 0x12345678);
    }

    // Fixed work, exact uniform reference. The nonlinear toy payoffs represent
    // keeping the strongest available face or buying one extra draw, NOT an
    // estimate of the full game's score or a confidence interval for it.
    #[test]
    #[ignore = "local fixed-work payoff variance study"]
    fn public_hand_payoff_study() {
        const N: usize = 10;
        const REPS: usize = 256;
        const VALUES: [i32; N] = [0,0,1,1,3,4,7,12,20,32];
        fn pay(d: &[usize]) -> [f64;3] {
            let [a,b,c,z] = [VALUES[d[0]],VALUES[d[1]],VALUES[d[2]],VALUES[d[3]]];
            let best = a.max(b).max(c);
            [f64::from(a+b+c+z),f64::from(best),f64::from(best.max(z)-best)]
        }
        let mut truth = [0.;3]; let mut permutations = 0;
        for a in 0..N { for b in 0..N { for c in 0..N { for z in 0..N {
            if a==b || a==c || a==z || b==c || b==z || c==z { continue; }
            let p = pay(&[a,b,c,z]); for k in 0..3 { truth[k] += p[k]; } permutations += 1;
        }}}}
        for v in &mut truth { *v /= f64::from(permutations); }
        let base = board(N);
        let mut squared = [[0.;3];2]; let mut bias = [[0.;3];2];
        for r in 0..REPS {
            let mut rng = 0xa194_6b3f_u32.wrapping_add((r as u32).wrapping_mul(0x9e37_79b9));
            let mut old_rng = rng;
            let mut sampler = DrawStrata::new(N);
            let mut ring: [usize;N] = std::array::from_fn(|i|i);
            // Frozen X: balance the first two positions, shuffle the remaining
            // suffix independently for each row. Same number of scored rows.
            for i in (1..N).rev() {
                ring.swap(i,((u64::from(sample_u32(&mut old_rng))*(i+1) as u64)>>32) as usize);
            }
            let mut sums = [[0.;3];2];
            for row in 0..(2*N) {
                let (a,b) = (ring[row%N],ring[(row%N+1+row/N)%N]);
                let mut old: [usize;N] = std::array::from_fn(|i|i);
                old.swap(0,a); old.swap(1,if b==0 {a} else {b});
                for i in (3..N).rev() {
                    old.swap(i,2+((u64::from(sample_u32(&mut old_rng))*(i-1) as u64)>>32) as usize);
                }
                sample_u32(&mut old_rng); sample_u32(&mut old_rng); // synthetic engine and action tapes
                let world = sampler.world(&base,&mut rng); sample_u32(&mut rng);
                for (sum, p) in sums.iter_mut().zip([pay(&old),pay(&world.pools.deck)]) {
                    for k in 0..3 { sum[k] += p[k]; }
                }
            }
            for i in 0..2 { for k in 0..3 {
                let err = sums[i][k]/(2*N) as f64-truth[k];
                squared[i][k] += err*err; bias[i][k] += err;
            }}
        }
        for i in 0..2 { for k in 0..3 {
            squared[i][k] = (squared[i][k]/REPS as f64).sqrt(); bias[i][k] /= REPS as f64;
        }}
        eprintln!("block study: {REPS} banks x {} rows; exact sum4/max3/extra = {truth:?}; X RMSE {:?} bias {:?}; Y RMSE {:?} bias {:?}",
            2*N,squared[0],bias[0],squared[1],bias[1]);
        assert!(squared[1][0] < 1e-10 && squared[0][0] > 0.);
    }

    #[test]
    fn tiny_decks_still_fork_and_refresh_randomness() {
        for n in 0..=2 {
            let b = board(n);
            let mut strata = DrawStrata::new(n);
            let mut rng = 29;
            for _ in 0..2 {
                let a = strata.world(&b, &mut rng);
                let z = strata.world(&b, &mut rng);
                assert_ne!(a.rng, z.rng);
                assert!(a.future_deck.is_empty() && z.future_deck.is_empty());
                if n == 2 {
                    assert_ne!(a.pools.deck[0], a.pools.deck[1]);
                    assert_eq!(a.pools.deck[0], z.pools.deck[1]);
                    assert_eq!(a.pools.deck[1], z.pools.deck[0]);
                } else {
                    assert_eq!(a.pools.deck, b.pools.deck);
                    assert_eq!(z.pools.deck, b.pools.deck);
                }
            }
        }
    }
}
