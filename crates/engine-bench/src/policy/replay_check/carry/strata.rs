//! Compare index orders in the actual finite opening-price bank. The public hand
//! scores are forecasts of ONE issued command, never scores of game strategies.
use super::*;
use crate::seedlock::price_grid_slot;
use std::collections::HashMap;

const WIDTH: usize = 16;
const REFERENCE: usize = 64;
type Face = Option<(u32, i32)>; // None is a genuinely absent hand slot.
type Hand = [Face; 3];

fn slots(n: usize, offset: u32, spread: bool) -> Vec<usize> {
    let attempts = n.min(4 * WIDTH);
    let mut out = Vec::with_capacity(n.min(WIDTH));
    if !spread || n <= WIDTH {
        out.extend((0..n.min(WIDTH)).map(|i| price_grid_slot(n, offset, attempts, i)));
    } else {
        let room = attempts.next_power_of_two();
        let shift = usize::BITS - room.ilog2();
        out.extend((0..room).map(|i| i.reverse_bits() >> shift).filter(|&i| i < attempts)
            .take(WIDTH).map(|i| price_grid_slot(n, offset, attempts, i)));
    }
    out
}

// Reservoir over the complement of BOTH arms, irrespective of whether a
// candidate's issued command or its eventual public-hand forecast succeeds.
fn excluded_sample(n: usize, a: &[usize], b: &[usize], offset: u32) -> Vec<usize> {
    let mut state = u64::from(offset) ^ 0x52b5_708c_c32e_ff17;
    let mut draw = |bound: u64| loop {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let word = z ^ (z >> 31);
        if word >= bound.wrapping_neg() % bound { break (word % bound) as usize; }
    };
    let mut out = Vec::with_capacity(REFERENCE.min(n));
    for (j, i) in (0..n).filter(|i| !a.contains(i) && !b.contains(i)).enumerate() {
        if j < REFERENCE { out.push(i); } else {
            let slot = draw(j as u64 + 1);
            if slot < REFERENCE { out[slot] = i; }
        }
    }
    out
}

#[derive(Default)]
struct Forecast {
    slots: [HashMap<Face, u32>; 3],
    count: usize,
    misses: [usize; 3],
}

impl Forecast {
    fn add(&mut self, h: Result<Hand, Miss>) {
        match h {
            Ok(hand) => {
                self.count += 1;
                for (m, face) in self.slots.iter_mut().zip(hand) { *m.entry(face).or_default() += 1; }
            }
            Err(e) => self.misses[match e { Miss::Illegal => 0, Miss::Unresolved => 1, Miss::Unsupported => 2 }] += 1,
        }
    }
    fn complete(&self, at_least: usize) -> bool { self.count >= at_least && self.misses == [0; 3] }

    // E_Y[sum_x (P(x)-1{x=Y})²], including unseen faces and empty slots.
    fn loss(&self, y: &Self) -> f64 {
        let (n, m) = (self.count as u64, y.count as u64);
        let (mut squares, mut matches) = (0u64, 0u64);
        for (p, q) in self.slots.iter().zip(&y.slots) {
            for (face, &count) in p {
                let c = u64::from(count);
                squares += c * c;
                matches += c * u64::from(q.get(face).copied().unwrap_or(0));
            }
        }
        // Counts are <= REFERENCE. Divide once: identical distributions
        // must report exactly the same loss regardless of HashMap order.
        let denom = 3 * n * n * m;
        (denom + m * squares - 2 * n * matches) as f64 / denom as f64
    }

    fn report(&self, reference: Option<&Self>, wire: Option<&Self>) -> Value {
        let valid = self.complete(1);
        json!({"advanced":self.count,"illegal":self.misses[0],"unresolved":self.misses[1],"unsupported":self.misses[2],
            "referenceBrier":reference.filter(|_| valid).map(|y| self.loss(y)),
            "wireBrier":wire.filter(|_| valid).map(|y| self.loss(y))})
    }
}

struct Pair { old: Forecast, spread: Forecast, reference: Forecast, common: usize, sectors: [u8; 2] }
pub(super) struct Frozen { n: usize, ids: HashMap<Box<str>, u32>, pairs: Vec<Pair>, simulated: usize }

pub(super) fn freeze(worlds: impl ExactSizeIterator<Item = Option<Engine>> + Clone,
                     obs: &Value, issued: &Value, choices: &[Vec<usize>]) -> Frozen {
    let n = worlds.len();
    let mut ids: HashMap<Box<str>, u32> = HashMap::new();
    let mut cache = HashMap::new();
    let mut project = |indices: &[usize]| {
        let mut f = Forecast::default();
        for &i in indices {
            let hand = cache.entry(i).or_insert_with(|| {
                let mut e = worlds.clone().nth(i).flatten().ok_or(Miss::Unsupported)?;
                advance_issued(&mut e, obs, issued, choices)?;
                Ok(std::array::from_fn(|k| e.pools.hand.get(k).map(|&c| {
                    let card = e.card_at(c);
                    let id = ids.get(card.id()).copied().unwrap_or_else(|| {
                        let id = ids.len() as u32; ids.insert(card.id().into(), id); id
                    });
                    (id, card.upgrade_count())
                })))
            });
            f.add(*hand);
        }
        f
    };
    let mut pairs = Vec::with_capacity(4);
    for tape in 0..4u32 {
        let offset = PUBLIC_TAPE_START ^ (1 + tape).wrapping_mul(0x9e37_79b9);
        let old = slots(n, offset, false);
        let spread = slots(n, offset, true);
        let held = excluded_sample(n, &old, &spread, offset);
        let sectors = [&old, &spread].map(|indices| indices.iter().fold(0u8, |bits, &i| {
            let distance = (i + n - offset as usize % n) % n;
            bits | (1 << (distance * 4 / n))
        }).count_ones() as u8);
        pairs.push(Pair { common: old.iter().filter(|i| spread.contains(i)).count(), sectors,
            old: project(&old), spread: project(&spread), reference: project(&held) });
    }
    Frozen { n, ids, pairs, simulated: cache.len() }
}

impl Frozen {
    pub(super) fn settle(self, report: &mut Value, child: Option<&Value>) {
        let wire = child.and_then(|o| {
            let shown = o["hand"].as_array()?;
            let mut h = [None; 3];
            for (dst, c) in h.iter_mut().zip(shown) {
                let (id, up) = public_guard::face(c)?;
                *dst = Some((self.ids.get(id).copied().unwrap_or(u32::MAX), up));
            }
            let mut f = Forecast::default(); f.add(Ok(h)); Some(f)
        });
        report["status"] = if wire.is_none() { "child-hand-absent" } else if self.n <= WIDTH { "entire-bank-fits" } else { "measured" }.into();
        report["candidateCount"] = self.n.into();
        report["distinctProjectedWorlds"] = self.simulated.into();
        report["tapes"] = self.pairs.into_iter().enumerate().map(|(tape, p)| {
            let reference = p.reference.complete(WIDTH).then_some(&p.reference);
            json!({"tape":tape,"armSize":self.n.min(WIDTH),"overlap":p.common,"sectors":p.sectors,
                "differentHandFrequencies":p.old.slots != p.spread.slots,
                "referenceSize":p.reference.count+p.reference.misses.iter().sum::<usize>(),
                "referenceAdvanced":p.reference.count,"referenceMisses":p.reference.misses,
                "original":p.old.report(reference,wire.as_ref()),"spread":p.spread.report(reference,wire.as_ref())})
        }).collect::<Vec<_>>().into();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn early_stop_covers_the_full_grid_without_replacing_a_physical_world() {
        let old = slots(128, 127, false);
        let new = slots(128, 127, true);
        assert!(old.iter().all(|&i| (i + 1) % 128 < 32));
        let mut positions: Vec<_> = new.iter().map(|&i| (i + 1) % 128).collect();
        positions.sort_unstable();
        assert_eq!(positions, (0..128).step_by(8).collect::<Vec<_>>());
        let held = excluded_sample(128, &old, &new, 17);
        let mut distinct = held.clone(); distinct.sort_unstable(); distinct.dedup();
        assert_eq!(distinct.len(), 64);
        assert!(distinct.iter().all(|i| !old.contains(i) && !new.contains(i)));
        for n in [6, 16, 17, 29, 61] {
            let mut proposed = slots(n, u32::MAX, true);
            if n <= WIDTH { assert_eq!(proposed, slots(n, u32::MAX, false)); }
            proposed.sort_unstable(); proposed.dedup();
            assert_eq!(proposed.len(), WIDTH.min(n)); assert!(proposed.iter().all(|&i| i < n));
        }
    }

    #[test]
    fn loss_prices_order_absence_and_unseen_faces_and_abstains_on_incomplete_reference() {
        let a = Some((1, 0)); let b = Some((2, 1));
        let mut p = Forecast::default(); p.add(Ok([a, None, b])); p.add(Ok([b, None, b]));
        let mut y = Forecast::default(); y.add(Ok([b, None, b]));
        assert!((p.loss(&y) - 1.0/6.0).abs() < 1e-12);
        let mut y = Forecast::default(); y.add(Ok([None, b, Some((9, 0))]));
        assert!((p.loss(&y) - 5.5/3.0).abs() < 1e-12);
        y.add(Err(Miss::Unresolved));
        assert!(p.report(y.complete(1).then_some(&y), None)["referenceBrier"].is_null());
    }
}
