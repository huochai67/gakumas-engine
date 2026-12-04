//! Population search across a fixed setup/conversion boundary. A setup competes on the
//! best *terminal* result found from its exact checkpoint, not its score at the boundary.
//! Separate prefix and suffix policies can be crossed without copying slots or Selects
//! from another board. Only immutable, strictly replayed whole guides cross threads.
use super::*;
use std::sync::Mutex;

const CAPACITY: usize = 8;

pub(super) fn lane(ti: usize, workers: usize) -> bool {
    if workers < 8 { workers >= 4 && ti == workers - 1 } else { ti % 8 >= 6 }
}

struct Cut { turn: i32, within: usize }

impl Cut {
    fn reached(&self, board: &Engine, spent: usize) -> bool {
        board.turn > self.turn || (board.turn == self.turn && spent >= self.within)
    }

    fn from_guide(&self, guide: &Guide) -> Option<Setup> {
        let mut spent = 0;
        let i = guide.before.iter().position(|b| {
            let reached = self.reached(b, spent);
            spent += usize::from(b.turn == self.turn);
            reached
        })?;
        (i > 0).then(|| Setup::new(guide.before[i].clone(), guide.commands[..i].to_vec(), guide.rank, guide.prior()))
    }

    fn from_line(&self, root: &Engine, mut line: BestLine, deadline: Instant) -> Option<Setup> {
        let mut board = root.clone();
        board.select_live = false;
        let mut spent = 0;
        for (i, c) in line.commands.iter().enumerate() {
            if Instant::now() >= deadline { return None; }
            if self.reached(&board, spent) {
                if i == 0 { return None; }
                line.commands.truncate(i);
                // Distil this sample, not its parent's accumulated preferences. This also
                // learns the identities chosen at every non-forced Select in the sample.
                let mut policy = PolicyMap::default();
                adapt(&mut policy, &line.seq, 2.8);
                return Some(Setup::new(board, line.commands, line.rank, policy));
            }
            spent += usize::from(board.turn == self.turn);
            board.step_with_selects(c.action, c.selects.clone()).ok()?;
        }
        None // game finished before the boundary; the full line was still offered
    }
}

// A diversity bucket, deliberately NOT a state identity or a bound on other states'
// values. Never reuse a score, continuation, or legality result by this fingerprint.
fn niche(b: &Engine) -> u64 {
    fn band(n: i32) -> u32 { n.unsigned_abs().checked_ilog2().map_or(0, |p| 1 + p) | (u32::from(n < 0) << 8) }
    let mut h = 0xcbf2_9ce4_8422_2325;
    for x in [b.turn, b.stance.ty, b.remaining_plays(), b.full_power_point, b.stamina / 8, b.block / 8] {
        h = fnv1a(h, &x.to_le_bytes());
    }
    for d in &b.drinks { h = fnv1a(h, &d.uses.to_le_bytes()); }
    for s in b.statuses.iter() {
        h = fnv1a(h, s.kind().as_bytes());
        h = fnv1a(h, &band(s.value()).to_le_bytes());
        h = fnv1a(h, &band(s.turns()).to_le_bytes());
    }
    h
}

struct Setup {
    board: Engine,
    prefix: Vec<RecordedCommand>,
    niche: u64,
    rank: LineRank,
    proposal: PolicyMap,
    conversion: PolicyMap,
}

impl Setup {
    fn new(board: Engine, prefix: Vec<RecordedCommand>, rank: LineRank, proposal: PolicyMap) -> Self {
        Self { niche: niche(&board), board, prefix, rank, proposal, conversion: PolicyMap::default() }
    }
    fn converter(&self) -> &PolicyMap {
        if self.conversion.is_empty() { &self.proposal } else { &self.conversion }
    }
}

fn admit(bank: &mut Vec<Setup>, new: Setup) {
    if let Some(old) = bank.iter_mut().find(|s| s.niche == new.niche) {
        if new.rank > old.rank { *old = new; }
    } else if bank.len() < CAPACITY {
        bank.push(new);
    } else {
        // Seven champions and a rotating challenger. A novel calendar gets a chance
        // to reproduce even if its first conversion batch didn't get the burst right.
        let worst = bank.iter_mut().min_by_key(|s| s.rank).unwrap();
        *worst = new;
    }
}

fn tournament(bank: &[Setup], rng: &mut u32) -> usize {
    let a = index(rng, bank.len());
    let b = index(rng, bank.len());
    if bank[b].rank > bank[a].rank { b } else { a }
}

#[allow(clippy::too_many_arguments)]
fn convert(s: &mut Setup, donor: Option<&PolicyMap>, depth: u8, root: &Engine, legal: &[i32],
           elite: &Mutex<Option<Arc<Guide>>>, rng: &mut u32, deadline: Instant, stats: &mut SearchStats) {
    if Instant::now() >= deadline { return; }
    // Short nested batches; release the lane to the population before another level of
    // NRPA monopolizes its slice. Each iteration checks the same absolute deadline.
    let rem_ms = deadline.saturating_duration_since(Instant::now()).as_millis() as u64;
    let slice_ms = if depth == 1 { 10 } else if rem_ms >= 2200 { 64 } else { 36 };
    let end = deadline.min(Instant::now() + Duration::from_millis(slice_ms));
    let line = nrpa_alpha::<false>(depth, donor.unwrap_or_else(|| s.converter()), &s.board, rng,
                                   end, if depth == 1 { 4 } else { 6 }, 0.95, None, stats);
    if line.rank > s.rank && s.prefix.len() + line.commands.len() <= 120 {
        offer(root, legal, &s.prefix, &line.commands, line.rank, elite, deadline);
        s.rank = line.rank;
        s.conversion.clear();
        adapt(&mut s.conversion, &line.seq, 2.8);
    }
}

pub(super) fn calendar_turn(root: &Engine, ti: usize) -> i32 {
    let third = (root.limit_turn - root.turn) / 3;
    root.turn + (third + i32::from(ti % 2 != 0) * third).max(1)
}

pub(super) fn search(root: &Engine, legal: &[i32], elite: &Mutex<Option<Arc<Guide>>>, rng: &mut u32,
                     ti: usize, deadline: Instant) -> u64 {
    search_at(root, legal, elite, rng, ti, calendar_turn(root, ti), deadline, |_| {}).rollouts
}

#[allow(clippy::too_many_arguments)]
pub(super) fn search_at(root: &Engine, legal: &[i32], elite: &Mutex<Option<Arc<Guide>>>, rng: &mut u32,
                        ti: usize, cut_turn: i32, deadline: Instant, mut imported_prefix: impl FnMut(usize)) -> SearchStats {
    let mut allowed = Vec::new();
    legal_actions_into(&mut root.clone(), &mut allowed);
    allowed.retain(|a| legal.contains(a));
    if allowed.is_empty() { return SearchStats { rollouts: 0, steps: 0 }; }
    let cut = Cut {
        turn: cut_turn,
        within: (ti / 8) % 2, // some lanes split inside a multi-command turn
    };
    let empty = PolicyMap::default();
    let mut bank = Vec::with_capacity(CAPACITY);
    let mut stats = SearchStats { rollouts: 0, steps: 0 };
    let mut imported = LineRank::MIN;
    let mut cycle = 0usize;
    while Instant::now() < deadline {
        if cycle % 4 == 0 {
            let shared = elite.lock().unwrap().clone();
            if let Some(g) = shared.filter(|g| g.rank > imported) {
                imported = g.rank;
                if let Some(s) = cut.from_guide(&g) { imported_prefix(s.prefix.len()); admit(&mut bank, s); }
            }
        }
        if Instant::now() >= deadline { break; }
        if bank.is_empty() || cycle % 2 == 0 {
            // Discover setups on complete trajectories. Keep a cold stream; otherwise
            // draw under a different champion's imitation policy on every new batch.
            let prior = if bank.is_empty() || cycle % 8 == 0 { &empty }
                        else { &bank[tournament(&bank, rng)].proposal };
            let fresh = nrpa_alpha::<false>(1, prior, root, rng, deadline, 4, 0.9, Some(&allowed), &mut stats);
            if fresh.rank != LineRank::MIN {
                offer(root, &allowed, &[], &fresh.commands, fresh.rank, elite, deadline);
                if let Some(mut s) = cut.from_line(root, fresh, deadline) {
                    let donor = (!bank.is_empty()).then(|| bank[tournament(&bank, rng)].converter());
                    convert(&mut s, donor, 1, root, &allowed, elite, rng, deadline, &mut stats);
                    admit(&mut bank, s);
                }
            }
        } else {
            let parent = if cycle % 4 == 1 { tournament(&bank, rng) } else { index(rng, bank.len()) };
            // Move the checkpoint out temporarily: a different setup can donate a
            // conversion policy, but can never donate its mutable board or its score.
            let mut s = bank.swap_remove(parent);
            let donor = (!bank.is_empty() && cycle % 4 == 3).then(|| bank[tournament(&bank, rng)].converter());
            let depth = if cycle % 8 == 5 { 3 } else { 2 };
            convert(&mut s, donor, depth, root, &allowed, elite, rng, deadline, &mut stats);
            bank.push(s);
        }
        cycle += 1;
    }
    stats
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversion_donor_reprices_the_exact_same_turn_prefix() {
        let mut root = super::super::tests::juice_root();
        root.drinks.push(Drink::new(data!("juice")).unwrap());
        let cmd = |action| RecordedCommand { action, selects: Vec::new() };
        let cut = Cut { turn: root.turn, within: 1 };
        let incumbent = Guide::replay(&root, &[-2], vec![cmd(-2), cmd(-1)]).unwrap();
        let other = Guide::replay(&root, &[-3], vec![cmd(-3), cmd(-1)]).unwrap();
        let mut setup = cut.from_guide(&incumbent).unwrap();
        let other_setup = cut.from_guide(&other).unwrap();
        assert_eq!(setup.rank, other_setup.rank);
        assert_ne!(setup.niche, other_setup.niche); // same score/turn, different drink stock
        let donor = [(move_code(&setup.board, -3), 16.0)].into_iter().collect();
        let elite = Mutex::new(Some(Arc::new(incumbent)));
        let mut stats = SearchStats { steps: 0, rollouts: 0 };
        let mut rng = 17;
        let cold = playout_with_temp::<false>(&root, &donor, &mut rng, Some(&[-2]), 1.0, &mut stats);
        let sampled = cut.from_line(&root, cold, Instant::now() + Duration::from_secs(1)).unwrap();
        assert_eq!(sampled.prefix.len(), 1);
        assert_eq!(sampled.prefix[0].action, -2);
        assert_eq!(sampled.niche, setup.niche);
        convert(&mut setup, Some(&donor), 1, &root, &[-2], &elite, &mut rng,
                Instant::now() + Duration::from_secs(1), &mut stats);
        let winner = elite.into_inner().unwrap().unwrap();
        assert_eq!(winner.commands.iter().map(|c| c.action).collect::<Vec<_>>(), [-2, -3, -1]);
        assert_eq!(winner.rank.score, 150);
        assert_eq!(root.drinks.iter().map(|d| d.uses).collect::<Vec<_>>(), [1, 1]);
        let masked = Mutex::new(None);
        offer(&root, &[-1], &[], &winner.commands, winner.rank, &masked, Instant::now() + Duration::from_secs(1));
        assert!(masked.into_inner().unwrap().is_none());
    }
}
