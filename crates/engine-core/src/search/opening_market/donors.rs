//! Paired disjoint-world test of transferring a winner's phase preferences versus
//! those learned after forcing the very same root action. No commands are donated.
use super::*;

struct Donor {
    winner: usize,
    policies: Vec<PolicyMap>,
}

struct Lane {
    sums: Vec<i64>,
    row: Vec<i32>,
    work: Work,
    certified: Vec<usize>,
}

impl Lane {
    fn new(arms: usize, worlds: usize) -> Self {
        Self { sums: vec![0; arms], row: Vec::with_capacity(arms), work: Work::default(),
            certified: Vec::with_capacity(worlds) }
    }

    fn vote(&mut self) {
        for (sum, &score) in self.sums.iter_mut().zip(&self.row) { *sum += i64::from(score); }
    }

    fn result(&self, actions: &[i32], rows: usize, discovery: &Work, transitions: u64) -> Cell {
        // Equal denominator on the two complete rectangles; first arm wins an exact tie.
        let action = (rows != 0).then(|| {
            let mut best = 0;
            for i in 1..actions.len() { if self.sums[i] > self.sums[best] { best = i; } }
            actions[best]
        });
        data!({"action":action,"sums":self.sums,"rows":rows,"certifiedByWorld":self.certified,
            "allowedCredits":transitions,"discoveryCredits":transitions / 3,
            "confirmationCredits":transitions - transitions / 3,"discoverySteps":discovery.steps,
            "confirmationSteps":self.work.steps,"steps":discovery.steps + self.work.steps,
            "discoveryVerifyCommands":discovery.verify,"confirmationVerifyCommands":self.work.verify,
            "verifyCommands":discovery.verify + self.work.verify})
    }
}

// Compare only the trained winners' phase weights on distinct, currently executable
// non-end keys. Never rank a donor by a confirmation result or a future command.
fn covering(bank: &[Option<Donor>], cyclic: Option<usize>, keys: &[u64]) -> (Option<usize>, usize, usize) {
    let Some(first) = cyclic else { return (None, 0, 0); };
    let hits = |d: &Donor| keys.iter().filter(|k| d.policies[d.winner].get(*k).is_some_and(|&w| w > 0.0)).count();
    let before = hits(bank[first].as_ref().unwrap());
    let (mut best, mut count) = (first, before);
    for n in 1..bank.len() {
        let i = (first + n) % bank.len();
        if let Some(d) = &bank[i] {
            let v = hits(d);
            if v > count { best = i; count = v; }
        }
    }
    (Some(best), before, count)
}

/// Proposal deals occupy indexes 0..worlds; reserved reference deals 16..20 stay
/// fixed across all three widths. `reference_transitions` is per reference world/arm.
/// Every method gets the full logical charge for shared quotes, even if executed once.
pub fn donor_probe(base: &Engine, actions: &[i32], worlds: usize, transitions: u64,
    reference_transitions: u64, tape: u32) -> R<Cell> {
    compare::<false>(base, actions, worlds, transitions, reference_transitions, tape)
}

/// Transfer only phase weights. Worlds 20..24 independently price both frozen nominations.
pub fn menu_donor_probe(base: &Engine, actions: &[i32], worlds: usize, transitions: u64,
    reference_transitions: u64, tape: u32) -> R<Cell> {
    compare::<true>(base, actions, worlds, transitions, reference_transitions, tape)
}

fn compare<const COVER: bool>(base: &Engine, actions: &[i32], worlds: usize, transitions: u64,
    reference_transitions: u64, tape: u32) -> R<Cell> {
    if !matches!(worlds, 4 | 6 | 8) { return Err("donor probe requires 4, 6 or 8 proposal worlds".into()); }
    let half = worlds / 2;
    validate(base, actions, half, reference_transitions)?;
    let cells = half.checked_mul(actions.len()).ok_or("donor proposal cell count exceeds range")?;
    let _guard = AutoDeckHoldGuard::set(None);
    let explore = transitions / 3;
    let mut discovery = Work::default();
    let mut donors = Vec::with_capacity(half);
    let mut training_counts = Vec::with_capacity(half);
    let mut quotes = Vec::with_capacity(actions.len());
    for w in 0..half {
        let world = deal(base, tape, w as u32);
        for (i, &a) in actions.iter().enumerate() {
            let cap = share(explore, cells, w * actions.len() + i);
            if let Some(q) = quote::<true>(&world, a, cap, world.discover, None, &mut discovery) {
                quotes.push(q);
            }
        }
        training_counts.push(quotes.len());
        donors.push((quotes.len() == actions.len()).then(|| {
            let mut winner = 0;
            for i in 1..quotes.len() { if quotes[i].score > quotes[winner].score { winner = i; } }
            let policies = quotes.iter().enumerate().map(|(i, q)| {
                let mut p = PolicyMap::default();
                if !COVER || i == winner { adapt(&mut p, &q.seq, 1.0); }
                p
            }).collect();
            Donor { winner, policies }
        }));
        quotes.clear();
    }

    let mut global = Lane::new(actions.len(), half);
    let mut matched = Lane::new(actions.len(), half);
    let mut assignment = Vec::with_capacity(half);
    let mut paired = Vec::with_capacity(half);
    let mut reused = 0usize;
    let (mut menu, mut keys, mut coverage) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..half {
        // No confirmation result enters donor assignment, even when donors are scarce.
        let donor_index = (0..half).map(|k| (j + k) % half).find(|&w| donors[w].is_some());
        assignment.push(donor_index);
        let donor = donor_index.and_then(|w| donors[w].as_ref());
        let world = deal(base, tape, (half + j) as u32);
        global.row.clear();
        matched.row.clear();
        for (i, &a) in actions.iter().enumerate() {
            let cap = share(transitions - explore, cells, j * actions.len() + i);
            if COVER {
                let before = global.work.steps;
                let after = force(&world.board, a, world.select, cap, &mut global.work);
                matched.work.steps += global.work.steps - before;
                let Some((child, root_cmd)) = after else { continue; };
                keys.clear();
                if donor.is_some() && !child.is_finished() {
                    // Keep even a fallible menu inspection off the common search board.
                    let mut view = child.clone();
                    if legal_menu(&mut view, &mut menu).1 && menu.len() >= 2 {
                        let ctx = move_context::<true>(&view);
                        keys.extend(menu.iter().filter(|&&a| a != -1).map(|&a| move_key(&view, a, ctx)));
                        keys.sort_unstable();
                        keys.dedup();
                    }
                }
                let (pick, old, new) = covering(&donors, donor_index, &keys);
                coverage.push(data!({"world":half+j,"action":a,"cyclic":donor_index,"selected":pick,
                    "keys":keys.len(),"cyclicHits":old,"selectedHits":new}));
                let alt_cmd = (pick != donor_index).then(|| root_cmd.clone());
                let start = (global.work.steps, global.work.verify);
                let g = tail::<true>(&world.board, &child, std::iter::once(root_cmd), cap - 1, world.confirm,
                    donor.map(|d| &d.policies[d.winner]), &mut global.work).map(|q| q.score);
                let m = if let Some(cmd) = alt_cmd {
                    let d = donors[pick.unwrap()].as_ref().unwrap();
                    tail::<true>(&world.board, &child, std::iter::once(cmd), cap - 1, world.confirm,
                        Some(&d.policies[d.winner]), &mut matched.work).map(|q| q.score)
                } else {
                    reused += 1;
                    matched.work.steps += global.work.steps - start.0;
                    matched.work.verify += global.work.verify - start.1;
                    g
                };
                if let Some(score) = g { global.row.push(score); }
                if let Some(score) = m { matched.row.push(score); }
                continue;
            }
            let before = (global.work.steps, global.work.verify);
            let g = quote::<true>(&world, a, cap, world.confirm, donor.map(|d| &d.policies[d.winner]),
                &mut global.work).map(|q| q.score);
            let m = if let Some(d) = donor.filter(|d| d.winner != i) {
                quote::<true>(&world, a, cap, world.confirm, Some(&d.policies[i]), &mut matched.work).map(|q| q.score)
            } else {
                reused += 1;
                matched.work.steps += global.work.steps - before.0;
                matched.work.verify += global.work.verify - before.1;
                g
            };
            if let Some(score) = g { global.row.push(score); }
            if let Some(score) = m { matched.row.push(score); }
        }
        global.certified.push(global.row.len());
        matched.certified.push(matched.row.len());
        if global.row.len() == actions.len() && matched.row.len() == actions.len() {
            global.vote();
            matched.vote();
            let mut row = data!({"world":half+j,"global":global.row});
            row[if COVER { "covered" } else { "matched" }] = data!(matched.row);
            paired.push(row);
        }
    }
    let global = global.result(actions, paired.len(), &discovery, transitions);
    let matched = matched.result(actions, paired.len(), &discovery, transitions);

    // Freeze both nominations first. Price the *entire* menu with a plain fine-key
    // search and a fixed root Select tape within each reference world, without donors.
    let mut work = Work::default();
    let mut scores = vec![Vec::new(); actions.len()];
    let mut row = Vec::with_capacity(actions.len());
    let mut reference_counts = Vec::with_capacity(4);
    let mut reference_worlds = Vec::with_capacity(4);
    let first_ref = if COVER { 20 } else { 16 };
    for index in first_ref..first_ref + 4 {
        let world = deal(base, tape, index);
        row.clear();
        for &a in actions {
            if let Some(q) = quote::<false>(&world, a, reference_transitions, world.confirm, None, &mut work) {
                row.push(q.score);
            }
        }
        reference_counts.push(row.len());
        if row.len() == actions.len() {
            reference_worlds.push(index);
            for (col, &score) in scores.iter_mut().zip(&row) { col.push(score); }
        }
    }
    let reference = actions.iter().zip(scores).map(|(&action, v)| data!({"action":action,"scores":v})).collect();
    let winners: Vec<_> = donors.iter().map(|d| d.as_ref().map(|d| actions[d.winner])).collect();
    let mut result = data!({"actions":actions,"worlds":worlds,"global":global,
        "discoveryRows":donors.iter().flatten().count(),"discoveryCertifiedByWorld":training_counts,
        "trainingWinners":winners,"donorWorlds":assignment,"paired":Cell::array(paired),
        "reusedConfirmationCells":reused,"reference":Cell::array(reference),"referenceWorlds":reference_worlds,
        "referenceCertifiedByWorld":reference_counts,"referenceCreditsPerCell":reference_transitions,
        "referenceSteps":work.steps,"referenceVerifyCommands":work.verify});
    result[if COVER { "covered" } else { "matched" }] = matched;
    if COVER { result["coverage"] = Cell::array(coverage); }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positive_applicable_weights_choose_a_donor_without_breaking_cyclic_ties() {
        let donor = |weights: &[(u64, f32)]| Some(Donor { winner:0, policies:vec![weights.iter().copied().collect()] });
        let bank = [donor(&[(1,9.),(3,-1.)]), None, donor(&[(1,0.2),(2,0.1),(4,-2.)])];
        assert_eq!(covering(&bank, Some(0), &[1, 2]), (Some(2), 1, 2));
        assert_eq!(covering(&bank, Some(2), &[1, 3]), (Some(2), 1, 1));
        assert_eq!(covering(&bank, Some(0), &[3, 4]), (Some(0), 0, 0));
    }

    #[test]
    fn incomplete_menu_cannot_donate_or_vote() {
        let root = score_drink_test_root();
        let run = |cap| donor_probe(&root, &[-1, -2], 4, cap, 2, 7).unwrap();
        let partial = run(6);
        assert_eq!(partial["global"]["certifiedByWorld"], data!([1,1]));
        assert_eq!(partial["global"]["action"], Cell::Null);
        assert_eq!(partial["matched"]["rows"], data!(0));
        let complete = run(12);
        assert_eq!(complete["discoveryCertifiedByWorld"], data!([1,1]));
        assert_eq!(complete["donorWorlds"], data!([null,null]));
        assert_eq!(complete["reusedConfirmationCells"], data!(4));
        assert_eq!(complete["global"], complete["matched"]);
        assert_eq!(complete["global"]["action"], data!(-2));
        assert_eq!(complete["global"]["rows"], data!(2));
    }
}
