//! Offline second-command strategy-fusion experiment. Discovery supplies candidates, not prices.
use super::*;
use std::collections::hash_map::DefaultHasher;
use std::hash::Hash;

// Bottle numbers are lexical ranks of public type names in the original inventory,
// never engine handles. Equal bottles execute against the first still-usable copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Reply { Play(i32), Bottle(usize), End }

fn face(types: &[&str], b: &Engine, a: i32) -> Option<Reply> {
    match a {
        0.. => Some(Reply::Play(a)),
        -1 => Some(Reply::End),
        _ => {
            let bottle = b.drinks.get((-2_i64 - i64::from(a)) as usize)?;
            Some(Reply::Bottle(types.binary_search(&bottle.id()).ok()?))
        }
    }
}

struct Screen { key: u64, menu: Vec<(Reply, i32)> }

impl Screen {
    fn observe(types: &[&str], b: &mut Engine, raw: &mut Vec<i32>) -> Option<Self> {
        if !legal_menu(b, raw).1 || !b.unsupported.is_empty() { return None; }
        let mut menu = Vec::with_capacity(raw.len());
        for &a in raw.iter() { menu.push((face(types, b, a)?, a)); }
        menu.sort_unstable_by_key(|&(r, a)| (r, std::cmp::Reverse(a)));
        menu.dedup_by_key(|(r, _)| *r);
        let mut h = DefaultHasher::new();
        (b.turn, b.limit_turn, b.remaining_plays(), b.pools.hand.len()).hash(&mut h);
        for &cid in &b.pools.hand {
            let c = b.card(cid);
            (c.id(), c.upgrade_count(), c.customize_count()).hash(&mut h);
        }
        for &(r, _) in &menu { r.hash(&mut h); }
        Some(Self { key: h.finish(), menu })
    }

    fn resolve(&self, wanted: Reply) -> Option<i32> {
        self.menu.binary_search_by_key(&wanted, |&(r, _)| r).ok().map(|i| self.menu[i].1)
    }

    fn fallback(&self, b: &Engine) -> i32 {
        let has_card = matches!(self.menu[0].0, Reply::Play(_));
        let mut best = self.menu[0].1; // legal_menu always contains End
        let mut bias = move_bias(b, best, has_card);
        for &(_, a) in &self.menu[1..] {
            let v = move_bias(b, a, has_card);
            if v > bias { best = a; bias = v; }
        }
        best
    }
}

#[derive(Clone, Copy)]
struct Tapes { root: u32, reply: u32 }

// Discovery already paid for the shared root. Every quote still audits that very
// root from the ORIGINAL world, followed by this forced reply and the full tail.
fn price(world: &Deal, after_root: &Engine, root: &RecordedCommand, a: i32, cap: u64,
    reply_tape: u32, work: &mut Work) -> Option<i32> {
    let (b, second) = force(after_root, a, reply_tape, cap, work)?;
    tail::<false>(&world.board, &b, [root.clone(), second].into_iter(), cap - 1,
        world.confirm, None, work).map(|q| q.score)
}

#[derive(Clone, Copy, Default)]
struct Values { hindsight: i64, shared: i64 }

// Reduce one common world-by-reply rectangle. Every column gets a quote on every
// row; even a failure must not abort the other experiments or permit a partial win.
fn settle(worlds: usize, replies: &[Reply], mut quote: impl FnMut(usize, usize) -> Option<i32>) -> Option<(Values, Reply)> {
    if replies.is_empty() { return None; }
    let mut sums = [0i64; 4]; // at most one distinct nominee per proposal world
    let mut hindsight = 0;
    let mut complete = true;
    for w in 0..worlds {
        let mut best = i32::MIN;
        for (j, sum) in sums[..replies.len()].iter_mut().enumerate() {
            if let Some(s) = quote(w, j) { best = best.max(s); *sum += i64::from(s); }
            else { complete = false; }
        }
        hindsight += i64::from(best);
    }
    let mut best = 0;
    for j in 1..replies.len() { if sums[j] > sums[best] { best = j; } }
    complete.then_some((Values { hindsight, shared: sums[best] }, replies[best]))
}

struct Member { board: Engine, root: RecordedCommand, screen: Screen, world: usize, credits: u64 }
struct Panel { key: u64, members: Vec<Member>, replies: Vec<Reply>, discovered: bool }
struct Arm { values: Option<Values>, rules: Vec<(u64, Option<Reply>)>, contested: usize }

struct Experiment<'a> { types: Vec<&'a str>, tapes: Tapes, cells: usize, cap: u64, arms: usize }

impl Experiment<'_> {
    fn fit(&self, bank: &[Deal], arm: usize, a: i32, work: &mut Work, discovery_steps: &mut u64) -> Arm {
        let mut panels: Vec<Panel> = Vec::new();
        let mut raw = Vec::new();
        let mut values = Values::default();
        let mut complete = true;
        let before = work.steps;
        let explore = self.cap / 3;
        for (w, world) in bank.iter().enumerate() {
            let cell = w * self.arms + arm;
            let cap = share(explore, self.cells, cell);
            let Some((mut b, root)) = force(&world.board, a, self.tapes.root, cap, work) else { complete = false; continue };
            if b.is_finished() {
                if let Some(q) = tail::<false>(&world.board, &b, std::iter::once(root), 0, world.discover, None, work) {
                    values.hindsight += i64::from(q.score);
                    values.shared += i64::from(q.score);
                } else { complete = false; }
                continue;
            }
            let Some(screen) = Screen::observe(&self.types, &mut b, &mut raw) else { complete = false; continue };
            let nominee = tail::<false>(&world.board, &b, std::iter::once(root.clone()), cap - 1,
                world.discover, None, work).and_then(|q| face(&self.types, &b, q.next?));
            let i = panels.iter().position(|p| p.key == screen.key).unwrap_or_else(|| {
                panels.push(Panel { key: screen.key, members: Vec::new(), replies: Vec::new(), discovered: true });
                panels.len() - 1
            });
            let p = &mut panels[i];
            if let Some(r) = nominee { if !p.replies.contains(&r) { p.replies.push(r); } }
            else { p.discovered = false; }
            let credits = share(self.cap - explore, self.cells, cell);
            p.members.push(Member { board: b, root, screen, world: w, credits });
        }
        *discovery_steps += work.steps - before;

        let mut rules = Vec::with_capacity(panels.len());
        let mut contested = 0;
        for p in panels {
            contested += usize::from(p.replies.len() > 1);
            let result = settle(p.members.len(), &p.replies, |w, j| {
                let m = &p.members[w];
                let cap = share(m.credits, p.replies.len(), j);
                price(&bank[m.world], &m.board, &m.root, m.screen.resolve(p.replies[j])?, cap, self.tapes.reply, work)
            }).filter(|_| p.discovered);
            if let Some((v, _)) = result { values.hindsight += v.hindsight; values.shared += v.shared; }
            else { complete = false; }
            rules.push((p.key, result.map(|(_, r)| r)));
        }
        Arm { values: complete.then_some(values), rules, contested }
    }

    fn reference(&self, world: &Deal, a: i32, arm: &Arm, cap: u64, raw: &mut Vec<i32>, work: &mut Work) -> Option<(i32, Coverage)> {
        let (mut b, root) = force(&world.board, a, self.tapes.root, cap, work)?;
        if b.is_finished() {
            let q = tail::<false>(&world.board, &b, std::iter::once(root), 0, world.confirm, None, work)?;
            return Some((q.score, Coverage::Terminal));
        }
        let screen = Screen::observe(&self.types, &mut b, raw)?;
        let (reply, coverage) = match arm.rules.iter().find(|(k, _)| *k == screen.key) {
            Some(&(_, r)) => (screen.resolve(r?)?, Coverage::Matched), // incomplete known group has no policy
            None => (screen.fallback(&b), Coverage::Unseen),
        };
        Some((price(world, &b, &root, reply, cap - 1, self.tapes.reply, work)?, coverage))
    }
}

#[derive(Clone, Copy)]
enum Coverage { Matched, Unseen, Terminal }

fn nominate(actions: &[i32], arms: &[Arm], value: fn(Values) -> i64) -> Cell {
    let sums: Vec<_> = arms.iter().map(|arm| arm.values.map(value)).collect();
    let action = sums.iter().all(Option::is_some).then(|| {
        let mut best = 0;
        for i in 1..sums.len() { if sums[i] > sums[best] { best = i; } }
        actions[best]
    });
    data!({"action":action,"sums":sums})
}

/// Price both root nominators on the same paired matrix. `sums` follow the input arms;
/// all proposal worlds and columns must be priced to nominate. `groups` excludes terminal
/// roots. Reference coverage counters describe only the paired, strictly audited rows.
/// Supply only a public-inventory board, not a private replay or an actual continuation.
pub fn reply_probe(base: &Engine, actions: &[i32], worlds: usize, transitions: u64,
    reference_transitions: u64, tape: u32) -> R<Cell> {
    validate(base, actions, worlds, reference_transitions)?;
    let cells = actions.len().checked_mul(worlds).ok_or("proposal work exceeds counter range")?;
    // Confirmations share a paid root, but audit it again for every union member.
    (cells as u64).checked_mul(worlds as u64).and_then(|extra| transitions.checked_add(extra))
        .ok_or("proposal replay work exceeds counter range")?;
    let _guard = AutoDeckHoldGuard::set(None);
    let mut types: Vec<_> = base.drinks.iter().filter(|d| d.uses > 0).map(Drink::id).collect();
    types.sort_unstable();
    types.dedup();
    // Deals 0..8 use addresses 1..=32. The two neutral prompt tapes are COMMON to
    // all actions, both banks and all worlds, and never derived from a search return.
    let ex = Experiment { types, tapes: Tapes { root: stream(tape, 33), reply: stream(tape, 34) },
        cells, cap: transitions, arms: actions.len() };
    let bank: Vec<_> = (0..worlds).map(|w| deal(base, tape, w as u32)).collect();
    let mut work = Work::default();
    let mut discovery_steps = 0;
    let arms: Vec<_> = actions.iter().enumerate().map(|(i, &a)| ex.fit(&bank, i, a, &mut work, &mut discovery_steps)).collect();
    let hindsight = nominate(actions, &arms, |v| v.hindsight);
    let shared = nominate(actions, &arms, |v| v.shared);

    let mut reference_work = Work::default();
    let mut rows = vec![(Vec::<i32>::new(), [0usize; 3]); arms.len()];
    let mut paired = Vec::with_capacity(arms.len());
    let mut raw = Vec::new();
    for index in 4..8 {
        paired.clear();
        let world = deal(base, tape, index);
        for (&a, arm) in actions.iter().zip(&arms) {
            if let Some(result) = ex.reference(&world, a, arm, reference_transitions, &mut raw, &mut reference_work) {
                paired.push(result);
            }
        }
        if paired.len() == arms.len() {
            for ((scores, counts), &(score, class)) in rows.iter_mut().zip(&paired) {
                scores.push(score); counts[class as usize] += 1;
            }
        }
    }
    let reference = actions.iter().zip(rows).map(|(a, (scores, [matched, unseen, terminal]))|
        data!({"action":a,"scores":scores,"matched":matched,"unseen":unseen,"terminal":terminal})).collect();
    Ok(data!({"hindsight":hindsight,"shared":shared,"steps":work.steps,"verifyCommands":work.verify,
        "discoverySteps":discovery_steps,"groups":arms.iter().map(|a| a.rules.len()).sum::<usize>(),
        "contestedGroups":arms.iter().map(|a| a.contested).sum::<usize>(),"complete":arms.iter().all(|a| a.values.is_some()),
        "reference":Cell::array(reference),"referenceSteps":reference_work.steps,"referenceVerifyCommands":reference_work.verify}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reply_market_conflicting_winners_share_one_attainable_reply() {
        let replies = [Reply::End, Reply::Play(0)];
        let (risk, selected) = settle(2, &replies, |w, r| Some([[10, 0], [0, 10]][w][r])).unwrap();
        assert_eq!(selected, replies[0]); // tied columns: one common choice, not a hidden-world switch
        assert_eq!((risk.hindsight, risk.shared), (20, 10));
        let (safe, _) = settle(2, &replies[..1], |_, _| Some(6)).unwrap();
        let arms = [risk, safe].map(|v| Arm { values: Some(v), rules: vec![], contested: 0 });
        assert_eq!(nominate(&[3, 1], &arms, |v| v.hindsight)["action"], data!(3));
        assert_eq!(nominate(&[3, 1], &arms, |v| v.shared)["action"], data!(1));
        let mut calls = 0;
        assert!(settle(2, &replies, |w, r| { calls += 1; (w != r).then_some(9) }).is_none());
        assert_eq!(calls, 4);
    }

    #[test]
    fn reply_market_fallback_uses_public_type_not_handle_or_rng() {
        let mut b = score_drink_test_root();
        b.drinks.push(Drink::new(data!("alpha")).unwrap());
        let types = ["alpha", "score"];
        let mut raw = Vec::new();
        let screen = Screen::observe(&types, &mut b, &mut raw).unwrap();
        assert_eq!(screen.fallback(&b), -3);
        b.rng ^= 567;
        b.drinks.swap(0, 1);
        let again = Screen::observe(&types, &mut b, &mut raw).unwrap();
        assert_eq!(again.key, screen.key);
        assert_eq!(again.fallback(&b), -2);
        assert_eq!(face(&types, &b, -2), Some(Reply::Bottle(0)));
    }

    #[test]
    fn reply_market_terminal_and_cutoff_only_quote_whole_paired_rows() {
        let root = score_drink_test_root();
        let run = |cap, reference| reply_probe(&root, &[-1, -2], 2, cap, reference, 7).unwrap();
        let tiny = run(12, 1); // only the forced root fits in each discovery cell
        assert_eq!(tiny["complete"], false);
        for lane in ["hindsight", "shared"] { assert_eq!(tiny[lane]["action"], Cell::Null); }
        for i in 0..2 { assert_eq!(tiny["reference"][i]["scores"], data!([])); }
        let full = run(24, 2);
        assert_eq!(full, run(24, 2));
        assert_eq!(full["complete"], true);
        for lane in ["hindsight", "shared"] { assert_eq!(full[lane]["action"], data!(-2)); }
        assert_eq!(full["groups"], data!(1));
        assert_eq!(full["contestedGroups"], data!(0));
        assert_eq!(full["reference"][0]["scores"], data!([0,0,0,0]));
        assert_eq!(full["reference"][0]["terminal"], data!(4));
        assert_eq!(full["reference"][1]["scores"], data!([75,75,75,75]));
        assert_eq!(full["reference"][1]["matched"], data!(4));
        assert_eq!(full["referenceSteps"], data!(12));
        assert_eq!(full["referenceVerifyCommands"], data!(12));
    }
}
