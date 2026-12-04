//! Beam states are exact prefixes ending at actual turn boundaries. Every price is a
//! witnessed terminal, never the current score or the value of a proposed action.
use super::*;
use std::rc::Rc;

mod frontier;
mod turns;

pub const LANE_MS: u64 = 200;
const WIDTH: usize = 3;
const TRIALS: usize = 4;
const POOL: usize = WIDTH * (1 + TRIALS);

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
enum Method { Noisy, Narrow, BlindWide, Wide, BlindThird, CommonOptions, NovelOptions }

#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Work {
    passes: u64,
    layers: u64,
    max_depth: usize,
    fresh_bids: u64,
    duplicates: u64,
    audit_commands: u64,
    standing_commands: u64,
    outside_segments: u64,
    separated_children: u64,
    winner_outside: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    frontier: Option<frontier::Work>,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Arm {
    method: Method,
    score: i32,
    first: i32,
    first_selects: Vec<Vec<usize>>,
    steps: u64,
    rollouts: u64,
    search_ms: f64,
    verify_commands: usize,
    verify_prompts: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    work: Option<Work>,
}

// Only planner coordinates enter these streams. A duplicate, interrupted trial,
// or a long Select history cannot advance a later trial's proposal or completion.
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn stream(address: u64, slot: usize) -> u32 {
    (mix(address.wrapping_add(slot as u64)) >> 32) as u32
}

fn blind_index(seed: &mut u64, n: usize) -> usize {
    let n = n as u64;
    let threshold = n.wrapping_neg() % n;
    loop {
        *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let x = mix(*seed);
        if x >= threshold { return (x % n) as usize; }
    }
}

// Partial Fisher-Yates for blind retention. Scored selection rotates rather
// than swaps the winner forward, preserving insertion order on exact score ties.
fn select(method: Method, indices: &mut [usize], mut seed: u64, score: impl Fn(usize) -> i32) -> usize {
    let n = indices.len().min(WIDTH);
    for i in 0..n {
        if method == Method::BlindWide {
            let offset = blind_index(&mut seed, indices.len() - i);
            indices.swap(i, i + offset);
        } else {
            let mut best = i;
            for j in i + 1..indices.len() {
                if score(indices[j]) > score(indices[best]) { best = j; }
            }
            indices[i..=best].rotate_right(1);
        }
    }
    n
}

#[derive(Clone, Copy, Default)]
struct Marks(Option<(i32, i32)>);

impl Marks {
    fn seal(self, turn: i32, outside: bool) -> Self {
        if !outside { return self; }
        Self(Some(self.0.map_or((turn, turn), |(lo, hi)| (lo.min(turn), hi.max(turn)))))
    }
    fn separated(self) -> bool { self.0.is_some_and(|(lo, hi)| hi.abs_diff(lo) >= 2) }
}

struct Parent {
    board: Engine,
    line: Rc<BestLine>, // exact already-audited prefix [..cut] AND its paid standing tail
    cut: usize,
    marks: Marks,
    preview: Option<frontier::Preview>,
}

enum Path {
    Standing,
    // Keep even an unpriced segment until this parent's four attempts finish:
    // a failed completion does not buy the same literal segment a second draw.
    Fresh { segment: Vec<RecordedCommand>, tail: Option<BestLine> },
}

struct Offer {
    parent: usize,
    end: usize,
    marks: Marks,
    path: Path,
    next: Option<Engine>, // only for verified, nonterminal whole-turn children
}

impl Offer {
    fn segment<'a>(&'a self, p: &'a Parent) -> &'a [RecordedCommand] {
        match &self.path {
            Path::Standing => &p.line.commands[p.cut..self.end],
            Path::Fresh { segment, .. } => segment,
        }
    }
    fn price(&self, p: &Parent) -> Option<i32> {
        match &self.path {
            Path::Standing => Some(p.line.rank.score),
            Path::Fresh { tail, .. } => Some(tail.as_ref()?.rank.score),
        }
    }
    // Materialize only a retained child or the global winner. Standing never
    // copies a route. The only prefix legal to prepend belongs to this parent.
    fn take_line(&mut self, parents: &[Parent]) -> Rc<BestLine> {
        let p = &parents[self.parent];
        match &mut self.path {
            Path::Standing => Rc::clone(&p.line),
            Path::Fresh { segment, tail } => {
                let mut line = tail.take().expect("only certified bids can be retained");
                let mut commands = if p.cut == 0 { std::mem::take(segment) } else {
                    let mut v = Vec::with_capacity(self.end + line.commands.len());
                    v.extend_from_slice(&p.line.commands[..p.cut]);
                    v.append(segment);
                    v
                };
                commands.append(&mut line.commands);
                line.first_action = commands[0].action;
                line.commands = commands;
                Rc::new(line)
            }
        }
    }
}

fn same_segment(a: &[RecordedCommand], b: &[RecordedCommand]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.action == y.action && x.selects == y.selects)
}

// Advance exactly the standing turn; the complete suffix (including hosted
// prompts) has already been audited on this literal prefix. Do not reprice it.
fn standing(p: &Parent, parent: usize, until: Instant, work: &mut Work) -> Option<Offer> {
    let mut b = p.board.clone();
    b.select_live = false;
    for (i, c) in p.line.commands[p.cut..].iter().enumerate() {
        if Instant::now() >= until { return None; }
        work.standing_commands += 1;
        b.step_with_selects(c.action, c.selects.clone()).ok()?;
        let finished = b.is_finished();
        if finished || b.turn != p.board.turn {
            let end = p.cut + i + 1;
            if finished != (end == p.line.commands.len()) || !b.unsupported.is_empty() || Instant::now() >= until { return None; }
            return Some(Offer { parent, end, marks: p.marks, path: Path::Standing, next: (!finished).then_some(b) });
        }
    }
    None
}

// Independently establish the whole-turn cut DURING strict replay, including
// the final command/Select. The board used for a retained child comes from that
// replay, not from the generator. An already-finished child has no checkpoint.
fn audit(p: &Parent, segment: &[RecordedCommand], tail: &BestLine, until: Instant,
         work: &mut Work) -> Option<Option<Engine>> {
    if segment.is_empty() || p.cut + segment.len() + tail.commands.len() > 120 || tail.rank == LineRank::MIN { return None; }
    let mut i = 0;
    let mut next = None;
    let replay = Guide::follow_while(&p.board, segment.iter().chain(&tail.commands), |b| {
        if Instant::now() >= until { return false; }
        if i < segment.len() && b.turn != p.board.turn { return false; }
        if i == segment.len() {
            if b.turn == p.board.turn { return false; }
            next = Some(b.clone());
        }
        i += 1;
        work.audit_commands += 1;
        true
    });
    (replay == Some(tail.rank) && Instant::now() < until).then_some(next)
}

#[allow(clippy::too_many_arguments)]
fn expand(parents: &[Parent], offers: &mut Vec<Offer>, gen: &mut turns::Generator, method: Method,
          legal: &[i32], nn: &NnGuidance<'_>, address: u64, depth: usize, until: Instant,
          stats: &mut SearchStats, work: &mut Work) -> bool {
    let wide = matches!(method, Method::Wide | Method::BlindWide);
    for (parent, p) in parents.iter().enumerate() {
        let begin = offers.len();
        let Some(s) = standing(p, parent, until, work) else { return false; };
        offers.push(s);
        work.max_depth = work.max_depth.max(depth);
        let addr = mix(address.wrapping_add(parent as u64));
        let mask = (p.cut == 0).then_some(legal);
        let Some(firsts) = p.preview.map(frontier::Preview::openings)
            .or_else(|| gen.openings(&p.board, mask, nn, wide, stream(addr, 0))) else { continue; };
        for (slot, first) in firsts.into_iter().enumerate() {
            if Instant::now() >= until { return false; }
            let Some(s) = gen.segment(&p.board, first, wide, stream(addr, 1 + slot * 2), p.cut, nn, until, stats) else { continue; };
            if s.commands.is_empty() || mask.is_some_and(|m| !m.contains(&s.commands[0].action)) { continue; }
            if offers[begin..].iter().any(|o| same_segment(o.segment(p), &s.commands)) {
                work.duplicates += 1;
                continue;
            }
            let end = p.cut + s.commands.len();
            let mut next = None;
            let marks = p.marks.seal(p.board.turn, s.outside);
            let tail = gen.finish(&s.after, None, end, stream(addr, 2 + slot * 2), true, nn, until, stats)
                .filter(|t| {
                    let Some(checked) = audit(p, &s.commands, t, until, work) else { return false; };
                    work.fresh_bids += 1;
                    work.outside_segments += u64::from(s.outside);
                    work.separated_children += u64::from(marks.separated());
                    if p.preview.is_some_and(|v| v.promoted(first.action)) {
                        work.frontier.as_mut().unwrap().priced_promoted_segments += 1;
                    }
                    next = checked;
                    true
                });
            offers.push(Offer { parent, end, marks, path: Path::Fresh { segment: s.commands, tail }, next });
        }
    }
    Instant::now() < until
}

// Publish the best verified bid even for an interrupted layer. Compute the NEXT
// population only after a full layer. The two decisions have different inputs:
// in particular blind selection never sees even the champion's identity.
fn retire(complete: bool, method: Method, address: u64, parents: &[Parent], offers: &mut [Offer],
          next: &mut Vec<Parent>, best: &mut Rc<BestLine>, work: &mut Work,
          mut look: impl FnMut(&Engine) -> Option<[i32; 2]>) -> bool {
    let mut score = best.rank.score;
    let mut winner = None;
    let mut eligible = [0; POOL];
    let mut n = 0;
    for (i, o) in offers.iter().enumerate() {
        if let Some(v) = o.price(&parents[o.parent]) {
            if v > score { winner = Some(i); score = v; }
            if complete && o.next.is_some() { eligible[n] = i; n += 1; }
        }
    }
    let keep = select(method, &mut eligible[..n], address, |i| offers[i].price(&parents[offers[i].parent]).unwrap());
    let mut advance = complete;
    let previews = if n > WIDTH && matches!(method, Method::BlindThird | Method::CommonOptions | Method::NovelOptions) {
        let mut cache = [None; POOL];
        advance = frontier::third(method, &mut eligible[..n], offers, parents, address, &mut cache,
            work.frontier.get_or_insert_with(Default::default), &mut look);
        Some(cache)
    } else { None };
    if let Some(i) = winner {
        work.winner_outside = offers[i].marks.0.is_some();
        *best = offers[i].take_line(parents);
    }
    if !advance { return false; }
    for &i in &eligible[..keep] {
        let o = &mut offers[i];
        let line = if winner == Some(i) { Rc::clone(best) } else { o.take_line(parents) };
        next.push(Parent { board: o.next.take().unwrap(), cut: o.end, marks: o.marks, line,
            preview: previews.as_ref().and_then(|cache| cache[i]) });
    }
    true
}

fn search(root: &Engine, legal: &[i32], nn: &NnGuidance<'_>, tape: u32, method: Method,
          until: Instant) -> (Option<Rc<BestLine>>, SearchStats, Work) {
    let mut gen = turns::Generator::default();
    let mut stats = SearchStats { steps: 0, rollouts: 0 };
    let mut work = Work::default();
    let mut champion: Option<Rc<BestLine>> = None;
    let mut parents = Vec::with_capacity(WIDTH);
    let mut next = Vec::with_capacity(WIDTH);
    let mut offers = Vec::with_capacity(POOL);
    for pass in 0u64.. {
        if Instant::now() >= until { break; }
        let base = mix(mix(u64::from(tape)).wrapping_add(pass));
        let Some(line) = gen.finish(root, Some(legal), 0, stream(base, 0), pass != 0, nn, until, &mut stats) else { break; };
        if line.commands.is_empty() || !legal.contains(&line.commands[0].action) || line.commands.len() > 120 || line.rank == LineRank::MIN ||
            Guide::follow_while(root, &line.commands, |_| {
                if Instant::now() >= until { return false; }
                work.audit_commands += 1;
                true
            }) != Some(line.rank) || Instant::now() >= until { break; }
        let line = Rc::new(line);
        if champion.as_ref().is_none_or(|best| line.rank.score > best.rank.score) {
            champion = Some(Rc::clone(&line));
            work.winner_outside = false;
        }
        work.passes += 1;
        parents.push(Parent { board: root.clone(), cut: 0, marks: Marks::default(), line, preview: None });
        for depth in 1..=120 {
            let addr = mix(base.wrapping_add(depth as u64));
            let complete = expand(&parents, &mut offers, &mut gen, method, legal, nn, addr, depth, until, &mut stats, &mut work);
            let advance = retire(complete, method, mix(addr ^ 0x7265_7461_696e), &parents, &mut offers, &mut next,
                champion.as_mut().unwrap(), &mut work, |b| {
                    if Instant::now() >= until { return None; }
                    let o = gen.openings(b, None, nn, false, 0)?;
                    (Instant::now() < until).then_some([o[0].action, o[1].action])
                });
            offers.clear();
            parents.clear();
            if !advance { return (champion, stats, work); }
            work.layers += 1;
            if next.is_empty() { break; }
            std::mem::swap(&mut parents, &mut next);
        }
    }
    (champion, stats, work)
}

pub fn measure(root: &Engine, public: &[i32], tape: u32, order: u8, hold: Option<usize>,
               nn: &NnGuidance<'_>, option_frontier: bool) -> R<Vec<Arm>> {
    let methods = if option_frontier { [Method::Narrow, Method::BlindThird, Method::CommonOptions, Method::NovelOptions] }
        else { [Method::Noisy, Method::Narrow, Method::BlindWide, Method::Wide] };
    let mut arms = Vec::with_capacity(methods.len());
    for i in 0..methods.len() {
        let method = methods[(usize::from(order) + i) % methods.len()];
        let start = Instant::now();
        let budget = Duration::from_millis(LANE_MS);
        let deadline = start + budget;
        let until = deadline - budget / 20;
        let _hold = AutoDeckHoldGuard::set(hold);
        reset_picks(tape);
        let legal = checked_menu(&mut root.clone(), public)?;
        let (line, stats, work) = if method == Method::Noisy {
            let (line, stats) = teacher_policy::restarts(root, &legal, nn, tape, until);
            (Rc::new(line), stats, None)
        } else {
            let (line, stats, work) = search(root, &legal, nn, tape, method, until);
            (line.ok_or_else(|| format!("{method:?}: no verified founder"))?, stats, Some(work))
        };
        let first = line.commands.first().map(|c| c.action).filter(|a| legal.contains(a))
            .ok_or_else(|| format!("{method:?}: no public first command"))?;
        if line.rank == LineRank::MIN || line.commands.len() > 120 || Instant::now() >= deadline ||
            Guide::follow_while(root, &line.commands, |_| Instant::now() < deadline) != Some(line.rank) {
            return Err(format!("{method:?}: timed original-root terminal/Select audit failed"));
        }
        let verify_commands = line.commands.len();
        let verify_prompts = line.commands.iter().map(|c| c.selects.len()).sum();
        let score = line.rank.score;
        let mut line = Rc::try_unwrap(line).unwrap_or_else(|_| unreachable!("beam already retired"));
        let first_selects = std::mem::take(&mut line.commands[0].selects);
        drop(line);
        drop(_hold);
        let elapsed = start.elapsed();
        if elapsed >= budget { return Err(format!("{method:?}: original-root price exceeded {LANE_MS}ms")); }
        arms.push(Arm { method, score, first, first_selects, steps: stats.steps, rollouts: stats.rollouts,
            search_ms: elapsed.as_secs_f64() * 1000., verify_commands, verify_prompts, work });
    }
    Ok(arms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::route::tests::juice_root;

    fn cmds(actions: &[i32]) -> Vec<RecordedCommand> {
        actions.iter().map(|&action| RecordedCommand { action, selects: Vec::new() }).collect()
    }
    fn parent(root: Engine, commands: Vec<RecordedCommand>) -> Parent {
        let rank = Guide::follow(&root, &commands, |_| ()).unwrap();
        let line = BestLine { rank, first_action: commands[0].action, commands, seq: Default::default() };
        Parent { board: root, line: Rc::new(line), cut: 0, marks: Marks::default(), preview: None }
    }

    #[test]
    fn scored_top_three_stable_but_blind_never_reads_any_price() {
        let prices = [50, 20, 50, 60, 50];
        for method in [Method::Narrow, Method::Wide] {
            let mut ids = [0, 1, 2, 3, 4];
            assert_eq!(select(method, &mut ids, 0, |i| prices[i]), 3);
            assert_eq!(ids[..3], [3, 0, 2]);
        }
        let mut reached = [false; 5];
        for seed in 0..64 {
            let mut ids = [0, 1, 2, 3, 4];
            let n = select(Method::BlindWide, &mut ids, seed, |_| panic!("price leak"));
            for (i, &id) in ids[..n].iter().enumerate() {
                assert!(!ids[..i].contains(&id));
                reached[id] = true;
            }
        }
        assert!(reached.into_iter().all(|b| b));
    }

    #[test]
    fn exact_segment_identity_includes_each_ordered_select_and_physical_slot() {
        let make = |action, selects| vec![RecordedCommand { action, selects }];
        let a = make(1, vec![vec![2, 0], vec![]]);
        assert!(same_segment(&a, &a.clone()));
        for b in [make(2, vec![vec![2, 0], vec![]]), make(1, vec![vec![0, 2], vec![]]),
                  make(1, vec![vec![], vec![2, 0]]), make(1, vec![vec![2, 0]])] {
            assert!(!same_segment(&a, &b));
        }
    }

    #[test]
    fn strict_audit_rejects_split_and_crossed_turns_and_stale_tails() {
        let mut root = juice_root();
        root.limit_turn = 2;
        let p = parent(root, cmds(&[-1, -2, -1]));
        let until = Instant::now() + Duration::from_secs(2);
        let mut work = Work::default();
        let s = standing(&p, 0, until, &mut work).unwrap();
        assert_eq!((s.end, work.standing_commands), (1, 1));
        let mut tail = BestLine::empty(-1);
        tail.rank = Guide::follow(&p.board, &cmds(&[-2, -1, -1]), |_| ()).unwrap();
        tail.commands = cmds(&[-1]);
        let next = audit(&p, &cmds(&[-2, -1]), &tail, until, &mut work).unwrap().unwrap();
        assert_eq!(next.turn, 2);
        assert_eq!(next.drinks[0].uses, 0);
        assert!(audit(&p, &cmds(&[-1, -2]), &tail, until, &mut work).is_none());
        tail.commands = cmds(&[-1, -1]);
        assert!(audit(&p, &cmds(&[-2]), &tail, until, &mut work).is_none());
        tail.commands = cmds(&[-2, -1]);
        assert!(audit(&p, &cmds(&[-2, -1]), &tail, until, &mut work).is_none());
    }

    #[test]
    fn interrupted_layer_keeps_paid_winner_not_children_or_unsealed_tail_marks() {
        let mut root = juice_root();
        root.limit_turn = 2;
        let p = parent(root, cmds(&[-1, -1]));
        let mut best = Rc::clone(&p.line);
        let mut tail = BestLine::empty(-1);
        let segment = cmds(&[-2, -1]);
        tail.commands = cmds(&[-1]);
        tail.rank = Guide::follow(&p.board, &cmds(&[-2, -1, -1]), |_| ()).unwrap();
        let mut work = Work::default();
        let checkpoint = audit(&p, &segment, &tail, Instant::now() + Duration::from_secs(2), &mut work).unwrap();
        assert!(checkpoint.is_some());
        assert!(tail.rank.score > best.rank.score);
        let marks = Marks::default().seal(1, true).seal(2, true);
        assert!(!marks.separated());
        assert!(!marks.seal(7, false).separated());
        assert!(marks.seal(3, true).separated());
        let mut offers = [Offer { parent: 0, end: 2, marks, path: Path::Fresh { segment, tail: Some(tail) }, next: checkpoint }];
        let mut next = Vec::new();
        assert!(!retire(false, Method::Wide, 7, &[p], &mut offers, &mut next, &mut best, &mut work, |_| unreachable!()));
        assert!(next.is_empty());
        assert!(work.winner_outside);
        assert_eq!(best.commands.iter().map(|c| c.action).collect::<Vec<_>>(), [-2, -1, -1]);
    }

    #[test]
    fn separated_seals_survive_a_standing_turn_without_grafting_another_parents_tail() {
        let mut root = juice_root();
        root.limit_turn = 3;
        root.drinks.push(Drink::new(data!("juice")).unwrap());
        let p = parent(root.clone(), cmds(&[-1, -1, -1]));
        let mut best = Rc::clone(&p.line);
        let mut work = Work::default();
        let until = Instant::now() + Duration::from_secs(2);
        let mut next = Vec::new();

        // A verified fresh first turn, followed by a paid ordinary teacher suffix.
        let mut tail = BestLine::empty(-1);
        tail.commands = cmds(&[-1, -1]);
        tail.rank = Guide::follow(&root, &cmds(&[-2, -1, -1, -1]), |_| ()).unwrap();
        let segment = cmds(&[-2, -1]);
        let board = audit(&p, &segment, &tail, until, &mut work).unwrap();
        let mut offer = [Offer { parent: 0, end: 2, marks: p.marks.seal(p.board.turn, true),
            path: Path::Fresh { segment, tail: Some(tail) }, next: board }];
        assert!(retire(true, Method::Wide, 1, &[p], &mut offer, &mut next, &mut best, &mut work, |_| unreachable!()));
        let p = next.pop().unwrap();
        assert_eq!((p.board.turn, p.cut), (2, 2));
        let paid = Rc::clone(&p.line);

        // Standing shares its price and provenance; this middle turn is NOT outside.
        let mut offer = [standing(&p, 0, until, &mut work).unwrap()];
        assert!(retire(true, Method::Wide, 2, &[p], &mut offer, &mut next, &mut best, &mut work, |_| unreachable!()));
        let p = next.pop().unwrap();
        assert_eq!((p.board.turn, p.cut, p.marks.0), (3, 3, Some((1, 1))));
        assert!(Rc::ptr_eq(&p.line, &paid));

        // Branch on the later actual turn, now with a real zero-command terminal tail.
        let segment = cmds(&[-3, -1]);
        let mut tail = BestLine::empty(-1);
        tail.rank = Guide::follow(&p.board, &segment, |_| ()).unwrap();
        let board = audit(&p, &segment, &tail, until, &mut work).unwrap();
        assert!(board.is_none());
        let marks = p.marks.seal(p.board.turn, true);
        assert!(marks.separated());
        let mut offer = [Offer { parent: 0, end: 5, marks,
            path: Path::Fresh { segment, tail: Some(tail) }, next: board }];
        assert!(retire(true, Method::Wide, 3, &[p], &mut offer, &mut next, &mut best, &mut work, |_| unreachable!()));
        assert!(next.is_empty()); // terminal is publishable, never expandable
        assert_eq!(best.commands.iter().map(|c| c.action).collect::<Vec<_>>(), [-2, -1, -1, -3, -1]);
        assert_eq!(Guide::follow(&root, &best.commands, |_| ()), Some(best.rank));
        assert!(work.winner_outside);
    }
}
