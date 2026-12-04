//! One root, one teacher, one worker. The timetable may change when a named
//! trajectory is evaluated, but not its physical menu, randomness or payment.
use super::*;
use crate::nn::PolicyWorkspace;
use sha2::{Digest, Sha256};

pub mod coalescence;
pub mod contrast;
pub mod rank_quant;
pub mod routed;
mod serial;
pub mod switchback;

pub const LANE_MS: u64 = 200;
pub const PATHS: usize = 32;
const WIDTH: usize = 4;
const LIMIT: usize = 120; // same command horizon as sample_teacher

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
enum Method { Serial, Interleaved, Fused, Noisy }

#[derive(Debug, Eq, PartialEq, serde::Serialize)]
struct PathReport { id: usize, score: i32, commands: usize, prompts: usize, witness: String }

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Arm {
    method: Method, first: i32, first_selects: Vec<Vec<usize>>, score: i32,
    steps: u64, rollouts: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    completed: Option<u64>,
    search_ms: f64, verify_commands: usize, verify_prompts: usize, verify_ms: f64,
    // The unmodified noisy teacher does not instrument its nonroot scalar calls.
    multi_menus: Option<u64>, fused_menus: u64, scalar_menus: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    paths: Option<Vec<PathReport>>,
}

#[inline]
fn expired(until: Option<Instant>) -> bool { until.is_some_and(|t| Instant::now() >= t) }

// SplitMix64 finalizer. These addresses belong only to the planner: path id and
// command ordinal, including forced commands. The two halves supply the move
// draw and the independent stream consumed by all Selects of just this command.
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn path_key(tape: u32, id: usize) -> u64 { mix(mix(u64::from(tape)).wrapping_add(id as u64)) }

fn event(key: u64, ordinal: usize) -> (u32, u32) {
    let bits = mix(key.wrapping_add((ordinal as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
    (bits as u32, (bits >> 32) as u32)
}

fn requested_rank(id: usize, draw: u32) -> usize {
    usize::from(id != 0 && uniform_teacher_draw(draw, 0.0))
}

fn pick(id: usize, draw: u32, pair: [i32; 2]) -> i32 {
    pair[requested_rank(id, draw)]
}

// Canonical native menu order, strict > (including tied signed zero), as in
// sample_teacher. Hash even the bids which can never win the top-two draw.
fn price(menu: &[i32], bids: &[f32], hash: &mut Option<Sha256>) -> R<[i32; 2]> {
    if menu.len() < 2 || bids.len() != menu.len() || !bids.iter().all(|v| v.is_finite()) {
        return Err("invalid native teacher bid vector".into());
    }
    if let Some(h) = hash {
        h.update(b"M");
        h.update((menu.len() as u64).to_le_bytes());
        for (&a, &v) in menu.iter().zip(bids) {
            h.update(a.to_le_bytes()); h.update(v.to_bits().to_le_bytes());
        }
    }
    let (mut a, mut b) = if bids[1] > bids[0] { (1, 0) } else { (0, 1) };
    for i in 2..bids.len() {
        if bids[i] > bids[a] { b = a; a = i; }
        else if bids[i] > bids[b] { b = i; }
    }
    Ok([menu[a], menu[b]])
}

fn hash_command(h: &mut Sha256, c: &RecordedCommand) {
    h.update(b"C"); h.update(c.action.to_le_bytes());
    h.update((c.selects.len() as u64).to_le_bytes());
    for pick in &c.selects {
        h.update((pick.len() as u64).to_le_bytes());
        for &i in pick { h.update((i as u64).to_le_bytes()); }
    }
}

fn live_command(b: &mut Engine, action: i32, seed: u32) -> R<RecordedCommand> {
    live_command_fired(b, action, seed).map(|(command, _)| command)
}

fn live_command_fired(b: &mut Engine, action: i32, seed: u32) -> R<(RecordedCommand, bool)> {
    // Never let a suspended lane's hints, previous empty prompt, or post-Select
    // RNG leak into this lane. The normal hosted fixed-Hold rule still runs.
    reset_picks(seed);
    b.step(action)?;
    let fired = std::mem::take(&mut b.select_fired);
    let selects = if fired {
        PICKS.with_borrow_mut(|p| std::mem::take(&mut p.actual))
    } else { Vec::new() };
    if !b.unsupported.is_empty() { return Err("unsupported native command".into()); }
    Ok((RecordedCommand { action, selects }, fired))
}

struct Terminal {
    id: usize, rank: LineRank, commands: Vec<RecordedCommand>,
    digest: Option<sha2::digest::Output<Sha256>>,
}

// Full route rank first, then the earliest named path, NOT the first lane to
// finish. In serial order this is exactly teacher_policy's strict-rank update.
fn improves(rank: LineRank, id: usize, old: &Terminal) -> bool {
    rank > old.rank || (rank == old.rank && id < old.id)
}

struct Book {
    fixed: bool, until: Option<Instant>, steps: u64, rollouts: u64, completed: u64,
    scalar: u64, fused: u64,
    lines: Vec<Terminal>, // fixed: one per id; timed: only the current winner
}

impl Book {
    fn new(until: Option<Instant>) -> Self {
        Self { fixed: until.is_none(), until, steps: 0, rollouts: 0, completed: 0, scalar: 0,
            fused: 0, lines: Vec::with_capacity(if until.is_none() { PATHS } else { 1 }) }
    }

    fn pay(&mut self, p: &mut Path, rank: LineRank) {
        if expired(self.until) { return; }
        self.completed += 1;
        if !self.fixed {
            if let Some(best) = self.lines.first_mut() {
                if improves(rank, p.id, best) {
                    best.rank = rank; best.id = p.id;
                    std::mem::swap(&mut p.commands, &mut best.commands);
                }
                return;
            }
        }
        let digest = p.hash.take().map(|mut h| {
            h.update(b"R"); h.update((p.id as u64).to_le_bytes());
            h.update((p.commands.len() as u64).to_le_bytes());
            for x in [rank.score, rank.drinks_remaining, rank.stamina, rank.neg_turn] {
                h.update(x.to_le_bytes());
            }
            h.finalize()
        });
        self.lines.push(Terminal { id: p.id, rank, commands: std::mem::take(&mut p.commands), digest });
    }
}

#[derive(Default)]
struct Path {
    id: usize, key: u64, open: bool, commands: Vec<RecordedCommand>, menu: Vec<i32>, hash: Option<Sha256>,
}

impl Path {
    fn begin(&mut self, id: usize, tape: u32, prefix: &Option<Sha256>) {
        self.id = id; self.key = path_key(tape, id); self.open = true;
        self.commands.clear(); self.menu.clear(); self.hash.clone_from(prefix);
    }

    fn reject(&mut self, book: &Book, reason: &str) -> R {
        self.open = false;
        if book.fixed { Err(format!("quartet path {} command {}: {reason}", self.id, self.commands.len())) }
        else { Ok(()) } // The id is spent, not retried or replaced in this group.
    }

    fn step(&mut self, b: &mut Engine, pair: [i32; 2], book: &mut Book) -> R {
        let (draw, select_seed) = event(self.key, self.commands.len());
        self.execute(b, pick(self.id, draw, pair), select_seed, book)
    }

    fn execute(&mut self, b: &mut Engine, action: i32, select_seed: u32, book: &mut Book) -> R {
        if expired(book.until) { return Ok(()); }
        if !b.unsupported.is_empty() { return self.reject(book, "unsupported teacher position"); }
        book.rollouts += u64::from(self.commands.is_empty());
        book.steps += 1; // includes forced and failed attempted commands
        let command = match live_command(b, action, select_seed) {
            Ok(c) => c, Err(e) => return self.reject(book, &e),
        };
        if let Some(h) = &mut self.hash { hash_command(h, &command); }
        self.commands.push(command);
        if b.is_finished() {
            self.open = false;
            book.pay(self, LineRank::of(b));
        } else if self.commands.len() >= LIMIT {
            return self.reject(book, "did not reach terminal within the native teacher horizon");
        }
        Ok(())
    }

    // Stop only at an actual next multi-option menu, a closed seat or the clock.
    fn drain(&mut self, b: &mut Engine, book: &mut Book) -> R {
        while self.open && !expired(book.until) {
            if !legal_menu(b, &mut self.menu).1 || !b.unsupported.is_empty() {
                return self.reject(book, "incomplete native menu");
            }
            match self.menu.as_slice() {
                [] => return self.reject(book, "empty native menu"),
                &[only] => self.step(b, [only; 2], book)?,
                _ => break,
            }
        }
        Ok(())
    }
}

fn scalar(nn: &NnGuidance<'_>, b: &mut Engine, menu: &[i32], ws: &mut PolicyWorkspace,
          hash: &mut Option<Sha256>) -> R<[i32; 2]> {
    price(menu, nn.net.action_scores(nn.vocab, b, menu, 1.0, 0.1, ws), hash)
}

fn use_four(method: Method, ready: usize) -> bool { method == Method::Fused && ready == WIDTH }

#[allow(clippy::too_many_arguments)]
fn play<const N: usize>(root: &Engine, tape: u32, method: Method, nn: &NnGuidance<'_>, opening: [i32; 2],
                        prefix: &Option<Sha256>, ws: &mut [PolicyWorkspace; WIDTH], book: &mut Book) -> R {
    let mut paths: [Path; N] = std::array::from_fn(|_| Path::default());
    let mut base = 0;
    while (!book.fixed || base < PATHS) && !expired(book.until) {
        let mut boards: [Engine; N] = std::array::from_fn(|_| DirectPath.start(root));
        for i in 0..N {
            paths[i].begin(base + i, tape, prefix);
            paths[i].step(&mut boards[i], opening, book)?;
        }
        while !expired(book.until) {
            for (p, b) in paths.iter_mut().zip(&mut boards) { p.drain(b, book)?; }
            let ready = paths.iter().filter(|p| p.open).count();
            if ready == 0 || expired(book.until) { break; }
            if use_four(method, ready) {
                let [a,b,c,d] = &mut boards[..] else { unreachable!("four distinct ready seats") };
                let menus = std::array::from_fn(|i| paths[i].menu.as_slice());
                let bids = nn.net.action_scores_four(nn.vocab, [a,b,c,d], menus, 1.0, 0.1, ws)
                    .ok_or("teacher rejected four real ready menus")?;
                book.fused += WIDTH as u64;
                for (i, bids) in bids.into_iter().enumerate() {
                    let p = &mut paths[i];
                    let pair = price(&p.menu, bids, &mut p.hash)?;
                    p.step(&mut boards[i], pair, book)?;
                }
            } else {
                for i in 0..N {
                    let p = &mut paths[i];
                    if !p.open || expired(book.until) { continue; }
                    // A named path always owns workspace id % 4, even in serial.
                    let pair = scalar(nn, &mut boards[i], &p.menu, &mut ws[p.id % WIDTH], &mut p.hash)?;
                    book.scalar += 1;
                    p.step(&mut boards[i], pair, book)?;
                }
            }
        }
        base += N;
    }
    Ok(())
}

fn audit(root: &Engine, legal: &[i32], line: &Terminal, deadline: Option<Instant>) -> R {
    if line.commands.is_empty() || line.commands.len() > LIMIT || !legal.contains(&line.commands[0].action)
        || expired(deadline) || Guide::follow_while(root, &line.commands, |_| !expired(deadline)) != Some(line.rank)
        || expired(deadline) {
        return Err(format!("quartet path {}: strict original-root terminal replay failed", line.id));
    }
    Ok(())
}

fn report(root: &Engine, legal: &[i32], method: Method, mut book: Book, deadline: Option<Instant>) -> R<Arm> {
    if book.lines.is_empty() { return Err(format!("{method:?}: no completed terminal line")); }
    if book.fixed {
        book.lines.sort_unstable_by_key(|line| line.id);
        if book.completed != PATHS as u64 || book.rollouts != PATHS as u64 || book.lines.len() != PATHS
            || !book.lines.iter().enumerate().all(|(id, line)| id == line.id) {
            return Err(format!("{method:?}: incomplete named path set"));
        }
    }
    let mut paths = book.fixed.then(|| Vec::with_capacity(PATHS));
    let (mut winner, mut verify_commands, mut verify_prompts) = (0, 0, 0);
    for (i, line) in book.lines.iter().enumerate() {
        audit(root, legal, line, deadline)?;
        let prompts = line.commands.iter().map(|c| c.selects.len()).sum::<usize>();
        verify_commands += line.commands.len(); verify_prompts += prompts;
        if improves(line.rank, line.id, &book.lines[winner]) { winner = i; }
        if let Some(paths) = &mut paths {
            let digest = line.digest.as_ref().ok_or("missing fixed bid/command witness")?;
            paths.push(PathReport { id: line.id, score: line.rank.score, commands: line.commands.len(),
                prompts, witness: format!("{digest:x}") });
        }
    }
    if book.fixed && book.steps != verify_commands as u64 { return Err("fixed native work mismatch".into()); }
    let line = &mut book.lines[winner];
    let first = &mut line.commands[0];
    let matched = method != Method::Noisy;
    Ok(Arm { method, first: first.action, first_selects: std::mem::take(&mut first.selects), score: line.rank.score,
        steps: book.steps, rollouts: book.rollouts, completed: matched.then_some(book.completed), search_ms: 0.0,
        verify_commands, verify_prompts, verify_ms: 0.0, multi_menus: matched.then_some(book.scalar + book.fused),
        scalar_menus: matched.then_some(book.scalar), fused_menus: book.fused, paths })
}

pub fn measure(root: &Engine, public: &[i32], tape: u32, order: u8, hold: Option<usize>,
               nn: &NnGuidance<'_>, timed: bool) -> R<Vec<Arm>> {
    let methods = [Method::Serial, Method::Interleaved, Method::Fused, Method::Noisy];
    let n = if timed { 4 } else { 3 };
    let mut arms = Vec::with_capacity(n);
    for j in 0..n {
        let method = methods[(usize::from(order) + j) % n];
        let start = Instant::now();
        let budget = Duration::from_millis(LANE_MS);
        let deadline = timed.then(|| start + budget);
        let until = deadline.map(|t| t - budget / 20);
        if !nn.net.has_adv_head || !nn.net.supports_four_policy() { return Err("quartet needs the exact native four-state GKNet-v2 teacher".into()); }
        let _hold = AutoDeckHoldGuard::set(hold);
        reset_picks(tape);
        let mut original = DirectPath.start(root);
        let legal = checked_menu(&mut original, public)?;
        let mut book = Book::new(until);
        if method == Method::Noisy {
            drop(original);
            let (line, stats) = teacher_policy::restarts(root, &legal, nn, tape, until.unwrap());
            book.steps = stats.steps; book.rollouts = stats.rollouts;
            if !line.commands.is_empty() {
                book.lines.push(Terminal { id: 0, rank: line.rank, commands: line.commands, digest: None });
            }
        } else {
            let mut ws = std::array::from_fn(|_| PolicyWorkspace::default());
            let mut prefix = (!timed).then(Sha256::new);
            let opening = if legal.len() == 1 { [legal[0]; 2] } else {
                scalar(nn, &mut original, &legal, &mut ws[0], &mut prefix)?
            };
            if !original.unsupported.is_empty() { return Err("unsupported masked root inference".into()); }
            drop(original);
            if method == Method::Serial { play::<1>(root, tape, method, nn, opening, &prefix, &mut ws, &mut book)?; }
            else { play::<WIDTH>(root, tape, method, nn, opening, &prefix, &mut ws, &mut book)?; }
        }
        let search_end = Instant::now();
        let mut arm = report(root, &legal, method, book, deadline)?;
        drop(_hold);
        let end = Instant::now();
        if deadline.is_some_and(|t| end >= t) { return Err(format!("{method:?}: terminal price exceeded {LANE_MS}ms")); }
        arm.search_ms = (search_end - start).as_secs_f64() * 1000.0;
        arm.verify_ms = (end - search_end).as_secs_f64() * 1000.0;
        arms.push(arm);
    }
    if !timed {
        let first = &arms[0];
        for other in &arms[1..] {
            if let Some((a, _)) = first.paths.iter().flatten().zip(other.paths.iter().flatten()).find(|(a,b)| a != b) {
                return Err(format!("{:?} and {:?} differ on named path {}", first.method, other.method, a.id));
            }
            if (first.steps, first.multi_menus, first.first, &first.first_selects, first.score)
                != (other.steps, other.multi_menus, other.first, &other.first_selects, other.score) {
                return Err("fixed quartet schedules disagree on work or terminal winner".into());
            }
        }
    }
    Ok(arms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::route::tests::juice_root;

    #[test]
    fn native_ties_and_every_bid_bit_are_preserved() {
        let menu = [2, 7, -2, -1];
        let mut a = Some(Sha256::new()); let mut b = a.clone();
        assert_eq!(price(&menu, &[0., -0., 1., -2.], &mut a).unwrap(), [-2, 2]);
        assert_eq!(price(&menu, &[0., 0., 1., -2.], &mut b).unwrap(), [-2, 2]);
        assert_ne!(a.unwrap().finalize(), b.unwrap().finalize());
        let pair = [3, -2];
        assert_eq!(pick(0, 0, pair), 3);
        assert_eq!(pick(1, 0, pair), -2);
        assert_eq!(pick(1, u32::MAX, pair), 3);
        assert_ne!(event(path_key(42, 0), 0), event(path_key(42, 1), 0));
        assert_ne!(event(path_key(42, 1), 0), event(path_key(42, 1), 1));
    }

    #[test]
    fn closing_a_seat_leaves_three_actual_menus_not_four() {
        let mut root = juice_root(); root.drinks.push(Drink::new(data!("juice")).unwrap());
        let mut boards = std::array::from_fn::<_, WIDTH, _>(|_| DirectPath.start(&root));
        let mut paths = std::array::from_fn::<_, WIDTH, _>(|_| Path::default());
        let mut book = Book::new(None);
        for i in 0..WIDTH {
            paths[i].begin(i, 92, &Some(Sha256::new()));
            paths[i].step(&mut boards[i], [if i == 0 { -1 } else { -2 }; 2], &mut book).unwrap();
            paths[i].drain(&mut boards[i], &mut book).unwrap();
        }
        let ready = paths.iter().filter(|p| p.open).count();
        assert_eq!((book.completed, book.steps, ready), (1, 4, 3));
        assert!(!use_four(Method::Fused, ready));
        assert!(paths[1..].iter().all(|p| p.menu == [-3, -1]));
        assert!(audit(&root, &[-2], &book.lines[0], None).is_err());
        assert!(audit(&root, &[-1], &book.lines[0], None).is_ok());
    }

    #[test]
    fn equal_rank_keeps_earliest_named_path_even_if_it_finishes_last() {
        let root = juice_root();
        let mut book = Book::new(Some(Instant::now() + Duration::from_secs(1)));
        for id in [2, 1, 3] {
            let mut p = Path::default(); p.begin(id, 57, &None);
            p.step(&mut DirectPath.start(&root), [-1; 2], &mut book).unwrap();
        }
        assert_eq!((book.completed, book.lines.len(), book.lines[0].id), (3, 1, 1));
        let mut other = root.clone(); other.drinks.push(Drink::new(data!("juice")).unwrap());
        assert!(audit(&other, &[-1], &book.lines[0], None).is_err());
    }

    #[test]
    fn suspended_seats_do_not_share_select_hints_draws_or_prompt_boundaries() {
        let mut tables = data!({});
        for &n in crate::master_pack::REQUIRED_TABLES { tables[n] = data!([]); }
        tables["ProduceDrink"] = data!([{"id":"swap","produceDrinkEffectIds":["hold","discard"]}]);
        tables["ProduceCardSearch"] = data!([{"id":"d","cardPositionType":"ProduceCardPositionType_Deck"},
            {"id":"h","cardPositionType":"ProduceCardPositionType_Hand"}]);
        tables["ProduceExamEffect"] = data!([
            {"id":"hold","effectType":"ExamCardMove","produceCardSearchId":"d","movePositionType":"ProduceCardMovePositionType_Hold","pickRangeType":"Select","pickCountMin":1,"pickCountMax":1,"effectCount":1},
            {"id":"discard","effectType":"ExamCardMove","produceCardSearchId":"h","movePositionType":"ProduceCardMovePositionType_Lost","pickRangeType":"Select","pickCountMin":1,"pickCountMax":1,"effectCount":1}]);
        tables["ProduceCard"] = data!([{"id":"blank"}]);
        let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{"holdLimit":1},"tables":tables})).unwrap());
        let mut root = Engine::empty(master, &mut data!({})); root.turn = 1; root.limit_turn = 1;
        root.drinks.push(Drink::new(data!("swap")).unwrap());
        for _ in 0..2 {
            let c = root.add_card(data!({"id":"blank"})); root.pools.deck.push(c);
            let c = root.add_card(data!({"id":"blank"})); root.pools.hand.push(c);
        }
        let _hold = AutoDeckHoldGuard::set(Some(4));
        let command = |id| {
            let mut b = DirectPath.start(&root);
            let c = live_command(&mut b, -2, event(path_key(19, id), 0).1).unwrap();
            assert_eq!(c.selects.len(), 2);
            let end = live_command(&mut b, -1, event(path_key(19, id), 1).1).unwrap();
            assert!(end.selects.is_empty());
            assert_eq!(Guide::follow(&root, &[c.clone(), end], |_| ()), Some(LineRank::of(&b)));
            c.selects
        };
        let expected = [command(0), command(1), command(2), command(3)];
        for id in [3, 1, 0, 2] {
            PICKS.with_borrow_mut(|p| { p.hint = vec![vec![1], vec![1]]; p.actual = vec![vec![]]; p.rng = 1; });
            assert_eq!(command(id), expected[id]);
        }
        let hash = |picks| {
            let mut h = Sha256::new(); hash_command(&mut h, &RecordedCommand { action: -2, selects: picks }); h.finalize()
        };
        assert_ne!(hash(vec![vec![]]), hash(vec![]));
        assert_ne!(hash(vec![vec![1, 0]]), hash(vec![vec![0, 1]]));
        assert_ne!(hash(vec![vec![1], vec![0]]), hash(vec![vec![0], vec![1]]));
    }
}
