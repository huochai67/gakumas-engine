//! Offline only. Log installed shared champions and one repair worker's accepted lower prices.
//! No board or game RNG is recorded; the search never reads either log.
use super::*;
use serde_json::{json, Value};
use std::sync::{Mutex, OnceLock};

struct Bid {
    at_us: u64,
    lane: usize,
    source: &'static str,
    rank: LineRank,
    commands: Vec<RecordedCommand>,
    copy_ns: u64,
}

#[derive(Default)]
pub(super) struct Journal {
    bids: Arc<Mutex<Vec<Bid>>>,
    excursions: OnceLock<Vec<Excursion>>,
}
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Excursion {
    from_score: i32, away_score: i32, changed_first: bool,
    at_us: u64, trial: u32, rollouts: u64,
    exit: Option<Return>,
}
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Return {
    reason: &'static str, private_score: i32, shared_score: Option<i32>,
    elapsed_us: u64, subsequent_trials: u32, subsequent_rollouts: u64,
}

// Local to the designated worker until the search ends. Only an already strictly
// replayed, actually adopted lower *score* opens an excursion; tie-breaks do not.
pub(super) struct Excursions<'a> {
    log: &'a Journal, start: Instant, rows: Vec<Excursion>,
}
impl Excursions<'_> {
    fn close(&mut self, trial: u32, rollouts: u64, private_score: i32, shared_score: Option<i32>, reason: &'static str) {
        if let Some(row) = self.rows.last_mut().filter(|r| r.exit.is_none()) {
            row.exit = Some(Return { reason, private_score, shared_score,
                elapsed_us: self.start.elapsed().as_micros() as u64 - row.at_us,
                subsequent_trials: trial - row.trial, subsequent_rollouts: rollouts - row.rollouts });
        }
    }
    pub(super) fn shared(&mut self, trial: u32, rollouts: u64, old: i32, new: i32) {
        self.close(trial, rollouts, old, Some(new), "shared");
    }
    pub(super) fn accepted(&mut self, trial: u32, rollouts: u64, old: &Guide, new: &Guide) {
        let score = new.rank.score;
        if score < old.rank.score {
            self.close(trial, rollouts, old.rank.score, None, "another-drop");
            self.rows.push(Excursion { from_score: old.rank.score, away_score: score,
                changed_first: old.commands.first() != new.commands.first(),
                at_us: self.start.elapsed().as_micros() as u64, trial, rollouts, exit: None });
        } else if self.rows.last().is_some_and(|r| r.exit.is_none() && score >= r.from_score) {
            self.close(trial, rollouts, score, None, "own-recovery");
        }
    }
    pub(super) fn finish(mut self, trial: u32, rollouts: u64, last: Option<&Guide>) {
        if let Some(g) = last { self.close(trial, rollouts, g.rank.score, None, "end-of-search"); }
        assert!(self.log.excursions.set(self.rows).is_ok());
    }
}

struct Lane { start: Instant, index: usize, bids: Arc<Mutex<Vec<Bid>>> }
thread_local! { static LANE: RefCell<Option<Lane>> = const { RefCell::new(None) }; }
pub(super) struct Active(Option<Lane>);
impl Drop for Active {
    fn drop(&mut self) { LANE.set(self.0.take()); }
}

pub(super) fn record(g: &Guide, source: &'static str) {
    LANE.with_borrow(|slot| {
        let Some(lane) = slot else { return; };
        let begin = Instant::now();
        // All publishers of this single team already hold the same elite mutex. Preserve that order.
        let mut bids = lane.bids.lock().unwrap();
        bids.push(Bid { at_us: (begin - lane.start).as_micros() as u64, lane: lane.index, source,
            rank: g.rank, commands: g.commands.clone(), copy_ns: 0 });
        bids.last_mut().unwrap().copy_ns = begin.elapsed().as_nanos() as u64;
    });
}

#[derive(Default)]
struct Choices { same: usize, different: usize, near: usize, selected: Option<usize> }

fn choices(winner: &Bid, earlier: &[Bid]) -> Choices {
    let mut found = Choices::default();
    for (i, b) in earlier.iter().enumerate() {
        if b.commands.first() != winner.commands.first() { continue; }
        found.same += 1;
        let (Some(a), Some(w)) = (b.commands.get(1), winner.commands.get(1)) else { continue; };
        if a == w { continue; }
        found.different += 1;
        if winner.rank.score > 0 && i64::from(b.rank.score) * 10 >= i64::from(winner.rank.score) * 9 {
            found.near += 1;
            found.selected = Some(i); // Publications strictly increase in full rank.
        }
    }
    found
}

impl Journal {
    pub(super) fn enter(&self, start: Instant, index: usize) -> Active {
        Active(LANE.replace(Some(Lane { start, index, bids: Arc::clone(&self.bids) })))
    }
    pub(super) fn excursions(&self, start: Instant, lane: usize) -> Option<Excursions<'_>> {
        (lane == 10).then(|| Excursions { log: self, start, rows: Vec::new() })
    }

    pub(super) fn finish(self, root: &Engine, public: &[i32], route: &RouteResult, hold: Option<usize>) -> R<Value> {
        let bids = Arc::into_inner(self.bids).ok_or("a worker still owns the bid log")?.into_inner().unwrap();
        let (winner, earlier) = bids.split_last().ok_or("no shared bid on the cold root")?;
        if route.exhaustive || winner.commands != route.commands || winner.rank.score != route.score
            || bids.iter().any(|b| b.commands.first().is_none_or(|c| !public.contains(&c.action)))
            || bids.windows(2).any(|p| p[0].rank >= p[1].rank || p[0].at_us > p[1].at_us) {
            return Err("bid log and actual returned terminal route disagree".into());
        }
        let found = choices(winner, earlier);
        let start = Instant::now();
        let _hold = AutoDeckHoldGuard::set(hold);
        let mut child = None;
        let mut commands = 0;
        let mut prompts = winner.commands.iter().map(|c| c.selects.len()).sum::<usize>();
        let rank = Guide::follow(root, &winner.commands, |b| {
            if commands == 1 && found.selected.is_some() { child = Some(b.clone()); }
            commands += 1;
        });
        if rank != Some(winner.rank) { return Err("winning bid failed its root rank check".into()); }
        if let Some(i) = found.selected {
            let other = &earlier[i];
            let child = child.as_ref().ok_or("paired bids have no shared child")?;
            for (from, line, expected) in [(root, &other.commands[..], other.rank),
                (child, &winner.commands[1..], winner.rank), (child, &other.commands[1..], other.rank)] {
                if Guide::follow(from, line, |_| ()) != Some(expected) { return Err("alternative pair failed strict repricing".into()); }
                commands += line.len();
                prompts += line.iter().map(|c| c.selects.len()).sum::<usize>();
            }
        }
        let verify_ms = start.elapsed().as_secs_f64() * 1000.0;
        let records: Vec<_> = bids.iter().map(|b| json!({"atUs":b.at_us,"lane":b.lane,"source":b.source,
            "rank":b.rank,"first":b.commands[0],"second":b.commands.get(1),"length":b.commands.len(),
            "prompts":b.commands.iter().map(|c| c.selects.len()).sum::<usize>()})).collect();
        Ok(json!({"records":records,"sameFirst":found.same,"differentSecond":found.different,"nearPrice":found.near,
            "laneTenExcursions":self.excursions.into_inner(),
            "selected":found.selected,"pair":found.selected.map(|i| json!({"winner":winner.commands,"alternative":earlier[i].commands})),
            "recordUs":bids.iter().map(|b| b.copy_ns).sum::<u64>() as f64 / 1000.0,
            "verifyCommands":commands,"verifyPrompts":prompts,"verifyMs":verify_ms}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn returning_to_the_same_price_by_repair_is_not_a_shared_reimport() {
        let b = super::super::tests::juice_root();
        let guide = |actions: &[i32]| Guide::replay(&b, &[-1, -2], actions.iter().map(|&action|
            RecordedCommand { action, selects: vec![] }).collect()).unwrap();
        let (high, low) = (guide(&[-2, -1]), guide(&[-1]));
        assert!(high.rank.score > low.rank.score);
        let log = Journal::default();
        let mut track = log.excursions(Instant::now(), 10).unwrap();
        track.accepted(4, 20, &high, &low);
        track.shared(4, 20, low.rank.score, high.rank.score);
        track.accepted(9, 32, &high, &low);
        track.accepted(11, 41, &low, &high);
        track.shared(12, 42, high.rank.score, high.rank.score);
        track.finish(12, 42, Some(&high));
        let seen = log.excursions.into_inner().unwrap();
        let first = seen[0].exit.as_ref().unwrap();
        let second = seen[1].exit.as_ref().unwrap();
        assert_eq!((first.reason, first.subsequent_trials, first.private_score, first.shared_score),
            ("shared", 0, low.rank.score, Some(high.rank.score)));
        assert_eq!((second.reason, second.subsequent_trials, second.subsequent_rollouts, second.private_score, second.shared_score),
            ("own-recovery", 2, 9, high.rank.score, None));
    }

    #[test]
    fn ordered_root_answers_limit_transfer_and_second_answers_can_distinguish_parents() {
        let bid = |score, first: &[usize], second: &[usize]| Bid { at_us: 0, lane: 0, source: "test", copy_ns: 0,
            rank: LineRank { score, ..LineRank::MIN }, commands: vec![
                RecordedCommand { action: 0, selects: vec![first.to_vec()] },
                RecordedCommand { action: 1, selects: vec![second.to_vec()] }] };
        let winner = bid(100, &[2,0], &[1,0]);
        let earlier = [bid(89, &[2,0], &[0]), bid(90, &[2,0], &[0,1]), bid(95, &[2,0], &[0,1]),
            bid(96, &[0,2], &[0,1]), bid(99, &[2,0], &[1,0])];
        let x = choices(&winner, &earlier);
        assert_eq!((x.same, x.different, x.near, x.selected), (4, 3, 2, Some(2)));
    }

    #[test]
    fn only_installed_bids_supply_two_strictly_priced_siblings_on_the_actual_child() {
        let mut b = super::super::tests::juice_root();
        for _ in 1..11 { b.drinks.push(Drink::new(data!("juice")).unwrap()); }
        let commands = |omit| (2..=12).filter(|&i| i != omit).map(|i| -i).chain([-1])
            .map(|action| RecordedCommand { action, selects: Vec::new() }).collect();
        let log = Journal::default();
        let slot = Mutex::new(None);
        {
            let _worker = log.enter(Instant::now(), 0);
            for omit in [3, 0, 3] {
                let g = Guide::replay(&b, &[-2], commands(omit)).unwrap();
                install(&slot, g.rank, "test", || Arc::new(g));
            }
        }
        let r = retire_elites([slot], [3], |_,_,_| {}).unwrap();
        let audit = log.finish(&b, &[-2], &r, None).unwrap();
        assert_eq!(audit["records"].as_array().unwrap().len(), 2);
        assert_eq!(audit["selected"], 0);
        assert_eq!(audit["pair"]["winner"][1]["action"], -3);
        assert_eq!(audit["pair"]["alternative"][1]["action"], -4);
        assert_eq!(audit["verifyCommands"], 12 + 11 + 11 + 10);
    }
}
