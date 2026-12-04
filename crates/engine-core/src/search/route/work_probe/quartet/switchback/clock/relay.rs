use super::*;

pub(super) struct Winner {
    pub(super) origin: usize,
    pub(super) rank: LineRank,
    pub(super) commands: Vec<RecordedCommand>,
    pub(super) stats: Stats,
}

#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Stats {
    pub(super) offers: usize,
    pub(super) paid: usize,
    pub(super) exhausted: bool,
    pub(super) accepted: [usize; 2],
    pub(super) work: Work,
}

struct Lane {
    source: Guide,
    // One-switch alone keeps searching the original founder after a gain.
    single: Option<(LineRank, Vec<RecordedCommand>)>,
    policies: [Policy; 2],
    donor: usize,
    next: usize,
}

impl Lane {
    fn new(source: Guide, policies: [Policy; 2]) -> Self {
        Self { source, single: None, policies, donor: 1, next: 1 }
    }

    fn rank(&self) -> LineRank { self.single.as_ref().map_or(self.source.rank, |(r, _)| *r) }

    fn boundary(&mut self) -> Option<usize> {
        let before = &self.source.before;
        while self.next < before.len() {
            let pivot = self.next;
            self.next += 1;
            if before[pivot].turn > before[pivot - 1].turn { return Some(pivot); }
        }
        None
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run(root: &Engine, legal: &[i32], tape: u32, policies: [Policy; 2], founders: [Guide; 2],
                  nn: &NnGuidance<'_>, mode: Sweep, until: Instant) -> R<Winner> {
    let [full, narrow] = founders;
    let mut lanes = [Lane::new(full, mode.pair(policies, 0)), Lane::new(narrow, mode.pair(policies, 1))];
    let mut playout = Playout::default();
    let mut stats = Stats::default();
    let recurrent = mode != Sweep::OneSwitch;
    'sweep: loop {
        let mut any = false;
        for (origin, lane) in lanes.iter_mut().enumerate() {
            if Instant::now() >= until { break 'sweep; }
            let Some(pivot) = lane.boundary() else { continue; };
            if Instant::now() >= until { break 'sweep; }
            any = true;
            stats.offers += 1;
            let incumbent = lane.rank();
            let bid = playout.quote_until(root, legal, nn, tape, Some((&lane.source, pivot)), lane.policies[lane.donor],
                                          Some(incumbent), recurrent, Some(until))?;
            stats.work += bid.work;
            let Some(rank) = bid.rank else { continue; };
            if (rank.score > incumbent.score) != bid.improved.is_some() {
                return Err("paid switch bid and replayed improvement disagree".into());
            }
            if let Some((commands, before)) = bid.improved {
                if recurrent {
                    // Cleanup can cost more than installing the new vectors. Keep
                    // the previous verified commands until the clock admits it.
                    drop(std::mem::take(&mut lane.source.before));
                    if Instant::now() >= until { break 'sweep; }
                    lane.source = Guide { rank, commands, before };
                    lane.donor ^= 1;
                    stats.accepted[origin] += 1;
                } else {
                    if Instant::now() >= until { break 'sweep; }
                    lane.single = Some((rank, commands));
                    stats.accepted[origin] = 1;
                }
            }
            stats.paid += 1;
            // lane.next is pivot + 1, not the next boundary on the old line.
        }
        if !any { stats.exhausted = Instant::now() < until; break; }
    }
    let [full, narrow] = lanes;
    let (origin, winner) = if narrow.rank().score > full.rank().score { (1, narrow) } else { (0, full) };
    let (rank, commands) = winner.single.unwrap_or((winner.source.rank, winner.source.commands));
    Ok(Winner { origin, rank, commands, stats })
}
