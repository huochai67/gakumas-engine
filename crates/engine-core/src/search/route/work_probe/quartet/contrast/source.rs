use super::*;

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Site {
    pub(super) pivot: usize,
    pub(super) turn: i32,
    pub(super) parent: i32,
    pub(super) narrow_second: i32,
    pub(super) full_first: i32,
    pub(super) full_advantage: f32,
    pub(super) narrow_gap: f32,
}

pub(super) struct Source {
    pub(super) guide: Guide,
    pub(super) sites: Vec<Site>,
    pub(super) contrast: Vec<usize>,
    pub(super) uncertain: Vec<usize>,
    pub(super) compact_calls: usize,
    pub(super) full_calls: usize,
}

// Both action codes come from this validated native menu. The caller borrows
// bids only until the next teacher call, retaining no activation vectors.
fn margin(menu: &[i32], bids: &[f32], top: i32, other: i32, floor: f32) -> R<f32> {
    let bid = |a| bids[menu.iter().position(|&code| code == a).unwrap()];
    let best = bid(top);
    let span = best - bids.iter().copied().fold(best, f32::min);
    let gap = (best - bid(other)) / span.max(floor);
    if !span.is_finite() || !gap.is_finite() { return Err("invalid normalized teacher margin".into()); }
    Ok(gap)
}

fn shortlist(sites: &[Site]) -> (Vec<usize>, Vec<usize>) {
    fn take(indices: impl Iterator<Item = usize>, k: usize, better: impl Fn(usize, usize) -> bool) -> Vec<usize> {
        let mut out = Vec::with_capacity(k);
        for i in indices {
            let at = out.iter().position(|&j| better(i, j)).unwrap_or(out.len());
            if at < k {
                if out.len() == k { out.pop(); }
                out.insert(at, i);
            }
        }
        out
    }
    // Input is chronological. Strict comparison preserves earlier sites on ties.
    let contrast = take((0..sites.len()).filter(|&i| sites[i].full_first != sites[i].parent && sites[i].full_advantage > 0.),
        4, |i, j| sites[i].full_advantage > sites[j].full_advantage);
    let uncertain = take(0..sites.len(), contrast.len(), |i, j| sites[i].narrow_gap < sites[j].narrow_gap);
    (contrast, uncertain)
}

pub(super) fn load(root: &Engine, legal: &[i32], tape: u32, id: usize, nn: &NnGuidance<'_>) -> R<Source> {
    reset_picks(tape);
    let mut b = DirectPath.start(root);
    let key = path_key(tape, id);
    let mut native = Vec::new();
    let mut ws = PolicyWorkspace::default();
    let mut commands = Vec::new();
    let mut sites = Vec::new();
    let (mut compact_calls, mut full_calls) = (0, 0);
    while !b.is_finished() && commands.len() < LIMIT {
        let pivot = commands.len();
        let menu = if pivot == 0 { legal } else {
            if !legal_menu(&mut b, &mut native).1 { return Err("incomplete parent menu".into()); }
            &native
        };
        let (draw, seed) = event(key, pivot);
        let action = match menu {
            [] => return Err("empty parent menu".into()),
            [only] => *only,
            _ => {
                compact_calls += 1;
                let bids = nn.net.probe_cascade_scores(nn.vocab, &mut b, menu, false, &mut ws)
                    .ok_or("missing narrow parent bids")?;
                let pair = price(menu, bids, &mut None)?;
                let parent = pick(id, draw, pair);
                // Only actual compact-#1 choices qualify; forced, two-option,
                // and late menus contribute neither sites nor full calls.
                if menu.len() >= 3 && b.limit_turn - b.turn >= 2 && parent == pair[0] {
                    let narrow_gap = margin(menu, bids, parent, pair[1], 0.05)?;
                    full_calls += 1;
                    let bids = nn.net.action_scores(nn.vocab, &mut b, menu, 1., 0.1, &mut ws);
                    let full_first = price(menu, bids, &mut None)?[0];
                    let full_advantage = margin(menu, bids, full_first, parent, 0.25)?;
                    sites.push(Site { pivot, turn: b.turn, parent, narrow_second: pair[1], full_first, full_advantage, narrow_gap });
                }
                parent
            }
        };
        if !b.unsupported.is_empty() { return Err("unsupported parent position".into()); }
        commands.push(live_command(&mut b, action, seed)?);
    }
    if !b.is_finished() { return Err("named parent exceeded native teacher horizon".into()); }
    let observed = LineRank::of(&b);
    drop(b);
    let guide = Guide::replay(root, legal, commands).filter(|g| g.rank == observed)
        .ok_or_else(|| format!("parent {id}: strict original-root terminal replay mismatch"))?;
    let (contrast, uncertain) = shortlist(&sites);
    Ok(Source { guide, sites, contrast, uncertain, compact_calls, full_calls })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nominations_use_positive_conflicts_and_uncertainty_uses_all_sites() {
        let sites: Vec<_> = [(0., 0.), (0.4, 0.7), (0.6, 0.5), (0.6, 0.5), (0.1, 0.2), (0.5, 0.8)]
            .into_iter().enumerate().map(|(i, (full_advantage, narrow_gap))| Site {
                pivot: i * 3, turn: 2, parent: 1, narrow_second: 2, full_first: 3, full_advantage, narrow_gap,
            }).collect();
        assert_eq!(shortlist(&sites), (vec![2, 3, 5, 1], vec![0, 4, 2, 3]));
        assert_eq!(shortlist(&sites[..1]), (vec![], vec![]));
    }
}
