//! Price a fixed intervention by ending every subsequent turn. This is one feasible
//! continuation, not a bound on better policies. The comparison search never sees it.
use super::*;

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Reference {
    score: i32,
    transitions: u64,
    rollouts: u64,
    verify_commands: usize,
}

pub struct Arm {
    pub action: i32,
    pub teacher: f32,
    pub immediate: i32,
    pub passive: i32,
    pub preview_commands: usize,
    pub references: Vec<Reference>,
}

pub struct Market {
    pub arms: Vec<Arm>,
    pub discovery_work: u64,
    pub reference_cap: u64,
    pub discovery_ms: f64,
    pub teacher_ms: f64,
}

struct Proposal {
    child: Engine,
    first: RecordedCommand,
    score: i32,
    commands: usize,
}

fn intervention(root: &Engine, action: i32) -> R<(Engine, RecordedCommand)> {
    // Separate planner streams, constant across all legal arms and reference tapes.
    let (mut child, selects) = belief::sample_intervention(root, action, 0x613c_a87f)
        .ok_or_else(|| format!("cannot execute intervention {action}"))?;
    if !child.unsupported.is_empty() { return Err(format!("unsupported intervention {action}")); }
    child.select_fired = false;
    Ok((child, RecordedCommand { action, selects }))
}

fn preview(root: &Engine, action: i32, cap: u64) -> R<Proposal> {
    if cap == 0 { return Err("no room for passive intervention and replay".into()); }
    let (child, first) = intervention(root, action)?;
    let mut pass = child.clone();
    let mut tail = Vec::with_capacity((pass.limit_turn - pass.turn + 1).clamp(0, 119) as usize);
    PICKS.with_borrow_mut(|p| { p.hint.clear(); p.actual.clear(); p.rng = 0x1d49_6a85; });
    pass.select_live = true;
    while !pass.is_finished() {
        if 1 + tail.len() as u64 >= cap.min(120) { return Err("passive continuation exceeded its command allowance".into()); }
        pass.step(-1)?;
        if !pass.unsupported.is_empty() { return Err("unsupported passive continuation".into()); }
        let selects = if pass.select_fired {
            pass.select_fired = false;
            PICKS.with_borrow_mut(|p| std::mem::take(&mut p.actual))
        } else { Vec::new() };
        tail.push(RecordedCommand { action: -1, selects });
    }
    let rank = LineRank::of(&pass);
    let mut commands = 0;
    if Guide::follow_while(root, std::iter::once(&first).chain(&tail), |_| { commands += 1; true }) != Some(rank) {
        return Err(format!("passive route {action} failed terminal replay"));
    }
    Ok(Proposal { child, first, score: rank.score, commands })
}

pub fn evaluate(root: &Engine, public: &[i32], limit: u64, tapes: impl ExactSizeIterator<Item = u32> + Clone,
                hosted_hold: Option<usize>, nn: &NnGuidance<'_>) -> R<Market> {
    if tapes.len() == 0 || limit == 0 { return Err("passive market needs reference tapes and a command allowance".into()); }
    let _guard = AutoDeckHoldGuard::set(hosted_hold);
    let start = Instant::now();
    let mut teacher_board = root.clone();
    let legal = checked_menu(&mut teacher_board, public)?;
    let teacher_start = Instant::now();
    let mut ws = crate::nn::PolicyWorkspace::default();
    let bids = teacher_bids(nn, &mut teacher_board, &legal, &mut ws).ok_or("non-finite teacher bid")?;
    let teacher_ms = teacher_start.elapsed().as_secs_f64() * 1000.0;
    let mut proposals = Vec::with_capacity(legal.len());
    let mut discovery_work = 0;
    for &a in &legal {
        let p = preview(root, a, (limit - discovery_work) / 2)?;
        discovery_work += 2 * p.commands as u64; // actual execution and strict replay, root included
        proposals.push(p);
    }
    let discovery_ms = start.elapsed().as_secs_f64() * 1000.0;
    let reference_cap = (limit - discovery_work) / legal.len() as u64;
    if reference_cap == 0 { return Err("passive market leaves no equal reference allowance".into()); }
    let mut arms = Vec::with_capacity(proposals.len());
    for (mut p, &teacher) in proposals.into_iter().zip(bids) {
        let immediate = p.child.score_of();
        let mut menu = Vec::new();
        if !p.child.is_finished() && !legal_menu(&mut p.child, &mut menu).1 { return Err("incomplete post-action menu".into()); }
        let mut references = Vec::with_capacity(tapes.len());
        for tape in tapes.clone() {
            let (line, stats) = fixed_gnrpa(&p.child, &menu, reference_cap, tape, false);
            let mut verify_commands = 0;
            if line.rank == LineRank::MIN || Guide::follow_while(root, std::iter::once(&p.first).chain(&line.commands),
                |_| { verify_commands += 1; true }) != Some(line.rank) { return Err(format!("missing verified reference for {}", p.first.action)); }
            references.push(Reference { score: line.rank.score, transitions: stats.steps, rollouts: stats.rollouts, verify_commands });
        }
        arms.push(Arm { action: p.first.action, teacher, immediate, passive: p.score, preview_commands: p.commands, references });
    }
    Ok(Market { arms, discovery_work, reference_cap, discovery_ms, teacher_ms })
}

pub struct ChildValue {
    pub action: i32,
    pub immediate: i32,
    pub terminal: bool,
    pub log_value: f32,
}

/// One forecast per AJ intervention, with no reference search or all-End rollout.
pub fn child_values(root: &Engine, public: &[i32], limit: u64, hosted_hold: Option<usize>, nn: &NnGuidance<'_>) -> R<Vec<ChildValue>> {
    let _guard = AutoDeckHoldGuard::set(hosted_hold);
    let legal = checked_menu(&mut root.clone(), public)?;
    if limit < legal.len() as u64 { return Err("child-value needs one command per distinct root action".into()); }
    let mut values = Vec::with_capacity(legal.len());
    let mut ws = crate::nn::PolicyWorkspace::default();
    let mut menu = Vec::new();
    for action in legal {
        let (mut child, _) = intervention(root, action)?;
        let terminal = child.is_finished();
        let immediate = child.score_of();
        let log_value = if terminal { (immediate.max(1) as f32).ln() } else {
            if !legal_menu(&mut child, &mut menu).1 { return Err("unsupported child menu".into()); }
            nn.net.public_log_value(nn.vocab, &mut child, &menu, &mut ws)
        };
        if !log_value.is_finite() { return Err("non-finite child value".into()); }
        values.push(ChildValue { action, immediate, terminal, log_value });
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn payable_review_can_outscore_immediate_points_without_another_play() {
        let mut t = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { t[name] = data!([]); }
        t["ProduceDrink"] = data!([{"id":"cash","produceDrinkEffectIds":["now"]},{"id":"income","produceDrinkEffectIds":["later"]}]);
        t["ProduceExamEffect"] = data!([{"id":"now","effectType":"ExamLesson","effectValue1":14,"effectCount":1},
            {"id":"later","effectType":"ExamReview","effectValue1":10,"effectCount":1}]);
        // With a zero entry threshold an empty test pack would enter Full Power for free on T2.
        let master = Master::from_pack(data!({"version":2,"rules":{"fullPowerAutoEntry":10},"tables":t})).unwrap();
        let mut root = Engine::empty(Arc::new(master), &mut data!({}));
        root.turn = 1; root.limit_turn = 3; root.stamina = 20; root.max_stamina = 20;
        for id in ["cash", "income"] { root.drinks.push(Drink::new(data!(id)).unwrap()); }
        let cash = preview(&root, -2, 4).unwrap(); let income = preview(&root, -3, 4).unwrap();
        assert!(cash.child.score_of() > income.child.score_of());
        assert!(income.score > cash.score);
        assert_eq!(income.commands, 4);
        assert!(preview(&root, -3, 3).is_err()); // no quote for the truncated payout
    }
}
