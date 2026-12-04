//! Bounded breadth-first one-turn rewrites on a strictly replayed parent. Only
//! the window is free: later original commands retain their physical targets and turns.
use super::*;

const CAP: usize = 192;
const DEPTH: usize = 8;

#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Tails {
    attempted: usize, attempted_commands: usize, nonidentical_terminals: usize,
    equal: usize, better: usize,
}

#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Counts {
    expansion_limit_per_turn: usize, depth_limit: usize, turns: usize, prompt_suffix: usize,
    expansion_commands: usize, control_only_first_commands: usize, first_siblings: usize,
    capped_turns: usize, depth_cutoffs: usize, deepest_attempt: usize, boundaries: usize,
    identity_boundaries: usize, shared_control_boundaries: usize,
    control: Tails, additional_rewrites: Tails, multi_edit_better: usize,
    best_control_score: i32, best_candidate_score: i32, best_any_one_edit_score: i32,
    multi_edit_beneficiary: bool,
}

// Negative native codes already identify a persistent drink slot or End. Card
// *handles*, not hand positions or master ids, distinguish physical plays.
fn target(b: &Engine, a: i32) -> i64 {
    if a < 0 { i64::from(a) } else { b.pools.hand[a as usize] as i64 }
}

fn admitted(pivot: &Engine, b: &Engine, a: i32) -> bool {
    if a == -1 { return true; }
    if a < -1 {
        let d = (-2_i64 - i64::from(a)) as usize;
        return pivot.drinks.get(d).is_some_and(|old| old.id() == b.drinks[d].id());
    }
    let h = b.pools.hand[a as usize];
    h < pivot.cards.len() && pivot.card(h).id() == b.card(h).id()
}

// At most one physical insertion, deletion or substitution (including edits
// away from the first command). A different length alone is not multi-edit.
fn one_edit(a: &[i64], b: &[i64]) -> bool {
    if a.len() == b.len() { return a.iter().zip(b).filter(|(x,y)| x != y).take(2).count() <= 1; }
    let (s,l) = if a.len() < b.len() { (a,b) } else { (b,a) };
    if l.len() != s.len()+1 { return false; }
    let i = s.iter().zip(l).position(|(x,y)| x != y).unwrap_or(s.len());
    s[i..] == l[i+1..]
}

#[derive(Clone, Copy, Default)]
struct Path { actions: [i32; DEPTH], targets: [i64; DEPTH] }
struct Node { b: Engine, path: Path, menu: Vec<i32> }

struct Best { score: i32, pivot: usize, suffix: Vec<RecordedCommand> }
impl Best {
    fn original(score: i32) -> Self { Self { score, pivot: 0, suffix: Vec::new() } }
}

struct Window<'a> { guide: &'a Guide, pivot: usize, end: usize }
impl Window<'_> {
    // `b` is after `actions`. Replay the rest, with no new Select or alias.
    fn price(&self, mut b: Engine, actions: &[i32], from: usize, work: &mut Tails,
             best: &mut Best, suffix: &mut Vec<RecordedCommand>) -> Option<i32> {
        work.attempted += 1;
        suffix.clear();
        suffix.extend(actions.iter().map(|&action| RecordedCommand { action, selects: Vec::new() }));
        let known = self.guide.before[self.pivot].cards.len();
        for k in from..self.guide.commands.len() {
            let old = &self.guide.before[k];
            if b.is_finished() || b.turn != old.turn { return None; }
            let a = physical(old,&b,self.guide.commands[k].action,known)?;
            if !playable(&mut b,a) { return None; }
            work.attempted_commands += 1;
            if b.step_with_selects(a,Vec::new()).is_err() || !b.unsupported.is_empty() { return None; }
            suffix.push(RecordedCommand { action:a, selects:Vec::new() });
        }
        if !b.is_finished() { return None; }
        let price = b.score_of();
        work.nonidentical_terminals += 1;
        work.better += usize::from(price > self.guide.rank.score);
        work.equal += usize::from(price == self.guide.rank.score);
        if price > best.score {
            best.score = price;
            best.pivot = self.pivot;
            best.suffix.clone_from(suffix);
        }
        Some(price)
    }
}

pub fn measure(root: &Engine, public: &[i32], commands: Vec<RecordedCommand>, score: i32,
    mut settle: impl FnMut(&str, usize, i32, &[RecordedCommand], &[RecordedCommand]) -> R<()>) -> R<Counts> {
    let legal = checked_menu(&mut root.clone(),public)?;
    let g = Guide::replay(root,&legal,commands).filter(|g| g.rank.score == score)
        .ok_or("original commands did not reproduce the supplied terminal")?;
    let last_select = g.commands.iter().rposition(|c| !c.selects.is_empty());
    let targets: Vec<_> = g.before.iter().zip(&g.commands).map(|(b,c)| target(b,c.action)).collect();
    let mut c = Counts { expansion_limit_per_turn:CAP, depth_limit:DEPTH, best_any_one_edit_score:score, ..Default::default() };
    let mut control = Best::original(score);
    let mut extra = Best::original(score);
    let mut suffix = Vec::with_capacity(g.commands.len()+DEPTH);
    let mut end = 0;
    while end < g.commands.len() {
        let pivot = end;
        let start = &g.before[pivot];
        while end < g.commands.len() && g.before[end].turn == start.turn { end += 1; }
        c.turns += 1;
        if last_select.is_some_and(|s| pivot <= s) { c.prompt_suffix += 1; continue; }
        let w = Window { guide:&g, pivot, end };
        let original = &targets[pivot..end];
        let mut b = start.clone();
        let mut menu = Vec::new();
        if !legal_menu(&mut b,&mut menu).1 { continue; }
        if pivot == 0 { menu.retain(|a| legal.contains(a)); }
        let mut layer = vec![Node { b, path:Path::default(), menu }];
        let mut spent = 0;
        let mut capped = false;
        'search: for depth in 1..=DEPTH {
            let mut next = Vec::new();
            // Round robin across parents within each depth rather than spending
            // the last layer's entire allowance on one wide hand.
            for sibling in 0..layer.iter().map(|n| n.menu.len()).max().unwrap_or(0) {
                for n in &layer {
                    let Some(&a) = n.menu.get(sibling) else { continue; };
                    let expand = spent < CAP;
                    if !expand {
                        capped = true;
                        if depth != 1 { break 'search; }
                        // Even a very wide root must run every control sibling.
                        c.control_only_first_commands += 1;
                    } else { spent += 1; c.expansion_commands += 1; }
                    if depth == 1 { c.first_siblings += 1; }
                    c.deepest_attempt = c.deepest_attempt.max(depth);
                    let mut b = n.b.clone();
                    if b.step_with_selects(a,Vec::new()).is_err() || !b.unsupported.is_empty() { continue; }
                    let mut path = n.path;
                    path.actions[depth-1] = a;
                    path.targets[depth-1] = target(&n.b,a);
                    let physical_path = &path.targets[..depth];
                    let actions = &path.actions[..depth];
                    let boundary = b.is_finished() || b.turn != start.turn;
                    if depth == 1 && physical_path[0] != original[0] {
                        if let Some(price) = w.price(b.clone(),actions,pivot+1,&mut c.control,&mut control,&mut suffix) {
                            c.best_any_one_edit_score = c.best_any_one_edit_score.max(price);
                        }
                    }
                    if !expand { continue; }
                    if boundary {
                        c.boundaries += 1;
                        if physical_path == original { c.identity_boundaries += 1; continue; }
                        if physical_path.len() == original.len() && physical_path[1..] == original[1..] {
                            c.shared_control_boundaries += 1; continue;
                        }
                        if let Some(price) = w.price(b,actions,w.end,&mut c.additional_rewrites,&mut extra,&mut suffix) {
                            if one_edit(physical_path,original) { c.best_any_one_edit_score = c.best_any_one_edit_score.max(price); }
                            else if price > score { c.multi_edit_better += 1; }
                        }
                    } else if depth == DEPTH { c.depth_cutoffs += 1; }
                    else {
                        let mut menu = Vec::new();
                        if legal_menu(&mut b,&mut menu).1 {
                            menu.retain(|&a| admitted(start,&b,a));
                            if !menu.is_empty() { next.push(Node { b,path,menu }); }
                        }
                    }
                }
            }
            if next.is_empty() { break; }
            layer = next;
        }
        c.capped_turns += usize::from(capped);
    }
    c.best_control_score = control.score;
    c.best_candidate_score = control.score.max(extra.score);
    c.multi_edit_beneficiary = c.best_candidate_score > c.best_any_one_edit_score;
    if control.score > score {
        let arm = if control.score >= extra.score { "controlAndCandidate" } else { "control" };
        settle(arm,control.pivot,control.score,&g.commands[..control.pivot],&control.suffix)?;
    }
    if extra.score > control.score {
        settle("candidate",extra.pivot,extra.score,&g.commands[..extra.pivot],&extra.suffix)?;
    }
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swapping_two_physical_drinks_beats_every_single_edit() {
        let mut t = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { t[name] = data!([]); }
        t["ProduceDrink"] = data!([{"id":"convert","produceDrinkEffectIds":["pay"]},{"id":"block","produceDrinkEffectIds":["give"]}]);
        t["ProduceExamEffect"] = data!([{"id":"pay","effectType":"ExamLessonDependBlock","effectValue1":1000,"effectValue2":1000,"effectCount":1},
            {"id":"give","effectType":"ExamBlockFix","effectValue1":40,"effectCount":1}]);
        let m = Master::from_pack(data!({"version":2,"rules":{},"tables":t})).unwrap();
        let root = Engine::new(Arc::new(m),data!({"startTurn":1,"limitTurn":1,"skipInitialTurnStart":true,
            "stamina":20,"maxStamina":20,"drinks":["convert","block"]})).unwrap();
        let line = [-2,-3,-1].map(|action| RecordedCommand { action,selects:Vec::new() });
        let score = replay_route_score(&root,&line,None).unwrap();
        let c = measure(&root,&[-1,-2,-3],line.into(),score,|arm,pivot,price,head,tail| {
            assert_eq!((arm,pivot),("candidate",0)); assert!(head.is_empty());
            assert_eq!(tail.iter().map(|c| c.action).collect::<Vec<_>>(),[-3,-2,-1]);
            assert_eq!(replay_route_score(&root,tail,None),Some(price)); Ok(())
        }).unwrap();
        assert!(c.multi_edit_beneficiary && c.best_candidate_score > score);
        assert_eq!(c.best_control_score,score);
        assert_eq!(c.best_any_one_edit_score,score);
    }

    #[test]
    fn allocations_after_pivot_cannot_authorize_a_new_play_or_a_rebound_tail() {
        let pivot = score_drink_test_root();
        let mut old = pivot.clone();
        let mut new = pivot.clone();
        let h = old.add_card(data!({"id":"same"}));
        let alias = new.add_card(data!({"id":"same"}));
        old.pools.hand.push(h); new.pools.hand.push(alias);
        assert_eq!(h,alias);
        assert!(!admitted(&pivot,&new,0));
        assert_eq!(physical(&old,&new,0,pivot.cards.len()),None);
    }
}
