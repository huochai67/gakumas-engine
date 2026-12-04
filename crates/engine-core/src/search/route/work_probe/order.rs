//! Price one adjacent same-turn transposition at a time. No search, random repair,
//! equivalent-card substitution, or reuse of a score on a different board.
use super::*;
pub mod retime;
pub mod turn;

#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Counts {
    same_turn: usize,
    prompt_suffix: usize,
    both_executed: usize,
    terminal: usize,
    improved: usize,
    equal: usize,
    attempted_commands: usize,
}

fn physical(old: &Engine, b: &Engine, action: i32, known_cards: usize) -> Option<i32> {
    match action {
        -1 => Some(-1),
        a if a < -1 => {
            let slot = (-2_i64 - i64::from(a)) as usize;
            let d = b.drinks.get(slot)?;
            (d.uses > 0 && d.id() == old.drinks.get(slot)?.id()).then_some(a)
        }
        a => {
            let handle = old.pools.hand[a as usize]; // strictly replayed parent
            if handle >= known_cards || old.card(handle).id() != b.card(handle).id() { return None; }
            b.pools.hand.iter().position(|&h| h == handle).map(|slot| slot as i32)
        }
    }
}

/// Report a profitable change only after the consumer independently settles it.
/// The prefix passed to `settle` was not modified; the suffix has no Selects.
pub fn measure(root: &Engine, commands: Vec<RecordedCommand>, score: i32,
    mut settle: impl FnMut(usize, i32, &[RecordedCommand], &[RecordedCommand]) -> R<()>) -> R<Counts> {
    let mut legal = Vec::new();
    legal_actions_into(&mut root.clone(), &mut legal);
    let g = Guide::replay(root, &legal, commands).filter(|g| g.rank.score == score)
        .ok_or("original commands did not reproduce the supplied terminal")?;
    let n = g.commands.len();
    let last_select = g.commands.iter().rposition(|c| !c.selects.is_empty());
    let mut counts = Counts::default();
    let mut suffix = Vec::with_capacity(n);
    'pivot: for i in 0..n.saturating_sub(1) {
        if g.before[i].turn != g.before[i+1].turn || g.commands[i].action == -1 || g.commands[i+1].action == -1 { continue; }
        counts.same_turn += 1;
        if last_select.is_some_and(|k| i <= k) { counts.prompt_suffix += 1; continue; }
        let Some(first) = physical(&g.before[i+1], &g.before[i], g.commands[i+1].action, g.before[i].cards.len()) else { continue; };
        if first == g.commands[i].action || i == 0 && !legal.contains(&first) { continue; }
        let mut b = g.before[i].clone();
        suffix.clear();
        for pos in i..n {
            let k = if pos == i { i+1 } else if pos == i+1 { i } else { pos };
            if b.is_finished() || b.turn != g.before[k].turn { continue 'pivot; }
            let a = if pos == i { first } else {
                let Some(a) = physical(&g.before[k], &b, g.commands[k].action, g.before[i].cards.len()) else { continue 'pivot; };
                a
            };
            if !playable(&mut b, a) { continue 'pivot; }
            counts.attempted_commands += 1;
            if b.step_with_selects(a, Vec::new()).is_err() || !b.unsupported.is_empty() { continue 'pivot; }
            suffix.push(RecordedCommand { action:a, selects:Vec::new() });
            if pos == i+1 { counts.both_executed += 1; }
        }
        if !b.is_finished() { continue; }
        counts.terminal += 1;
        let new_score = b.score_of();
        if new_score > score {
            settle(i, new_score, &g.commands[..i], &suffix)?;
            counts.improved += 1;
        } else if score == new_score { counts.equal += 1; }
    }
    Ok(counts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_same_face_twin_or_new_handle_does_not_authorize_the_old_play() {
        let mut old = score_drink_test_root();
        let a = old.add_card(data!({"id":"same"}));
        let twin = old.add_card(data!({"id":"same"}));
        old.pools.hand.extend([a, twin]);
        let mut changed = old.clone();
        changed.pools.hand.remove(0);
        assert_eq!(physical(&old,&changed,0,old.cards.len()), None);
        assert_eq!(physical(&old,&changed,1,old.cards.len()), Some(0));
        assert_eq!(physical(&old,&changed,1,twin), None);
    }

    #[test]
    fn moving_block_before_its_conversion_changes_the_settled_score() {
        let mut t = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { t[name] = data!([]); }
        t["ProduceDrink"] = data!([{"id":"convert","produceDrinkEffectIds":["pay"]},{"id":"block","produceDrinkEffectIds":["give"]}]);
        t["ProduceExamEffect"] = data!([{"id":"pay","effectType":"ExamLessonDependBlock","effectValue1":1000,"effectValue2":1000,"effectCount":1},
            {"id":"give","effectType":"ExamBlockFix","effectValue1":40,"effectCount":1}]);
        let m = Master::from_pack(data!({"version":2,"rules":{},"tables":t})).unwrap();
        let root = Engine::new(Arc::new(m), data!({"startTurn":1,"limitTurn":1,"skipInitialTurnStart":true,
            "stamina":20,"maxStamina":20,"drinks":["convert","block"]})).unwrap();
        let line: Vec<_> = [-2,-3,-1].map(|a| RecordedCommand { action:a, selects:Vec::new() }).into();
        let original = replay_route_score(&root,&line,None).unwrap();
        let counts = measure(&root,line,original,|pivot,price,head,tail| {
            assert_eq!(pivot,0); assert!(head.is_empty());
            assert_eq!(tail.iter().map(|c| c.action).collect::<Vec<_>>(), [-3,-2,-1]);
            assert_eq!(replay_route_score(&root,tail,None),Some(price));
            assert!(price > original);
            Ok(())
        }).unwrap();
        assert_eq!((counts.improved, counts.terminal), (1,1));
    }
}
