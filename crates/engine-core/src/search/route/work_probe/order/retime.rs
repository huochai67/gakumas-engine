//! Isolate a single change of drink timing on an already settled local route.
//! Other commands keep their original order, physical targets and actual turns.
use super::*;

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Move { from: usize, before: usize, from_turn: i32, to_turn: i32, slot: usize }

#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Prices {
    destinations: usize, crossed_charge: usize, prompt_suffix: usize, attempted_commands: usize,
    terminal: usize, equal: usize, improved: usize,
}

#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Counts { within: Prices, cross: Prices }

pub fn measure(root: &Engine, commands: Vec<RecordedCommand>, score: i32,
    mut settle: impl FnMut(&Move, i32, &[RecordedCommand], &[RecordedCommand]) -> R<()>) -> R<Counts> {
    let mut legal = Vec::new();
    legal_actions_into(&mut root.clone(), &mut legal);
    let g = Guide::replay(root, &legal, commands).filter(|g| g.rank.score == score)
        .ok_or("original commands did not reproduce the supplied terminal")?;
    let last_prompt = g.commands.iter().rposition(|c| !c.selects.is_empty());
    let n = g.commands.len();
    let mut counts = Counts::default();
    let mut tail = Vec::with_capacity(n);
    for (from, drink) in g.commands.iter().enumerate().filter(|(_,c)| c.action < -1) {
        'destination: for before in 0..n {
            if from == before || before == from + 1 { continue; }
            let from_turn = g.before[from].turn;
            let to_turn = g.before[before].turn;
            let p = if from_turn == to_turn { &mut counts.within } else { &mut counts.cross };
            p.destinations += 1;
            // The nth use of a physical slot stays its nth use, even for stacked identical drinks.
            let crossed = if before < from { before..from } else { from+1..before };
            if g.commands[crossed].iter().any(|c| c.action == drink.action) { p.crossed_charge += 1; continue; }
            let pivot = from.min(before);
            if last_prompt.is_some_and(|k| k >= pivot) { p.prompt_suffix += 1; continue; }
            let initial = &g.before[pivot];
            let mut b = initial.clone();
            tail.clear();
            let mut issue = |k: usize, turn: i32| {
                if b.is_finished() || b.turn != turn { return false; }
                let Some(action) = physical(&g.before[k], &b, g.commands[k].action, initial.cards.len()) else { return false; };
                if !playable(&mut b, action) || (pivot == 0 && tail.is_empty() && !legal.contains(&action)) { return false; }
                p.attempted_commands += 1;
                if b.step_with_selects(action, Vec::new()).is_err() || !b.unsupported.is_empty() { return false; }
                tail.push(RecordedCommand { action, selects: Vec::new() });
                true
            };
            for k in pivot..n {
                if k == before && !issue(from, to_turn) { continue 'destination; }
                if k != from && !issue(k, g.before[k].turn) { continue 'destination; }
            }
            if !b.is_finished() { continue; }
            p.terminal += 1;
            let price = b.score_of();
            if price == score { p.equal += 1; }
            if price > score {
                let mv = Move { from, before, from_turn, to_turn, slot: (-2_i64 - i64::from(drink.action)) as usize };
                settle(&mv, price, &g.commands[..pivot], &tail)?;
                p.improved += 1;
            }
        }
    }
    Ok(counts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holding_the_conversion_until_a_later_turn_can_really_pay() {
        let mut t = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { t[name] = data!([]); }
        t["ProduceDrink"] = data!([{"id":"convert","produceDrinkEffectIds":["pay"]},{"id":"block","produceDrinkEffectIds":["give"]}]);
        t["ProduceExamEffect"] = data!([{"id":"pay","effectType":"ExamLessonDependBlock","effectValue1":1000,"effectValue2":1000,"effectCount":1},
            {"id":"give","effectType":"ExamBlockFix","effectValue1":40,"effectCount":1}]);
        let m = Master::from_pack(data!({"version":2,"rules":{"fullPowerAutoEntry":10},"tables":t})).unwrap();
        let root = Engine::new(Arc::new(m), data!({"startTurn":1,"limitTurn":2,"skipInitialTurnStart":true,
            "stamina":20,"maxStamina":20,"drinks":["convert","block"]})).unwrap();
        let line = |actions: [i32;4]| actions.map(|action| RecordedCommand { action, selects:Vec::new() });
        let parent = line([-2,-1,-3,-1]);
        let original = replay_route_score(&root,&parent,None).unwrap();
        let delayed_price = replay_route_score(&root,&line([-1,-3,-2,-1]),None).unwrap();
        assert!(delayed_price > original);
        let mut delayed = false;
        let c = measure(&root,parent.into(),original,|m,price,head,tail| {
            if (m.from,m.before) == (0,3) {
                assert_eq!((m.from_turn,m.to_turn,m.slot),(1,2,0));
                assert!(head.is_empty());
                assert_eq!(tail.iter().map(|c| c.action).collect::<Vec<_>>(),[-1,-3,-2,-1]);
                assert_eq!(replay_route_score(&root,tail,None),Some(price));
                delayed = price == delayed_price;
            }
            Ok(())
        }).unwrap();
        assert!(delayed && c.cross.improved > 0);
        assert_eq!(c.within.improved,0);
    }
}
