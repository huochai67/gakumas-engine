//! A rollout prior, not a legality rule: on the last credit a play that returns a
//! credit can leave another card playable. Its stamina/status costs are still real.
use super::*;

#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RefundWork {
    forks: u64,
    selected: u64,
    kept_turn: u64,
}

#[derive(Default)]
struct LastCredit {
    marked: Vec<bool>, // indexed by actual hand slot, never by policy key
    issued_turn: Option<i32>,
    counts: RefundWork,
}

impl LastCredit {
    fn mixed(&mut self, b: &Engine, actions: &[i32]) -> bool {
        if b.remaining_plays() != 1 || actions.iter().filter(|&&a| a >= 0).nth(1).is_none() { return false; }
        self.marked.clear();
        self.marked.resize(b.pools.hand.len(), false);
        let (mut refund, mut other) = (false, false);
        for &a in actions.iter().filter(|&&a| a >= 0) {
            let Some(&cid) = b.pools.hand.get(a as usize) else { continue; };
            let yes = b.master.form_refunds_play(b.card(cid));
            self.marked[a as usize] = yes;
            refund |= yes;
            other |= !yes;
        }
        refund && other
    }

    fn marked(&self, a: i32) -> bool { a >= 0 && self.marked.get(a as usize) == Some(&true) }
}

impl RolloutPath for LastCredit {
    type Position = Engine;
    fn start(&mut self, root: &Engine) -> Engine { DirectPath.start(root) }
    fn board<'a>(&'a self, pos: &'a Engine) -> &'a Engine { pos }
    fn choose<const PHASE: bool>(&mut self, b: &mut Engine, actions: &mut Vec<i32>, filter: Option<&[i32]>,
        policy: &PolicyMap, prng: &mut u32, inv_temp: f32, extra: &impl Fn(&Engine, i32) -> f32) -> Option<i32> {
        self.issued_turn = None;
        let has_card = action_menu(b, actions, filter);
        if !has_card || !self.mixed(b, actions) {
            return draw_action(actions, || action_options::<PHASE>(b, actions, has_card, extra), policy, prng, inv_temp);
        }
        self.counts.forks += 1;
        let chosen = draw_action(actions, || action_options::<PHASE>(b, actions, has_card, extra).zip(actions.iter())
            .map(|((key, bias), &a)| (key, if self.marked(a) { bias + 1.0 } else { bias })), policy, prng, inv_temp)?;
        if self.marked(chosen) { self.counts.selected += 1; self.issued_turn = Some(b.turn); }
        Some(chosen)
    }
    fn step(&mut self, b: &mut Engine, act: i32) -> R<Vec<Vec<usize>>> {
        let picks = DirectPath.step(b, act)?;
        if self.issued_turn == Some(b.turn) && !b.is_finished() && b.remaining_plays() > 0 { self.counts.kept_turn += 1; }
        Ok(picks)
    }
}

pub(super) fn run(root: &Engine, legal: &[i32], cap: u64, tape: u32) -> (BestLine, SearchStats, RefundWork) {
    let mut path = LastCredit::default();
    let (line, stats) = fixed_fine_path(root, legal, cap, tape, None, &mut path);
    (line, stats, path.counts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_legal_recurring_refund_can_preserve_the_last_play() {
        let mut t = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { t[name] = data!([]); }
        t["ProduceExamEffect"] = data!([{"id":"again","effectType":"ExamPlayableValueAdd","effectCount":1},
            {"id":"score","effectType":"ExamLesson","effectValue1":10,"effectCount":1}]);
        t["ProduceCard"] = data!([{"id":"setup","upgradeCount":0,"playEffects":[{"produceExamEffectId":"score"}]},
            {"id":"setup","upgradeCount":1,"playEffects":[{"produceExamEffectId":"again"},{"produceExamEffectId":"score"}]},
            {"id":"gated","upgradeCount":0,"playEffects":[{"produceExamEffectId":"again","produceExamTriggerId":"conditional"}]},
            {"id":"once","upgradeCount":0,"playEffects":[{"produceExamEffectId":"again","isOncePlayEffect":true}]}]);
        let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{"fullPowerAutoEntry":10,"handLimit":5},"tables":t})).unwrap());
        let mut root = Engine::empty(master, &mut data!({}));
        root.turn = 1; root.limit_turn = 1; root.play_per_turn = 1; root.stamina = 20; root.max_stamina = 20;
        for (id, up) in [("setup",0), ("setup",1), ("gated",0), ("once",0)] {
            let c = root.add_card(data!({"id":id,"upgradeCount":up})); root.pools.hand.push(c);
        }
        let mut path = LastCredit::default();
        assert!(!path.mixed(&root, &[0, 2, 3, -1]));
        assert!(path.mixed(&root, &[0, 1, -1]));
        assert!(path.marked(1) && !path.marked(0));
        root.pools.hand.truncate(2);
        let (line, _, counts) = run(&root, &[0, 1, -1], 64, 19);
        let (masked, _, denied) = run(&root, &[0, -1], 64, 19);
        assert_eq!((line.first_action, masked.first_action), (1, 0));
        assert!(counts.kept_turn > 0 && denied.forks == 0 && line.rank.score > masked.rank.score);
        assert_eq!(Guide::follow(&root, &line.commands, |_| {}), Some(line.rank));
    }
}
