//! Cold phase-policy comparison on a certified simulated board, never a dependency of blind play.
//! The front is the ordinary native draw end, not a promise about the next move or a future shuffle.
use super::*;

// Phase action keys use time values 0..=2 at bit 57; Select keys have bit 63 set.
const REFUND_CONTEXT: u64 = 1 << 62;

#[derive(Clone, Copy, serde::Serialize)]
#[serde(rename_all = "camelCase")]
enum Mode { Phase, Front, Rear }

#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Seen { menus: u64, empty: u64, front: u64, rear: u64, different: u64 }

fn ends(b: &Engine) -> Option<(bool, bool)> {
    let first = *b.pools.deck.first()?;
    let a = b.master.form_refunds_play(b.card(first));
    let last = *b.pools.deck.last().unwrap();
    Some((a, if first == last { a } else { b.master.form_refunds_play(b.card(last)) }))
}

struct Marked { front: bool, seen: Seen }
impl RolloutPath for Marked {
    type Position = Engine;
    fn start(&mut self, root: &Engine) -> Engine { DirectPath.start(root) }
    fn board<'a>(&'a self, pos: &'a Engine) -> &'a Engine { pos }
    fn step(&mut self, b: &mut Engine, a: i32) -> R<Vec<Vec<usize>>> { DirectPath.step(b, a) }
    fn choose<const PHASE: bool>(&mut self, b: &mut Engine, menu: &mut Vec<i32>, filter: Option<&[i32]>,
        policy: &PolicyMap, prng: &mut u32, temp: f32, extra: &impl Fn(&Engine, i32) -> f32) -> Option<i32> {
        debug_assert!(PHASE);
        let has_card = action_menu(b, menu, filter);
        draw_action(menu, || {
            let mut ctx = move_context::<true>(b);
            self.seen.menus += 1;
            if let Some((front, rear)) = ends(b) {
                self.seen.front += u64::from(front);
                self.seen.rear += u64::from(rear);
                self.seen.different += u64::from(front != rear);
                let marked = if self.front { front } else { rear };
                if marked { ctx |= REFUND_CONTEXT; }
            } else { self.seen.empty += 1; }
            menu.iter().map(move |&a| (move_key(b, a, ctx), move_bias(b, a, has_card) + extra(b, a)))
        }, policy, prng, temp)
    }
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Arm {
    mode: Mode, first: i32, first_selects: Vec<Vec<usize>>, rank: [i32; 4], steps: u64, rollouts: u64,
    search_ms: f64, verify_commands: usize, verify_prompts: usize, seen: Option<Seen>,
}

pub fn measure(root: &Engine, public: &[i32], limit: u64, tape: u32, rotation: u8, hold: Option<usize>) -> R<[Arm; 3]> {
    if !(1..=32768).contains(&limit) { return Err("draw-context requires 1..=32768 commands per arm".into()); }
    let _hold = AutoDeckHoldGuard::set(hold);
    let legal = checked_menu(&mut root.clone(), public)?;
    let run = |mode| -> R<Arm> {
        reset_picks(tape);
        let start = Instant::now();
        let (out, seen) = match mode {
            Mode::Phase => (search_world_path::<true,1>(root, tape, StepCap(limit), 2, 10, 0.8, Some(&legal), None, &mut DirectPath), None),
            Mode::Front | Mode::Rear => {
                let mut path = Marked { front:matches!(mode, Mode::Front), seen:Seen::default() };
                let out = search_world_path::<true,1>(root, tape, StepCap(limit), 2, 10, 0.8, Some(&legal), None, &mut path);
                (out, Some(path.seen))
            }
        };
        let search_ms = start.elapsed().as_secs_f64() * 1000.;
        let (line, stats) = out;
        let r = line.rank;
        let c = line.commands.first().filter(|c| c.action == line.first_action && legal.contains(&c.action)).ok_or("missing legal first command")?;
        if stats.steps != limit || Guide::follow(root, &line.commands, |_| ()) != Some(r) { return Err("draw-context work or terminal witness differs".into()); }
        Ok(Arm { mode, first:c.action, first_selects:c.selects.clone(), rank:[r.score,r.drinks_remaining,r.stamina,r.neg_turn],
            steps:stats.steps, rollouts:stats.rollouts, search_ms, verify_commands:line.commands.len(),
            verify_prompts:line.commands.iter().map(|c| c.selects.len()).sum(), seen })
    };
    let mut order = [Mode::Phase, Mode::Front, Mode::Rear];
    order.rotate_left(usize::from(rotation % 3));
    Ok([run(order[0])?, run(order[1])?, run(order[2])?])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modeled_front_is_the_drawn_form_and_an_empty_deck_does_not_peek_at_recycling() {
        let mut t = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { t[name] = data!([]); }
        t["ProduceExamEffect"] = data!([{"id":"again","effectType":"ExamPlayableValueAdd","effectCount":1}]);
        t["ProduceCard"] = data!([{"id":"setup","upgradeCount":0},
            {"id":"setup","upgradeCount":1,"playEffects":[{"produceExamEffectId":"again"}]}]);
        let m = Master::from_pack(data!({"version":2,"rules":{"handLimit":5},"tables":t})).unwrap();
        let mut b = Engine::empty(Arc::new(m), &mut data!({}));
        let plain = b.add_card(data!({"id":"setup","upgradeCount":0}));
        let refund = b.add_card(data!({"id":"setup","upgradeCount":1}));
        b.pools.deck.extend([plain, refund]);
        assert_eq!(ends(&b), Some((false,true)));
        b.pools.deck.reverse();
        assert_eq!(ends(&b), Some((true,false)));
        b.draw(1, &Cell::Null).unwrap();
        assert_eq!(b.pools.hand.as_slice(), &[refund]);
        assert_eq!(ends(&b), Some((false,false)));
        b.pools.deck.clear();
        b.pools.grave.push(plain);
        assert_eq!(ends(&b), None);
    }
}
