//! Defer one expendable skill for a later *playable encounter*. A date on a
//! calendar cannot promise the card will actually be redrawn or affordable.
use super::*;

#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Work {
    nominations: u64,
    delayed_menus: u64,
    later_offers: u64,
    collection_menus: u64,
    played_initial: u64,
    played_on_offer: u64,
    lost_on_offer: u64,
    played_after_offer: u64,
    forced_plays: u64,
    retired_without_play: u64,
}

#[derive(Clone, Copy)]
struct Ticket { card: C, first: i32, offer: Option<i32> }

struct Reserve<'a, const COLLECT: bool> {
    root: &'a Engine, eligible: Vec<bool>, stream: u32, pick: u32,
    ticket: Option<Ticket>, nominated: bool, work: Work,
}

fn printed_lost(board: &Engine, cid: C) -> bool {
    let c = board.card(cid);
    let row = board.master.card(c.id(), c.upgrade_count());
    matches!(tail(s(&row["category"])), "ActiveSkill" | "MentalSkill") && tail(s(&row["playMovePositionType"])) == "Lost"
}

impl<'a, const COLLECT: bool> Reserve<'a, COLLECT> {
    fn new(root: &'a Engine, tape: u32) -> Self {
        let mut eligible = vec![false; root.cards.len()];
        for pool in [&root.pools.hand, &root.pools.deck, &root.pools.grave, &root.pools.hold] {
            for &cid in pool { eligible[cid] = true; }
        }
        for p in &root.played { eligible[p.card] = false; }
        Self { root, eligible, stream:(tape ^ 0x918b_d359).max(1), pick:0, ticket:None, nominated:false, work:Work::default() }
    }

    fn adjustment(&mut self, b: &Engine, actions: &[i32]) -> Option<(i32, f32)> {
        if !self.nominated && b.limit_turn - b.turn >= 2 && actions.iter().filter(|&&a| a >= 0).take(2).count() == 2 {
            let mut seen = 0;
            for &slot in actions.iter().filter(|&&a| a >= 0) {
                let c = b.pools.hand[slot as usize];
                if !self.eligible.get(c).copied().unwrap_or(false) || b.card(c).id() != self.root.card(c).id()
                    || !printed_lost(b,c) || b.played[self.root.played.len()..].iter().any(|p| p.card == c) { continue; }
                seen += 1;
                if index(&mut self.pick, seen) == 0 { self.ticket = Some(Ticket { card:c, first:b.turn, offer:None }); }
            }
            if self.ticket.is_some() { self.nominated = true; self.work.nominations += 1; }
        }
        let t = self.ticket.as_mut()?;
        let &slot = actions.iter().find(|&&a| a >= 0 && b.pools.hand[a as usize] == t.card)?;
        if !printed_lost(b,t.card) || b.card(t.card).id() != self.root.card(t.card).id() { self.ticket = None; return None; }
        if b.turn == t.first {
            if b.turn < b.limit_turn && actions.iter().any(|&a| a >= 0 && a != slot) {
                self.work.delayed_menus += 1;
                return Some((slot, -6.));
            }
        } else if b.turn > t.first {
            if t.offer.is_none() { self.work.later_offers += 1; t.offer = Some(b.turn); }
            if COLLECT && t.offer == Some(b.turn) && actions.len() > 1 {
                self.work.collection_menus += 1;
                return Some((slot, 3.));
            }
        }
        None
    }
}

impl<const COLLECT: bool> RolloutPath for Reserve<'_, COLLECT> {
    type Position = Engine;
    fn start(&mut self, root: &Engine) -> Engine {
        self.pick = sample_u32(&mut self.stream);
        self.ticket = None; self.nominated = false;
        DirectPath.start(root)
    }
    fn board<'a>(&self, b: &'a Engine) -> &'a Engine { b }
    fn choose<const PHASE: bool>(&mut self, b: &mut Engine, actions: &mut Vec<i32>, filter: Option<&[i32]>,
        policy: &PolicyMap, rng: &mut u32, inv_temp: f32, extra: &impl Fn(&Engine,i32)->f32) -> Option<i32> {
        let has_card = action_menu(b, actions, filter);
        let tilt = has_card.then(|| self.adjustment(b, actions)).flatten();
        let bias = |e: &Engine, a| extra(e, a) + tilt.filter(|&(slot,_)| slot == a).map_or(0., |(_,v)| v);
        draw_action(actions, || action_options::<PHASE>(b, actions, has_card, &bias), policy, rng, inv_temp)
    }
    fn step(&mut self, b: &mut Engine, a: i32) -> R<Vec<Vec<usize>>> {
        let before = b.played.len();
        let selects = DirectPath.step(b, a)?;
        if let Some(t) = self.ticket {
            if let Some(play) = b.played[before..].iter().find(|p| p.card == t.card) {
                if play.forced { self.work.forced_plays += 1; }
                else if play.turn == t.first { self.work.played_initial += 1; }
                else if t.offer == Some(play.turn) {
                    self.work.played_on_offer += 1;
                    self.work.lost_on_offer += u64::from(b.pools.lost.contains(&t.card));
                } else { self.work.played_after_offer += 1; }
                self.ticket = None;
            } else if b.pools.lost.contains(&t.card) || b.card(t.card).id() != self.root.card(t.card).id() {
                self.work.retired_without_play += 1; self.ticket = None;
            }
        }
        Ok(selects)
    }
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Arm {
    method: &'static str, first: i32, first_selects: Vec<Vec<usize>>, score: i32, transitions: u64, rollouts: u64,
    work: Work, search_ms: f64, verify_commands: usize, verify_prompts: usize,
}

pub fn measure(root: &Engine, public: &[i32], limit: u64, tape: u32, order: u8, hold: Option<usize>) -> R<Vec<Arm>> {
    if !(1..=32768).contains(&limit) { return Err("consumable-card needs 1..=32768 commands per arm".into()); }
    let _hold = AutoDeckHoldGuard::set(hold);
    let legal = checked_menu(&mut root.clone(), public)?;
    let mut arms = Vec::with_capacity(3);
    for i in 0..3 {
        reset_picks(tape);
        let start = Instant::now();
        let (method, (line, stats), work) = match (usize::from(order) + i) % 3 {
            0 => ("ordinary", fixed_fine(root, &legal, limit, tape, None), Work::default()),
            1 => {
                let mut p = Reserve::<false>::new(root,tape);
                ("pass-turn", fixed_fine_path(root,&legal,limit,tape,None,&mut p), p.work)
            }
            _ => {
                let mut p = Reserve::<true>::new(root,tape);
                ("pass-collect", fixed_fine_path(root,&legal,limit,tape,None,&mut p), p.work)
            }
        };
        let search_ms = start.elapsed().as_secs_f64()*1000.;
        let first = line.commands.first().filter(|c| c.action == line.first_action && legal.contains(&c.action))
            .ok_or("no public first command in consumable-card route")?;
        if stats.steps != limit || line.rank == LineRank::MIN || Guide::follow(root,&line.commands, |_| ()) != Some(line.rank) {
            return Err(format!("{method}: wrong work or invalid original-root terminal price"));
        }
        arms.push(Arm { method, first:first.action, first_selects:first.selects.clone(), score:line.rank.score,
            transitions:stats.steps, rollouts:stats.rollouts, work, search_ms, verify_commands:line.commands.len(),
            verify_prompts:line.commands.iter().map(|c| c.selects.len()).sum() });
    }
    Ok(arms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reservation_follows_the_actual_copy_not_a_twin_or_reused_slot() {
        let mut tables = data!({});
        for &n in crate::master_pack::REQUIRED_TABLES { tables[n] = data!([]); }
        tables["ProduceCard"] = data!([{"id":"once","category":"ProduceCardCategory_ActiveSkill","playMovePositionType":"ProduceCardMovePositionType_Lost"},
            {"id":"plain","category":"ProduceCardCategory_MentalSkill","playMovePositionType":"ProduceCardMovePositionType_Grave"}]);
        let m = Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap();
        let mut root = Engine::new(Arc::new(m), data!({"skipInitialTurnStart":true,"startTurn":1,"limitTurn":4,
            "stamina":20,"maxStamina":20,"initialHand":[{"id":"once"},{"id":"plain"}]})).unwrap();
        root.auto_end_turn = false;
        let c = root.pools.hand[0];
        let mut path = Reserve::<true>::new(&root,13); let mut b = path.start(&root);
        assert_eq!(path.adjustment(&b,&[0,-1]), None); // no other skill to play
        assert_eq!(path.adjustment(&b,&[0,1,-1]), Some((0,-6.)));
        let twin = b.add_card(data!({"id":"once"}));
        b.pools.hand[0] = twin; b.pools.grave.push(c); b.turn += 1;
        assert_eq!(path.adjustment(&b,&[0,1,-1]), None);
        b.pools.grave.pop(); b.pools.hand.push(c);
        assert_eq!(path.adjustment(&b,&[0,1,2,-1]), Some((2,3.)));
        b.pools.hand.swap(1,2);
        assert_eq!(path.adjustment(&b,&[0,1,2,-1]), Some((1,3.)));
        path.step(&mut b,1).unwrap();
        assert!(b.pools.lost.contains(&c) && !b.pools.lost.contains(&twin));
        assert_eq!((path.work.later_offers,path.work.played_on_offer,path.work.lost_on_offer),(1,1,1));
        assert_eq!(path.adjustment(&b,&[0,1,-1]), None);
    }
}
