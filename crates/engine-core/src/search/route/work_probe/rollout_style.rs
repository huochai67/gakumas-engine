//! Change only the correlation of an exploratory card preference across a playout.
//! Each arm keeps the sampled bias with its legal menu for the ordinary NRPA update.
use super::*;

const FACE: u64 = (1 << 50) - 1;

fn tilt(key: u64, salt: u64, phase: u64) -> f32 {
    // Reuse the already computed face bits, not the current physical hand slot.
    let mut h = (key & FACE) ^ salt ^ phase.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((h ^ (h >> 31)) >> 40) as f32 * (1.0 / 8_388_608.0) - 1.0
}

struct Style<const STICKY: bool> { stream: u32, ordinal: u32, menus: u64 }

impl<const STICKY: bool> Style<STICKY> {
    fn new(tape: u32) -> Self { Self { stream:(tape ^ 0xa5c6_3d87).max(1), ordinal:0, menus:0 } }

    fn salt(&mut self) -> u64 {
        self.menus += 1;
        // Address the menu inside this leaf; fresh menu #2 is not the next leaf's first salt.
        let salt = (u64::from(self.stream) << 32) ^ u64::from(self.ordinal).wrapping_mul(0xd6e8_feb8_6659_fd93);
        if !STICKY { self.ordinal += 1; }
        salt
    }
}

impl<const STICKY: bool> RolloutPath for Style<STICKY> {
    type Position = Engine;
    fn start(&mut self, root: &Engine) -> Engine {
        sample_u32(&mut self.stream);
        self.ordinal = 0;
        DirectPath.start(root)
    }
    fn board<'a>(&self, b: &'a Engine) -> &'a Engine { b }
    fn step(&mut self, b: &mut Engine, a: i32) -> R<Vec<Vec<usize>>> { DirectPath.step(b, a) }
    fn choose<const PHASE: bool>(&mut self, b: &mut Engine, actions: &mut Vec<i32>, filter: Option<&[i32]>,
        policy: &PolicyMap, prng: &mut u32, inv_temp: f32, extra: &impl Fn(&Engine, i32) -> f32) -> Option<i32> {
        let card = action_menu(b, actions, filter);
        if !card || actions.len() < 2 {
            return draw_action(actions, || action_options::<PHASE>(b,actions,card,extra), policy,prng,inv_temp);
        }
        let salt = self.salt();
        let phase = if b.limit_turn - b.turn <= 1 { 2 } else if b.turn <= b.limit_turn / 2 { 0 } else { 1 };
        let context = move_context::<PHASE>(b);
        draw_action(actions, || actions.iter().map(|&a| {
            let k = move_key(b, a, context);
            let offset = if a >= 0 { tilt(k,salt,phase) } else { 0.0 };
            (k, move_bias(b,a,card) + extra(b,a) + offset)
        }), policy,prng,inv_temp)
    }
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Arm {
    sticky: bool, first: i32, first_selects: Vec<Vec<usize>>, score: i32, transitions: u64, rollouts: u64,
    tilted_menus: u64, search_ms: f64, verify_commands: usize, verify_prompts: usize,
}

fn run<const STICKY: bool>(root: &Engine, legal: &[i32], limit: u64, tape: u32) -> R<Arm> {
    reset_picks(tape);
    let mut path = Style::<STICKY>::new(tape);
    let start = Instant::now();
    let (line, stats) = fixed_fine_path(root,legal,limit,tape,None,&mut path);
    let search_ms = start.elapsed().as_secs_f64()*1000.;
    let first = line.commands.first().filter(|c| c.action == line.first_action && legal.contains(&c.action)).ok_or("missing public first action")?;
    if stats.steps != limit || Guide::follow(root,&line.commands, |_| ()) != Some(line.rank) { return Err("style work or terminal replay differs".into()); }
    Ok(Arm { sticky:STICKY, first:first.action, first_selects:first.selects.clone(), score:line.rank.score, transitions:stats.steps,
        rollouts:stats.rollouts, tilted_menus:path.menus, search_ms, verify_commands:line.commands.len(),
        verify_prompts:line.commands.iter().map(|c| c.selects.len()).sum() })
}

pub fn measure(root: &Engine, public: &[i32], limit: u64, tape: u32, sticky_first: bool, hold: Option<usize>) -> R<[Arm; 2]> {
    if !(1..=32768).contains(&limit) { return Err("rollout-style needs 1..=32768 commands per arm".into()); }
    let _hold = AutoDeckHoldGuard::set(hold);
    let legal = checked_menu(&mut root.clone(),public)?;
    if sticky_first { Ok([run::<true>(root,&legal,limit,tape)?, run::<false>(root,&legal,limit,tape)?]) }
    else { Ok([run::<false>(root,&legal,limit,tape)?, run::<true>(root,&legal,limit,tape)?]) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn moving_an_identical_face_to_another_slot_preserves_only_its_within_leaf_style() {
        let mut b = score_drink_test_root();
        let a = b.add_card(data!({"id":"a"}));
        let twin = b.add_card(data!({"id":"a"}));
        b.pools.hand.extend([a,twin]);
        let k = move_code(&b,0);
        let mut stable = Style::<true>::new(19);
        let mut fresh = Style::<false>::new(19);
        let _ = (stable.start(&b),fresh.start(&b));
        let old = tilt(k,stable.salt(),0);
        assert_eq!(old,tilt(k,fresh.salt(),0));
        b.turn += 1; b.play_count += 1; b.pools.hand.swap(0,1);
        let next = move_code(&b,1);
        assert_ne!(next,k);
        assert_eq!(old,tilt(next,stable.salt(),0));
        assert_ne!(old,tilt(next,fresh.salt(),0));
        let _ = stable.start(&b);
        assert_ne!(old,tilt(next,stable.salt(),0));
    }
}
