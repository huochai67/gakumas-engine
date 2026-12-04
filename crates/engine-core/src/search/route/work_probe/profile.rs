//! Time actual native decisions without changing the sampled path. Measure scans
//! on private snapshots after the search, never on the live rollout's board.
use super::*;

const STRIDE: u64 = 64;
const REPEATS: usize = 64;

#[derive(Default)]
struct Timed {
    starts: Duration,
    menus: Duration,
    draws: Duration,
    steps: Duration,
    plays: u64,
    snapshots: Vec<Engine>,
    #[cfg(feature = "native-profile")]
    native: crate::native_profile::Totals,
}

impl RolloutPath for Timed {
    type Position = Engine;
    fn start(&mut self, root: &Engine) -> Engine {
        let start = Instant::now();
        let b = DirectPath.start(root);
        self.starts += start.elapsed();
        b
    }
    fn board<'a>(&self, pos: &'a Engine) -> &'a Engine { pos }
    fn choose<const PHASE: bool>(&mut self, b: &mut Engine, actions: &mut Vec<i32>, filter: Option<&[i32]>,
        policy: &PolicyMap, rng: &mut u32, inv_temp: f32, extra: &impl Fn(&Engine, i32) -> f32) -> Option<i32> {
        let start = Instant::now();
        let has_card = action_menu(b, actions, filter);
        let ready = Instant::now();
        self.menus += ready - start;
        let a = draw_action(actions, || action_options::<PHASE>(b, actions, has_card, extra), policy, rng, inv_temp);
        self.draws += ready.elapsed();
        a
    }
    fn step(&mut self, b: &mut Engine, act: i32) -> R<Vec<Vec<usize>>> {
        if act >= 0 {
            if self.plays % STRIDE == 0 { self.snapshots.push(b.clone()); }
            self.plays += 1;
        }
        let start = Instant::now();
        #[cfg(feature = "native-profile")]
        let result = self.native.sample(STRIDE, || DirectPath.step(b, act));
        #[cfg(not(feature = "native-profile"))]
        let result = DirectPath.step(b, act);
        self.steps += start.elapsed();
        result
    }
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Sample {
    #[serde(skip)]
    pub first: i32,
    score: i32,
    transitions: u64,
    rollouts: u64,
    verify_commands: usize,
    control_ms: f64,
    profiled_ms: f64,
    start_ms: f64,
    menu_ms: f64,
    draw_ms: f64,
    native_step_ms: f64,
    plays: u64,
    snapshots: usize,
    small_clean_arenas: usize,
    large_arenas: usize,
    pool_entries: usize,
    stale_entries: usize,
    clean_sweeps: usize,
    clean_sweep_ms: f64,
    #[cfg(feature = "native-profile")]
    native_phases: Vec<crate::native_profile::Row>,
    #[cfg(feature = "form-profile")]
    form_lookups: crate::master::form_profile::Timing,
}

pub fn measure(root: &Engine, public: &[i32], limit: u64, tape: u32, profile_first: bool,
               hold: Option<usize>) -> R<Sample> {
    if !(1..=8192).contains(&limit) { return Err("step-profile takes 1..=8192 commands per arm".into()); }
    let _hold = AutoDeckHoldGuard::set(hold);
    let menu = checked_menu(&mut root.clone(), public)?;
    let reset = || PICKS.with_borrow_mut(|p| { p.actual.clear(); p.hint.clear(); p.rng = tape.max(1); });
    let mut timed = Timed::default();
    let mut profiled = || {
        reset();
        let begin = Instant::now();
        let (line, stats) = fixed_fine_path(root, &menu, limit, tape, None, &mut timed);
        (line, stats, begin.elapsed())
    };
    let control = || {
        reset();
        let begin = Instant::now();
        let (line, stats) = fixed_fine(root, &menu, limit, tape, None);
        (line, stats, begin.elapsed())
    };
    let ((base, a, plain), (line, b, watched)) = if profile_first {
        let out = profiled(); (control(), out)
    } else { (control(), profiled()) };
    if base.rank != line.rank || base.first_action != line.first_action || a.steps != b.steps || a.rollouts != b.rollouts
        || !base.seq.menus().eq(line.seq.menus()) || base.commands.len() != line.commands.len()
        || !base.commands.iter().zip(&line.commands).all(|(x, y)| x.action == y.action && x.selects == y.selects) {
        return Err("profiling changed native NRPA's witness, learning menus or work".into());
    }
    if !line.commands.first().is_some_and(|c| c.action == line.first_action && menu.contains(&c.action))
        || Guide::follow(root, &line.commands, |_| ()) != Some(line.rank) { return Err("profiled witness failed terminal replay".into()); }

    fn pools(b: &Engine) -> [&[C]; 5] { [&b.pools.hand, &b.pools.deck, &b.pools.grave, &b.pools.lost, &b.pools.hold] }
    let clean = |c: &Card| c.growth_key() == Some(i64::from(c.expected_growth_key()));
    let mut stale_entries = 0;
    let mut pool_entries = 0;
    let mut small_clean_arenas = 0;
    let mut large_arenas = 0;
    for state in &mut timed.snapshots {
        if state.cards.len() > 64 { large_arenas += 1; }
        else if state.cards.iter().all(|c| clean(c)) { small_clean_arenas += 1; }
        for pool in pools(state) {
            pool_entries += pool.len();
            stale_entries += pool.iter().filter(|&&i| !clean(state.card(i))).count();
        }
        state.arm_pooled_growth()?;
        if !pools(state).into_iter().flatten().all(|&i| clean(state.card(i))) { return Err("growth scan did not stabilize".into()); }
    }
    let begin = Instant::now();
    for _ in 0..REPEATS {
        for state in &mut timed.snapshots { std::hint::black_box(state).arm_pooled_growth()?; }
    }
    let ms = |d: Duration| d.as_secs_f64() * 1000.0;
    let clean_sweep_ms = ms(begin.elapsed());
    #[cfg(feature = "form-profile")]
    let form_lookups = root.master.time_form_trace(&timed.native.form_queries, timed.native.missing_forms, profile_first)?;
    Ok(Sample { first: line.first_action, score: line.rank.score, transitions: b.steps, rollouts: b.rollouts,
        verify_commands: line.commands.len(), control_ms: ms(plain), profiled_ms: ms(watched),
        start_ms: ms(timed.starts), menu_ms: ms(timed.menus), draw_ms: ms(timed.draws), native_step_ms: ms(timed.steps),
        plays: timed.plays, snapshots: timed.snapshots.len(), small_clean_arenas, large_arenas, pool_entries, stale_entries,
        #[cfg(feature = "native-profile")]
        native_phases: timed.native.report(),
        #[cfg(feature = "form-profile")]
        form_lookups,
        clean_sweeps: REPEATS * timed.snapshots.len(), clean_sweep_ms })
}
