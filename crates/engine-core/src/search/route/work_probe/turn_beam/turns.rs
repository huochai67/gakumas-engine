use super::*;

const COMMAND_LIMIT: usize = 120;

#[derive(Clone, Copy)]
pub(super) struct First {
    pub(super) action: i32,
    pub(super) outside: bool,
}

pub(super) struct Segment {
    pub(super) after: Engine,
    pub(super) commands: Vec<RecordedCommand>,
    pub(super) outside: bool,
}

#[derive(Default)]
pub(super) struct Generator {
    menu: Vec<i32>,
    ws: crate::nn::PolicyWorkspace,
}

fn physical_menu(b: &mut Engine, mask: Option<&[i32]>, menu: &mut Vec<i32>) -> Option<()> {
    if b.is_finished() || !legal_menu(b, menu).1 || !b.unsupported.is_empty() { return None; }
    if let Some(mask) = mask { menu.retain(|a| mask.contains(a)); }
    (!menu.is_empty()).then_some(())
}

// Only the first two ranks matter. Preserve native tie order (including signed zero)
// and keep every other physical command available, even when faces coincide.
fn place_leaders(menu: &mut [i32], bids: &[f32]) {
    let (mut a, mut b) = if bids[1] > bids[0] { (1, 0) } else { (0, 1) };
    for i in 2..bids.len() {
        if bids[i] > bids[a] { b = a; a = i; }
        else if bids[i] > bids[b] { b = i; }
    }
    menu.swap(0, a);
    menu.swap(1, if b == 0 { a } else { b });
}

fn first_four(menu: &mut [i32], wide: bool, mut tape: u32) -> [First; 4] {
    let mut picks = [First { action: menu[0], outside: false }; 4];
    if menu.len() == 1 { return picks; }
    let second = menu[1];
    if wide {
        // Partial Fisher-Yates: only three shuffled entries can be consumed.
        for i in 1..menu.len().min(4) {
            let j = i + index(&mut tape, menu.len() - i);
            menu.swap(i, j);
        }
        for (i, pick) in picks[1..].iter_mut().enumerate() {
            let action = menu[1 + i % (menu.len() - 1)];
            *pick = First { action, outside: action != second };
        }
    } else {
        picks[1].action = second;
        picks[3].action = second;
    }
    picks
}

fn draw(menu: &[i32], noisy: bool, wide: bool, tape: &mut u32) -> First {
    let rank = if menu.len() > 1 && noisy && index(tape, 6) == 0 {
        if wide && menu.len() > 2 { 1 + index(tape, menu.len() - 1) } else { 1 }
    } else { 0 };
    First { action: menu[rank], outside: rank >= 2 }
}

// A preselected first move seals exactly this turn. Otherwise continue all the way
// to terminal. The chooser sees only the current board; the simulator owns its RNG.
fn walk(start: &Engine, mut first: Option<First>, prefix_len: usize, tape: u32, until: Instant,
        stats: &mut SearchStats, mut choose: impl FnMut(&mut Engine) -> Option<First>) -> Option<Segment> {
    if prefix_len >= COMMAND_LIMIT || start.is_finished() || !start.unsupported.is_empty() || Instant::now() >= until { return None; }
    let seal = first.is_some();
    let mut b = DirectPath.start(start);
    let mut commands = Vec::with_capacity((COMMAND_LIMIT - prefix_len).min(if seal { 3 } else { 40 }));
    let mut outside = false;
    // The selector's stream is local to this proposal, independent of native game
    // RNG and of how many choices or prompts an earlier proposal happened to use.
    reset_picks(tape ^ 0x8c3c_010d);
    for _ in prefix_len..COMMAND_LIMIT {
        if Instant::now() >= until { return None; }
        let choice = first.take().or_else(|| choose(&mut b))?;
        if !b.unsupported.is_empty() || Instant::now() >= until { return None; }
        stats.steps += 1;
        b.step(choice.action).ok()?;
        if !b.unsupported.is_empty() { return None; }
        let selects = if std::mem::take(&mut b.select_fired) {
            PICKS.with_borrow_mut(|p| std::mem::take(&mut p.actual))
        } else { Vec::new() };
        commands.push(RecordedCommand { action: choice.action, selects });
        outside |= choice.outside;
        if b.is_finished() || (seal && b.turn != start.turn) {
            return (Instant::now() < until).then_some(Segment { after: b, commands, outside });
        }
    }
    None
}

impl Generator {
    fn rank(&mut self, b: &mut Engine, mask: Option<&[i32]>, nn: &NnGuidance<'_>) -> Option<()> {
        physical_menu(b, mask, &mut self.menu)?;
        if self.menu.len() > 1 {
            let bids = teacher_bids(nn, b, &self.menu, &mut self.ws)?;
            if !b.unsupported.is_empty() { return None; }
            place_leaders(&mut self.menu, bids);
        }
        Some(())
    }

    pub(super) fn openings(&mut self, b: &Engine, mask: Option<&[i32]>, nn: &NnGuidance<'_>, wide: bool, tape: u32) -> Option<[First; 4]> {
        self.rank(&mut DirectPath.start(b), mask, nn)?;
        Some(first_four(&mut self.menu, wide, tape))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn segment(&mut self, b: &Engine, first: First, wide: bool, tape: u32, prefix_len: usize,
                          nn: &NnGuidance<'_>, until: Instant, stats: &mut SearchStats) -> Option<Segment> {
        let mut moves = tape;
        walk(b, Some(first), prefix_len, tape, until, stats, |next| {
            self.rank(next, None, nn)?;
            Some(draw(&self.menu, true, wide, &mut moves))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish(&mut self, b: &Engine, mut mask: Option<&[i32]>, prefix_len: usize, tape: u32,
                         noisy: bool, nn: &NnGuidance<'_>, until: Instant, stats: &mut SearchStats) -> Option<BestLine> {
        stats.rollouts += 1;
        if prefix_len > COMMAND_LIMIT || !b.unsupported.is_empty() || Instant::now() >= until { return None; }
        let (rank, commands) = if b.is_finished() { (LineRank::of(b), Vec::new()) } else {
            let mut moves = tape;
            let tail = walk(b, None, prefix_len, tape, until, stats, |next| {
                self.rank(next, mask.take(), nn)?;
                Some(draw(&self.menu, noisy, false, &mut moves))
            })?;
            (LineRank::of(&tail.after), tail.commands)
        };
        (Instant::now() < until).then(|| BestLine { rank, first_action: commands.first().map_or(-1, |c| c.action),
            commands, seq: Default::default() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::route::tests::juice_root;

    #[test]
    fn wide_openings_cycle_only_other_physical_choices_with_their_true_rank() {
        let mut menu = [-2, -3, -4, -1];
        place_leaders(&mut menu, &[-0.0, 0.0, 3.0, -1.0]);
        assert_eq!(&menu[..2], &[-4, -2]);
        assert_eq!(first_four(&mut menu, false, 11).map(|f| f.action), [-4, -2, -4, -2]);
        for n in 1..=4 {
            let mut entries = menu;
            let choices = first_four(&mut entries[..n], true, 0x97af_283e);
            assert_eq!(choices[0].action, -4);
            for (i, c) in choices.iter().enumerate() {
                assert_eq!(c.outside, ![-4, -2].contains(&c.action));
                if i < n { assert!(!choices[..i].iter().any(|p| p.action == c.action)); }
            }
            if n == 3 { assert_eq!(choices[1].action, choices[3].action); }
        }
    }

    #[test]
    fn alternative_draw_reaches_every_rank_only_in_wide_segments() {
        let menu = [5, 2, -2, -1, -3];
        let mut seen = [false; 5];
        let mut schedule = 341;
        for _ in 0..1000 {
            let seed = sample_u32(&mut schedule);
            let (mut a, mut b) = (seed, seed);
            let wide = draw(&menu, true, true, &mut a);
            let narrow = draw(&menu, true, false, &mut b);
            let rank = menu.iter().position(|&c| c == wide.action).unwrap();
            seen[rank] = true;
            assert_eq!(wide.outside, rank >= 2);
            assert_eq!(narrow.action, menu[usize::from(rank != 0)]);
            assert!(!narrow.outside);
        }
        assert!(seen.iter().all(|&v| v));
    }

    #[test]
    fn masked_drink_segment_stops_at_real_turn_boundary_and_charges_prefix() {
        let mut root = juice_root();
        root.limit_turn = 2;
        let mut menu = Vec::new();
        physical_menu(&mut root, Some(&[-8, -2, -2]), &mut menu).unwrap();
        assert_eq!(menu, [-2]);
        let start = First { action: -2, outside: false };
        let end = First { action: -1, outside: false };
        let mut stats = SearchStats { steps: 0, rollouts: 0 };
        let until = Instant::now() + Duration::from_secs(5);
        let mut choose = |b: &mut Engine| {
            physical_menu(b, None, &mut menu)?;
            assert_eq!(menu, [-1]);
            Some(end)
        };
        assert!(walk(&root, Some(start), 119, 19, until, &mut stats, &mut choose).is_none());
        let s = walk(&root, Some(start), 117, 19, until, &mut stats, &mut choose).unwrap();
        assert_eq!(s.commands.iter().map(|c| c.action).collect::<Vec<_>>(), [-2, -1]);
        assert!(!s.outside && !s.after.is_finished());
        assert_ne!(s.after.turn, root.turn);
        let tail = walk(&s.after, None, 119, 21, until, &mut stats, choose).unwrap();
        assert!(tail.after.is_finished());
        assert_eq!((tail.commands.len(), stats.steps), (1, 4));
    }
}
