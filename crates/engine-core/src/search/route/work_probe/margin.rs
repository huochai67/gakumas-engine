//! Vary only the noisy teacher's existing runner-up draw. The greedy teacher and
//! the full-budget NRPA student are unchanged; no terminal label is used at search time.
use super::*;

// Median top-two gap on the non-Core v10 training menus, in route::teacher_bids units
// (5x the stored GKAF base bids). Use the GKNet-v2 advantage head, not the value head.
const CLOSE_GAP: f32 = 0.063_268_32;

#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct MarginWork {
    menus: u32, close: u32, second: u32, uniform_on_visited: u32, changed_on_visited: u32,
}

impl MarginWork {
    fn choose(&mut self, draw: u32, gap: f32) -> bool {
        let close = gap <= CLOSE_GAP;
        let second = bucket(draw, if close { 4 } else { 12 }) == 0;
        let ordinary = bucket(draw, 6) == 0;
        self.menus += 1;
        self.close += u32::from(close);
        self.second += u32::from(second);
        self.uniform_on_visited += u32::from(ordinary);
        self.changed_on_visited += u32::from(second != ordinary);
        second
    }
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Sample { quote: shortlist::Quote, noisy: MarginWork, search_ms: f64, verify_ms: f64 }

pub fn measure(root: &Engine, public: &[i32], limit: u64, tape: u32, hold: Option<usize>, nn: &NnGuidance<'_>,
               conditional: bool) -> R<Sample> {
    if !nn.net.has_adv_head || limit == 0 { return Err("teacher-margin requires an advantage head and a positive command budget".into()); }
    let _hold = AutoDeckHoldGuard::set(hold);
    let legal = checked_menu(&mut root.clone(), public)?;
    let mut noisy = MarginWork::default();
    let begin = Instant::now();
    reset_picks(tape);
    let (line, stats) = if conditional {
        teacher_policy::search_with_noise(root, &legal, StepCap(limit), tape, nn, teacher_policy::Prior::Menu,
            |draw, gap| noisy.choose(draw, gap))
    } else {
        teacher_policy::search(root, &legal, StepCap(limit), tape, nn, teacher_policy::Prior::Menu)
    };
    let search_ms = begin.elapsed().as_secs_f64() * 1000.0;
    let check = Instant::now();
    let quote = shortlist::price(root, &legal, None, line, stats, limit, None)?;
    Ok(Sample { quote, noisy, search_ms, verify_ms: check.elapsed().as_secs_f64() * 1000.0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn close_menu_gets_extra_runner_up_draws_without_excluding_wide_challenges() {
        let mut w = MarginWork::default();
        assert!(w.choose(u32::MAX / 5, CLOSE_GAP)); // ordinary keeps the leader
        assert!(!w.choose(u32::MAX / 8, CLOSE_GAP.next_up())); // ordinary would challenge
        assert!(w.choose(u32::MAX / 16, 1.0)); // a clear teacher lead is never a veto
        assert_eq!((w.menus, w.close, w.second, w.uniform_on_visited, w.changed_on_visited), (3, 1, 2, 2, 2));
    }
}
