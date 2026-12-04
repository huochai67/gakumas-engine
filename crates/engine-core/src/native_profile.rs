//! Optional, current-thread instrumentation for the fixed-work rollout probe.
//! Normal builds have no spans. Nested time belongs only to the active innermost scope.
use std::cell::RefCell;
use std::time::Instant;

#[derive(Clone, Copy, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum Phase {
    Other, Play, Boundary, Dispatch, Activate, Effect, CardFilter, Candidates, Trigger,
    Custom, Cost, GrownRoots, StatusRebuild, Deal, Move,
}
use Phase::*;
const PHASES: &[Phase] = &[Other, Play, Boundary, Dispatch, Activate, Effect, CardFilter, Candidates, Trigger,
    Custom, Cost, GrownRoots, StatusRebuild, Deal, Move];
const N: usize = PHASES.len();

#[derive(Default)]
pub(crate) struct Totals {
    commands: u64,
    calls: [u64; N],
    ns: [u64; N],
    #[cfg(feature = "form-profile")]
    pub(crate) form_queries: Vec<(usize, i32)>,
    #[cfg(feature = "form-profile")]
    pub(crate) missing_forms: u64,
}

struct Window {
    totals: Totals,
    phase: Phase,
    last: Instant,
}

impl Window {
    fn switch(&mut self, phase: Phase) -> Phase {
        let now = Instant::now();
        self.totals.ns[self.phase as usize] += (now - self.last).as_nanos() as u64;
        self.last = now;
        std::mem::replace(&mut self.phase, phase)
    }
}

thread_local! { static WINDOW: RefCell<Option<Window>> = const { RefCell::new(None) }; }

#[cfg(feature = "form-profile")]
#[inline]
pub(crate) fn form_request(index: Option<usize>, up: i32) {
    WINDOW.with_borrow_mut(|slot| {
        if let Some(w) = slot {
            if let Some(i) = index { w.totals.form_queries.push((i, up)); }
            else { w.totals.missing_forms += 1; }
        }
    });
}

pub(crate) struct Span(Phase);
#[inline]
pub(crate) fn enter(phase: Phase) -> Option<Span> {
    WINDOW.with_borrow_mut(|slot| {
        let w = slot.as_mut()?;
        let parent = w.switch(phase);
        w.totals.calls[phase as usize] += 1;
        Some(Span(parent))
    })
}
impl Drop for Span {
    fn drop(&mut self) { WINDOW.with_borrow_mut(|slot| { slot.as_mut().unwrap().switch(self.0); }); }
}

#[derive(serde::Serialize)]
pub(crate) struct Row { phase: Phase, calls: u64, ns: u64 }

struct Finish<'a>(&'a mut Totals);
impl Drop for Finish<'_> {
    fn drop(&mut self) {
        let mut w = WINDOW.with_borrow_mut(Option::take).unwrap();
        w.switch(Other);
        for i in 0..N {
            self.0.calls[i] += w.totals.calls[i];
            self.0.ns[i] += w.totals.ns[i];
        }
        #[cfg(feature = "form-profile")]
        {
            self.0.form_queries = w.totals.form_queries;
            self.0.missing_forms += w.totals.missing_forms;
        }
    }
}
impl Totals {
    pub(crate) fn sample<T>(&mut self, stride: u64, step: impl FnOnce() -> T) -> T {
        let take = self.commands % stride == 0;
        self.commands += 1;
        if !take { return step(); }
        WINDOW.with_borrow_mut(|slot| {
            assert!(slot.is_none(), "nested sampled engine command");
            let mut totals = Totals::default();
            #[cfg(feature = "form-profile")]
            { totals.form_queries = std::mem::take(&mut self.form_queries); }
            totals.calls[Other as usize] = 1;
            *slot = Some(Window { totals, phase: Other, last: Instant::now() });
        });
        let _close = Finish(self);
        step()
    }
    pub(crate) fn report(&self) -> Vec<Row> {
        PHASES.iter().map(|&phase| Row { phase, calls: self.calls[phase as usize], ns: self.ns[phase as usize] }).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nested_calls_belong_to_the_selected_command_only() {
        let mut totals = Totals::default();
        totals.sample(2, || { let _p = enter(Play); let _e = enter(Effect); let _r = enter(Effect); });
        totals.sample(2, || { let _b = enter(Boundary); });
        let res = totals.sample(2, || { let _p = enter(Play); Err::<(), _>("discarded command") });
        assert!(res.is_err() && enter(Play).is_none());
        assert_eq!(totals.calls[Other as usize], 2);
        assert_eq!(totals.calls[Play as usize], 2);
        assert_eq!(totals.calls[Effect as usize], 2);
        assert_eq!(totals.calls[Boundary as usize], 0);
    }
}
