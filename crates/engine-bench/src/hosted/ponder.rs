//! Dispatch the selected command immediately, with optional work on a
//! private successor. Only the next real observation can authorize the offer.
use crate::policy::open_plan::PonderJob;
use engine_core::{search::route::RouteResult, R};
use serde_json::Value;
use std::time::{Duration, Instant};

pub(super) struct StepReply {
    pub response: R<Value>,
    pub elapsed: Duration,
    pub overlap: Duration,
    pub search_ms: f64,
    pub quote: Option<(RouteResult, bool)>,
}

/// Time spent improving an already issued route while a response is in
/// flight. Report both clocks so overlap is charged once as computation.
#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct PonderLog {
    attempts: usize,
    pub(super) improved: usize,
    pub(super) pauses: usize,
    pub(super) skipped: usize,
    search_ms: f64,
    overlap_ms: f64,
    pub(super) rollouts: u64,
}

impl PonderLog {
    fn account(&mut self, sent: Instant, received: Instant, start: Instant, end: Instant) -> Duration {
        self.attempts += 1;
        let overlap = end.min(received).saturating_duration_since(start.max(sent));
        self.search_ms += end.duration_since(start).as_secs_f64() * 1000.0;
        self.overlap_ms += overlap.as_secs_f64() * 1000.0;
        overlap
    }

    pub(super) fn send(&mut self, job: Option<PonderJob>, send: impl FnOnce() -> R<Value>) -> StepReply {
        let Some(job) = job else {
            let sent = Instant::now();
            return StepReply {
                response: send(),
                elapsed: sent.elapsed(),
                overlap: Duration::ZERO,
                search_ms: 0.0,
                quote: None,
            };
        };
        std::thread::scope(|scope| {
            let worker = scope.spawn(move || {
                let start = Instant::now();
                let quote = job.run();
                (start, Instant::now(), quote)
            });
            let sent = Instant::now();
            let response = send();
            let received = Instant::now();
            let (start, end, quote) = worker.join().unwrap();
            StepReply {
                response,
                elapsed: received.duration_since(sent),
                overlap: self.account(sent, received, start, end),
                search_ms: end.duration_since(start).as_secs_f64() * 1000.0,
                quote,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_search_cannot_spend_the_same_time_twice() {
        let ms = Duration::from_millis;
        let start = Instant::now();
        let mut log = PonderLog::default();
        log.account(start, start + ms(60), start + ms(5), start + ms(40));
        log.account(start + ms(10), start + ms(60), start, start + ms(100));
        log.account(start, start + ms(60), start + ms(70), start + ms(80));
        assert_eq!(log.attempts, 3);
        assert_eq!((log.overlap_ms, log.search_ms), (85.0, 145.0));
    }

    #[test]
    fn a_plain_request_has_no_background_cost() {
        let mut log = PonderLog::default();
        let result = log.send(None, || Ok(Value::Bool(true)));
        assert_eq!(result.response, Ok(Value::Bool(true)));
        assert!(result.overlap.is_zero() && result.quote.is_none());
        assert_eq!(result.search_ms, 0.0);
        assert_eq!(log.attempts, 0);
    }
}
