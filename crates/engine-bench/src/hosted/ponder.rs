//! Dispatch the selected command immediately, with optional work on a
//! private successor. Only the next real observation can authorize the offer.
use crate::policy::open_plan::{PonderQuote, PonderRequest};
use engine_core::R;
use serde_json::Value;
use std::time::{Duration, Instant};

pub(super) struct StepReply {
    pub response: R<Value>,
    pub elapsed: Duration,
    pub overlap: Duration,
    pub search_ms: Option<f64>,
    pub quote: Option<PonderQuote>,
}

fn overlap(sent: Instant, received: Instant, start: Instant, end: Instant) -> Duration {
    end.min(received).saturating_duration_since(start.max(sent))
}

pub(super) fn send(request: PonderRequest, send: impl FnOnce() -> R<Value>) -> StepReply {
    let PonderRequest::Run(job) = request else {
        let sent = Instant::now();
        return StepReply {
            response: send(),
            elapsed: sent.elapsed(),
            overlap: Duration::ZERO,
            search_ms: None,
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
            overlap: overlap(sent, received, start, end),
            search_ms: Some(end.duration_since(start).as_secs_f64() * 1000.0),
            quote,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_search_cannot_spend_the_same_time_twice() {
        let ms = Duration::from_millis;
        let start = Instant::now();
        assert_eq!(overlap(start, start + ms(60), start + ms(5), start + ms(40)), ms(35));
        assert_eq!(overlap(start + ms(10), start + ms(60), start, start + ms(100)), ms(50));
        assert_eq!(overlap(start, start + ms(60), start + ms(70), start + ms(80)), Duration::ZERO);
    }

    #[test]
    fn a_plain_request_has_no_background_cost() {
        for request in [PonderRequest::Idle, PonderRequest::Skipped] {
            let result = send(request, || Ok(Value::Bool(true)));
            assert_eq!(result.response, Ok(Value::Bool(true)));
            assert!(result.overlap.is_zero() && result.quote.is_none());
            assert_eq!(result.search_ms, None);
        }
    }
}
