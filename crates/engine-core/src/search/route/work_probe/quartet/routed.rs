//! Equal-wall serial controls for the SHA-bound compact teacher. Only the price
//! of a physical menu changes; path identity, stepping and payment belong to DY.
use super::*;

#[derive(Clone, Copy, Debug, serde::Serialize)]
#[serde(rename_all = "lowercase")]
enum Method { Full, Narrow, Margin, Blind }

#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Prices {
    menus: u64, root_menus: u64, compact_calls: u64, full_calls: u64, failed_inferences: u64,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Arm {
    method: Method,
    #[serde(flatten)]
    paid: serial::Paid,
    #[serde(flatten)]
    prices: Prices,
}

// A third planner domain, not either half of DY's move/Select event. Address
// by command ordinal (forced commands included), never by number of paid bids,
// number of prompts, completion order, or how much of a prior path survived.
fn blind_defer(key: u64, ordinal: usize) -> bool {
    let addr = (key ^ 0xc923_6163_bac5_7a41).wrapping_add((ordinal as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    mix(addr) < (u64::MAX / 100) * 32
}

impl Prices {
    #[allow(clippy::too_many_arguments)]
    fn pair(&mut self, method: Method, nn: &NnGuidance<'_>, b: &mut Engine, menu: &[i32],
            key: u64, ordinal: usize, ws: &mut PolicyWorkspace) -> Option<[i32; 2]> {
        debug_assert!(menu.len() >= 2);
        self.menus += 1;
        // Only the cached masked opening is requested at command 0.
        self.root_menus += u64::from(ordinal == 0);
        let bids = match method {
            Method::Full => Some(nn.net.action_scores(nn.vocab, b, menu, 1.0, 0.1, ws)),
            Method::Margin => Some(nn.net.action_scores(nn.vocab, b, menu, 0.20, 0.02, ws)),
            Method::Narrow | Method::Blind => nn.net.probe_cascade_scores(nn.vocab, b, menu,
                matches!(method, Method::Blind) && blind_defer(key, ordinal), ws),
        };
        let ran = bids.is_some();
        let pair = bids.and_then(|bids| price(menu, bids, &mut None).ok())
            .filter(|_| b.unsupported.is_empty());
        // Account before stepping, even if the bids were invalid, or the clock
        // runs out before this command or path can be paid. None rejected the
        // forced probe before it ran a trunk. A deferral ran *both* trunks.
        match method {
            Method::Full => self.full_calls += 1,
            Method::Margin => {
                // DY supplies actual native card/drink codes. The native margin
                // bypasses compact if a physical hand ordinal doesn't fit u8.
                let encodable = b.pools.hand.len() <= usize::from(u8::MAX) + 1
                    || menu.iter().all(|&a| a <= i32::from(u8::MAX));
                self.compact_calls += u64::from(encodable);
                self.full_calls += u64::from(ws.used_teacher());
            }
            Method::Narrow | Method::Blind => {
                self.compact_calls += u64::from(ran);
                self.full_calls += u64::from(ws.used_teacher());
            }
        }
        self.failed_inferences += u64::from(pair.is_none());
        pair
    }
}

fn measure_arm(root: &Engine, public: &[i32], tape: u32, hold: Option<usize>,
               nn: &NnGuidance<'_>, method: Method) -> R<Arm> {
    let start = Instant::now();
    let net = nn.net;
    let vocab = nn.vocab;
    if !net.has_cascade() || net.has_actor_switch() || !net.has_adv_head || net.vocab_hash != vocab.vocab_hash
        || (net.n_cards, net.n_drinks, net.n_enchs) != (vocab.n_cards, vocab.n_drinks, vocab.n_enchs) {
        return Err("routed teacher needs the bound GKCT and matching public vocabulary".into());
    }
    let mut prices = Prices::default();
    let paid = serial::run(start, root, public, tape, hold, |b, menu, key, ordinal, _, ws|
        prices.pair(method, nn, b, menu, key, ordinal, ws)).map_err(|e| format!("{method:?}: {e}"))?;
    Ok(Arm { method, paid, prices })
}

pub fn measure(root: &Engine, public: &[i32], tape: u32, order: u8, hold: Option<usize>,
               nn: &NnGuidance<'_>) -> R<Vec<Arm>> {
    let methods = [Method::Full, Method::Narrow, Method::Margin, Method::Blind];
    let mut arms = Vec::with_capacity(methods.len());
    for j in 0..methods.len() {
        let method = methods[(usize::from(order) + j) % methods.len()];
        arms.push(measure_arm(root, public, tape, hold, nn, method)?);
    }
    Ok(arms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blind_price_is_addressed_separately_from_both_dy_draws() {
        // Look at coverage conditional on actually picking #2 vs #1, AND on
        // the independent Select stream. Reusing either event half directly
        // as the threshold draw would collapse some of these strata.
        let mut strata = [(0, 0); 4];
        for id in 1..513 {
            let key = path_key(27, id);
            for ordinal in 1..33 {
                let (draw, select) = event(key, ordinal);
                let bucket = 2 * usize::from(pick(id, draw, [2, 7]) == 7) + (select >> 31) as usize;
                strata[bucket].0 += i32::from(blind_defer(key, ordinal));
                strata[bucket].1 += 1;
            }
        }
        for (deferred, n) in strata {
            assert!(n > 1000 && 26 * n < 100 * deferred && 100 * deferred < 38 * n,
                "blind deferrals {deferred} / {n}");
        }
    }
}
