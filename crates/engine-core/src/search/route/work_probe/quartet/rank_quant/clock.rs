//! Execute the selected precision policy; unlike the shadow audit, never run
//! an exact reference on menus awarded to the guarded integer teacher.
use super::*;

#[derive(Clone, Copy, Debug, serde::Serialize)]
#[serde(rename_all = "camelCase")]
enum Precision { Full, Guarded, RankAware, Blind }

impl Precision {
    fn exact(self, key: u64, ordinal: usize, rank: usize) -> bool {
        ordinal == 0 || match self {
            Self::Full => true, Self::Guarded => false,
            Self::RankAware => rank == 1, Self::Blind => blind_exact(key, ordinal),
        }
    }
}

#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Prices {
    root_menus: u64, first_draws: u64, runner_draws: u64,
    direct_first: u64, direct_runner: u64, quant_calls: u64, guard_deferred: u64,
    failed_inferences: u64,
}

#[derive(serde::Serialize)]
pub struct Arm {
    method: Precision,
    #[serde(flatten)] paid: serial::Paid,
    #[serde(flatten)] prices: Prices,
}

fn measure_arm(root: &Engine, public: &[i32], tape: u32, hold: Option<usize>,
               nn: &NnGuidance<'_>, method: Precision) -> R<Arm> {
    let start = Instant::now();
    let net = nn.net;
    let vocab = nn.vocab;
    if net.has_cascade() || net.has_actor_switch() || !net.has_adv_head || net.vocab_hash != vocab.vocab_hash
        || (net.n_cards, net.n_drinks, net.n_enchs) != (vocab.n_cards, vocab.n_drinks, vocab.n_enchs) {
        return Err("rank-quant needs a single teacher and its public vocabulary".into());
    }
    let mut prices = Prices::default();
    let paid = serial::run(start, root, public, tape, hold, |b, menu, key, ordinal, rank, ws| {
        let root = ordinal == 0;
        prices.root_menus += u64::from(root);
        prices.first_draws += u64::from(!root && rank == 0);
        prices.runner_draws += u64::from(!root && rank == 1);
        let actions = if method.exact(key, ordinal, rank) {
            prices.direct_first += u64::from(!root && rank == 0);
            prices.direct_runner += u64::from(!root && rank == 1);
            scalar(nn, b, menu, ws, &mut None).ok()
        } else {
            prices.quant_calls += 1;
            net.probe_rank_quant(vocab, b, menu, ws).map(|(pair, deferred)| {
                prices.guard_deferred += u64::from(deferred);
                pair
            })
        }.filter(|_| b.unsupported.is_empty());
        prices.failed_inferences += u64::from(actions.is_none());
        actions
    }).map_err(|e| format!("{method:?}: {e}"))?;
    if prices.failed_inferences != 0 { return Err(format!("{method:?}: {} rejected prices", prices.failed_inferences)); }
    Ok(Arm { method, paid, prices })
}

pub fn measure(root: &Engine, public: &[i32], tape: u32, order: u8, hold: Option<usize>, nn: &NnGuidance<'_>) -> R<Vec<Arm>> {
    let methods = [Precision::Full, Precision::Guarded, Precision::RankAware, Precision::Blind];
    (0..methods.len()).map(|i| measure_arm(root, public, tape, hold, nn, methods[(i + usize::from(order)) % methods.len()])).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_runner_allocation_is_not_the_blind_sixth_or_the_greedy_path() {
        let mut blind = [(0, 0); 2];
        for id in 0..128 {
            let key = path_key(43, id);
            for method in [Precision::Full, Precision::Guarded, Precision::RankAware, Precision::Blind] {
                assert!(method.exact(key, 0, 0) && method.exact(key, 0, 1));
            }
            for ordinal in 1..64 {
                let rank = requested_rank(id, event(key, ordinal).0);
                if id == 0 { assert_eq!(rank, 0); }
                assert_eq!(Precision::RankAware.exact(key, ordinal, rank), rank == 1);
                assert!(!Precision::Guarded.exact(key, ordinal, rank));
                let direct = Precision::Blind.exact(key, ordinal, rank);
                assert_eq!(direct, Precision::Blind.exact(key, ordinal, 1 - rank));
                blind[rank].0 += usize::from(direct); blind[rank].1 += 1;
            }
        }
        for (direct, total) in blind { assert!(direct > total / 9 && direct < total / 4); }
    }
}
