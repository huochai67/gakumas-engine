//! Calibration only. The direct arm is given the answer to each lookup; it
//! measures the opportunity before implementing any real binding on a card.
use super::*;
use std::{hint::black_box, time::Instant};

const PASSES: usize = 64;

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Timing {
    hits: usize, misses: u64, upgrade_fallbacks: usize, passes_per_arm: usize, named_ms: f64, bound_ms: f64,
}

impl Master {
    pub(crate) fn time_form_trace(&self, hits: &[(usize, i32)], misses: u64, bound_first: bool) -> R<Timing> {
        let mut trace = Vec::with_capacity(hits.len());
        let mut upgrade_fallbacks = 0;
        for &(i, up) in hits {
            let form = self.forms.get(i).ok_or("form trace uses a row from a different pack")?;
            let row = &self.card_table.rows[form.row];
            let id = row["id"].as_str().ok_or("form trace missing public face ID")?;
            if self.form_index(id, up) != Some(i) { return Err("form trace does not reproduce the original lookup".into()); }
            upgrade_fallbacks += usize::from(n(&row["upgradeCount"]) != up);
            trace.push((id, up, i));
        }
        fn block<const BOUND: bool>(m: &Master, trace: &[(&str, i32, usize)]) -> (f64, usize) {
            let start = Instant::now();
            let mut stamp = 0usize;
            for _ in 0..PASSES {
                for &(id, up, direct) in black_box(trace) {
                    let row = if BOUND { m.forms[direct].row }
                        else { m.form_index(id, up).map_or(usize::MAX, |i| m.forms[i].row) };
                    stamp = stamp.wrapping_add(row);
                }
                black_box(stamp);
            }
            (start.elapsed().as_secs_f64() * 1000.0, stamp)
        }
        let (mut named_ms, mut bound_ms, mut expected) = (0.0, 0.0, None);
        for direct in [bound_first, !bound_first, !bound_first, bound_first] {
            let (ms, sum) = if direct { block::<true>(self, &trace) } else { block::<false>(self, &trace) };
            if expected.replace(sum).is_some_and(|s| s != sum) { return Err("form trace row checksum changed".into()); }
            if direct { bound_ms += ms; } else { named_ms += ms; }
        }
        Ok(Timing { hits: trace.len(), misses, upgrade_fallbacks, passes_per_arm: 2 * PASSES, named_ms, bound_ms })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fallback_and_missing_forms_keep_the_original_request_in_the_sampled_trace() {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceCard"] = data!([{"id":"a","upgradeCount":0},{"id":"a","upgradeCount":2}]);
        let master = Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap();
        let mut stats = crate::native_profile::Totals::default();
        stats.sample(2, || {
            assert_eq!(n(&master.card("a", 2)["upgradeCount"]), 2);
            assert_eq!(n(&master.card("a", 7)["upgradeCount"]), 0);
            assert!(master.card("unknown", 3).is_null());
        });
        stats.sample(2, || { master.card("not sampled", 0); });
        stats.sample(2, || { master.card("a", 0); });
        assert_eq!(stats.form_queries.iter().map(|r| r.1).collect::<Vec<_>>(), [2, 7, 0]);
        let times = master.time_form_trace(&stats.form_queries, stats.missing_forms, false).unwrap();
        assert_eq!((times.hits, times.misses, times.upgrade_fallbacks), (3, 1, 1));
    }
}
