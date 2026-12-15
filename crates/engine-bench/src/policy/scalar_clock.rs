//! Hosted finite countdowns include the current end-of-turn even if the native
//! status skips its first decrement. Do not feed the displayed extra turn back into the simulator.
use engine_core::{Engine, Status};

pub(super) fn uses_boundaries(kind: &str) -> bool {
    matches!(kind, "parameterBuffPerTurn" | "staminaConsumptionAdd" | "staminaConsumptionDown" | "blockRestriction")
}

pub(super) fn boundaries(st: &Status, turn: i32) -> i32 {
    let native = st.turns();
    native + i32::from((1..900).contains(&native) && st.grant_clock() == Some((turn, false)))
}

pub(crate) fn turns(e: &Engine, kind: &str, hosted: bool) -> i32 {
    let native = e.status_turns(kind);
    if !hosted || native == 0 || !uses_boundaries(kind) { return native; }
    e.statuses.iter().filter(|s| s.is_kind(kind)).map(|s| boundaries(s, e.turn)).sum()
}

// Reconstruct a finite wire duration. Only an agreeing single row on this turn
// can donate its grant clock. Without it, tick at the next boundary: the screen
// establishes expiry, not that the current command was the original grant.
pub(super) fn decode(wire: i32, turn: i32, kind: &str, shadow: Option<&Engine>) -> (i32, i32, bool) {
    if let Some(b) = shadow.filter(|b| b.turn == turn && b.count_statuses(kind) == 1) {
        if let Some(st) = b.statuses.iter().find(|st| st.is_kind(kind) && boundaries(st, turn) == wire) {
            if let Some((grant, first_ticks)) = st.grant_clock().filter(|(grant, _)| (0..=turn).contains(grant)) {
                return (st.turns(), grant, first_ticks);
            }
        }
    }
    (wire, turn - 1, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seedlock::correct_public_gauges;
    use engine_core::{data, master_pack::REQUIRED_TABLES, Cell, Master};
    use std::sync::Arc;

    #[test]
    fn hosted_scalar_countdown_preserves_expiry_and_still_corrects_real_disagreements() {
        let mut tables = data!({});
        for &name in REQUIRED_TABLES { tables[name] = data!([]); }
        let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
        let mut blank = engine_core::search::hydrate_obs_engine(master, data!({})).unwrap();
        blank.turn = 6;
        let kind = "parameterBuffPerTurn";
        let mut locked = blank.clone();
        locked.apply_status_enchant("excellent", 1, 5, kind, &Cell::Null).unwrap();
        let observed = |wire| {
            let mut b = blank.clone();
            b.apply_status_enchant("excellent", 1, wire, kind, &data!({"snapshot":true,"tickOnGrant":true})).unwrap();
            b
        };
        assert_eq!(decode(6, 6, kind, Some(&locked)), (5, 6, false));
        assert_eq!(decode(6, 6, kind, None), (6, 5, true));
        assert_eq!(turns(&locked, kind, false), 5); // local judge uses native turns
        let mut expected = observed(6);
        assert!(!correct_public_gauges(&mut locked, &expected, true));
        assert_eq!(locked.status_turns(kind), 5);
        let mut wrong = locked.clone();
        assert!(correct_public_gauges(&mut wrong, &observed(4), true));
        assert_eq!(wrong.status_turns(kind), 3);
        assert!(correct_public_gauges(&mut wrong, &observed(1), true));
        assert!(wrong.has(kind));
        wrong.tick_statuses();
        assert!(!wrong.has(kind)); // one displayed boundary never erases the current effect early
        for b in [&mut locked, &mut expected] { b.tick_statuses(); b.turn += 1; }
        assert_eq!(turns(&locked, kind, true), 5);
        assert!(!correct_public_gauges(&mut locked, &expected, true));
        // A two-turn block restriction granted by a manual card shows
        // three upcoming boundaries on UIObs v2, including this turn end.
        let mut blocked = blank.clone();
        let restriction = "blockRestriction";
        blocked.apply_status_enchant("manual", 1, 2, restriction, &Cell::Null).unwrap();
        assert_eq!(turns(&blocked, restriction, false), 2);
        assert_eq!(turns(&blocked, restriction, true), 3);
        assert_eq!(decode(3, 6, restriction, Some(&blocked)), (2, 6, false));
        blocked.tick_statuses();
        blocked.turn += 1;
        assert_eq!(turns(&blocked, restriction, true), 2);
        let mut item = blank;
        item.apply_status_enchant("cost", 1, 2, "staminaConsumptionAdd", &data!({"itemGrant":true})).unwrap();
        assert_eq!(decode(2, 6, "staminaConsumptionAdd", Some(&item)), (2, 6, true));
        item.tick_statuses(); item.turn += 1;
        assert_eq!(turns(&item, "staminaConsumptionAdd", true), 1);
    }
}
