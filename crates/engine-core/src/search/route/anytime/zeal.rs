//! Time a short enthusiasm multiplier near a sequence of stance changes.
//! These logits guide sampling only. Eligibility and terminal score always
//! come from SimCore, including the effects of extending the exam.
use super::LiveSim;
use crate::sim::master::EffectOp;

const FLAT: u8 = 1;
const MULTIPLY: u8 = 2;
const ATTACK: u8 = 4;
const ENCORE: u8 = 8;
const STORE: u8 = 16;
const TURN_END: u8 = 32;
const PERMANENT: u8 = 64;
const REPEAT: u8 = 128;
const SERIES: u8 = ATTACK | ENCORE | TURN_END;

pub(super) struct Timing {
    // Small, physical-card lookup within this restart. A card created
    // after the checkpoint receives no extra bias.
    roles: [u8; 64],
    extensions: u32,
    window: i32,
}

impl Timing {
    pub(super) fn new<S: crate::sim::SelectDriver>(
        b: &crate::sim::SimCore<crate::sim::NoopObserver, S>,
        variant: usize,
    ) -> Option<Self> {
        if b.plan_code() != 3 || b.turn() >= b.limit_turn() || variant % 8 >= 6 {
            return None;
        }
        let mut roles = [0; 64];
        let mut found = false;
        // Both a lasting flat gain and the recurring stance trigger matter.
        // A flat bonus already activated in the opening survives its card.
        let mut setup = b.nn_layer_val(crate::status::Kind::enthusiasticAddFix) > 0;
        for zone in [0, 1, 2, 4] {
            for i in 0..b.pool_len(zone) {
                let h = b.pool_card_at(zone, i);
                let Some(role) = roles.get_mut(h as usize) else {
                    continue;
                };
                b.visit_play_effects(h, |e| {
                    *role |= match e.op {
                        EffectOp::ExamEnthusiasticAdditive if e.turns < 0 => FLAT,
                        EffectOp::ExamEnthusiasticMultiple if e.turns < 0 => PERMANENT,
                        EffectOp::ExamEnthusiasticMultiple if e.turns > 0 && e.v1 >= 500 => {
                            MULTIPLY
                        }
                        EffectOp::ExamConcentration => ATTACK,
                        EffectOp::ExamPreservation => STORE,
                        EffectOp::ExamStatusEnchantEncore => ENCORE,
                        EffectOp::ExamEffectTimerEndTurn => TURN_END,
                        EffectOp::ExamCardSearchEffectPlayCountBuff => REPEAT,
                        _ => 0,
                    }
                });
                found |= *role & SERIES == SERIES;
                setup |= *role & FLAT != 0;
            }
        }
        if !(found && setup) {
            return None;
        }
        let mut extensions = 0;
        for i in 0..b.drinks_len().min(32) {
            if b.drink_uses(i) > 0 && b.extra_turn_drink(i) {
                extensions |= 1 << i;
            }
        }
        // Vary the start of the finish across restarts. Discarding a
        // multiplier early can still be right with unusually strong draws.
        let window = [3, 2, 4][variant % 8 / 2];
        Some(Self {
            roles,
            extensions,
            window,
        })
    }

    #[inline]
    pub(super) fn bias(&self, b: &LiveSim, action: i32) -> f32 {
        if action < 0 {
            return 0.0;
        }
        let Some(h) = b.hand_card_handle_opt(action as usize) else {
            return 0.0;
        };
        let Some(&role) = self.roles.get(h as usize) else {
            return 0.0;
        };
        if role == 0 {
            return 0.0;
        }
        let mut left = b.limit_turn() - b.turn();
        let mut bits = self.extensions;
        while bits != 0 {
            left += b.drink_uses(bits.trailing_zeros() as usize).max(0);
            bits &= bits - 1;
        }
        Self::weight(role, b.stance_ty(), left, self.window)
    }

    fn weight(role: u8, stance: i8, left: i32, window: i32) -> f32 {
        let early = left > window;
        let stored = matches!(stance, 2 | 4);
        let mut inc = 0.0;
        if role & MULTIPLY != 0 {
            inc += if early {
                -5.0
            } else if left + 1 >= window {
                3.4
            } else {
                1.6
            };
        }
        if role & SERIES == SERIES {
            inc += if early {
                -2.6
            } else if left + 1 < window {
                0.47
            } else if stored {
                1.69
            } else {
                0.845
            };
        }
        if role & FLAT != 0 {
            inc += if left > 2 {
                1.8
            } else if left == 0 {
                -1.44
            } else {
                0.54
            };
        }
        if role & PERMANENT != 0 && early {
            inc += 0.63;
        }
        if role & ATTACK != 0 && stored && !early {
            inc += 1.6;
        }
        if role & STORE != 0 && stance == 1 && !early {
            inc += 1.6;
        }
        if role & REPEAT != 0 && early {
            inc -= 1.6;
        }
        inc
    }
}

/// A setup can be effectively irreversible before the short multiplier
/// pays off. The hint only uses the current hand and membership of the
/// active pools. It does not depend on their draw order.
pub(in crate::search) fn opening_multipliers<S: crate::sim::SelectDriver>(
    b: &crate::sim::SimCore<crate::sim::NoopObserver, S>,
) -> u64 {
    if b.turn() > 2 || b.limit_turn() - b.turn() < 4 {
        return 0;
    }
    let Some(timing) = Timing::new(b, 0) else {
        return 0;
    };
    let mut mask = 0;
    for i in 0..b.hand_len().min(64) {
        if b.hand_card_handle_opt(i)
            .and_then(|h| timing.roles.get(h as usize))
            .is_some_and(|&role| role & MULTIPLY != 0)
        {
            mask |= 1 << i;
        }
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{data, master_pack::REQUIRED_TABLES, Drink, Engine, Master};
    use std::sync::Arc;

    #[test]
    fn flat_setup_and_short_multipliers_target_different_turns() {
        assert!(Timing::weight(FLAT, 0, 6, 3) > 0.0);
        assert!(Timing::weight(FLAT, 0, 0, 3) < 0.0);
        assert!(Timing::weight(MULTIPLY, 1, 4, 3) < 0.0);
        assert!(Timing::weight(MULTIPLY, 1, 2, 3) > 0.0);
        assert!(Timing::weight(SERIES, 2, 3, 3) > Timing::weight(SERIES, 0, 3, 3));
        assert_eq!(Timing::weight(ATTACK, 1, 2, 3), 0.0);
        assert_eq!(Timing::weight(ATTACK, 3, 2, 3), 0.0);
    }

    #[test]
    fn active_pools_gate_the_heuristic_and_unspent_turn_charges_count() {
        let mut tables = data!({});
        for &key in REQUIRED_TABLES {
            tables[key] = data!([]);
        }
        tables["ProduceDrink"] = data!([{"id":"long","produceDrinkEffectIds":["extend"]}]);
        tables["ProduceExamEffect"] = data!([
            {"id":"extend","effectType":"ExamExtraTurn","effectCount":1},
            {"id":"multi","effectType":"ExamEnthusiasticMultiple","effectTurn":3,"effectValue1":1500},
            {"id":"again","effectType":"ExamStatusEnchantEncore","effectTurn":-1},
            {"id":"timer","effectType":"ExamEffectTimerEndTurn","chainProduceExamEffectId":"attack"},
            {"id":"flat","effectType":"ExamEnthusiasticAdditive","effectValue1":6,"effectTurn":-1},
            {"id":"attack","effectType":"ExamConcentration"}
        ]);
        tables["ProduceCard"] = data!([
            {"id":"series","playEffects":[{"produceExamEffectId":"attack"},{"produceExamEffectId":"timer"},{"produceExamEffectId":"again"}]},
            {"id":"base","playEffects":[{"produceExamEffectId":"flat"}]},
            {"id":"short","playEffects":[{"produceExamEffectId":"multi"}]}
        ]);
        let master = Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap();
        let mut game = Engine::new(
            Arc::new(master),
            data!({
                "planType":"Plan3","skipInitialTurnStart":true,"startTurn":4,"limitTurn":7,
                "initialHand":[{"id":"short"}],"deck":[{"id":"series"},{"id":"base"}]
            }),
        )
        .unwrap();
        let board = super::super::to_live_sim(&game).unwrap();
        let time = Timing::new(&board, 0).unwrap();
        assert!(time.bias(&board, 0) > 0.0);
        assert_eq!(opening_multipliers(&board), 0);
        let mut early = game.clone();
        early.turn = 1;
        let board = super::super::to_live_sim(&early).unwrap();
        assert_eq!(opening_multipliers(&board), 1);
        early.pools.deck.reverse();
        assert_eq!(
            opening_multipliers(&super::super::to_live_sim(&early).unwrap()),
            1
        );
        game.drinks.push(Drink::new(data!("long")).unwrap());
        let board = super::super::to_live_sim(&game).unwrap();
        let time = Timing::new(&board, 0).unwrap();
        assert!(time.bias(&board, 0) < 0.0);
        assert_eq!(time.bias(&board, -2), 0.0);
        assert_eq!(time.bias(&board, -1), 0.0);
        assert!(Timing::new(&board, 6).is_none());
        game.pools.deck.truncate(1);
        let board = super::super::to_live_sim(&game).unwrap();
        assert!(Timing::new(&board, 0).is_none());
        game.pools.deck.clear();
        let flat = game.add_card(data!({"id":"base"}));
        game.pools.deck.push(flat);
        let board = super::super::to_live_sim(&game).unwrap();
        assert!(Timing::new(&board, 0).is_none());
    }
}
