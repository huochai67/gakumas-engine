//! The master schema and the V2 operands are not the same set. Only scored
//! keys get slots in the dot product, in native accumulation order. Every
//! named key (including ignored and reserved rows) participates in validation.
use super::AutoBoard;
use crate::status::Kind;
use crate::{Cell, R};

macro_rules! features {
    (scored { $($scored:ident,)+ } ignored { $($ignored:ident,)+ } reserved { $($reserved:ident,)+ }) => {
        #[derive(Copy, Clone)]
        #[repr(usize)]
        pub(super) enum Feature { $($scored,)+ $($ignored,)+ $($reserved,)+ }
        pub(super) const N: usize = [$(stringify!($scored),)+].len();
        pub(super) const KEYS: &[&str] = &[
            $(stringify!($scored),)+ $(stringify!($ignored),)+ $(stringify!($reserved),)+
        ];
        pub(super) const ALL: u64 = (1 << KEYS.len()) - 1;

        impl Feature {
            // Presence and contribution are separate: ignored rows must not
            // masquerade as unsupported fields whose values happen to be zero.
            pub(super) fn parse(key: &str, row: &Cell) -> R<(u64, Option<Self>)> {
                match key {
                    $(stringify!($scored) => Ok((1 << Self::$scored as usize, Some(Self::$scored))),)+
                    $(stringify!($ignored) => Ok((1 << Self::$ignored as usize, None)),)+
                    $(stringify!($reserved) => {
                        let value = |name: &str| row.get(name).map_or(Some(0), Cell::as_i64);
                        let pair = (value("evaluation"), value("examStatusEnchantCoefficientPermil"));
                        if !matches!(pair, (Some(0), Some(0)) | (Some(1), Some(1))) {
                            return Err(format!("unsupported reserved auto evaluation {key}: {pair:?}"));
                        }
                        Ok((1 << Self::$reserved as usize, None))
                    },)+
                    _ => Err(format!("unsupported auto evaluation {key}")),
                }
            }
        }
    };
}

features! {
    scored {
        Parameter,
        Block,
        Stamina,
        ExamLessonBuff,
        ExamReview,
        ExamCardPlayAggressive,
        ExamParameterBuff,
        ExamStaminaConsumptionDown,
        ExamStaminaConsumptionAdd,
        ExamBlockAddDown,
        ExamGimmickLessonDebuff,
        ExamGimmickParameterDebuff,
        ExamGimmickSleepy,
        ExamGimmickSlump,
        ExamStaminaConsumptionDownFix,
        PlayableValueAdd,
        ParameterBuffMultiplePerTurn,
        ParameterBuffOverTurn,
        ExamExtraTurn,
        ExamConcentration,
        ExamPreservation,
        ExamFullPower,
        ExamFullPowerPointTotal,
        ExamConcentrationCount,
        ExamPreservationCount,
        ExamFullPowerCount,
        HoldCount,
        DrawCardCount,
        RemainTurn,
        ExamAntiDebuff,
        StanceLock,
        ExamBlockRestriction,
        ExamLessonValueMultiple,
        ExamReviewMultiple,
        ExamEnthusiasticAdditive,
        ExamEnthusiasticMultiple,
        ExamFullPowerLessonMultipleAdditive,
        ExamConcentrationLessonMultipleAdditive,
        ExamLessonBuffAdditive,
        ExamParameterBuffAdditive,
        ExamAggressiveAdditive,
        ExamReviewAdditive,
        ExamFullPowerPointAdditive,
        ExamLessonValueMultipleDependReviewOrAggressive,
        ExamBuffConsumptionDown,
        ExamBuffConsumptionAdd,
    }
    // V2 reads neither a state operand nor a projected delta for this key,
    // even for profiles whose master rows have substantial nonzero weights.
    ignored {
        ExamReviewCountAdd,
    }
    // No independent operands in V2. A non-placeholder weight would need
    // new semantics; do not substitute a similarly named status counter.
    reserved {
        ExamGrowEffectLessonAddAdditive,
        StanceLockConcentration,
        StanceLockFullPower,
        StanceLockPreservation,
        ExamReviewTurnEndReduceLock,
        ExamParameterBuffTurnEndReduceLock,
        ExamMetamorphose,
    }
}
use Feature::*;
pub(super) const EPS: f64 = 0.0001f32 as f64;

pub(super) fn normalized_score(board: &AutoBoard) -> f64 {
    board.score_of() as f64 * 3000.0 / board.round.attr_permils.iter().sum::<i32>() as f64 + EPS
}

pub(super) fn features(b: &AutoBoard, remain: i32) -> [f64; N] {
    let st = &b.st;
    let mut v = [0.0; N];
    let duration = |k| b.nn_layer_turns(k).min(remain) as f64;
    let stance = |kind| {
        if st.stance_ty == kind {
            st.stance_step as f64
        } else {
            0.0
        }
    };
    v[Parameter as usize] = normalized_score(b);
    v[Block as usize] = st.block as f64;
    v[Stamina as usize] = st.stamina as f64;
    v[ExamLessonBuff as usize] = st.concentration as f64;
    v[ExamReview as usize] = st.review as f64;
    v[ExamCardPlayAggressive as usize] = st.aggressive as f64;
    v[ExamParameterBuff as usize] = duration(Kind::parameterBuff);
    v[ParameterBuffOverTurn as usize] = b.param_buff_turns() as f64;
    v[ParameterBuffMultiplePerTurn as usize] = duration(Kind::parameterBuffPerTurn);
    v[ExamStaminaConsumptionDown as usize] = duration(Kind::staminaConsumptionDown);
    v[ExamStaminaConsumptionAdd as usize] = duration(Kind::staminaConsumptionAdd);
    v[ExamBlockAddDown as usize] = duration(Kind::blockAddDown);
    v[ExamGimmickLessonDebuff as usize] = b.nn_layer_val(Kind::lessonDebuff) as f64;
    v[ExamGimmickParameterDebuff as usize] = duration(Kind::parameterDebuff);
    v[ExamGimmickSleepy as usize] = b.nn_layer_val(Kind::blockAddDownFix) as f64;
    v[ExamGimmickSlump as usize] = duration(Kind::slump);
    v[ExamStaminaConsumptionDownFix as usize] =
        b.nn_layer_val(Kind::staminaConsumptionDownFix) as f64;
    v[ExamExtraTurn as usize] = (st.limit_turn - b.round.n_turn_targets as i32).max(0) as f64;
    v[PlayableValueAdd as usize] = b.remaining_plays() as f64;
    v[ExamConcentration as usize] = stance(1);
    v[ExamPreservation as usize] = stance(2);
    v[ExamFullPower as usize] = stance(3);
    v[ExamFullPowerPointTotal as usize] = st.full_power_point_sum as f64;
    v[ExamConcentrationCount as usize] = st.stance_counts[0] as f64;
    v[ExamPreservationCount as usize] = st.stance_counts[1] as f64;
    v[ExamFullPowerCount as usize] = st.stance_counts[2] as f64;
    v[HoldCount as usize] = b.hold_len() as f64;
    v[DrawCardCount as usize] = b.observer.draws as f64;
    v[RemainTurn as usize] = remain as f64;
    v[StanceLock as usize] = b.nn_layer_turns(Kind::stanceLock) as f64;
    v[ExamBlockRestriction as usize] = b.nn_layer_turns(Kind::blockRestriction) as f64;
    v[ExamLessonValueMultipleDependReviewOrAggressive as usize] = duration(Kind::pride);
    v[ExamBuffConsumptionDown as usize] = duration(Kind::buffConsumptionDown);
    v[ExamBuffConsumptionAdd as usize] = duration(Kind::buffConsumptionAdd);
    for i in 0..b.layer_count() {
        let l = b.layer_ref(i);
        let Some(kind) = Kind::from_u8(l.kind) else {
            continue;
        };
        let feature = match kind {
            Kind::antiDebuff => {
                v[ExamAntiDebuff as usize] += f64::from(l.uses.max(1));
                continue;
            }
            Kind::lessonParameterMultiple => ExamLessonValueMultiple,
            Kind::reviewMultiple => ExamReviewMultiple,
            Kind::enthusiasticAddFix => ExamEnthusiasticAdditive,
            Kind::enthusiasticMultiple => ExamEnthusiasticMultiple,
            Kind::fullPowerLessonAdditive => ExamFullPowerLessonMultipleAdditive,
            Kind::concentrationLessonAdditive => ExamConcentrationLessonMultipleAdditive,
            Kind::lessonBuffAdditive => ExamLessonBuffAdditive,
            Kind::parameterBuffAdditive => ExamParameterBuffAdditive,
            Kind::aggressiveAddMultiple => ExamAggressiveAdditive,
            Kind::reviewAdditive => ExamReviewAdditive,
            Kind::fullPowerPointAdditive => ExamFullPowerPointAdditive,
            _ => continue,
        };
        // GetTurnAccumulatedStatusMultiple uses the signed native duration,
        // including -1 for permanent effects, and accumulates in single precision.
        let turns = if l.turns >= 900 {
            -1
        } else {
            i32::from(l.turns).min(remain)
        };
        let slot = &mut v[feature as usize];
        *slot = f64::from(*slot as f32 + (turns * l.value) as f32 * 0.001);
    }
    v
}
