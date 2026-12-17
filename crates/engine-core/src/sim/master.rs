//! Compiled, integer-indexed, read-only tables for `FastEngine`.
//! Built lazily once per `Master` (`OnceLock<FastMaster>`) and once per opening (`FastRound`).
use crate::config::{Config, ExamRules, Settings};
use crate::master::{ClauseKind, Master, MOVE_TRIG_NONE};
use crate::{arr, b, n, refs, s, Cell};
use std::collections::HashMap;
use std::sync::OnceLock;

pub(crate) const NONE16: u16 = u16::MAX;
pub(crate) const NONE8: u8 = u8::MAX;
/// High bit on `u16` effect index indicating an opening/inline effect in `FastRound::inline_effects`.
pub(crate) const EFF_INLINE_BIT: u16 = 0x8000;

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum MovePos {
    Default = 0,
    Grave = 1,
    Lost = 2,
    Deck = 3,
    DeckTop = 4,
    DeckRandom = 5,
    Hold = 6,
    Hand = 7,
}

impl MovePos {
    pub(crate) fn parse(raw: &str) -> Self {
        if raw.is_empty() {
            return Self::Default;
        }
        let lower = raw.to_ascii_lowercase();
        if lower.contains("hand") {
            Self::Hand
        } else if lower.contains("hold") {
            Self::Hold
        } else if lower.contains("grave") {
            Self::Grave
        } else if lower.contains("lost") {
            Self::Lost
        } else if lower.contains("deckrandom") {
            Self::DeckRandom
        } else if lower.contains("decktop") || lower.contains("deckfirst") {
            Self::DeckTop
        } else if lower.contains("deck") {
            Self::Deck
        } else {
            Self::Default
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PhaseKind {
    ExamCardPlay = 0,
    ExamCardPlayAfter = 1,
    ExamStartTurn = 2,
    ExamEndTurn = 3,
    ExamTurnInterval = 4,
    ExamEndTurnInterval = 5,
    ExamTurnTimer = 6,
    ExamTurnSkip = 7,
    ExamCardMoveLost = 8,
    ExamStaminaReduce = 9,
    ExamStaminaReduceCard = 10,
    ExamBuffConsume = 11,
    ExamPlayCountInterval = 12,
    ExamPlayCountIntervalAfter = 13,
    ExamPlayTurnCountInterval = 14,
    ExamStanceChangeFromFullPower = 15,
    ExamStanceChangeConcentration = 16,
    ExamStanceChangePreservation = 17,
    ExamStanceChangeFullPower = 18,
    ExamStanceChangeCountInterval = 19,
    ExamReviewUpInterval = 20,
    ExamAggressiveUpInterval = 21,
    ExamStartExam = 22,
    StartPlay = 23,
    StartExamPlay = 24,
    ExamStatusChange = 25,
    Other = 26,
}
pub(crate) const PHASE_COUNT: usize = 26;

impl PhaseKind {
    #[inline]
    pub(crate) fn parse(raw: &str) -> Self {
        let tail = raw.strip_prefix("ProduceExamPhaseType_").unwrap_or(raw);
        match tail {
            "ExamCardPlay" => Self::ExamCardPlay,
            "ExamCardPlayAfter" => Self::ExamCardPlayAfter,
            "ExamStartTurn" => Self::ExamStartTurn,
            "ExamEndTurn" => Self::ExamEndTurn,
            "ExamTurnInterval" => Self::ExamTurnInterval,
            "ExamEndTurnInterval" => Self::ExamEndTurnInterval,
            "ExamTurnTimer" => Self::ExamTurnTimer,
            "ExamTurnSkip" => Self::ExamTurnSkip,
            "ExamCardMoveLost" => Self::ExamCardMoveLost,
            "ExamStaminaReduce" => Self::ExamStaminaReduce,
            "ExamStaminaReduceCard" => Self::ExamStaminaReduceCard,
            "ExamBuffConsume" => Self::ExamBuffConsume,
            "ExamPlayCountInterval" => Self::ExamPlayCountInterval,
            "ExamPlayCountIntervalAfter" => Self::ExamPlayCountIntervalAfter,
            "ExamPlayTurnCountInterval" => Self::ExamPlayTurnCountInterval,
            "ExamStanceChangeFromFullPower" => Self::ExamStanceChangeFromFullPower,
            "ExamStanceChangeConcentration" => Self::ExamStanceChangeConcentration,
            "ExamStanceChangePreservation" => Self::ExamStanceChangePreservation,
            "ExamStanceChangeFullPower" => Self::ExamStanceChangeFullPower,
            "ExamStanceChangeCountInterval" => Self::ExamStanceChangeCountInterval,
            "ExamReviewUpInterval" => Self::ExamReviewUpInterval,
            "ExamAggressiveUpInterval" => Self::ExamAggressiveUpInterval,
            "ExamStartExam" => Self::ExamStartExam,
            "StartPlay" => Self::StartPlay,
            "StartExamPlay" => Self::StartExamPlay,
            "ExamStatusChange" => Self::ExamStatusChange,
            _ => Self::Other,
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum WatchKind {
    None = 0,
    Review = 1,
    LessonBuff = 2,
    ParameterBuff = 3,
    Aggressive = 4,
    Block = 5,
    FullPowerPoint = 6,
}

impl WatchKind {
    pub(crate) fn parse(s: &str) -> Self {
        match s {
            "review" => Self::Review,
            "lesson_buff" => Self::LessonBuff,
            "parameter_buff" => Self::ParameterBuff,
            "card_play_aggressive" => Self::Aggressive,
            "block" => Self::Block,
            "full_power_point" => Self::FullPowerPoint,
            _ => Self::None,
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum SearchPos {
    DeckAll = 0,
    Deck = 1,
    Hand = 2,
    Grave = 3,
    Hold = 4,
    Lost = 5,
    NotLost = 6,
    DeckGrave = 7,
    HandGrave = 8,
    DeckHand = 9,
    Target = 10,
    RandomPool = 11,
}

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum SearchOrder {
    First = 0,
    Last = 1,
    Random = 2,
}

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum EffectOp {
    Unsupported = 0,
    ExamAggressive,
    ExamLesson,
    ExamLessonAddMultipleParameterBuff,
    ExamMultipleEnthusiasticLesson,
    ExamLessonFix,
    ExamLessonDependBlock,
    ExamLessonDependBlockAndSearchCount,
    ExamLessonDependExamCardPlayAggressive,
    ExamLessonDependExamReview,
    ExamLessonDependParameterBuff,
    ExamMultipleLessonBuffLesson,
    ExamLessonFullPowerPoint,
    ExamLessonPerSearchCount,
    ExamLessonDependPlayCardCountSum,
    ExamLessonDependStamina,
    ExamLessonDependStaminaConsumptionSum,
    ExamLessonDependBlockConsumptionSum,
    ExamBlock,
    ExamBlockFix,
    ExamBlockValueMultiple,
    ExamBlockAddMultipleAggressive,
    ExamBlockDown,
    ExamBlockPerUseCardCount,
    ExamBlockDependBlockConsumptionSum,
    ExamBlockDependExamReview,
    ExamStaminaRecoverFix,
    ExamStaminaRecoverAdd,
    ExamStaminaRecoverMultiple,
    ExamStaminaDamage,
    ExamStaminaReduce,
    ExamStaminaReduceFix,
    ExamBlockAddDown,
    ExamParameterBuff,
    ExamParameterBuffAdditive,
    ExamParameterBuffAdditiveFix,
    ExamParameterBuffMultiplePerTurn,
    ExamStaminaConsumptionDown,
    ExamPanic,
    ExamMetamorphose,
    ExamStaminaConsumptionAdd,
    ExamStaminaConsumptionDownFix,
    ExamStaminaConsumptionAddFix,
    ExamBlockRestriction,
    ExamStaminaRecoverRestriction,
    ExamBuffConsumptionAdd,
    ExamAntiDebuff,
    ExamPlayableValueAdd,
    ExamFullPowerPointAdditive,
    ExamFullPowerPointAdditiveFix,
    ExamConcentrationLessonMultipleAdditive,
    ExamFullPowerLessonMultipleAdditive,
    ExamLessonValueMultiple,
    ExamLessonValueMultipleDown,
    ExamLessonBuffMultiple,
    ExamLessonBuffAdditive,
    ExamLessonBuffAdditiveFix,
    ExamReviewAdditive,
    ExamReviewMultiple,
    ExamEnthusiasticAdditive,
    ExamReviewCountAdd,
    ExamEnthusiasticMultiple,
    ExamEnthusiasticTurnAdd,
    ExamAggressiveAdditive,
    ExamAggressiveAdditiveFix,
    ExamGimmickParameterDebuff,
    ExamGimmickSlump,
    ExamGimmickLessonDebuff,
    ExamGimmickStartTurnCardDrawDown,
    ExamLessonValueMultipleDependReviewOrAggressive,
    ExamSearchPlayCardStaminaConsumptionChange,
    ExamCardSearchEffectPlayCountBuff,
    ExamGimmickPlayCardLimit,
    ExamItemFireLimitAdd,
    ExamStanceLock,
    StanceLock,
    ExamConcentration,
    ExamPreservation,
    ExamFullPower,
    ExamOverPreservation,
    ExamStanceReset,
    ExamExtraTurn,
    ExamDebuffRecover,
    ExamReview,
    ExamReviewReduce,
    ExamAggressiveValueMultiple,
    ExamAggressiveReduce,
    ExamCardPlayAggressive,
    ExamFullPowerPoint,
    ExamFullPowerPointReduce,
    ExamFullPowerPointReduceCancellable,
    ExamLessonBuff,
    ExamLessonBuffReduce,
    ExamParameterBuffReduce,
    ExamParameterBuffMultiplePerTurnReduce,
    ExamParameterBuffDependLessonBuff,
    ExamLessonBuffPerSearchCount,
    ExamReviewValueMultiple,
    ExamReviewDependExamBlock,
    ExamReviewDependExamCardPlayAggressive,
    ExamLessonAddMultipleLessonBuff,
    ExamReviewDependReviewConsumptionSum,
    ExamReviewPerSearchCount,
    ExamLessonBuffDependParameterBuff,
    ExamStatusEnchant,
    ExamStatusEnchantEncore,
    ExamCardDraw,
    ExamCardUpgrade,
    ExamCardDuplicate,
    ExamCardCreateSearch,
    ExamCardCreateId,
    ExamCardMove,
    MissingCardMoveSearch,
    ExamCardShuffleDeckGrave,
    ExamCardShuffleDeckLost,
    ExamHandGraveCountCardDraw,
    ExamAddGrowEffect,
    ExamForcePlayCardSearch,
    ExamForcePlayCardSearchWithCost,
    ExamEffectPerSearchCount,
    ExamEffectTimer,
    ExamEffectTimerEndTurn,
    ExamChainEffect,
    ExamLessonAddBlock,
    ExamMultipleConcentrationLesson,
    ExamMultipleFullPowerLesson,
}

impl EffectOp {
    pub(crate) fn parse(raw: &str) -> Self {
        let ty = raw.strip_prefix("ProduceExamEffectType_").unwrap_or(raw);
        match ty {
            "ExamAggressive" => Self::ExamAggressive,
            "ExamLesson" => Self::ExamLesson,
            "ExamLessonAddMultipleParameterBuff" => Self::ExamLessonAddMultipleParameterBuff,
            "ExamMultipleEnthusiasticLesson" => Self::ExamMultipleEnthusiasticLesson,
            "ExamLessonFix" => Self::ExamLessonFix,
            "ExamLessonDependBlock" => Self::ExamLessonDependBlock,
            "ExamLessonDependBlockAndSearchCount" => Self::ExamLessonDependBlockAndSearchCount,
            "ExamLessonDependExamCardPlayAggressive" => Self::ExamLessonDependExamCardPlayAggressive,
            "ExamLessonDependExamReview" => Self::ExamLessonDependExamReview,
            "ExamLessonDependParameterBuff" => Self::ExamLessonDependParameterBuff,
            "ExamMultipleLessonBuffLesson" => Self::ExamMultipleLessonBuffLesson,
            "ExamLessonFullPowerPoint" => Self::ExamLessonFullPowerPoint,
            "ExamLessonPerSearchCount" => Self::ExamLessonPerSearchCount,
            "ExamLessonDependPlayCardCountSum" => Self::ExamLessonDependPlayCardCountSum,
            "ExamLessonDependStamina" => Self::ExamLessonDependStamina,
            "ExamLessonDependStaminaConsumptionSum" => Self::ExamLessonDependStaminaConsumptionSum,
            "ExamLessonDependBlockConsumptionSum" => Self::ExamLessonDependBlockConsumptionSum,
            "ExamBlock" => Self::ExamBlock,
            "ExamBlockFix" => Self::ExamBlockFix,
            "ExamBlockValueMultiple" => Self::ExamBlockValueMultiple,
            "ExamBlockAddMultipleAggressive" => Self::ExamBlockAddMultipleAggressive,
            "ExamBlockDown" => Self::ExamBlockDown,
            "ExamBlockPerUseCardCount" => Self::ExamBlockPerUseCardCount,
            "ExamBlockDependBlockConsumptionSum" => Self::ExamBlockDependBlockConsumptionSum,
            "ExamBlockDependExamReview" => Self::ExamBlockDependExamReview,
            "ExamStaminaRecoverFix" => Self::ExamStaminaRecoverFix,
            "ExamStaminaRecoverAdd" => Self::ExamStaminaRecoverAdd,
            "ExamStaminaRecoverMultiple" => Self::ExamStaminaRecoverMultiple,
            "ExamStaminaDamage" => Self::ExamStaminaDamage,
            "ExamStaminaReduce" => Self::ExamStaminaReduce,
            "ExamStaminaReduceFix" => Self::ExamStaminaReduceFix,
            "ExamBlockAddDown" => Self::ExamBlockAddDown,
            "ExamParameterBuff" => Self::ExamParameterBuff,
            "ExamParameterBuffAdditive" => Self::ExamParameterBuffAdditive,
            "ExamParameterBuffAdditiveFix" => Self::ExamParameterBuffAdditiveFix,
            "ExamParameterBuffMultiplePerTurn" => Self::ExamParameterBuffMultiplePerTurn,
            "ExamStaminaConsumptionDown" => Self::ExamStaminaConsumptionDown,
            "ExamPanic" => Self::ExamPanic,
            "ExamMetamorphose" => Self::ExamMetamorphose,
            "ExamStaminaConsumptionAdd" => Self::ExamStaminaConsumptionAdd,
            "ExamStaminaConsumptionDownFix" => Self::ExamStaminaConsumptionDownFix,
            "ExamStaminaConsumptionAddFix" => Self::ExamStaminaConsumptionAddFix,
            "ExamBlockRestriction" => Self::ExamBlockRestriction,
            "ExamStaminaRecoverRestriction" => Self::ExamStaminaRecoverRestriction,
            "ExamBuffConsumptionAdd" => Self::ExamBuffConsumptionAdd,
            "ExamAntiDebuff" => Self::ExamAntiDebuff,
            "ExamPlayableValueAdd" => Self::ExamPlayableValueAdd,
            "ExamFullPowerPointAdditive" => Self::ExamFullPowerPointAdditive,
            "ExamFullPowerPointAdditiveFix" => Self::ExamFullPowerPointAdditiveFix,
            "ExamConcentrationLessonMultipleAdditive" => Self::ExamConcentrationLessonMultipleAdditive,
            "ExamFullPowerLessonMultipleAdditive" => Self::ExamFullPowerLessonMultipleAdditive,
            "ExamLessonValueMultiple" => Self::ExamLessonValueMultiple,
            "ExamLessonValueMultipleDown" => Self::ExamLessonValueMultipleDown,
            "ExamLessonBuffMultiple" => Self::ExamLessonBuffMultiple,
            "ExamLessonBuffAdditive" => Self::ExamLessonBuffAdditive,
            "ExamLessonBuffAdditiveFix" => Self::ExamLessonBuffAdditiveFix,
            "ExamReviewAdditive" => Self::ExamReviewAdditive,
            "ExamReviewMultiple" => Self::ExamReviewMultiple,
            "ExamEnthusiasticAdditive" => Self::ExamEnthusiasticAdditive,
            "ExamReviewCountAdd" => Self::ExamReviewCountAdd,
            "ExamEnthusiasticMultiple" => Self::ExamEnthusiasticMultiple,
            "ExamEnthusiasticTurnAdd" => Self::ExamEnthusiasticTurnAdd,
            "ExamAggressiveAdditive" => Self::ExamAggressiveAdditive,
            "ExamAggressiveAdditiveFix" => Self::ExamAggressiveAdditiveFix,
            "ExamGimmickParameterDebuff" => Self::ExamGimmickParameterDebuff,
            "ExamGimmickSlump" => Self::ExamGimmickSlump,
            "ExamGimmickLessonDebuff" => Self::ExamGimmickLessonDebuff,
            "ExamGimmickStartTurnCardDrawDown" => Self::ExamGimmickStartTurnCardDrawDown,
            "ExamLessonValueMultipleDependReviewOrAggressive" => Self::ExamLessonValueMultipleDependReviewOrAggressive,
            "ExamSearchPlayCardStaminaConsumptionChange" => Self::ExamSearchPlayCardStaminaConsumptionChange,
            "ExamCardSearchEffectPlayCountBuff" => Self::ExamCardSearchEffectPlayCountBuff,
            "ExamGimmickPlayCardLimit" => Self::ExamGimmickPlayCardLimit,
            "ExamItemFireLimitAdd" => Self::ExamItemFireLimitAdd,
            "ExamStanceLock" => Self::ExamStanceLock,
            "StanceLock" => Self::StanceLock,
            "ExamConcentration" => Self::ExamConcentration,
            "ExamPreservation" => Self::ExamPreservation,
            "ExamFullPower" => Self::ExamFullPower,
            "ExamOverPreservation" => Self::ExamOverPreservation,
            "ExamStanceReset" => Self::ExamStanceReset,
            "ExamExtraTurn" => Self::ExamExtraTurn,
            "ExamDebuffRecover" => Self::ExamDebuffRecover,
            "ExamReview" => Self::ExamReview,
            "ExamReviewReduce" => Self::ExamReviewReduce,
            "ExamAggressiveValueMultiple" => Self::ExamAggressiveValueMultiple,
            "ExamAggressiveReduce" => Self::ExamAggressiveReduce,
            "ExamCardPlayAggressive" => Self::ExamCardPlayAggressive,
            "ExamFullPowerPoint" => Self::ExamFullPowerPoint,
            "ExamFullPowerPointReduce" => Self::ExamFullPowerPointReduce,
            "ExamFullPowerPointReduceCancellable" => Self::ExamFullPowerPointReduceCancellable,
            "ExamLessonBuff" => Self::ExamLessonBuff,
            "ExamLessonBuffReduce" => Self::ExamLessonBuffReduce,
            "ExamParameterBuffReduce" => Self::ExamParameterBuffReduce,
            "ExamParameterBuffMultiplePerTurnReduce" => Self::ExamParameterBuffMultiplePerTurnReduce,
            "ExamParameterBuffDependLessonBuff" => Self::ExamParameterBuffDependLessonBuff,
            "ExamLessonBuffPerSearchCount" => Self::ExamLessonBuffPerSearchCount,
            "ExamReviewValueMultiple" => Self::ExamReviewValueMultiple,
            "ExamReviewDependExamBlock" => Self::ExamReviewDependExamBlock,
            "ExamReviewDependExamCardPlayAggressive" => Self::ExamReviewDependExamCardPlayAggressive,
            "ExamLessonAddMultipleLessonBuff" => Self::ExamLessonAddMultipleLessonBuff,
            "ExamReviewDependReviewConsumptionSum" => Self::ExamReviewDependReviewConsumptionSum,
            "ExamReviewPerSearchCount" => Self::ExamReviewPerSearchCount,
            "ExamLessonBuffDependParameterBuff" => Self::ExamLessonBuffDependParameterBuff,
            "ExamStatusEnchant" => Self::ExamStatusEnchant,
            "ExamStatusEnchantEncore" => Self::ExamStatusEnchantEncore,
            "ExamCardDraw" => Self::ExamCardDraw,
            "ExamCardUpgrade" => Self::ExamCardUpgrade,
            "ExamCardDuplicate" => Self::ExamCardDuplicate,
            "ExamCardCreateSearch" => Self::ExamCardCreateSearch,
            "ExamCardCreateId" => Self::ExamCardCreateId,
            "ExamCardMove" => Self::ExamCardMove,
            "ExamCardShuffleDeckGrave" => Self::ExamCardShuffleDeckGrave,
            "ExamCardShuffleDeckLost" => Self::ExamCardShuffleDeckLost,
            "ExamHandGraveCountCardDraw" => Self::ExamHandGraveCountCardDraw,
            "ExamAddGrowEffect" => Self::ExamAddGrowEffect,
            "ExamForcePlayCardSearch" => Self::ExamForcePlayCardSearch,
            "ExamForcePlayCardSearchWithCost" => Self::ExamForcePlayCardSearchWithCost,
            "ExamEffectPerSearchCount" => Self::ExamEffectPerSearchCount,
            "ExamEffectTimer" => Self::ExamEffectTimer,
            "ExamEffectTimerEndTurn" => Self::ExamEffectTimerEndTurn,
            "ExamChainEffect"
            | "ExamChainEffectPerPassedTurn"
            | "ExamChainEffectPerRemainTurn" => Self::ExamChainEffect,
            "ExamLessonAddBlock" => Self::ExamLessonAddBlock,
            "ExamMultipleConcentrationLesson" => Self::ExamMultipleConcentrationLesson,
            "ExamMultipleFullPowerLesson" => Self::ExamMultipleFullPowerLesson,
            _ => Self::Unsupported,
        }
    }

    #[inline]
    pub(crate) const fn is_lesson_source(self) -> bool {
        matches!(
            self,
            Self::ExamLesson
                | Self::ExamMultipleLessonBuffLesson
                | Self::ExamLessonAddBlock
                | Self::ExamLessonFullPowerPoint
                | Self::ExamLessonPerSearchCount
                | Self::ExamLessonAddMultipleParameterBuff
                | Self::ExamLessonDependPlayCardCountSum
                | Self::ExamMultipleEnthusiasticLesson
                | Self::ExamMultipleConcentrationLesson
                | Self::ExamMultipleFullPowerLesson
        )
    }

    // IsLessonEffectType admits direct scoring effects, including those whose
    // value depends on a gauge. A status that might score later is not one.
    pub(crate) const fn is_lesson_effect(self) -> bool {
        self.is_lesson_source() || matches!(
            self,
            Self::ExamLessonFix
                | Self::ExamLessonDependBlock
                | Self::ExamLessonDependBlockAndSearchCount
                | Self::ExamLessonDependExamCardPlayAggressive
                | Self::ExamLessonDependExamReview
                | Self::ExamLessonDependParameterBuff
                | Self::ExamLessonDependStamina
                | Self::ExamLessonDependStaminaConsumptionSum
                | Self::ExamLessonDependBlockConsumptionSum
        )
    }
}

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum GrowKind {
    Other = 0,
    LessonAdd,
    LessonReduce,
    LessonCountAdd,
    LessonCountReduce,
    CostReduce,
    CostAdd,
    CostPenetrateReduce,
    CostPenetrateAdd,
    CostReviewReduce,
    CostReviewAdd,
    CostLessonBuffReduce,
    CostLessonBuffAdd,
    CostAggressiveReduce,
    CostAggressiveAdd,
    CostParameterBuffReduce,
    CostParameterBuffAdd,
    CostParameterBuffPerTurnReduce,
    CostFullPowerPointReduce,
    CostFullPowerPointAdd,
    BlockAdd,
    BlockReduce,
    ReviewAdd,
    ReviewReduce,
    AggressiveAdd,
    AggressiveReduce,
    LessonBuffAdd,
    LessonBuffReduce,
    FullPowerPointAdd,
    FullPowerPointReduce,
    LessonDependBlockAdd,
    LessonDependReviewAdd,
    LessonDependAggressiveAdd,
    Duration(DurationTarget, i8),
    EffectAdd,
    EffectChange,
    PlayTriggerChange,
    PlayEffectTriggerChange,
    PlayMovePositionChange,
    InitialAdd,
    StatusEnchantAdd,
    CardStatusEnchantChange,
}

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum DurationTarget {
    ParameterBuff, ParameterBuffPerTurn, StaminaDown, StaminaAdd,
}

impl DurationTarget {
    pub(crate) fn modifier(self, sign: i8, value: i32) -> (usize, i64) {
        (self as usize, i64::from(sign) * i64::from(value))
    }
}

impl GrowKind {
    pub(crate) fn parse(raw: &str) -> Self {
        let ty = raw.strip_prefix("ProduceCardGrowEffectType_").unwrap_or(raw);
        match ty {
            "LessonAdd" => Self::LessonAdd,
            "LessonReduce" => Self::LessonReduce,
            "LessonCountAdd" => Self::LessonCountAdd,
            "LessonCountReduce" => Self::LessonCountReduce,
            "CostReduce" => Self::CostReduce,
            "CostAdd" => Self::CostAdd,
            "CostPenetrateReduce" => Self::CostPenetrateReduce,
            "CostPenetrateAdd" => Self::CostPenetrateAdd,
            "CostReviewReduce" => Self::CostReviewReduce,
            "CostReviewAdd" => Self::CostReviewAdd,
            "CostLessonBuffReduce" => Self::CostLessonBuffReduce,
            "CostLessonBuffAdd" => Self::CostLessonBuffAdd,
            "CostAggressiveReduce" | "CostCardPlayAggressiveReduce" => Self::CostAggressiveReduce,
            "CostAggressiveAdd" | "CostCardPlayAggressiveAdd" => Self::CostAggressiveAdd,
            "CostParameterBuffReduce" => Self::CostParameterBuffReduce,
            "CostParameterBuffAdd" => Self::CostParameterBuffAdd,
            "CostParameterBuffMultiplePerTurnReduce" => Self::CostParameterBuffPerTurnReduce,
            "CostFullPowerPointReduce" => Self::CostFullPowerPointReduce,
            "CostFullPowerPointAdd" => Self::CostFullPowerPointAdd,
            "BlockAdd" => Self::BlockAdd,
            "BlockReduce" => Self::BlockReduce,
            "ReviewAdd" => Self::ReviewAdd,
            "ReviewReduce" => Self::ReviewReduce,
            "AggressiveAdd" => Self::AggressiveAdd,
            "AggressiveReduce" => Self::AggressiveReduce,
            "LessonBuffAdd" => Self::LessonBuffAdd,
            "LessonBuffReduce" => Self::LessonBuffReduce,
            "FullPowerPointAdd" => Self::FullPowerPointAdd,
            "FullPowerPointReduce" => Self::FullPowerPointReduce,
            "LessonDependBlockAdd" => Self::LessonDependBlockAdd,
            "LessonDependExamReviewAdd" => Self::LessonDependReviewAdd,
            "LessonDependExamCardPlayAggressiveAdd" => Self::LessonDependAggressiveAdd,
            "ParameterBuffTurnAdd" => Self::Duration(DurationTarget::ParameterBuff, 1),
            "ParameterBuffTurnReduce" => Self::Duration(DurationTarget::ParameterBuff, -1),
            "ParameterBuffMultiplePerTurnAdd" => Self::Duration(DurationTarget::ParameterBuffPerTurn, 1),
            "ParameterBuffMultiplePerTurnReduce" => Self::Duration(DurationTarget::ParameterBuffPerTurn, -1),
            "StaminaConsumptionDownTurnAdd" => Self::Duration(DurationTarget::StaminaDown, 1),
            "StaminaConsumptionDownTurnReduce" => Self::Duration(DurationTarget::StaminaDown, -1),
            "StaminaConsumptionAddTurnAdd" => Self::Duration(DurationTarget::StaminaAdd, 1),
            "StaminaConsumptionAddTurnReduce" => Self::Duration(DurationTarget::StaminaAdd, -1),
            "EffectAdd" => Self::EffectAdd,
            "EffectChange" => Self::EffectChange,
            "PlayTriggerChange" => Self::PlayTriggerChange,
            "PlayEffectTriggerChange" => Self::PlayEffectTriggerChange,
            "PlayMovePositionChange" | "PlayMovePositionTypeChange" => Self::PlayMovePositionChange,
            "InitialAdd" => Self::InitialAdd,
            "CardStatusEnchantAdd" | "StatusEnchantAdd" => Self::StatusEnchantAdd,
            "CardStatusEnchantChange" => Self::CardStatusEnchantChange,
            _ => Self::Other,
        }
    }
}

pub(crate) const FORM_IS_INITIAL: u8 = 1 << 0;
pub(crate) const FORM_END_TURN_LOST: u8 = 1 << 1;
pub(crate) const FORM_CAN_UPGRADE: u8 = 1 << 2;
pub(crate) const FORM_IS_ACT: u8 = 1 << 3;
pub(crate) const FORM_IS_MEN: u8 = 1 << 4;
pub(crate) const FORM_IS_TRB: u8 = 1 << 5;
pub(crate) const FORM_HAS_UNRESOLVED: u8 = 1 << 6;
pub(crate) const FORM_HAS_BLOCK: u8 = 1 << 7;

pub(crate) const FORM_STAT_LOST_PLAY: u8 = 1 << 0;
pub(crate) const FORM_STAT_GRAVE_PLAY: u8 = 1 << 1;
pub(crate) const FORM_STAT_RESTRICT: u8 = 1 << 2;
pub(crate) const FORM_ACCEPTS_LESSON_VALUE: u8 = 1 << 3;
pub(crate) const FORM_ACCEPTS_LESSON_COUNT: u8 = 1 << 4;
pub(crate) const FORM_HAS_LESSON_EFFECT: u8 = 1 << 5;

pub(crate) const SEARCH_STAT_NONE: u8 = 0;
pub(crate) const SEARCH_STAT_LOST_PLAY: u8 = 1;
pub(crate) const SEARCH_STAT_GRAVE_PLAY: u8 = 2;
pub(crate) const SEARCH_STAT_INITIAL: u8 = 3;
pub(crate) const SEARCH_STAT_RESTRICT: u8 = 4;
pub(crate) const SEARCH_STAT_OTHER: u8 = 5;

pub(crate) const COST_STAMINA: u8 = 0;
pub(crate) const COST_REVIEW: u8 = 1;
pub(crate) const COST_CONC: u8 = 2;
pub(crate) const COST_FPP: u8 = 3;
pub(crate) const COST_AGGR: u8 = 4;
pub(crate) const COST_GOOD: u8 = 5;
pub(crate) const COST_EXCELLENT: u8 = 6;

#[derive(Clone, Copy)]
pub(crate) struct FastForm {
    pub cost_type: u8,
    pub cost_val: i16,
    pub stamina: i16,
    pub force_stamina: i16,
    pub play_trigger: u16,
    pub play_move_pos: MovePos,
    pub move_trigger_type: u8,
    pub upgrade_form: u16,
    pub card_enchant: u16,
    pub upgrade_count: i8,
    pub flags: u8,
    pub status_bits: u8,
    pub plays_start: u32,
    pub plays_len: u16,
    pub moves_start: u32,
    pub moves_len: u16,
    pub id_hash: u64,
}

#[derive(Clone, Copy)]
pub(crate) struct FastPlayLink {
    pub effect_idx: u16,
    pub trigger_idx: u16,
}

#[derive(Clone, Copy)]
pub(crate) struct FastEffect {
    pub op: EffectOp,
    pub v1: i32,
    pub v2: i32,
    pub count: i16,
    pub lesson_count: i16,
    pub turns: i32,
    /// Lowercase operand used by duration grows, distinct from the handler's default/alias.
    pub duration_base: Option<i32>,
    pub non_lesson_source: bool,
    pub search_idx: u16,
    pub enchant_idx: u16,
    pub move_pos: MovePos,
    pub pick_is_select: bool,
    pub range_is_select: bool,
    pub pick_is_random: bool,
    pub pick_is_all: bool,
    pub pick_shortage: bool,
    pub pick_min: i8,
    pub pick_max: i8,
    pub pick_ref_search: u16,
    pub chain_start: u32,
    pub chain_len: u32,
    pub grow_start: u32,
    pub grow_len: u16,
    pub create_start: u32,
    pub create_len: u16,
    pub status_val_fallback: i32,
    pub status_turn_fallback: i16,
}

/// Cold search metadata for master effects (kept out of `FastEffect` to preserve hot L1 density).
#[derive(Clone, Copy)]
pub(crate) struct FastEffectMeta {
    pub effect_type_id: u16,
    pub lesson_count_target: bool,
    pub groups_start: u32,
    pub groups_len: u16,
}

#[derive(Clone, Copy)]
pub(crate) struct FastGrow {
    pub kind: GrowKind,
    pub value: i32,
    pub play_effect_idx: u16,
    pub groups_start: u32,
    pub groups_len: u16,
}

#[derive(Clone, Copy)]
pub(crate) struct FastClause {
    pub kind: ClauseKind,
    pub need: i32,
    pub negated: bool,
    pub less: bool,
    pub search_idx: u16,
}

#[derive(Clone, Copy)]
pub(crate) struct FastTrigger {
    pub phase: PhaseKind,
    pub value: i32,
    pub play_search_idx: u16,
    pub play_search_is_self: bool,
    pub lesson_attr: u8, // 0=Any, 1=Vocal, 2=Dance, 3=Visual
    pub clauses_start: u32,
    pub clauses_len: u16,
}

#[derive(Clone, Copy)]
pub(crate) struct FastEnchantDef {
    pub trigger_idx: u16,
    pub phase: PhaseKind,
    pub value: i32,
    pub play_search_idx: u16,
    pub play_search_is_self: bool,
    pub lesson_attr: u8,
    pub watch: WatchKind,
    pub watch_attr: u8, // 0=Any, 1=Vocal, 2=Dance, 3=Visual
    pub effects_start: u32,
    pub effects_len: u16,
    pub grows_start: u32,
    pub grows_len: u16,
    pub default_charges: i16, // -1 = unlimited
    pub per_turn_limit: i8,
    pub clauses_start: u32,
    pub clauses_len: u16,
}

#[derive(Clone, Copy)]
pub(crate) struct FastPoolEntry {
    pub form_idx: u16,
    pub copies: u16,
    pub plan_code: u8, // 0=Common, 1=Plan1, 2=Plan2, 3=Plan3, 4=Other
}

#[derive(Clone, Copy)]
pub(crate) struct FastSearch {
    pub pos: SearchPos,
    pub order: SearchOrder,
    pub limit: i16,
    pub is_direct_pos: bool,
    pub is_fresh_pool: bool,
    pub is_self: bool,
    pub filter_bits: u16,
    pub pool_start: u32,
    pub pool_len: u16,
}

/// Cold native-search metadata for `FastSearch` (only read on `card_matches_search_native_slow`).
#[derive(Clone, Copy)]
pub(crate) struct FastSearchMeta {
    pub upgrade_mask: u16,
    pub status_kind: u8,
    pub want_effect_type_id: u16,
    pub groups_start: u32,
    pub groups_len: u16,
}

/// Keep unresolved operands in their exact execution positions. Only invalid
/// links need diagnostic storage; normal chains remain dense u16 indices.
#[derive(Clone, Default)]
pub(crate) struct ChainLinks {
    ids: Vec<u16>,
    missing: HashMap<usize, std::sync::Arc<str>>,
}

impl ChainLinks {
    fn missing(&mut self, msg: String) {
        self.missing.insert(self.ids.len(), msg.into());
        self.ids.push(NONE16);
    }

    pub(crate) fn resolve(&self, pos: usize) -> Result<u16, std::sync::Arc<str>> {
        match self.ids[pos] {
            NONE16 => Err(self.missing[&pos].clone()),
            id => Ok(id),
        }
    }
}

pub(crate) struct FastMaster {
    pub forms: Box<[FastForm]>,
    pub form_ids: Box<[std::sync::Arc<str>]>,
    pub play_links: Box<[FastPlayLink]>,
    pub move_links: Box<[FastPlayLink]>,
    pub effects: Box<[FastEffect]>,
    pub effect_meta: Box<[FastEffectMeta]>,
    pub chain_effects: ChainLinks,
    pub grow_ids: Box<[u16]>,
    pub create_forms: Box<[u16]>,
    pub grows: Box<[FastGrow]>,
    pub grow_id_strs: Box<[std::sync::Arc<str>]>,
    pub groups: Box<[u16]>,
    pub triggers: Box<[FastTrigger]>,
    pub has_score_predicate: bool,
    pub clauses: Box<[FastClause]>,
    pub enchants: Box<[FastEnchantDef]>,
    pub enchant_ids: Box<[std::sync::Arc<str>]>,
    pub enchant_effects: Box<[u16]>,
    pub enchant_grows: Box<[u16]>,
    pub searches: Box<[FastSearch]>,
    pub search_meta: Box<[FastSearchMeta]>,
    pub search_static_form_bits: Box<[OnceLock<Box<[u64]>>]>,
    pub pool_entries: Box<[FastPoolEntry]>,
    pub enchant_by_id: HashMap<Box<str>, u16>,
    pub grow_by_id: HashMap<Box<str>, u16>,
    pub drink_effects_map: HashMap<Box<str>, (u32, u16)>,
    pub drink_effect_ids: Box<[u16]>,
    pub plan_ids: HashMap<Box<str>, u8>,
    pub full_power_grow_search_hosted: u16,
    pub full_power_grow_search_native: u16,
    pub full_power_grow_id: u16,
}

impl FastMaster {
    #[inline(always)]
    pub(crate) fn form_id_str(&self, fi: u16) -> &str {
        self.form_ids
            .get(fi as usize)
            .map_or("", |s| s.as_ref())
    }
}

#[derive(Clone, Copy)]
pub(crate) struct FastSupport {
    pub filter_attr: u8, // 0=Any, 1=Vocal, 2=Dance, 3=Visual
    pub search_idx: u16,
    pub permil: i16,
    pub id_idx: u8,
}

pub(crate) const GIM_ONCE: u8 = 1 << 0;
pub(crate) const GIM_EVERY: u8 = 1 << 1;
pub(crate) const GIM_PER_TURN: u8 = 1 << 2;
pub(crate) const GIM_REARM_PER_TURN: u8 = 1 << 3;
pub(crate) const GIM_PASSIVE: u8 = 1 << 4;
pub(crate) const GIM_HAS_COND: u8 = 1 << 5;

#[derive(Clone, Copy)]
pub(crate) struct FastGimmickAction {
    /// 0=effect, 1=status, 2=enthusiastic, 3=block, 4=scaledBlock, 5=blockPercentParameter,
    /// 6=extraTurn, 7=review, 8=staminaReduce, 9=staminaRecover
    pub op: u8,
    pub status_kind: u8,
    pub effect_idx: u16,
    pub value: i32,
    pub turns: i16,
}

#[derive(Clone, Copy)]
pub(crate) struct FastGimmick {
    pub phase: u8, // 0=turnStart, 1=turnEnd, 2=onAggressive, 3=other
    pub flags: u8,
    pub attr: u8,  // 0=any, 1=vocal, 2=dance, 3=visual
    pub cond_check: u8, // 0=default (>= or <= for Down/Less), 1=Not (<), 2=Lower (<=)
    pub cond_kind: ClauseKind,
    pub cond_is_down: bool,
    pub cond_is_presence: bool,
    pub turn_start: i16,
    pub max_uses: i16, // -1 = unlimited
    pub cond_need: i32,
    pub cond_search_idx: u16,
    pub actions_start: u16,
    pub actions_len: u16,
}

#[derive(Clone, Copy)]
pub(crate) struct FastCustomRule {
    /// 0 = EffectAdd (effect_idx, trigger_idx)
    /// 1 = EffectChange (target_idx = old effect_idx, effect_idx = new effect_idx)
    /// 2 = PlayEffectTriggerChange (target_idx = old trigger_idx or NONE16 for any, trigger_idx = new trigger_idx)
    pub kind: u8,
    pub target_idx: u16,
    pub effect_idx: u16,
    pub trigger_idx: u16,
}

/// Immutable compiled opening/round rules, shared across all forks via `Arc<FastRound>`.
/// Rebound customizer rules for a customized card at a specific upgrade level
/// (`EffectChange`, `PlayEffectTriggerChange`, `EffectAdd`, `CardStatusEnchantChange`,
/// `PlayTriggerChange`, `PlayMovePositionChange`). Keyed by `(grown_slot, up)`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CustomUpVariant {
    pub grown_slot: u8,
    pub up: i8,
    pub rules_start: u16,
    pub rules_len: u8,
    pub growth_enchant: u16,
    pub play_trigger: u16,
    pub play_move: MovePos,
}

#[derive(Clone)]
pub(crate) struct IntrinsicLesson {
    pub key: std::sync::Arc<str>,
    pub value: i32,
    pub hits: i32,
    pub value_delta: i32,
    pub hits_delta: i32,
}

#[derive(Clone)]
pub(crate) struct FastRound {
    pub settings: Settings,
    pub strict: bool,
    pub turn_end_recovery: i32,
    pub grave_recycle: bool,
    pub reset_block: bool,
    pub reset_aggressive: bool,
    pub no_draw: bool,
    pub hosted_audition: bool,
    pub select_menu_limit: u16,
    pub extend_last_target: bool,
    pub delay_mode: u8, // 0=off, 1=raw, 2=bonus, 3=add
    pub route_own: bool,
    pub turn_scoring: bool,
    pub has_score_predicate: bool,
    pub plan_code: u8,
    pub judge_weights: Option<[f64; 3]>,
    pub attr_permils: [i32; 3], // vocal, dance, visual
    pub n_turn_targets: u16,
    pub n_turn_permils: u16,
    pub turn_targets_inline: [u8; 32], // 0=None, 1=Vocal, 2=Dance, 3=Visual
    pub turn_permils_inline: [i32; 32],
    pub extra_turn_targets: Box<[u8]>,
    pub extra_turn_permils: Box<[i32]>,
    pub supports: Box<[FastSupport]>,
    pub gimmicks: Box<[FastGimmick]>,
    pub gimmick_actions: Vec<FastGimmickAction>,
    /// Per-card customizer rules (`EffectChange`, `PlayEffectTriggerChange`, `EffectAdd`) applied live to `form.play_links`
    pub custom_play_rules: Vec<FastCustomRule>,
    /// A card stores a one-based handle, so clones/duplicates share immutable
    /// transforms. Each slot is max(base + delta, floor); zero floor is identity.
    pub duration_profiles: Vec<[(i64, i64); 4]>,
    /// Per-upgrade-level rebound rules for customized cards (supporting temporary/permanent upgrades & reverts)
    pub custom_up_variants: Vec<CustomUpVariant>,
    /// Pre-bound drinks for this opening (`(start, len)` into `FastMaster::drink_effect_ids`)
    pub drink_spans: [(u32, u16); 8],
    pub drink_hashes: [u64; 8],
    pub drink_timing: [u8; 8],
    pub extra_drink_spans: Vec<(u32, u16)>,
    pub extra_drink_hashes: Vec<u64>,
    pub extra_drink_timing: Vec<u8>,
    /// Extra enchants from opening (e.g. item/gimmick enchants with custom clauses/fire_turns)
    pub opening_enchants: Vec<FastEnchantDef>,
    pub opening_enchant_ids: Vec<std::sync::Arc<str>>,
    pub opening_enchant_effects: Vec<u16>,
    pub opening_enchant_grows: Vec<u16>,
    pub opening_enchant_clauses: Vec<FastClause>,
    /// Compiled inline effects (`EffectBinding::Inline` from enchants, scheduled timers, or gimmicks)
    pub inline_effects: Vec<FastEffect>,
    /// Original operands for cold wire projection and effect identity diagnostics.
    pub inline_effect_rows: Vec<Result<Cell, String>>,
    pub inline_chain_effects: ChainLinks,
    pub inline_grow_ids: Vec<u16>,
    pub inline_create_forms: Vec<u16>,
    /// Sorted form indices for `produceCardBlackList` and `planIgnoreProduceCardWhiteList`
    pub card_blacklist_forms: Vec<u16>,
    pub plan_whitelist_forms: Vec<u16>,
    /// Native integer grow IDs for cards with static/imported growth affecting search filters
    pub card_search_grows_spans: Vec<(u32, u16)>,
    pub card_search_grows: Vec<u16>,
    /// Drink ID strings parallel to drink slots (for audit `op: "drink", id: ...` lookup)
    pub drink_ids: Vec<std::sync::Arc<str>>,
    pub exam_rules: ExamRules,
    pub select_plan_three: bool,
    pub select_effect_type: Box<str>,
    /// Per-card customizer raw modifiers for `evaluate_card_select` tie-breaking (indexed by card handle)
    pub card_custom_raw: Vec<Cell>,
    /// Immutable first-play changes, shared by duplicates of the same physical card.
    pub intrinsic_lessons: Vec<IntrinsicLesson>,
}

impl FastRound {
    pub(crate) fn bind_intrinsic_lesson(
        &mut self, fc: &mut super::state::FastCard, mods: &[Cell],
        old_key: &str, old_value: i32, old_hits: i32,
    ) {
        use std::fmt::Write;
        let mut key = String::new();
        let (mut value, mut hits) = (0, 0);
        for m in mods {
            let ty = s(&m["growType"]);
            let v = n(&m["value"]);
            match GrowKind::parse(ty) {
                GrowKind::LessonAdd => value += v,
                GrowKind::LessonCountAdd => hits += v,
                _ => continue,
            }
            if !key.is_empty() { key.push('|'); }
            let effect = s(&m["effectId"]);
            let effect = if effect.is_empty() { s(&m["growEffectId"]) } else { effect };
            write!(key, "{ty}:{v}:{effect}").unwrap();
        }
        if key != old_key {
            fc.intrinsic_lesson = self.intrinsic_lessons.len() as u16;
            fc.added_grow_count |= super::state::GROW_CUSTOM_LESSON_UNAPPLIED;
            self.intrinsic_lessons.push(IntrinsicLesson {
                key: key.into(), value, hits, value_delta: value - old_value, hits_delta: hits - old_hits,
            });
        }
    }

    pub(crate) fn extend_duration(&mut self, handle: u32, (slot, delta): (usize, i64)) -> u32 {
        let mut profile = if handle == 0 { [(0, 0); 4] } else { self.duration_profiles[handle as usize - 1] };
        let (sum, floor) = &mut profile[slot];
        *sum += delta;
        *floor = if *floor == 0 { 1 } else { (*floor + delta).max(1) };
        self.duration_profiles.push(profile);
        self.duration_profiles.len() as u32
    }

    #[inline(always)]
    pub(crate) fn custom_up_variant(&self, grown_slot: u8, up: i8) -> Option<&CustomUpVariant> {
        if self.custom_up_variants.is_empty() || grown_slot == NONE8 {
            return None;
        }
        self.custom_up_variants
            .iter()
            .find(|v| v.grown_slot == grown_slot && v.up == up)
    }

    pub(crate) fn compile_custom_variant(
        &mut self,
        master: &Master,
        fm: &FastMaster,
        grown_slot: u8,
        up: i8,
        cmods: &[Cell],
        added_mods: &[Cell],
    ) -> CustomUpVariant {
        let start_idx = self.custom_play_rules.len();
        let mut growth_enchant = NONE16;
        let mut play_trigger = NONE16;
        let mut play_move = MovePos::Default;
        for mods in [cmods, added_mods] {
            for m in mods {
                let gk = GrowKind::parse(s(&m["growType"]));
                match gk {
                    GrowKind::PlayTriggerChange => {
                        let tid = s(&m["triggerId"]);
                        if let Some(ti) = master.trigger_index(tid) {
                            play_trigger = ti as u16;
                        }
                    }
                    GrowKind::PlayMovePositionChange => {
                        let mp = MovePos::parse(s(&m["movePositionType"]));
                        if mp != MovePos::Default {
                            play_move = mp;
                        }
                    }
                    GrowKind::CardStatusEnchantChange => {
                        let eid = s(&m["statusEnchantId"]);
                        if !eid.is_empty()
                            && !arr(&master.enchant(eid)["produceCardGrowEffectIds"]).is_empty()
                        {
                            if let Some(&eidx) = fm.enchant_by_id.get(eid) {
                                growth_enchant = eidx;
                            }
                        }
                    }
                    GrowKind::EffectChange => {
                        let new_eid = s(&m["effectId"]);
                        if let Some(new_ei) = master.effect_index(new_eid) {
                            for t in arr(&m["targetEffectIds"]) {
                                if let Some(old_ei) = master.effect_index(s(t)) {
                                    self.custom_play_rules.push(FastCustomRule {
                                        kind: 1,
                                        target_idx: old_ei as u16,
                                        effect_idx: new_ei as u16,
                                        trigger_idx: NONE16,
                                    });
                                }
                            }
                        }
                    }
                    GrowKind::PlayEffectTriggerChange => {
                        let new_tid = s(&m["triggerId"]);
                        let new_ti = master.trigger_index(new_tid).map_or(NONE16, |x| x as u16);
                        let targets = arr(&m["targetTriggerIds"]);
                        if targets.is_empty() {
                            self.custom_play_rules.push(FastCustomRule {
                                kind: 2,
                                target_idx: NONE16,
                                effect_idx: NONE16,
                                trigger_idx: new_ti,
                            });
                        } else {
                            for t in targets {
                                if let Some(old_ti) = master.trigger_index(s(t)) {
                                    self.custom_play_rules.push(FastCustomRule {
                                        kind: 2,
                                        target_idx: old_ti as u16,
                                        effect_idx: NONE16,
                                        trigger_idx: new_ti,
                                    });
                                }
                            }
                        }
                    }
                    GrowKind::EffectAdd => {
                        let add_eid = s(&m["effectId"]);
                        if let Some(add_ei) = master.effect_index(add_eid) {
                            let tidx = if !s(&m["triggerId"]).is_empty() {
                                master.trigger_index(s(&m["triggerId"])).map_or(NONE16, |x| x as u16)
                            } else {
                                NONE16
                            };
                            self.custom_play_rules.push(FastCustomRule {
                                kind: 0,
                                target_idx: NONE16,
                                effect_idx: add_ei as u16,
                                trigger_idx: tidx,
                            });
                        }
                    }
                    _ => {}
                }
            }
        }
        let rlen = self.custom_play_rules.len() - start_idx;
        let (rules_start, rules_len) = if rlen > 0 && start_idx <= u16::MAX as usize && rlen <= u8::MAX as usize {
            (start_idx as u16, rlen as u8)
        } else {
            (0, 0)
        };
        CustomUpVariant {
            grown_slot,
            up,
            rules_start,
            rules_len,
            growth_enchant,
            play_trigger,
            play_move,
        }
    }

    #[inline(always)]
    pub(crate) fn is_blacklisted(&self, fi: u16) -> bool {
        !self.card_blacklist_forms.is_empty() && self.card_blacklist_forms.binary_search(&fi).is_ok()
    }
    #[inline(always)]
    pub(crate) fn is_whitelisted(&self, fi: u16) -> bool {
        !self.plan_whitelist_forms.is_empty() && self.plan_whitelist_forms.binary_search(&fi).is_ok()
    }
    #[inline(always)]
    pub(crate) fn turn_target_at(&self, i: usize) -> u8 {
        if i < 32 {
            self.turn_targets_inline[i]
        } else {
            self.extra_turn_targets[i - 32]
        }
    }
    #[inline(always)]
    pub(crate) fn turn_permil_at(&self, i: usize) -> i32 {
        if i < 32 {
            self.turn_permils_inline[i]
        } else {
            self.extra_turn_permils[i - 32]
        }
    }
    #[inline(always)]
    pub(crate) fn drink_span(&self, slot: usize) -> (u32, u16) {
        if slot < 8 {
            self.drink_spans[slot]
        } else {
            self.extra_drink_spans[slot - 8]
        }
    }
    #[inline(always)]
    pub(crate) fn drink_hash(&self, slot: usize) -> u64 {
        if slot < 8 {
            self.drink_hashes[slot]
        } else {
            self.extra_drink_hashes[slot - 8]
        }
    }
    pub(crate) fn compile_inline_effect(&mut self, row: &Cell, master: &Master, fm: &FastMaster) -> u16 {
        let mut dummy_groups = Vec::new();
        let mut dummy_et_map = HashMap::new();
        let mut dummy_grp_map = HashMap::new();
        let (ef, _meta) = compile_effect_row(
            row,
            master,
            &fm.enchant_by_id,
            &fm.grow_by_id,
            &mut self.inline_chain_effects,
            &mut self.inline_grow_ids,
            &mut self.inline_create_forms,
            &mut dummy_groups,
            &mut dummy_et_map,
            &mut dummy_grp_map,
        );
        let idx = self.inline_effects.len() as u16;
        self.inline_effects.push(ef);
        self.inline_effect_rows.push(Ok(row.clone()));
        EFF_INLINE_BIT | idx
    }
    pub(crate) fn push_unmodeled_inline_effect(&mut self, message: String) -> u16 {
        let idx = self.inline_effects.len() as u16;
        self.inline_effect_rows.push(Err(message));
        self.inline_effects.push(FastEffect {
            op: EffectOp::Unsupported,
            v1: 0,
            v2: 0,
            count: 0,
            lesson_count: 1,
            turns: 0,
            duration_base: None,
            non_lesson_source: true,
            search_idx: NONE16,
            enchant_idx: NONE16,
            move_pos: MovePos::Default,
            pick_is_select: false,
            range_is_select: false,
            pick_is_random: false,
            pick_is_all: false,
            pick_shortage: false,
            pick_min: 0,
            pick_max: 0,
            pick_ref_search: NONE16,
            chain_start: 0,
            chain_len: 0,
            grow_start: 0,
            grow_len: 0,
            create_start: 0,
            create_len: 0,
            status_val_fallback: 0,
            status_turn_fallback: 0,
        });
        EFF_INLINE_BIT | idx
    }
}

#[inline]
pub(crate) fn attr_code(name: &str) -> u8 {
    let tail = name.rsplit_once('_').map_or(name, |(_, t)| t);
    let tail = tail.strip_prefix("Lesson").unwrap_or(tail);
    if tail.eq_ignore_ascii_case("vocal") {
        1
    } else if tail.eq_ignore_ascii_case("dance") {
        2
    } else if tail.eq_ignore_ascii_case("visual") {
        3
    } else {
        0
    }
}

fn norm_key_str(v: &str) -> String {
    v.bytes()
        .filter(u8::is_ascii_alphanumeric)
        .map(|b| (b.to_ascii_uppercase()) as char)
        .collect()
}

fn norm_key_cell(v: &Cell) -> String {
    match v {
        Cell::String(s) => norm_key_str(s),
        Cell::Number(num) => norm_key_str(&num.to_string()),
        Cell::Bool(b) => norm_key_str(if *b { "true" } else { "false" }),
        _ => String::new(),
    }
}

fn intern_u16(map: &mut HashMap<Box<str>, u16>, raw: &str) -> u16 {
    let k = norm_key_str(raw);
    if k.is_empty() {
        return 0;
    }
    if let Some(&id) = map.get(k.as_str()) {
        return id;
    }
    let next = (map.len() + 1).min(u16::MAX as usize - 1) as u16;
    map.insert(k.into_boxed_str(), next);
    next
}

fn intern_cell_u16(map: &mut HashMap<Box<str>, u16>, v: &Cell) -> u16 {
    let k = norm_key_cell(v);
    if k.is_empty() {
        return 0;
    }
    if let Some(&id) = map.get(k.as_str()) {
        return id;
    }
    let next = (map.len() + 1).min(u16::MAX as usize - 1) as u16;
    map.insert(k.into_boxed_str(), next);
    next
}

pub(crate) fn intern_plan_code(plan_ids: &mut HashMap<Box<str>, u8>, raw: &str) -> u8 {
    let t = raw.trim_start_matches("ProducePlanType_");
    if t.is_empty() {
        return u8::MAX;
    }
    if t.eq_ignore_ascii_case("common") {
        return 0;
    }
    if t.eq_ignore_ascii_case("plan1") {
        return 1;
    }
    if t.eq_ignore_ascii_case("plan2") {
        return 2;
    }
    if t.eq_ignore_ascii_case("plan3") {
        return 3;
    }
    let lower = t.to_ascii_lowercase();
    if let Some(&code) = plan_ids.get(lower.as_str()) {
        return code;
    }
    let next = (4 + plan_ids.len()).min(254) as u8;
    plan_ids.insert(lower.into_boxed_str(), next);
    next
}

fn parse_search_pos(raw: &str, has_pool: bool) -> SearchPos {
    if has_pool {
        return SearchPos::RandomPool;
    }
    let lower = raw.to_ascii_lowercase();
    if lower.contains("randompool") {
        SearchPos::RandomPool
    } else if lower.contains("playhand") {
        SearchPos::Hand
    } else if lower.contains("target") || lower.contains("self") || lower.contains("playing") {
        SearchPos::Target
    } else if lower.contains("hold") {
        SearchPos::Hold
    } else if lower.contains("notlost") {
        SearchPos::NotLost
    } else if lower.contains("deckgrave") || (lower.contains("deck") && lower.contains("grave")) {
        SearchPos::DeckGrave
    } else if lower.contains("handgrave") || (lower.contains("hand") && lower.contains("grave")) {
        SearchPos::HandGrave
    } else if lower.contains("deckhand") || (lower.contains("deck") && lower.contains("hand")) {
        SearchPos::DeckHand
    } else if lower.contains("hand") {
        SearchPos::Hand
    } else if lower.contains("grave") {
        SearchPos::Grave
    } else if lower.contains("lost") {
        SearchPos::Lost
    } else if lower.is_empty() || lower.contains("deckall") {
        SearchPos::DeckAll
    } else {
        // Matches `pools.rs:611`: unrecognized cardPositionType defaults to Deck.
        SearchPos::Deck
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_effect_row(
    row: &Cell,
    master: &Master,
    enchant_by_id: &HashMap<Box<str>, u16>,
    grow_by_id: &HashMap<Box<str>, u16>,
    chain_effects: &mut ChainLinks,
    grow_ids: &mut Vec<u16>,
    create_forms: &mut Vec<u16>,
    groups_out: &mut Vec<u16>,
    effect_type_ids: &mut HashMap<Box<str>, u16>,
    group_ids: &mut HashMap<Box<str>, u16>,
) -> (FastEffect, FastEffectMeta) {
    let ty_s = if !s(&row["effectType"]).is_empty() {
        s(&row["effectType"])
    } else {
        s(&row["EffectType"])
    };
    let op = EffectOp::parse(ty_s);
    let effect_type_id = intern_u16(effect_type_ids, ty_s);
    let groups_start = groups_out.len() as u32;
    for g in arr(&row["effectGroupIds"]) {
        let gid = intern_cell_u16(group_ids, g);
        if gid != 0 {
            groups_out.push(gid);
        }
    }
    let groups_len = (groups_out.len() as u32 - groups_start) as u16;
    let v1 = n(if row["effectValue1"].is_null() { &row["EffectValue1"] } else { &row["effectValue1"] });
    let v2 = n(if row["effectValue2"].is_null() { &row["EffectValue2"] } else { &row["effectValue2"] });
    let lc = &row["effectCount"];
    let hits = n(lc);
    let count = if lc.is_null() { n(&row["EffectCount"]) } else { hits } as i16;
    let lesson_count = (if hits == 0 { 1 } else { hits }) as i16;
    let turns = n(if row["effectTurn"].is_null() { &row["EffectTurn"] } else { &row["effectTurn"] });
    let non_lesson_source = !ty_s.is_empty() && !op.is_lesson_source();
    let sid = if !s(&row["produceCardSearchId"]).is_empty() {
        s(&row["produceCardSearchId"])
    } else {
        s(&row["ProduceCardSearchId"])
    };
    let search_idx = master.search_index(sid).map_or(NONE16, |i| i as u16);
    let op = if op == EffectOp::ExamCardMove && !sid.is_empty() && search_idx == NONE16 {
        EffectOp::MissingCardMoveSearch
    } else {
        op
    };
    let eid = if !s(&row["produceExamStatusEnchantId"]).is_empty() {
        s(&row["produceExamStatusEnchantId"])
    } else {
        s(&row["ProduceExamStatusEnchantId"])
    };
    let enchant_idx = enchant_by_id.get(eid).copied().unwrap_or(NONE16);
    let (status_val_fallback, status_turn_fallback) = if !eid.is_empty() {
        let erow = master.enchant(eid);
        if erow.is_null() {
            (0, 0)
        } else {
            let sv = {
                let a = n(&erow["effectValue1"]);
                if a != 0 { a } else { n(&erow["value"]) }
            };
            let st = {
                let a = n(&erow["effectTurn"]);
                if a != 0 { a } else { n(&erow["turn"]) }
            };
            (sv, st as i16)
        }
    } else {
        (0, 0)
    };
    let mp = if !s(&row["movePositionType"]).is_empty() {
        s(&row["movePositionType"])
    } else {
        s(&row["MovePositionType"])
    };
    let pr = s(&row["pickRangeType"]);
    let pick_is_select = pr.to_ascii_lowercase().contains("select");
    let range = if pr.is_empty() && search_idx != NONE16 {
        s(&master.search(sid)["pickRangeType"])
    } else { pr };
    let range_is_select = range.to_ascii_lowercase().contains("select");
    let pick_is_random = range.to_ascii_lowercase().contains("random");
    let pick_is_all = crate::tail(pr).eq_ignore_ascii_case("All");
    let pick_shortage = s(&row["pickCountType"]).to_ascii_lowercase().ends_with("shortage");
    let pick_min = n(&row["pickCountMin"]) as i8;
    let pick_max = n(&row["pickCountMax"]) as i8;
    let pick_ref_search = master
        .search_index(s(&row["pickCountReferenceProduceCardSearchId"]))
        .map_or(NONE16, |i| i as u16);

    let chain_start = chain_effects.ids.len() as u32;
    let chain = arr(if row["chainProduceExamEffectIds"].is_null() {
        &row["ChainProduceExamEffectIds"]
    } else {
        &row["chainProduceExamEffectIds"]
    });
    let single = if s(&row["chainProduceExamEffectId"]).is_empty() {
        &row["ChainProduceExamEffectId"]
    } else {
        &row["chainProduceExamEffectId"]
    };
    let timer = matches!(op, EffectOp::ExamEffectTimer | EffectOp::ExamEffectTimerEndTurn);
    let children = match op {
        EffectOp::ExamChainEffect if chain.is_empty() => {
            chain_effects.missing(format!("{ty_s} without chain effects"));
            &[][..]
        }
        EffectOp::ExamChainEffect => chain,
        EffectOp::ExamEffectPerSearchCount if !s(single).is_empty() => std::slice::from_ref(single),
        _ if timer && chain.is_empty() => std::slice::from_ref(single),
        _ if timer => chain,
        _ => &[],
    };
    for child in children {
        if let Some(index) = master.effect_index(s(child)) {
            chain_effects.ids.push(index as u16);
        } else if timer {
            let id = row["id"].as_str().filter(|s| !s.is_empty()).unwrap_or(s(&row["Id"]));
            chain_effects.missing(format!("timer effect {id} references unknown effect {child}"));
        } else {
            chain_effects.missing(format!("chain references unknown effect {child}"));
        }
    }
    let chain_len = chain_effects.ids.len() as u32 - chain_start;

    let grow_start = grow_ids.len() as u32;
    let g_field = if !row["produceCardGrowEffectIds"].is_null() {
        &row["produceCardGrowEffectIds"]
    } else {
        &row["ProduceCardGrowEffectIds"]
    };
    for g in refs(g_field, "id") {
        if let Some(&gi) = grow_by_id.get(g) {
            grow_ids.push(gi);
        }
    }
    let grow_len = (grow_ids.len() as u32 - grow_start) as u16;

    let create_start = create_forms.len() as u32;
    let tcid = s(&row["targetProduceCardId"]);
    if !tcid.is_empty() {
        let tup = n(&row["targetUpgradeCount"]).max(0);
        if let Some(fi) = master.form_index_of(tcid, tup).or_else(|| master.form_index_of(tcid, 0)) {
            create_forms.push(fi as u16);
        }
    } else {
        for cid in refs(&row["produceCardIds"], "id") {
            if let Some(fi) = master.form_index_of(cid, 0) {
                create_forms.push(fi as u16);
            }
        }
    }
    let create_len = (create_forms.len() as u32 - create_start) as u16;

    (
        FastEffect {
            op,
            v1,
            v2,
            count,
            lesson_count,
            turns,
            duration_base: match s(&row["effectType"]) {
                "ProduceExamEffectType_ExamParameterBuff"
                | "ProduceExamEffectType_ExamParameterBuffMultiplePerTurn"
                | "ProduceExamEffectType_ExamStaminaConsumptionDown"
                | "ProduceExamEffectType_ExamStaminaConsumptionAdd" => Some(n(&row["effectTurn"])),
                _ => None,
            },
            non_lesson_source,
            search_idx,
            enchant_idx,
            move_pos: MovePos::parse(mp),
            pick_is_select,
            range_is_select,
            pick_is_random,
            pick_is_all,
            pick_shortage,
            pick_min,
            pick_max,
            pick_ref_search,
            chain_start,
            chain_len,
            grow_start,
            grow_len,
            create_start,
            create_len,
            status_val_fallback,
            status_turn_fallback,
        },
        FastEffectMeta {
            effect_type_id,
            lesson_count_target: ty_s.starts_with("ProduceExamEffectType_ExamLesson"),
            groups_start,
            groups_len,
        },
    )
}

impl FastMaster {
    pub(crate) fn compile(master: &Master) -> Self {
        let card_rows = master.table("ProduceCard");
        let effect_rows = master.table("ProduceExamEffect");
        let trigger_rows = master.table("ProduceExamTrigger");
        let search_rows = master.table("ProduceCardSearch");
        let grow_rows = master.table("ProduceCardGrowEffect");
        let enchant_rows = master.table("ProduceExamStatusEnchant");
        let card_enchant_rows = master.table("ProduceCardStatusEnchant");

        let mut effect_type_ids: HashMap<Box<str>, u16> = HashMap::new();
        let mut group_ids: HashMap<Box<str>, u16> = HashMap::new();
        let mut plan_ids: HashMap<Box<str>, u8> = HashMap::new();
        let mut groups: Vec<u16> = Vec::new();

        // 1. Compile Grows
        let mut grows = Vec::with_capacity(grow_rows.len());
        let mut grow_id_strs: Vec<std::sync::Arc<str>> = Vec::with_capacity(grow_rows.len());
        let mut grow_by_id = HashMap::with_capacity(grow_rows.len());
        for (gi, row) in grow_rows.iter().enumerate() {
            let id = s(&row["id"]);
            grow_id_strs.push(std::sync::Arc::from(id));
            if !id.is_empty() && gi < NONE16 as usize {
                grow_by_id.insert(Box::from(id), gi as u16);
            }
            let ty_raw = if !s(&row["effectType"]).is_empty() {
                s(&row["effectType"])
            } else {
                s(&row["growType"])
            };
            let kind = GrowKind::parse(ty_raw);
            let value = n(&row["value"]);
            let pe_id = if !s(&row["playProduceExamEffectId"]).is_empty() {
                s(&row["playProduceExamEffectId"])
            } else {
                s(&row["effectId"])
            };
            let play_effect_idx = master.effect_index(pe_id).map_or(NONE16, |i| i as u16);
            let g_start = groups.len() as u32;
            for g in arr(&row["effectGroupIds"]) {
                let gid = intern_cell_u16(&mut group_ids, g);
                if gid != 0 {
                    groups.push(gid);
                }
            }
            let g_len = (groups.len() as u32 - g_start) as u16;
            grows.push(FastGrow {
                kind,
                value,
                play_effect_idx,
                groups_start: g_start,
                groups_len: g_len,
            });
        }

        // 2. Compile Triggers
        let mut triggers = Vec::with_capacity(trigger_rows.len());
        let mut clauses = Vec::new();
        for (ti, row) in trigger_rows.iter().enumerate() {
            let phase = PhaseKind::parse(s(&row["phaseTypes"][0]));
            let value = n(&row["phaseValues"][0]);
            let sid = if !s(&row["playProduceCardSearchId"]).is_empty() {
                s(&row["playProduceCardSearchId"])
            } else {
                s(&row["produceCardSearchId"])
            };
            let play_search_idx = master.search_index(sid).map_or(NONE16, |i| i as u16);
            let sr = master.search(sid);
            let play_search_is_self = sid.is_empty() || sr.is_null() || b(&sr["isSelf"]);
            let lesson_attr = attr_code(s(&row["lessonType"]));
            let clauses_start = clauses.len() as u32;
            for cl in master.trigger_clauses(ti) {
                clauses.push(FastClause {
                    kind: cl.kind,
                    need: cl.need,
                    negated: cl.negated,
                    less: cl.less,
                    search_idx: cl.search_idx.map_or(NONE16, |i| i as u16),
                });
            }
            let clauses_len = (clauses.len() as u32 - clauses_start) as u16;
            triggers.push(FastTrigger {
                phase,
                value,
                play_search_idx,
                play_search_is_self,
                lesson_attr,
                clauses_start,
                clauses_len,
            });
        }

        // 3. Compile Enchants (ProduceExamStatusEnchant + ProduceCardStatusEnchant)
        let mut enchants = Vec::with_capacity(enchant_rows.len() + card_enchant_rows.len());
        let mut enchant_ids: Vec<std::sync::Arc<str>> = Vec::with_capacity(enchant_rows.len() + card_enchant_rows.len());
        let mut enchant_effects = Vec::new();
        let mut enchant_grows = Vec::new();
        let mut enchant_by_id = HashMap::with_capacity(enchant_rows.len() + card_enchant_rows.len());
        for row in enchant_rows.iter().chain(card_enchant_rows.iter()) {
            let id = s(&row["id"]);
            if id.is_empty() || enchant_by_id.contains_key(id) || enchants.len() >= NONE16 as usize {
                continue;
            }
            let idx = enchants.len() as u16;
            enchant_by_id.insert(Box::from(id), idx);
            enchant_ids.push(std::sync::Arc::from(id));
            let tid = s(&row["produceExamTriggerId"]);
            let trigger_idx = master.trigger_index(tid).map_or(NONE16, |i| i as u16);
            let (phase, value, play_search_idx, play_search_is_self, lesson_attr, c_start, c_len) =
                if trigger_idx != NONE16 {
                    let tr = &triggers[trigger_idx as usize];
                    (
                        tr.phase,
                        tr.value,
                        tr.play_search_idx,
                        tr.play_search_is_self,
                        tr.lesson_attr,
                        tr.clauses_start,
                        tr.clauses_len,
                    )
                } else {
                    (PhaseKind::Other, 0, NONE16, true, 0, 0, 0)
                };
            let effects_start = enchant_effects.len() as u32;
            for eid in refs(&row["produceExamEffectIds"], "produceExamEffectId") {
                if let Some(ei) = master.effect_index(eid) {
                    enchant_effects.push(ei as u16);
                }
            }
            let effects_len = (enchant_effects.len() as u32 - effects_start) as u16;
            let grows_start = enchant_grows.len() as u32;
            for gid in refs(&row["produceCardGrowEffectIds"], "id") {
                if let Some(&gi) = grow_by_id.get(gid) {
                    enchant_grows.push(gi);
                }
            }
            let grows_len = (enchant_grows.len() as u32 - grows_start) as u16;
            let limit_raw = n(&row["triggerCount"]);
            let default_charges = if limit_raw > 0 { limit_raw as i16 } else { -1 };
            let (watch, watch_attr) = infer_watch(tid, id);
            enchants.push(FastEnchantDef {
                trigger_idx,
                phase,
                value,
                play_search_idx,
                play_search_is_self,
                lesson_attr,
                watch,
                watch_attr,
                effects_start,
                effects_len,
                grows_start,
                grows_len,
                default_charges,
                per_turn_limit: 0,
                clauses_start: c_start,
                clauses_len: c_len,
            });
        }

        // 4. Compile Effects
        let mut effects = Vec::with_capacity(effect_rows.len());
        let mut effect_meta = Vec::with_capacity(effect_rows.len());
        let mut chain_effects = ChainLinks::default();
        let mut grow_ids = Vec::new();
        let mut create_forms = Vec::new();
        for row in effect_rows {
            let (ef, meta) = compile_effect_row(
                row,
                master,
                &enchant_by_id,
                &grow_by_id,
                &mut chain_effects,
                &mut grow_ids,
                &mut create_forms,
                &mut groups,
                &mut effect_type_ids,
                &mut group_ids,
            );
            effects.push(ef);
            effect_meta.push(meta);
        }

        // 5. Compile Forms
        let mut forms = Vec::with_capacity(card_rows.len());
        let mut form_ids: Vec<std::sync::Arc<str>> = Vec::with_capacity(card_rows.len());
        let mut play_links = Vec::new();
        let mut move_links = Vec::new();
        for (fi, row) in card_rows.iter().enumerate() {
            let id = s(&row["id"]);
            form_ids.push(std::sync::Arc::from(id));
            let up = n(&row["upgradeCount"]);
            let forced = n(&row["forceStamina"]);
            let cty = s(&row["costType"]);
            let cval = n(&row["costValue"]);
            let cost_type = if cty.contains("ExamReview") {
                COST_REVIEW
            } else if cty.contains("ExamLessonBuff") {
                COST_CONC
            } else if cty.contains("ExamFullPowerPoint") {
                COST_FPP
            } else if cty.contains("ExamCardPlayAggressive") {
                COST_AGGR
            } else if cty.ends_with("ExamParameterBuff") {
                COST_GOOD
            } else if cty.contains("ExamParameterBuffMultiplePerTurn") {
                COST_EXCELLENT
            } else {
                COST_STAMINA
            };
            let stamina = if forced > 0 { forced } else { n(&row["stamina"]) } as i16;
            let force_stamina = forced as i16;
            let play_trigger = master
                .trigger_index(s(&row["playProduceExamTriggerId"]))
                .map_or(NONE16, |i| i as u16);
            let play_move_pos = MovePos::parse(s(&row["playMovePositionType"]));
            let move_trigger_type = crate::master::parse_move_trigger_type(s(&row["moveEffectTriggerType"]));

            let plays_start = play_links.len() as u32;
            let mut has_unresolved = false;
            for pe in arr(&row["playEffects"]) {
                let tid = s(&pe["produceExamTriggerId"]);
                let tidx = if tid.is_empty() {
                    NONE16
                } else {
                    master.trigger_index(tid).map_or(NONE16, |i| i as u16)
                };
                if let Some(eidx) = master.effect_index(s(&pe["produceExamEffectId"])) {
                    play_links.push(FastPlayLink {
                        effect_idx: eidx as u16,
                        trigger_idx: tidx,
                    });
                } else {
                    has_unresolved = true;
                }
            }
            let plays_len = (play_links.len() as u32 - plays_start) as u16;

            let moves_start = move_links.len() as u32;
            if move_trigger_type != MOVE_TRIG_NONE {
                for (mi, mid) in refs(&row["moveProduceExamEffectIds"], "produceExamEffectId")
                    .into_iter()
                    .enumerate()
                {
                    if let Some(eidx) = master.effect_index(mid) {
                        let rf = &row["moveProduceExamTriggerIds"][mi];
                        let tid = rf.as_str().unwrap_or_else(|| {
                            ["produceExamTriggerId", "__ref", "id"]
                                .into_iter()
                                .find_map(|key| rf[key].as_str().filter(|s| !s.is_empty()))
                                .unwrap_or("")
                        });
                        let tidx = master.trigger_index(tid).map_or(NONE16, |i| i as u16);
                        move_links.push(FastPlayLink {
                            effect_idx: eidx as u16,
                            trigger_idx: tidx,
                        });
                    }
                }
            }
            let moves_len = (move_links.len() as u32 - moves_start) as u16;

            let upgrade_form = master
                .form_index_of(id, up + 1)
                .filter(|&uf| uf != fi && master.form_upgrade_at(uf) == up + 1)
                .map_or(NONE16, |i| i as u16);
            let card_enchant = {
                let ceid = s(&row["produceCardStatusEnchantId"]);
                if !ceid.is_empty() && !arr(&master.enchant(ceid)["produceCardGrowEffectIds"]).is_empty() {
                    enchant_by_id.get(ceid).copied().unwrap_or(NONE16)
                } else {
                    NONE16
                }
            };

            let mut flags = 0u8;
            if b(&row["isInitial"]) { flags |= FORM_IS_INITIAL; }
            if b(&row["isEndTurnLost"]) { flags |= FORM_END_TURN_LOST; }
            if upgrade_form != NONE16 { flags |= FORM_CAN_UPGRADE; }
            let cat = s(&row["category"]);
            if !cat.is_empty() {
                if cat.contains("ActiveSkill") { flags |= FORM_IS_ACT; }
                if cat.contains("MentalSkill") { flags |= FORM_IS_MEN; }
                if cat.contains("Trouble") { flags |= FORM_IS_TRB; }
            } else {
                if id.contains("-act-") { flags |= FORM_IS_ACT; }
                if id.contains("-men-") { flags |= FORM_IS_MEN; }
                if id.contains("-trb-") || id.contains("-acc-") { flags |= FORM_IS_TRB; }
            }
            if has_unresolved { flags |= FORM_HAS_UNRESOLVED; }
            if play_links[plays_start as usize..(plays_start as usize + plays_len as usize)]
                .iter()
                .any(|l| effects[l.effect_idx as usize].op == EffectOp::ExamBlock)
            {
                flags |= FORM_HAS_BLOCK;
            }

            let mut status_bits = 0u8;
            let roots = &play_links[plays_start as usize..][..plays_len as usize];
            if roots.iter().any(|l| effects[l.effect_idx as usize].op.is_lesson_source()) {
                status_bits |= FORM_ACCEPTS_LESSON_VALUE;
            }
            let groups = arr(&row["effectGroupIds"]);
            let accepts_count = if groups.is_empty() {
                roots.iter().any(|l| effect_meta[l.effect_idx as usize].lesson_count_target)
            } else {
                groups.iter().any(|g| s(g).contains("exam_lesson-"))
            };
            if accepts_count { status_bits |= FORM_ACCEPTS_LESSON_COUNT; }
            if roots.iter().any(|l| effects[l.effect_idx as usize].op.is_lesson_effect()) {
                status_bits |= FORM_HAS_LESSON_EFFECT;
            }
            let pm_norm = norm_key_cell(&row["playMovePositionType"]);
            if pm_norm.ends_with("LOST") || pm_norm.ends_with('6') {
                status_bits |= FORM_STAT_LOST_PLAY;
            }
            if pm_norm.ends_with("GRAVE") || pm_norm.ends_with('5') {
                status_bits |= FORM_STAT_GRAVE_PLAY;
            }
            if b(&row["isRestrict"]) {
                status_bits |= FORM_STAT_RESTRICT;
            }

            let mut h: u64 = 0xcbf29ce484222325;
            for &byte in id.as_bytes() {
                h ^= byte as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            forms.push(FastForm {
                cost_type,
                cost_val: cval as i16,
                stamina,
                force_stamina,
                play_trigger,
                play_move_pos,
                move_trigger_type,
                upgrade_form,
                card_enchant,
                upgrade_count: up as i8,
                flags,
                status_bits,
                plays_start,
                plays_len,
                moves_start,
                moves_len,
                id_hash: h,
            });
        }

        // 6. Compile Searches & ProduceCardPool entries
        let mut searches = Vec::with_capacity(search_rows.len());
        let mut search_meta = Vec::with_capacity(search_rows.len());
        let mut pool_entries = Vec::new();
        for (si, row) in search_rows.iter().enumerate() {
            let pos_raw = s(&row["cardPositionType"]);
            let pool_id = if !s(&row["produceCardRandomPoolId"]).is_empty() {
                s(&row["produceCardRandomPoolId"])
            } else {
                s(&row["produceCardPoolId"])
            };
            let pos = parse_search_pos(pos_raw, !pool_id.is_empty());
            let ord_raw = s(&row["orderType"]).to_ascii_lowercase();
            let order = if ord_raw.ends_with("last") {
                SearchOrder::Last
            } else if ord_raw.ends_with("random") {
                SearchOrder::Random
            } else {
                SearchOrder::First
            };
            let limit = n(&row["limitCount"]) as i16;
            let is_direct_pos = pos == SearchPos::Target;
            let is_fresh_pool = pos == SearchPos::RandomPool;
            let is_self = b(&row["isSelf"]);
            let filter_bits = master.search_filter_bits(si);
            let mut upgrade_mask = 0u16;
            for v in arr(&row["upgradeCounts"]) {
                if let Some(u) = v.as_i64() {
                    if (0..16).contains(&u) {
                        upgrade_mask |= 1u16 << (u as u16);
                    }
                }
            }
            let st_norm = norm_key_cell(&row["cardStatusType"]);
            let status_kind = if (filter_bits & (1 << 6)) == 0 {
                SEARCH_STAT_NONE
            } else if st_norm.ends_with("LOSTPLAY") {
                SEARCH_STAT_LOST_PLAY
            } else if st_norm.ends_with("GRAVEPLAY") {
                SEARCH_STAT_GRAVE_PLAY
            } else if st_norm.ends_with("INITIAL") {
                SEARCH_STAT_INITIAL
            } else if st_norm.ends_with("RESTRICT") {
                SEARCH_STAT_RESTRICT
            } else {
                SEARCH_STAT_OTHER
            };
            let want_effect_type_id = if (filter_bits & (1 << 7)) != 0 {
                intern_cell_u16(&mut effect_type_ids, &row["examEffectType"])
            } else {
                0
            };
            let sr_groups_start = groups.len() as u32;
            for g in arr(&row["effectGroupIds"]) {
                let gid = intern_cell_u16(&mut group_ids, g);
                if gid != 0 {
                    groups.push(gid);
                }
            }
            let sr_groups_len = (groups.len() as u32 - sr_groups_start) as u16;
            let pool_start = pool_entries.len() as u32;
            if is_fresh_pool && !pool_id.is_empty() {
                let prow = master.row("ProduceCardPool", pool_id);
                for ratio in arr(&prow["produceCardRatios"]) {
                    let cid = if !s(ratio).is_empty() {
                        s(ratio)
                    } else if !s(&ratio["id"]).is_empty() {
                        s(&ratio["id"])
                    } else {
                        s(&ratio["produceCardId"])
                    };
                    if cid.is_empty() { continue; }
                    let copies = n(&ratio["ratio"]).max(0) as u16;
                    let up = n(&ratio["upgradeCount"]);
                    let Some(fi) = master.form_index_of(cid, up) else { continue; };
                    if !master.search_form_matches(si, fi) { continue; }
                    let crow = master.form_row(fi);
                    let plan_code = intern_plan_code(&mut plan_ids, s(&crow["planType"]));
                    pool_entries.push(FastPoolEntry { form_idx: fi as u16, copies, plan_code });
                }
            }
            let pool_len = (pool_entries.len() as u32 - pool_start) as u16;
            searches.push(FastSearch {
                pos,
                order,
                limit,
                is_direct_pos,
                is_fresh_pool,
                is_self,
                filter_bits,
                pool_start,
                pool_len,
            });
            search_meta.push(FastSearchMeta {
                upgrade_mask,
                status_kind,
                want_effect_type_id,
                groups_start: sr_groups_start,
                groups_len: sr_groups_len,
            });
        }

        // 7. Compile Drink effect lists
        let mut drink_effects_map = HashMap::new();
        let mut drink_effect_ids = Vec::new();
        for drow in master.table("ProduceDrink") {
            let did = s(&drow["id"]);
            if did.is_empty() {
                continue;
            }
            let start = drink_effect_ids.len() as u32;
            for ev in master.consumable_effect_views(did, true) {
                if let Some(ei) = master.effect_index(ev.id()) {
                    drink_effect_ids.push(ei as u16);
                }
            }
            let len = (drink_effect_ids.len() as u32 - start) as u16;
            drink_effects_map.insert(Box::from(did), (start, len));
        }

        let full_power_grow_search_hosted = master
            .search_index("p_card_search-deck_all")
            .map_or(NONE16, |i| i as u16);
        let full_power_grow_search_native = master
            .search_index("p_card_search-active_skill-deck_all")
            .map_or(NONE16, |i| i as u16);
        let full_power_grow_id = grow_by_id
            .get("g_effect-lesson_add-10")
            .copied()
            .unwrap_or(NONE16);

        let search_static_form_bits = (0..searches.len())
            .map(|_| OnceLock::new())
            .collect::<Vec<_>>()
            .into_boxed_slice();

        Self {
            forms: forms.into_boxed_slice(),
            form_ids: form_ids.into_boxed_slice(),
            play_links: play_links.into_boxed_slice(),
            move_links: move_links.into_boxed_slice(),
            effects: effects.into_boxed_slice(),
            effect_meta: effect_meta.into_boxed_slice(),
            chain_effects,
            grow_ids: grow_ids.into_boxed_slice(),
            create_forms: create_forms.into_boxed_slice(),
            grows: grows.into_boxed_slice(),
            grow_id_strs: grow_id_strs.into_boxed_slice(),
            groups: groups.into_boxed_slice(),
            triggers: triggers.into_boxed_slice(),
            has_score_predicate: clauses.iter().any(|c| matches!(c.kind, ClauseKind::ConditionThresholdMultiple)),
            clauses: clauses.into_boxed_slice(),
            enchants: enchants.into_boxed_slice(),
            enchant_ids: enchant_ids.into_boxed_slice(),
            enchant_effects: enchant_effects.into_boxed_slice(),
            enchant_grows: enchant_grows.into_boxed_slice(),
            searches: searches.into_boxed_slice(),
            search_meta: search_meta.into_boxed_slice(),
            search_static_form_bits,
            pool_entries: pool_entries.into_boxed_slice(),
            enchant_by_id,
            grow_by_id,
            drink_effects_map,
            drink_effect_ids: drink_effect_ids.into_boxed_slice(),
            plan_ids,
            full_power_grow_search_hosted,
            full_power_grow_search_native,
            full_power_grow_id,
        }
    }

    #[inline]
    pub(crate) fn plan_code_of(&self, raw: &str) -> u8 {
        let t = raw.trim_start_matches("ProducePlanType_");
        if t.is_empty() {
            return u8::MAX;
        }
        if t.eq_ignore_ascii_case("common") {
            return 0;
        }
        if t.eq_ignore_ascii_case("plan1") {
            return 1;
        }
        if t.eq_ignore_ascii_case("plan2") {
            return 2;
        }
        if t.eq_ignore_ascii_case("plan3") {
            return 3;
        }
        self.plan_ids
            .get(t.to_ascii_lowercase().as_str())
            .copied()
            .unwrap_or(u8::MAX)
    }

    #[inline]
    pub(crate) fn search_static_form_matches(&self, master: &Master, search_idx: usize, form_idx: usize) -> bool {
        let bits = self.search_static_form_bits[search_idx].get_or_init(|| {
            let n = self.forms.len();
            let mut words = vec![0u64; (n + 63) / 64].into_boxed_slice();
            let sv = master.search_view_at(search_idx);
            for fi in 0..n {
                let row = master.form_row(fi);
                let id = s(&row["id"]);
                let up = crate::n(&row["upgradeCount"]);
                if crate::master_views::matches_form_static(master, sv, id, up) {
                    words[fi >> 6] |= 1u64 << (fi & 63);
                }
            }
            words
        });
        (bits[form_idx >> 6] & (1u64 << (form_idx & 63))) != 0
    }
}

fn infer_watch(tid: &str, _id: &str) -> (WatchKind, u8) {
    let watch = if tid.contains("exam_card_play_aggressive") {
        WatchKind::Aggressive
    } else if tid.contains("exam_parameter_buff") {
        WatchKind::ParameterBuff
    } else if tid.contains("exam_lesson_buff") {
        WatchKind::LessonBuff
    } else if tid.contains("exam_review") {
        WatchKind::Review
    } else if tid.contains("exam_block") {
        WatchKind::Block
    } else if tid.contains("exam_full_power_point") {
        WatchKind::FullPowerPoint
    } else {
        WatchKind::None
    };
    let lower = tid.to_ascii_lowercase();
    let attr = lower
        .match_indices("lesson_")
        .find_map(|(i, _)| {
            let rest = &lower[i + 7..];
            if rest.starts_with("vocal") { Some(1u8) }
            else if rest.starts_with("dance") { Some(2u8) }
            else if rest.starts_with("visual") { Some(3u8) }
            else { None }
        })
        .unwrap_or(0);
    (watch, attr)
}

impl FastRound {
    pub(crate) fn from_config(cfg: &Config, strict: bool, master: &Master, fm: &FastMaster) -> Self {
        let mut turn_targets_inline = [0u8; 32];
        let mut extra_turn_targets_v = Vec::new();
        for (i, t) in cfg.turn_targets.iter().enumerate() {
            let v = t.as_deref().map_or(0, attr_code);
            if i < 32 {
                turn_targets_inline[i] = v;
            } else {
                extra_turn_targets_v.push(v);
            }
        }
        let n_turn_targets = cfg.turn_targets.len() as u16;
        let mut turn_permils_inline = [0i32; 32];
        let mut extra_turn_permils_v = Vec::new();
        for (i, p) in cfg.turn_permils.iter().enumerate() {
            let v = p.unwrap_or(0);
            if i < 32 {
                turn_permils_inline[i] = v;
            } else {
                extra_turn_permils_v.push(v);
            }
        }
        let n_turn_permils = cfg.turn_permils.len() as u16;
        let mut supports = Vec::with_capacity(cfg.support_cards.len());
        let mut sid_map: Vec<&str> = Vec::new();
        for sc in &cfg.support_cards {
            let param = s(&sc["filterParameterType"]);
            let filter_attr = if param.is_empty() || ["Unknown", "None", "0"].iter().any(|v| param.eq_ignore_ascii_case(v)) {
                0
            } else {
                attr_code(param)
            };
            let sidx = master.search_index(s(&sc["cardSearchId"])).map_or(NONE16, |x| x as u16);
            let permil = n(&sc["produceCardUpgradePermil"]) as i16;
            let sid = s(&sc["supportCardId"]);
            let id_idx = if let Some(pos) = sid_map.iter().position(|&x| x == sid) {
                pos as u8
            } else {
                let p = sid_map.len().min(255) as u8;
                sid_map.push(sid);
                p
            };
            supports.push(FastSupport { filter_attr, search_idx: sidx, permil, id_idx });
        }

        let mut inline_effects = Vec::new();
        let mut inline_effect_rows = Vec::new();
        let mut inline_chain_effects = ChainLinks::default();
        let mut inline_grow_ids = Vec::new();
        let mut inline_create_forms = Vec::new();
        let mut dummy_groups = Vec::new();
        let mut dummy_et_map = HashMap::new();
        let mut dummy_grp_map = HashMap::new();

        let mut gimmicks = Vec::with_capacity(cfg.turn_gimmicks.len());
        let mut gimmick_actions = Vec::new();
        for g in &cfg.turn_gimmicks {
            let ph_s = g["when"].as_str().filter(|x| !x.is_empty()).unwrap_or("turnStart");
            let phase = match ph_s {
                "" | "turnStart" => 0,
                "turnEnd" => 1,
                "onAggressive" => 2,
                _ => 3,
            };
            let mut flags = 0u8;
            if b(&g["once"]) { flags |= GIM_ONCE; }
            if b(&g["every"]) { flags |= GIM_EVERY; }
            if b(&g["perTurn"]) { flags |= GIM_PER_TURN; }
            if b(&g["rearmPerTurn"]) { flags |= GIM_REARM_PER_TURN; }
            if b(&g["passive"]) { flags |= GIM_PASSIVE; }
            if !g["condition"].is_null() { flags |= GIM_HAS_COND; }
            let attr = g["attribute"].as_str().filter(|a| !a.is_empty()).map_or(0, attr_code);
            let turn_start = n(&g["turn"]) as i16;
            let max_uses = if g["uses"].is_null() { -1 } else { n(&g["uses"]) as i16 };
            let cond = &g["condition"];
            let c_raw = s(&cond["kind"]);
            let c_tail = c_raw.rsplit_once('_').map_or(c_raw, |(_, t)| t);
            let cond_kind = if c_tail == "ConditionThresholdMultipleDown" {
                ClauseKind::ConditionThresholdMultiple
            } else {
                super::state::parse_clause_kind(c_tail)
            };
            let cond_is_presence = matches!(
                c_tail,
                "NoBlock"
                    | "NoStance"
                    | "ParameterBuff"
                    | "StaminaConsumptionDown"
                    | "ConcentrationUp"
                    | "PreservationUp"
                    | "FullPowerUp"
                    | "OverPreservationUp"
                    | "PlayCardLesson"
                    | "PlayCardSkill"
            );
            let cond_is_down = (c_tail.ends_with("Down") && !cond_is_presence)
                || (!c_tail.contains("Lesson") && c_tail.contains("Less"))
                || c_tail == "RemainingTurn";
            let chk_raw = s(&cond["check"]);
            let chk_tail = chk_raw.rsplit_once('_').map_or(chk_raw, |(_, t)| t);
            let cond_check = match chk_tail {
                "Not" => 1,
                "Lower" => 2,
                _ => 0,
            };
            let cond_need = n(&cond["value"]);
            let cond_search_idx = master
                .search_index(s(&cond["searchId"]))
                .map_or(NONE16, |i| i as u16);
            let actions_start = gimmick_actions.len() as u16;
            for a in arr(&g["actions"]) {
                let v = n(&a["value"]);
                let act = match s(&a["op"]) {
                    "effect" => {
                        let eidx = if !a["effect"].is_null() {
                            let (ef, _) = compile_effect_row(
                                &a["effect"],
                                master,
                                &fm.enchant_by_id,
                                &fm.grow_by_id,
                                &mut inline_chain_effects,
                                &mut inline_grow_ids,
                                &mut inline_create_forms,
                                &mut dummy_groups,
                                &mut dummy_et_map,
                                &mut dummy_grp_map,
                            );
                            let idx = inline_effects.len() as u16;
                            inline_effects.push(ef);
                            inline_effect_rows.push(Ok(a["effect"].clone()));
                            EFF_INLINE_BIT | idx
                        } else {
                            let eid = s(&a["id"]);
                            if let Some(i) = master.effect_index(eid) {
                                i as u16
                            } else {
                                let idx = inline_effects.len() as u16;
                                let (ef, _) = compile_effect_row(
                                    &Cell::Null,
                                    master,
                                    &fm.enchant_by_id,
                                    &fm.grow_by_id,
                                    &mut inline_chain_effects,
                                    &mut inline_grow_ids,
                                    &mut inline_create_forms,
                                    &mut dummy_groups,
                                    &mut dummy_et_map,
                                    &mut dummy_grp_map,
                                );
                                inline_effects.push(ef);
                                inline_effect_rows.push(Err(format!("turn gimmick references unknown effect {}", a["id"])));
                                EFF_INLINE_BIT | idx
                            }
                        };
                        FastGimmickAction { op: 0, status_kind: 0, effect_idx: eidx, value: v, turns: 0 }
                    }
                    "status" => {
                        if let Some(sk) = crate::status::Kind::parse(s(&a["kind"])) {
                            FastGimmickAction { op: 1, status_kind: sk as u8, effect_idx: NONE16, value: v, turns: n(&a["turns"]) as i16 }
                        } else {
                            continue;
                        }
                    }
                    "enthusiastic" => FastGimmickAction { op: 2, status_kind: 0, effect_idx: NONE16, value: v, turns: 0 },
                    "block" => FastGimmickAction { op: 3, status_kind: 0, effect_idx: NONE16, value: v, turns: 0 },
                    "scaledBlock" => FastGimmickAction { op: 4, status_kind: 0, effect_idx: NONE16, value: v, turns: 0 },
                    "blockPercentParameter" => FastGimmickAction { op: 5, status_kind: 0, effect_idx: NONE16, value: v, turns: 0 },
                    "extraTurn" => FastGimmickAction { op: 6, status_kind: 0, effect_idx: NONE16, value: v, turns: 0 },
                    "review" => FastGimmickAction { op: 7, status_kind: 0, effect_idx: NONE16, value: v, turns: 0 },
                    "staminaReduce" => FastGimmickAction { op: 8, status_kind: 0, effect_idx: NONE16, value: v, turns: 0 },
                    "staminaRecover" => FastGimmickAction { op: 9, status_kind: 0, effect_idx: NONE16, value: v, turns: 0 },
                    _ => continue,
                };
                gimmick_actions.push(act);
            }
            let actions_len = (gimmick_actions.len() as u16) - actions_start;
            gimmicks.push(FastGimmick {
                phase, flags, attr, cond_check, cond_kind, cond_is_down, cond_is_presence,
                turn_start, max_uses, cond_need, cond_search_idx, actions_start, actions_len,
            });
        }
        let delay_mode = match cfg.delay_mode.as_ref() {
            "off" | "" => 0,
            "raw" => 1,
            "bonus" => 2,
            _ => 3,
        };
        let mut card_blacklist_forms = Vec::new();
        let mut plan_whitelist_forms = Vec::new();
        if !cfg.card_blacklist.is_empty() || !cfg.plan_whitelist.is_empty() {
            for fi in 0..fm.forms.len() {
                let cid = s(&master.form_row(fi)["id"]);
                if cfg.card_blacklist.contains(cid) {
                    card_blacklist_forms.push(fi as u16);
                }
                if cfg.plan_whitelist.contains(cid) {
                    plan_whitelist_forms.push(fi as u16);
                }
            }
            card_blacklist_forms.sort_unstable();
            plan_whitelist_forms.sort_unstable();
        }
        Self {
            settings: cfg.settings.clone(),
            strict,
            turn_end_recovery: cfg.turn_end_recovery,
            grave_recycle: cfg.grave_recycle,
            reset_block: cfg.reset_block,
            reset_aggressive: cfg.reset_aggressive,
            no_draw: cfg.no_draw,
            hosted_audition: cfg.hosted_audition,
            select_menu_limit: cfg.select_menu_limit,
            extend_last_target: cfg.extend_last_target,
            delay_mode,
            route_own: cfg.route_own,
            turn_scoring: cfg.turn_scoring,
            has_score_predicate: fm.has_score_predicate || gimmicks.iter().any(|g| matches!(g.cond_kind, ClauseKind::ConditionThresholdMultiple)),
            plan_code: fm.plan_code_of(&cfg.plan_type),
            judge_weights: cfg.judge_weights,
            attr_permils: [
                cfg.attribute_permil("vocal"),
                cfg.attribute_permil("dance"),
                cfg.attribute_permil("visual"),
            ],
            n_turn_targets,
            n_turn_permils,
            turn_targets_inline,
            turn_permils_inline,
            extra_turn_targets: extra_turn_targets_v.into_boxed_slice(),
            extra_turn_permils: extra_turn_permils_v.into_boxed_slice(),
            supports: supports.into_boxed_slice(),
            gimmicks: gimmicks.into_boxed_slice(),
            gimmick_actions,
            custom_play_rules: Vec::new(),
            duration_profiles: Vec::new(),
            custom_up_variants: Vec::new(),
            drink_spans: [(0, 0); 8],
            drink_hashes: [0; 8],
            drink_timing: [0; 8],
            extra_drink_spans: Vec::new(),
            extra_drink_hashes: Vec::new(),
            extra_drink_timing: Vec::new(),
            opening_enchants: Vec::new(),
            opening_enchant_ids: Vec::new(),
            opening_enchant_effects: Vec::new(),
            opening_enchant_grows: Vec::new(),
            opening_enchant_clauses: Vec::new(),
            inline_effects,
            inline_effect_rows,
            inline_chain_effects,
            inline_grow_ids,
            inline_create_forms,
            card_blacklist_forms,
            plan_whitelist_forms,
            card_search_grows_spans: Vec::new(),
            card_search_grows: Vec::new(),
            drink_ids: Vec::new(),
            exam_rules: cfg.exam_rules,
            select_plan_three: cfg.select_plan_three,
            select_effect_type: cfg.select_effect_type.clone(),
            card_custom_raw: Vec::new(),
            intrinsic_lessons: Vec::new(),
        }
    }
}
