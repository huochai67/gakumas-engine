//! Compiled, integer-indexed, read-only tables for `FastEngine`.
//! Built lazily once per `Master` (`OnceLock<FastMaster>`) and once per opening (`FastRound`).
use crate::config::{Config, Settings};
use crate::master::{ClauseKind, Master, MOVE_TRIG_NONE};
use crate::{arr, b, n, refs, s};
use std::collections::HashMap;

pub(crate) const NONE16: u16 = u16::MAX;
pub(crate) const NONE8: u8 = u8::MAX;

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
    Other = 25,
}
pub(crate) const PHASE_COUNT: usize = 25;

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
    Other = 12,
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
}

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum GrowKind {
    Other = 0,
    LessonAdd,
    LessonCountAdd,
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
    ReviewAdd,
    AggressiveAdd,
    LessonBuffAdd,
    FullPowerPointAdd,
    LessonDependBlockAdd,
    LessonDependReviewAdd,
    LessonDependAggressiveAdd,
    ParamBuffTurnAdd,
    ParamBuffTurnReduce,
    ParamBuffPtTurnAdd,
    ParamBuffPtTurnReduce,
    StamDownTurnAdd,
    StamDownTurnReduce,
    StamAddTurnAdd,
    StamAddTurnReduce,
    EffectAdd,
    EffectChange,
    PlayTriggerChange,
    PlayEffectTriggerChange,
    PlayMovePositionChange,
    InitialAdd,
    StatusEnchantAdd,
}

impl GrowKind {
    pub(crate) fn parse(raw: &str) -> Self {
        let ty = raw.strip_prefix("ProduceCardGrowEffectType_").unwrap_or(raw);
        match ty {
            "LessonAdd" => Self::LessonAdd,
            "LessonCountAdd" => Self::LessonCountAdd,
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
            "ReviewAdd" => Self::ReviewAdd,
            "AggressiveAdd" => Self::AggressiveAdd,
            "LessonBuffAdd" => Self::LessonBuffAdd,
            "FullPowerPointAdd" => Self::FullPowerPointAdd,
            "LessonDependBlockAdd" => Self::LessonDependBlockAdd,
            "LessonDependExamReviewAdd" => Self::LessonDependReviewAdd,
            "LessonDependExamCardPlayAggressiveAdd" => Self::LessonDependAggressiveAdd,
            "ParameterBuffTurnAdd" => Self::ParamBuffTurnAdd,
            "ParameterBuffTurnReduce" => Self::ParamBuffTurnReduce,
            "ParameterBuffMultiplePerTurnAdd" => Self::ParamBuffPtTurnAdd,
            "ParameterBuffMultiplePerTurnReduce" => Self::ParamBuffPtTurnReduce,
            "StaminaConsumptionDownTurnAdd" => Self::StamDownTurnAdd,
            "StaminaConsumptionDownTurnReduce" => Self::StamDownTurnReduce,
            "StaminaConsumptionAddTurnAdd" => Self::StamAddTurnAdd,
            "StaminaConsumptionAddTurnReduce" => Self::StamAddTurnReduce,
            "EffectAdd" => Self::EffectAdd,
            "EffectChange" => Self::EffectChange,
            "PlayTriggerChange" => Self::PlayTriggerChange,
            "PlayEffectTriggerChange" => Self::PlayEffectTriggerChange,
            "PlayMovePositionChange" | "PlayMovePositionTypeChange" => Self::PlayMovePositionChange,
            "InitialAdd" => Self::InitialAdd,
            "CardStatusEnchantAdd" | "StatusEnchantAdd" => Self::StatusEnchantAdd,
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
    pub turns: i16,
    pub non_lesson_source: bool,
    pub search_idx: u16,
    pub enchant_idx: u16,
    pub move_pos: MovePos,
    pub pick_is_select: bool,
    pub pick_is_random: bool,
    pub pick_is_all: bool,
    pub pick_shortage: bool,
    pub pick_min: i8,
    pub pick_max: i8,
    pub pick_ref_search: u16,
    pub chain_start: u32,
    pub chain_len: u16,
    pub grow_start: u32,
    pub grow_len: u16,
    pub create_start: u32,
    pub create_len: u16,
    pub status_val_fallback: i32,
    pub status_turn_fallback: i16,
}

#[derive(Clone, Copy)]
pub(crate) struct FastGrow {
    pub kind: GrowKind,
    pub value: i32,
    pub move_pos: MovePos,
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
    pub default_turns: i16,   // 0 = none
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

pub(crate) struct FastMaster {
    pub forms: Box<[FastForm]>,
    pub play_links: Box<[FastPlayLink]>,
    pub move_links: Box<[FastPlayLink]>,
    pub effects: Box<[FastEffect]>,
    pub chain_effects: Box<[u16]>,
    pub grow_ids: Box<[u16]>,
    pub create_forms: Box<[u16]>,
    pub grows: Box<[FastGrow]>,
    pub triggers: Box<[FastTrigger]>,
    pub clauses: Box<[FastClause]>,
    pub enchants: Box<[FastEnchantDef]>,
    pub enchant_effects: Box<[u16]>,
    pub enchant_grows: Box<[u16]>,
    pub searches: Box<[FastSearch]>,
    pub pool_entries: Box<[FastPoolEntry]>,
    pub enchant_by_id: HashMap<Box<str>, u16>,
    pub grow_by_id: HashMap<Box<str>, u16>,
    pub drink_effects_map: HashMap<Box<str>, (u32, u16)>,
    pub drink_effect_ids: Box<[u16]>,
    pub full_power_grow_search_hosted: u16,
    pub full_power_grow_search_native: u16,
    pub full_power_grow_id: u16,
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
pub(crate) struct FastRound {
    pub settings: Settings,
    pub turn_end_recovery: i32,
    pub grave_recycle: bool,
    pub reset_block: bool,
    pub reset_aggressive: bool,
    pub no_draw: bool,
    pub hosted_audition: bool,
    pub extend_last_target: bool,
    pub delay_mode: u8, // 0=off, 1=raw, 2=bonus, 3=add
    pub route_own: bool,
    pub turn_scoring: bool,
    pub plan_code: u8,
    pub judge_weights: Option<[f64; 3]>,
    pub attr_permils: [i32; 3], // vocal, dance, visual
    pub turn_targets: [u8; 32], // 0=None, 1=Vocal, 2=Dance, 3=Visual
    pub turn_targets_len: u8,
    pub turn_permils: [i32; 32],
    pub turn_permils_len: u8,
    pub supports: [FastSupport; 16],
    pub n_supports: u8,
    pub gimmicks: [FastGimmick; 16],
    pub n_gimmicks: u8,
    pub gimmick_actions: Vec<FastGimmickAction>,
    /// Per-card customizer rules (`EffectChange`, `PlayEffectTriggerChange`, `EffectAdd`) applied live to `form.play_links`
    pub custom_play_rules: Vec<FastCustomRule>,
    /// Pre-bound drinks for this opening (`(start, len)` into `FastMaster::drink_effect_ids`)
    pub drink_spans: [(u32, u16); 8],
    pub drink_hashes: [u64; 8],
    pub drink_timing: [u8; 8],
    /// Extra enchants from opening (e.g. item/gimmick enchants with custom clauses/fire_turns)
    pub opening_enchants: Vec<FastEnchantDef>,
    pub opening_enchant_effects: Vec<u16>,
    pub opening_enchant_grows: Vec<u16>,
    pub opening_enchant_clauses: Vec<FastClause>,
    /// Sorted form indices for `produceCardBlackList` and `planIgnoreProduceCardWhiteList`
    pub card_blacklist_forms: Vec<u16>,
    pub plan_whitelist_forms: Vec<u16>,
    /// Physical `Card` snapshots for cards with dynamic/customize growth affecting search filters
    pub grown_cards: Vec<std::sync::Arc<crate::Card>>,
}

impl FastRound {
    #[inline(always)]
    pub(crate) fn is_blacklisted(&self, fi: u16) -> bool {
        !self.card_blacklist_forms.is_empty() && self.card_blacklist_forms.binary_search(&fi).is_ok()
    }
    #[inline(always)]
    pub(crate) fn is_whitelisted(&self, fi: u16) -> bool {
        !self.plan_whitelist_forms.is_empty() && self.plan_whitelist_forms.binary_search(&fi).is_ok()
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

pub(crate) fn parse_plan_code(raw: &str) -> u8 {
    let t = raw.trim_start_matches("ProducePlanType_");
    if t.eq_ignore_ascii_case("common") {
        0
    } else if t.eq_ignore_ascii_case("plan1") {
        1
    } else if t.eq_ignore_ascii_case("plan2") {
        2
    } else if t.eq_ignore_ascii_case("plan3") {
        3
    } else {
        4
    }
}

fn parse_search_pos(raw: &str, has_pool: bool) -> SearchPos {
    if has_pool {
        return SearchPos::RandomPool;
    }
    let lower = raw.to_ascii_lowercase();
    if lower.contains("randompool") {
        SearchPos::RandomPool
    } else if lower.contains("target") || lower.contains("self") || lower.contains("playing") {
        SearchPos::Target
    } else if lower.is_empty() || lower.contains("deckall") {
        SearchPos::DeckAll
    } else if lower.contains("notlost") {
        SearchPos::NotLost
    } else if lower.contains("deckgrave") || (lower.contains("deck") && lower.contains("grave")) {
        SearchPos::DeckGrave
    } else if lower.contains("handgrave") || (lower.contains("hand") && lower.contains("grave")) {
        SearchPos::HandGrave
    } else if lower.contains("deckhand") || (lower.contains("deck") && lower.contains("hand")) {
        SearchPos::DeckHand
    } else if lower.ends_with("hand") {
        SearchPos::Hand
    } else if lower.ends_with("deck") {
        SearchPos::Deck
    } else if lower.ends_with("grave") {
        SearchPos::Grave
    } else if lower.ends_with("hold") {
        SearchPos::Hold
    } else if lower.ends_with("lost") {
        SearchPos::Lost
    } else {
        SearchPos::Other
    }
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

        // 1. Compile Grows
        let mut grows = Vec::with_capacity(grow_rows.len());
        let mut grow_by_id = HashMap::with_capacity(grow_rows.len());
        for (gi, row) in grow_rows.iter().enumerate() {
            let id = s(&row["id"]);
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
            let mp_raw = if !s(&row["playMovePositionType"]).is_empty() {
                s(&row["playMovePositionType"])
            } else {
                s(&row["movePositionType"])
            };
            grows.push(FastGrow {
                kind,
                value,
                move_pos: MovePos::parse(mp_raw),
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
            let default_turns = n(&row["effectTurn"]) as i16;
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
                default_turns,
                per_turn_limit: 0,
                clauses_start: c_start,
                clauses_len: c_len,
            });
        }

        // 4. Compile Effects
        let mut effects = Vec::with_capacity(effect_rows.len());
        let mut chain_effects = Vec::new();
        let mut grow_ids = Vec::new();
        let mut create_forms = Vec::new();
        for row in effect_rows {
            let ty_s = if !s(&row["effectType"]).is_empty() {
                s(&row["effectType"])
            } else {
                s(&row["EffectType"])
            };
            let op = EffectOp::parse(ty_s);
            let v1 = n(if row["effectValue1"].is_null() { &row["EffectValue1"] } else { &row["effectValue1"] });
            let v2 = n(if row["effectValue2"].is_null() { &row["EffectValue2"] } else { &row["effectValue2"] });
            let lc = &row["effectCount"];
            let hits = n(lc);
            let count = if lc.is_null() { n(&row["EffectCount"]) } else { hits } as i16;
            let lesson_count = (if hits == 0 { 1 } else { hits }) as i16;
            let turns = n(if row["effectTurn"].is_null() { &row["EffectTurn"] } else { &row["effectTurn"] }) as i16;
            let non_lesson_source = !ty_s.is_empty() && !op.is_lesson_source();
            let sid = if !s(&row["produceCardSearchId"]).is_empty() {
                s(&row["produceCardSearchId"])
            } else {
                s(&row["ProduceCardSearchId"])
            };
            let search_idx = master.search_index(sid).map_or(NONE16, |i| i as u16);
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
            let pick_is_random = pr.to_ascii_lowercase().contains("random");
            let pick_is_all = pr.ends_with("PickRangeType_All");
            let pick_shortage = s(&row["pickCountType"]).to_ascii_lowercase().ends_with("shortage");
            let pick_min = n(&row["pickCountMin"]) as i8;
            let pick_max = n(&row["pickCountMax"]) as i8;
            let pick_ref_search = master
                .search_index(s(&row["pickCountReferenceProduceCardSearchId"]))
                .map_or(NONE16, |i| i as u16);

            let chain_start = chain_effects.len() as u32;
            let c_arr = if !arr(&row["chainProduceExamEffectIds"]).is_empty() {
                arr(&row["chainProduceExamEffectIds"])
            } else {
                arr(&row["ChainProduceExamEffectIds"])
            };
            if !c_arr.is_empty() {
                for cv in c_arr {
                    if let Some(ci) = master.effect_index(s(cv)) {
                        chain_effects.push(ci as u16);
                    }
                }
            } else {
                let single = if !s(&row["chainProduceExamEffectId"]).is_empty() {
                    s(&row["chainProduceExamEffectId"])
                } else {
                    s(&row["ChainProduceExamEffectId"])
                };
                if !single.is_empty() {
                    if let Some(ci) = master.effect_index(single) {
                        chain_effects.push(ci as u16);
                    }
                }
            }
            let chain_len = (chain_effects.len() as u32 - chain_start) as u16;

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

            effects.push(FastEffect {
                op,
                v1,
                v2,
                count,
                lesson_count,
                turns,
                non_lesson_source,
                search_idx,
                enchant_idx,
                move_pos: MovePos::parse(mp),
                pick_is_select,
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
            });
        }

        // 5. Compile Forms
        let mut forms = Vec::with_capacity(card_rows.len());
        let mut play_links = Vec::new();
        let mut move_links = Vec::new();
        for (fi, row) in card_rows.iter().enumerate() {
            let id = s(&row["id"]);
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
                if let Some(eidx) = master.effect_index(s(&pe["produceExamEffectId"])) {
                    let tid = s(&pe["produceExamTriggerId"]);
                    let tidx = if tid.is_empty() {
                        NONE16
                    } else {
                        master.trigger_index(tid).map_or(NONE16, |i| i as u16)
                    };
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
            if cat.ends_with("ActiveSkill") || id.contains("-act-") { flags |= FORM_IS_ACT; }
            if cat.ends_with("MentalSkill") || id.contains("-men-") { flags |= FORM_IS_MEN; }
            if cat.ends_with("Trouble") || id.contains("-trb-") || id.contains("-acc-") { flags |= FORM_IS_TRB; }
            if has_unresolved { flags |= FORM_HAS_UNRESOLVED; }
            if play_links[plays_start as usize..(plays_start as usize + plays_len as usize)]
                .iter()
                .any(|l| effects[l.effect_idx as usize].op == EffectOp::ExamBlock)
            {
                flags |= FORM_HAS_BLOCK;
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
                plays_start,
                plays_len,
                moves_start,
                moves_len,
                id_hash: h,
            });
        }

        // 6. Compile Searches & ProduceCardPool entries
        let mut searches = Vec::with_capacity(search_rows.len());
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
                    let plan_code = parse_plan_code(s(&crow["planType"]));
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

        Self {
            forms: forms.into_boxed_slice(),
            play_links: play_links.into_boxed_slice(),
            move_links: move_links.into_boxed_slice(),
            effects: effects.into_boxed_slice(),
            chain_effects: chain_effects.into_boxed_slice(),
            grow_ids: grow_ids.into_boxed_slice(),
            create_forms: create_forms.into_boxed_slice(),
            grows: grows.into_boxed_slice(),
            triggers: triggers.into_boxed_slice(),
            clauses: clauses.into_boxed_slice(),
            enchants: enchants.into_boxed_slice(),
            enchant_effects: enchant_effects.into_boxed_slice(),
            enchant_grows: enchant_grows.into_boxed_slice(),
            searches: searches.into_boxed_slice(),
            pool_entries: pool_entries.into_boxed_slice(),
            enchant_by_id,
            grow_by_id,
            drink_effects_map,
            drink_effect_ids: drink_effect_ids.into_boxed_slice(),
            full_power_grow_search_hosted,
            full_power_grow_search_native,
            full_power_grow_id,
        }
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
    pub(crate) fn from_config(cfg: &Config, master: &Master, fm: &FastMaster) -> Option<Self> {
        if cfg.turn_targets.len() > 32 || cfg.turn_permils.len() > 32 || cfg.support_cards.len() > 16 || cfg.turn_gimmicks.len() > 16 {
            return None;
        }
        let mut turn_targets = [0u8; 32];
        for (i, t) in cfg.turn_targets.iter().enumerate() {
            turn_targets[i] = t.as_deref().map_or(0, attr_code);
        }
        let mut turn_permils = [1000i32; 32];
        let mut last_p = 1000i32;
        for (i, p) in cfg.turn_permils.iter().enumerate() {
            let v = p.unwrap_or(0);
            turn_permils[i] = v;
            last_p = v;
        }
        let _ = last_p;
        let mut supports = [FastSupport { filter_attr: 0, search_idx: NONE16, permil: 0, id_idx: 0 }; 16];
        let mut sid_map: Vec<&str> = Vec::new();
        for (i, sc) in cfg.support_cards.iter().enumerate() {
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
                let p = sid_map.len() as u8;
                sid_map.push(sid);
                p
            };
            supports[i] = FastSupport { filter_attr, search_idx: sidx, permil, id_idx };
        }
        let mut gimmicks = [FastGimmick {
            phase: 3, flags: 0, attr: 0, cond_check: 0, cond_kind: ClauseKind::Unknown,
            cond_is_down: false, cond_is_presence: false, turn_start: 0, max_uses: -1,
            cond_need: 0, actions_start: 0, actions_len: 0,
        }; 16];
        let mut gimmick_actions = Vec::new();
        for (i, g) in cfg.turn_gimmicks.iter().enumerate() {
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
                "ParameterBuff"
                    | "StaminaConsumptionDown"
                    | "ConcentrationUp"
                    | "PreservationUp"
                    | "FullPowerUp"
                    | "OverPreservationUp"
                    | "PlayCardLesson"
                    | "PlayCardSkill"
            );
            let cond_is_down = (c_tail.ends_with("Down") && !cond_is_presence)
                || (!c_tail.contains("Lesson") && c_tail.contains("Less"));
            let chk_raw = s(&cond["check"]);
            let chk_tail = chk_raw.rsplit_once('_').map_or(chk_raw, |(_, t)| t);
            let cond_check = match chk_tail {
                "Not" => 1,
                "Lower" => 2,
                _ => 0,
            };
            let cond_need = n(&cond["value"]);
            let actions_start = gimmick_actions.len() as u16;
            for a in arr(&g["actions"]) {
                let v = n(&a["value"]);
                let act = match s(&a["op"]) {
                    "effect" => {
                        if !a["effect"].is_null() {
                            return None; // inline custom gimmick effect -> fall back to Engine
                        }
                        let eid = s(&a["id"]);
                        let eidx = master.effect_index(eid)? as u16;
                        FastGimmickAction { op: 0, status_kind: 0, effect_idx: eidx, value: v, turns: 0 }
                    }
                    "status" => {
                        let sk = crate::status::Kind::parse(s(&a["kind"]))?;
                        FastGimmickAction { op: 1, status_kind: sk as u8, effect_idx: NONE16, value: v, turns: n(&a["turns"]) as i16 }
                    }
                    "enthusiastic" => FastGimmickAction { op: 2, status_kind: 0, effect_idx: NONE16, value: v, turns: 0 },
                    "block" => FastGimmickAction { op: 3, status_kind: 0, effect_idx: NONE16, value: v, turns: 0 },
                    "scaledBlock" => FastGimmickAction { op: 4, status_kind: 0, effect_idx: NONE16, value: v, turns: 0 },
                    "blockPercentParameter" => FastGimmickAction { op: 5, status_kind: 0, effect_idx: NONE16, value: v, turns: 0 },
                    "extraTurn" => FastGimmickAction { op: 6, status_kind: 0, effect_idx: NONE16, value: v, turns: 0 },
                    "review" => FastGimmickAction { op: 7, status_kind: 0, effect_idx: NONE16, value: v, turns: 0 },
                    "staminaReduce" => FastGimmickAction { op: 8, status_kind: 0, effect_idx: NONE16, value: v, turns: 0 },
                    "staminaRecover" => FastGimmickAction { op: 9, status_kind: 0, effect_idx: NONE16, value: v, turns: 0 },
                    _ => return None,
                };
                gimmick_actions.push(act);
            }
            let actions_len = (gimmick_actions.len() as u16) - actions_start;
            gimmicks[i] = FastGimmick {
                phase, flags, attr, cond_check, cond_kind, cond_is_down, cond_is_presence,
                turn_start, max_uses, cond_need, actions_start, actions_len,
            };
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
        Some(Self {
            settings: cfg.settings.clone(),
            turn_end_recovery: cfg.turn_end_recovery,
            grave_recycle: cfg.grave_recycle,
            reset_block: cfg.reset_block,
            reset_aggressive: cfg.reset_aggressive,
            no_draw: cfg.no_draw,
            hosted_audition: cfg.hosted_audition,
            extend_last_target: cfg.extend_last_target,
            delay_mode,
            route_own: cfg.route_own,
            turn_scoring: cfg.turn_scoring,
            plan_code: parse_plan_code(&cfg.plan_type),
            judge_weights: cfg.judge_weights,
            attr_permils: [
                cfg.attribute_permil("vocal"),
                cfg.attribute_permil("dance"),
                cfg.attribute_permil("visual"),
            ],
            turn_targets,
            turn_targets_len: cfg.turn_targets.len() as u8,
            turn_permils,
            turn_permils_len: cfg.turn_permils.len() as u8,
            supports,
            n_supports: cfg.support_cards.len() as u8,
            gimmicks,
            n_gimmicks: cfg.turn_gimmicks.len() as u8,
            gimmick_actions,
            custom_play_rules: Vec::new(),
            drink_spans: [(0, 0); 8],
            drink_hashes: [0; 8],
            drink_timing: [0; 8],
            opening_enchants: Vec::new(),
            opening_enchant_effects: Vec::new(),
            opening_enchant_grows: Vec::new(),
            opening_enchant_clauses: Vec::new(),
            card_blacklist_forms,
            plan_whitelist_forms,
            grown_cards: Vec::new(),
        })
    }
}
