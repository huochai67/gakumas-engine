use crate::*;
use std::collections::{HashMap, HashSet};

// Simulation reads native fields directly. Preserve Engine::setting for callers
// supplying additional versioned rules, without retaining the opening document.
macro_rules! settings {
    ($($name:ident => $wire:literal),+ $(,)?) => {
        #[derive(Clone, Default)]
        pub(crate) struct Settings {
            $(pub(crate) $name: i32,)+
            pub(crate) panic_stamina: Arc<[i32]>,
            other: HashMap<Box<str>, i32>,
        }
        impl Settings {
            fn apply(&mut self, rows: &Cell) {
                if let Some(fields) = rows.as_object() {
                    for (k, v) in fields {
                        match k {
                            $($wire => self.$name = n(v),)+
                            "produceExamPanicStaminaCandidates" => {
                                // Repeated entries are weights. Preserve master order.
                                self.panic_stamina = arr(v).iter().map(n).collect();
                            }
                            _ => { self.other.insert(k.into(), n(v)); }
                        }
                    }
                }
            }
            pub(crate) fn get(&self, key: &str) -> i32 {
                match key {
                    $($wire => self.$name,)+
                    _ => self.other.get(key).copied().unwrap_or(0),
                }
            }
        }
    };
}
settings! {
    turn_start_distribute => "turnStartDistribute",
    random_position_end => "fixMoveCardDeckRandomPositionEnable",
    turn_end_recovery_stamina => "examTurnEndRecoveryStamina",
    hand_limit => "handLimit",
    hold_limit => "holdLimit",
    auto_play_enable_version => "examAutoPlayEnableVersion",
    full_power_auto_entry => "fullPowerAutoEntry",
    full_power_consume_on_leave => "fullPowerConsumeOnLeave",
    full_power_playable_value_add => "fullPowerPlayableValueAdd",
    full_power_point_reduce_cancel_disable => "examFullPowerPointReduceCancelDisable",
    parameter_buff_permil => "examParameterBuffPermil",
    parameter_buff_multiple_per_turn_permil => "examParameterBuffMultiplePerTurnPermil",
    block_add_down_permil => "examBlockAddDownPermil",
    concentration_lesson_value_multiple_permil1 => "examConcentrationLessonValueMultiplePermil1",
    concentration_lesson_value_multiple_permil2 => "examConcentrationLessonValueMultiplePermil2",
    preservation_lesson_value_multiple_permil1 => "examPreservationLessonValueMultiplePermil1",
    preservation_lesson_value_multiple_permil2 => "examPreservationLessonValueMultiplePermil2",
    full_power_lesson_value_multiple_permil => "examFullPowerLessonValueMultiplePermil",
    over_preservation_lesson_value_multiple_permil => "examOverPreservationLessonValueMultiplePermil",
    over_preservation_release_playable_value_add => "overPreservationReleasePlayableValueAdd",
    over_preservation_release_block_add => "overPreservationReleaseBlockAdd",
    over_preservation_release_enthusiastic => "overPreservationReleaseEnthusiastic",
    preservation_release_playable_value_add1 => "preservationReleasePlayableValueAdd1",
    preservation_release_playable_value_add2 => "preservationReleasePlayableValueAdd2",
    preservation_release_block_add1 => "preservationReleaseBlockAdd1",
    preservation_release_block_add2 => "preservationReleaseBlockAdd2",
    preservation_release_enthusiastic1 => "preservationReleaseEnthusiastic1",
    preservation_release_enthusiastic2 => "preservationReleaseEnthusiastic2",
    stamina_consumption_down_permil => "examStaminaConsumptionDownPermil",
    stamina_consumption_add_permil => "examStaminaConsumptionAddPermil",
    stamina_consumption_down_add_permil => "examStaminaConsumptionDownAddPermil",
    stamina_consumption_add_down_permil => "examStaminaConsumptionAddDownPermil",
    buff_consumption_down_permil => "examBuffConsumptionDownPermil",
    buff_consumption_add_permil => "examBuffConsumptionAddPermil",
    concentration_stamina_multiple_permil1 => "examConcentrationStaminaMultiplePermil1",
    concentration_stamina_multiple_permil2 => "examConcentrationStaminaMultiplePermil2",
    preservation_stamina_multiple_permil1 => "examPreservationStaminaMultiplePermil1",
    preservation_stamina_multiple_permil2 => "examPreservationStaminaMultiplePermil2",
    over_preservation_stamina_multiple_permil => "examOverPreservationStaminaMultiplePermil",
    stamina_reduce_change => "examStaminaReduceChange",
    gimmick_parameter_debuff_permil => "examGimmickParameterDebuffPermil",
    metamorphose_before_turn_permil => "examMetamorphoseBeforeTurnPermil",
    metamorphose_before_buff_value_add => "examMetamorphoseBeforeBuffValueAdd",
    metamorphose_before_parameter_down_permil => "examMetamorphoseBeforeParameterDownPermil",
    metamorphose_after_buff_value_reduce => "examMetamorphoseAfterBuffValueReduce",
    metamorphose_after_parameter_up_permil => "examMetamorphoseAfterParameterUpPermil",
    lesson_value_multiple_depend_review_or_aggressive_max_permil => "examLessonValueMultipleDependReviewOrAggressiveMaxPermil",
    lesson_value_multiple_depend_review_or_aggressive_multiple_permil => "examLessonValueMultipleDependReviewOrAggressiveMultiplePermil",
}

/// Compile the opening's exam profile once. Effect execution consumes rules,
/// not the caller's exam identifier, observer or recording settings.
#[derive(Clone, Copy)]
pub(crate) struct ExamRules {
    pub(crate) rank_move_targets: bool,
    pub(crate) rank_offered_cards: bool,
    pub(crate) select_includes_current_turn: bool,
    pub(crate) fire_dealt_hand_effects: bool,
    pub(crate) direct_lesson_count_only: bool,
    pub(crate) queue_repeats_before_triggers: bool,
    pub(crate) allow_deck_append: bool,
}

impl ExamRules {
    fn resolve<'a>(opts: &'a Cell, settings: &Settings) -> (Self, &'a Cell) {
        // Older reconstructions carry the exam type only in autoSelectContext.
        // Competition also ranks duplicate recorded targets, but does not use
        // Contest's deal, growth, command timing or automatic pick rules.
        let auto = &opts["autoSelectContext"];
        let exam = s(opts.get("examType").unwrap_or(&auto["examType"]));
        let native = !b(&opts["hostedAudition"]);
        let contest = native && exam == "Contest";
        let use_auto = native && matches!(exam, "Contest" | "Competition") && b(auto);
        let context = if use_auto {
            auto
        } else {
            &opts["selectionContext"]
        };
        let rules = Self {
            rank_move_targets: contest || use_auto,
            rank_offered_cards: contest,
            select_includes_current_turn: contest,
            fire_dealt_hand_effects: contest,
            direct_lesson_count_only: contest,
            queue_repeats_before_triggers: contest,
            allow_deck_append: native && settings.random_position_end != 0,
        };
        (rules, context)
    }
}

/// Immutable rules for one opening. Forks share these, never the input board or replay transcript.
#[derive(Clone)]
pub struct Config {
    pub(crate) settings: Settings,
    pub(crate) turn_end_recovery: i32,
    pub(crate) grave_recycle: bool,
    pub(crate) reset_block: bool,
    pub(crate) reset_aggressive: bool,
    pub(crate) no_draw: bool,
    pub(crate) block: i32,
    pub(crate) main_start_seen: bool,
    pub(crate) hosted_audition: bool,
    pub(crate) select_menu_limit: u16,
    pub(crate) extend_last_target: bool,
    pub(crate) delay_mode: Box<str>,
    pub(crate) plan_type: Box<str>,
    pub(crate) route_own: bool,
    pub(crate) turn_scoring: bool,
    pub(crate) judge_weights: Option<[f64; 3]>,
    attribute_permils: Attr,
    extra_attribute_permils: HashMap<Box<str>, i32>,
    pub(crate) turn_targets: Box<[Option<Box<str>>]>,
    pub(crate) turn_permils: Box<[Option<i32>]>,
    pub(crate) plan_whitelist: HashSet<Box<str>>,
    pub(crate) card_blacklist: HashSet<Box<str>>,
    pub(crate) item_triggers: Box<[Box<str>]>,
    pub(crate) support_cards: Box<[Cell]>,
    pub(crate) turn_gimmicks: Box<[Cell]>,
    pub(crate) grow_pins: Cell,
    pub(crate) exam_rules: ExamRules,
    pub(crate) select_plan_three: bool,
    pub(crate) select_effect_type: Box<str>,
    #[allow(dead_code)]
    pub(crate) cache_id: u64,
}
impl Config {
    pub(crate) fn new(defaults: &Cell, opts: &mut Cell) -> Self {
        let overrides = &opts["rules"];
        let mut settings = Settings::default();
        settings.apply(defaults);
        settings.apply(overrides);
        let (exam_rules, context) = ExamRules::resolve(opts, &settings);
        let rule = |key: &str| overrides.get(key).unwrap_or(&defaults[key]);
        let turn_end_recovery = if opts["turnEndStaminaRecovery"].is_null() {
            settings.turn_end_recovery_stamina
        } else {
            n(&opts["turnEndStaminaRecovery"])
        };
        let weights = &opts["judgeWeights"];
        let attributes = &opts["attributePermils"];
        let ids = |v: &Cell| {
            arr(v)
                .iter()
                .filter_map(Cell::as_str)
                .map(Box::from)
                .collect::<HashSet<Box<str>>>()
        };
        static NEXT_CONFIG_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let cache_id = NEXT_CONFIG_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self {
            settings,
            cache_id,
            exam_rules,
            select_plan_three: crate::selection::enum_name(&context["planType"]) == "Plan3",
            select_effect_type: crate::selection::enum_name(&context["mainEffectType"]).into(),
            turn_end_recovery,
            grave_recycle: rule("graveRecycle").as_bool() != Some(false),
            reset_block: b(rule("blockResetAtTurnEnd")),
            reset_aggressive: b(rule("aggressiveResetAtTurnEnd")),
            no_draw: b(rule("isTurnNoDraw")),
            block: n(&opts["block"]),
            main_start_seen: b(&opts["mainStartSeen"]),
            hosted_audition: b(&opts["hostedAudition"]),
            select_menu_limit: n(&opts["selectMenuLimit"]).clamp(0, i32::from(u16::MAX)) as u16,
            extend_last_target: b(&opts["extendLastTurnTarget"]),
            delay_mode: opts["delayMode"].as_str().unwrap_or("off").into(),
            plan_type: s(&opts["planType"]).into(),
            route_own: opts["parameterRouting"] == "own",
            turn_scoring: b(&opts["turnPermils"]),
            judge_weights: (!weights.is_null()).then(|| {
                ["vocal", "dance", "visual"]
                    .map(|key| weights[key].as_f64().unwrap_or(1000.) / 1000. - 1.)
            }),
            attribute_permils: Attr {
                vocal: n(&attributes["vocal"]),
                dance: n(&attributes["dance"]),
                visual: n(&attributes["visual"]),
            },
            extra_attribute_permils: attributes
                .as_object()
                .into_iter()
                .flat_map(|fields| fields.iter())
                .filter(|(k, _)| !matches!(*k, "vocal" | "dance" | "visual"))
                .map(|(k, v)| (k.into(), n(v)))
                .collect(),
            turn_targets: arr(&opts["turnTargets"])
                .iter()
                .map(|v| v.as_str().map(Box::from))
                .collect(),
            turn_permils: arr(&opts["turnPermils"])
                .iter()
                .map(|v| (!v.is_null()).then(|| n(v)))
                .collect(),
            plan_whitelist: ids(&opts["planIgnoreProduceCardWhiteList"]),
            card_blacklist: ids(&opts["produceCardBlackList"]),
            item_triggers: arr(&opts["itemTriggerIds"])
                .iter()
                .filter_map(Cell::as_str)
                .map(Box::from)
                .collect(),
            support_cards: take_field(opts, "supportCards")
                .into_array()
                .unwrap_or_default()
                .into_boxed_slice(),
            turn_gimmicks: take_field(opts, "turnGimmicks")
                .into_array()
                .unwrap_or_default()
                .into_boxed_slice(),
            grow_pins: take_field(opts, "growPins"),
        }
    }
    #[inline]
    pub(crate) fn attribute_permil(&self, key: &str) -> i32 {
        match key {
            "vocal" | "dance" | "visual" => self.attribute_permils.get(key),
            _ => self.extra_attribute_permils.get(key).copied().unwrap_or(0),
        }
    }
}
