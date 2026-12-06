//! Master effect executors. Each entry in `handler` is both the capability declaration
//! and the implementation used by cards, items, drinks, timers, and enchants.
use crate::enchants::EnchantOptions;
use crate::gauges::ParamOpts;
use crate::*;
use std::sync::LazyLock;

static ITEM_GRANT: LazyLock<Cell> = LazyLock::new(|| data!({"itemGrant": true}));
static SKIP_MODIFIERS: LazyLock<Cell> = LazyLock::new(|| data!({"skipModifiers": true}));
static ROLL_UPGRADES: LazyLock<Cell> = LazyLock::new(|| data!({"rollUpgrades": true}));

// Strings in a compiled program share the original pack atoms. Numeric aliases and
// dispatch are resolved once; a physical/synthesized row instead compiles its OWN values.
#[derive(Copy, Clone)]
struct Operands {
    run: Option<Handler>,
    value1: i32,
    value2: i32,
    count: i32,
    lesson_count: i32,
    turns: i32,
    non_lesson_source: bool,
}

fn field<'a>(row: &'a Cell, lower: &str, upper: &str) -> &'a Cell {
    let value = &row[lower];
    if value.is_null() {
        &row[upper]
    } else {
        value
    }
}
fn text_field<'a>(row: &'a Cell, lower: &str, upper: &str) -> &'a Cell {
    let value = &row[lower];
    if s(value).is_empty() {
        &row[upper]
    } else {
        value
    }
}
impl Operands {
    fn compile(row: &Cell, ty: &str) -> Self {
        // lesson_hits reads only the lowercase operand, unlike generic effectCount.
        let lower_count = &row["effectCount"];
        let hits = n(lower_count);
        let stripped = ty.strip_prefix("ProduceExamEffectType_").unwrap_or(ty);
        let is_lesson_val = matches!(
            stripped,
            "ExamLesson"
                | "ExamMultipleLessonBuffLesson"
                | "ExamLessonAddBlock"
                | "ExamLessonFullPowerPoint"
                | "ExamLessonPerSearchCount"
                | "ExamLessonAddMultipleParameterBuff"
                | "ExamLessonDependPlayCardCountSum"
                | "ExamMultipleEnthusiasticLesson"
                | "ExamMultipleConcentrationLesson"
                | "ExamMultipleFullPowerLesson"
        );
        Self {
            run: handler(ty),
            value1: n(field(row, "effectValue1", "EffectValue1")),
            value2: n(field(row, "effectValue2", "EffectValue2")),
            count: if lower_count.is_null() {
                n(&row["EffectCount"])
            } else {
                hits
            },
            lesson_count: or(hits, 1),
            turns: n(field(row, "effectTurn", "EffectTurn")),
            non_lesson_source: !ty.is_empty() && !is_lesson_val,
        }
    }
}

pub(crate) struct EffectProgram {
    args: Operands,
    id: Option<Arc<str>>,
    ty: Option<Arc<str>>,
    status: Option<Arc<str>>,
    search: Option<Arc<str>>,
    position: Option<Arc<str>>,
}
impl EffectProgram {
    pub(crate) fn compile(row: &Cell) -> Self {
        fn atom(v: &Cell) -> Option<Arc<str>> {
            if let Cell::String(text) = v {
                Some(Arc::clone(text))
            } else {
                None
            }
        }
        let ty = text_field(row, "effectType", "EffectType");
        Self {
            args: Operands::compile(row, s(ty)),
            id: atom(text_field(row, "id", "Id")),
            ty: atom(ty),
            status: atom(text_field(row, "produceExamStatusEnchantId", "ProduceExamStatusEnchantId")),
            search: atom(text_field(row, "produceCardSearchId", "ProduceCardSearchId")),
            position: atom(text_field(row, "movePositionType", "MovePositionType")),
        }
    }
    // Bind only a matching row: original master operands (possibly with a
    // card-specific trigger), or a program compiled from this physical row.
    pub(crate) fn bind<'a>(&'a self, row: &'a Cell) -> EffectView<'a> {
        EffectView {
            row,
            args: self.args,
            id: self.id.as_deref().unwrap_or(""),
            ty: self.ty.as_deref().unwrap_or(""),
            status: self.status.as_deref().unwrap_or(""),
            search: self.search.as_deref().unwrap_or(""),
            position: self.position.as_deref().unwrap_or(""),
        }
    }
}

#[derive(Copy, Clone)]
pub(crate) struct EffectView<'a> {
    row: &'a Cell,
    args: Operands,
    id: &'a str,
    ty: &'a str,
    status: &'a str,
    search: &'a str,
    position: &'a str,
}

impl<'a> From<&'a Cell> for EffectView<'a> {
    fn from(row: &'a Cell) -> Self {
        let ty = s(text_field(row, "effectType", "EffectType"));
        Self {
            row,
            args: Operands::compile(row, ty),
            id: s(text_field(row, "id", "Id")),
            ty,
            status: s(text_field(row, "produceExamStatusEnchantId", "ProduceExamStatusEnchantId")),
            search: s(text_field(row, "produceCardSearchId", "ProduceCardSearchId")),
            position: s(text_field(row, "movePositionType", "MovePositionType")),
        }
    }
}
impl<'a> EffectView<'a> {
    pub(crate) fn as_row(self) -> &'a Cell {
        self.row
    }
    pub(crate) fn id(self) -> &'a str {
        self.id
    }
    pub(crate) fn ty(self) -> &'a str {
        self.ty
    }
    pub(crate) fn supported(self) -> bool {
        self.args.run.is_some()
    }
    pub(crate) fn non_lesson_source(self) -> bool {
        self.args.non_lesson_source
    }
    fn field(self, lower: &str, upper: &str) -> &'a Cell {
        field(self.row, lower, upper)
    }
    fn v1(self) -> i32 {
        self.args.value1
    }
    fn v2(self) -> i32 {
        self.args.value2
    }
    fn raw_count(self) -> i32 {
        self.args.count
    }
    fn count(self) -> i32 {
        or(self.raw_count(), 1)
    }
    fn turns(self) -> i32 {
        self.args.turns
    }
    fn status(self) -> &'a str {
        self.status
    }
    fn search(self) -> &'a str {
        self.search
    }
    fn position(self) -> &'a str {
        self.position
    }
    fn chain(self) -> &'a [Cell] {
        arr(self.field("chainProduceExamEffectIds", "ChainProduceExamEffectIds"))
    }
    fn single_inner(self) -> &'a Cell {
        let id = &self.row["chainProduceExamEffectId"];
        if s(id).is_empty() {
            &self.row["ChainProduceExamEffectId"]
        } else {
            id
        }
    }
    fn card_count(self) -> i32 {
        or(self.v1(), self.count()).max(1)
    }
}

// Grows can rebind a root to another master program, or change a single input.
// Do not reconstruct a program for untouched neighbors. A changed root compiles
// lazily after the last rewrite and keeps its own program across repeated plays.
pub(crate) enum RootEffect<'a> {
    Master(EffectView<'a>),
    Physical {
        row: Cell,
        program: std::cell::OnceCell<EffectProgram>,
    },
}
impl RootEffect<'_> {
    pub(crate) fn owned(row: Cell) -> Self {
        Self::Physical {
            row,
            program: std::cell::OnceCell::new(),
        }
    }
    pub(crate) fn to_mut(&mut self) -> &mut Cell {
        if let Self::Master(base) = self {
            *self = Self::owned(base.row.clone());
        }
        let Self::Physical { row, program } = self else {
            unreachable!()
        };
        program.take();
        row
    }
    pub(crate) fn view(&self) -> EffectView<'_> {
        match self {
            Self::Master(view) => *view,
            Self::Physical { row, program } => program
                .get_or_init(|| EffectProgram::compile(row))
                .bind(row),
        }
    }
}
impl std::ops::Deref for RootEffect<'_> {
    type Target = Cell;
    fn deref(&self) -> &Cell {
        match self {
            Self::Master(view) => view.row,
            Self::Physical { row, .. } => row,
        }
    }
}

fn or(value: i32, default: i32) -> i32 {
    if value == 0 {
        default
    } else {
        value
    }
}

// Match FloatFromPermil followed by float multiplication, not an integer product
// followed by division. Only certain executor sites have the 1e-4 guard.
const EPS: f32 = 1.0e-4;
fn permil(v: i32) -> f32 {
    v as f32 / 1000.0
}
fn gain(v: i32, rate: i32) -> i32 {
    (v as f32 * permil(rate)).ceil() as i32
}
fn guarded_gain(v: i32, rate: i32) -> i32 {
    (v as f32 * permil(rate) - EPS).ceil() as i32
}
fn retained(v: i32, rate: i32) -> i32 {
    ((1.0 - permil(rate)) * v as f32).ceil().max(0.0) as i32
}

impl Engine {
    pub(crate) fn execute_view(&mut self, row: EffectView<'_>, card: Option<C>) -> R {
        match row.args.run {
            Some(run) => run(self, row, card),
            None => self.unmodeled(&format!(
                "unsupported effect type {} (effect {})",
                row.ty(),
                row.id()
            )),
        }
    }

    // Row-driven grants have different grant-turn lifetimes from setup grants.
    #[inline]
    fn is_item_grant_now(&self) -> bool {
        !self.x.using_drink
            && !self.x.in_turn_end
            && (self.x.scheduled_source.as_deref() == Some("item")
                || (self.active_enchant().rule().from_item
                    && self.x.playing.is_none()
                    && !self.x.resolving_play_triggers
                    && !self.x.in_play_card))
    }
    #[inline]
    fn effect_known_status(&mut self, id: &str, value: i32, turns: i32, kind: StatusKind) -> R {
        let item_grant = self.is_item_grant_now();
        self.apply_known_status(id, value, turns, kind, item_grant)
    }
    fn effect_status(&mut self, id: &str, value: i32, turns: i32, kind: &str, mut opts: Cell) -> R {
        let is_item_grant = self.is_item_grant_now();
        if is_item_grant {
            if opts.is_null() {
                return self.apply_status_enchant(id, value, turns, kind, &ITEM_GRANT);
            }
            opts["itemGrant"] = Cell::Bool(true);
        }
        self.apply_status_enchant(id, value, turns, kind, &opts)
    }

    fn effect_set_stamina(&mut self, value: i32) {
        if value < self.stamina {
            self.total_consume_stamina += self.stamina - value;
            self.x.effect_stamina_reduced = true;
        }
        self.stamina = value;
    }

    fn effect_reduce_stamina(&mut self, amount: i32) {
        let next = (self.stamina - amount).max(0);
        if next != self.stamina {
            if self.turns_k(StatusKind::uplifting) > 0 {
                self.reduce_status_turns("uplifting", 1);
            }
            self.effect_set_stamina(next);
        }
    }

    fn effect_recover_stamina(&mut self, value: i32) {
        if !self.has_k(StatusKind::staminaRecoverRestriction) {
            self.stamina = (self.stamina + value).min(self.max_stamina);
        }
    }

    fn effect_set_block(&mut self, value: i32) -> R {
        self.add_block(value - self.block)
    }

    fn effect_lessons(&mut self, amount: i32, count: i32) -> R {
        for _ in 0..count {
            self.add_parameter_opts(amount, None, ParamOpts::default())?;
        }
        Ok(())
    }

    fn effect_lesson_hits(&mut self, e: EffectView<'_>, amount: i32, opts: ParamOpts) -> R {
        let mut i = 0;
        while i < self.lesson_hits(e.args.lesson_count) {
            self.add_parameter_opts(amount, None, opts)?;
            i += 1;
        }
        Ok(())
    }

    fn effect_prior_plays(&self) -> i32 {
        self.played.len() as i32 - i32::from(self.x.playing.is_some())
    }

    fn effect_register(&mut self, id: &str, opts: EnchantOptions<'_>) -> R {
        if self.register_subscription(id, opts)?.is_none() {
            return self.unmodeled(&format!(
                "effect references unavailable status enchant {id}"
            ));
        }
        Ok(())
    }

    fn effect_timer(&mut self, e: EffectView<'_>, phase: &str, delay: i32) -> R {
        let chain = e.chain();
        let ids = if chain.is_empty() {
            std::slice::from_ref(e.single_inner())
        } else {
            chain
        };
        for id in ids {
            if let Some(index) = self.master.effect_index(s(id)) {
                self.schedule_master(delay, index, None, phase)?;
            } else {
                self.unmodeled(&format!(
                    "timer effect {} references unknown effect {id}",
                    e.id()
                ))?;
            }
        }
        Ok(())
    }
}

type Handler = fn(&mut Engine, EffectView<'_>, Option<C>) -> R;

macro_rules! value_status {
    ($kind:ident) => {
        |ctx, e, _| ctx.effect_known_status(e.status(), e.v1(), e.turns(), StatusKind::$kind)
    };
}
macro_rules! turn_status {
    ($kind:ident, $default:expr) => {
        |ctx, e, _| ctx.effect_known_status(e.status(), 0, or(e.turns(), $default), StatusKind::$kind)
    };
}

fn handler(ty: &str) -> Option<Handler> {
    let ty = ty.strip_prefix("ProduceExamEffectType_").unwrap_or(ty);
    Some(match ty {
        // Parameter effects operate on individual hits: rounding and score limits apply to each one.
        "ExamAggressive" => |ctx, e, _| ctx.add_score(e.v1() * e.count()),
        "ExamLesson" => |ctx, e, _| ctx.effect_lesson_hits(e, e.v1(), ParamOpts::default()),
        "ExamLessonAddMultipleParameterBuff" => |ctx, e, _| {
            ctx.effect_lesson_hits(
                e,
                e.v1(),
                ParamOpts {
                    parameter_buff_scale: Some(1.0 + permil(e.v2())),
                    ..ParamOpts::default()
                },
            )
        },
        "ExamMultipleEnthusiasticLesson" => |ctx, e, _| {
            ctx.effect_lesson_hits(
                e,
                e.v1(),
                ParamOpts {
                    enthusiastic_scale: Some((1.0 + e.v2() as f64 / 1000.0) as f32),
                    ..ParamOpts::default()
                },
            )
        },
        "ExamLessonFix" => |ctx, e, _| {
            ctx.add_parameter_opts(e.v1(), None, ParamOpts { fixed: true, ..ParamOpts::default() })
        },
        "ExamLessonDependBlock" => |ctx, e, _| {
            let before = ctx.block;
            // Hosted pays no hit on empty block, even with concentration. The
            // native executor still applies its parameter modifiers to base zero.
            if before != 0 || !ctx.config.hosted_audition {
                ctx.effect_lessons(guarded_gain(before, e.v1()), e.count())?;
            }
            ctx.effect_set_block(retained(before, e.v2()))
        },
        "ExamLessonDependBlockAndSearchCount" => |ctx, e, _| {
            let matches = ctx.search_count(e.search())?;
            let rate = permil(e.v1()) + matches as f32 * permil(e.v2());
            ctx.effect_lessons((ctx.block as f32 * rate - EPS).ceil() as i32, e.raw_count())
        },
        "ExamLessonDependExamCardPlayAggressive" => |ctx, e, _| {
            let before = ctx.val_k(StatusKind::enthusiastic);
            ctx.effect_lessons(guarded_gain(before, e.v1()), e.count())?;
            ctx.set_val_k(StatusKind::enthusiastic, retained(before, e.v2()), None);
            Ok(())
        },
        "ExamLessonDependExamReview" => |ctx, e, _| {
            let before = ctx.val_k(StatusKind::review);
            ctx.effect_lessons(guarded_gain(before, e.v1()), e.count())?;
            if e.v2() > 0 {
                ctx.set_val_k(StatusKind::review, retained(before, e.v2()), None);
            }
            Ok(())
        },
        "ExamLessonDependParameterBuff" => |ctx, e, _| {
            let before = ctx.turns_k(StatusKind::parameterBuff);
            if before > 0 {
                ctx.effect_lessons(guarded_gain(before, e.v1()), e.count())?;
                if e.v2() > 0 {
                    ctx.set_status_turns("parameterBuff", retained(before, e.v2()));
                }
            }
            Ok(())
        },
        "ExamMultipleLessonBuffLesson" => |ctx, e, _| {
            let product = i64::from(e.v2()) * i64::from(ctx.val_k(StatusKind::concentration));
            let extra = (product as f32 * ctx.lesson_buff_multiple() / 1000.0).ceil() as i32;
            ctx.effect_lessons(e.v1() + extra, e.count())
        },
        "ExamLessonFullPowerPoint" => |ctx, e, _| {
            let extra = (ctx.full_power_point_sum as f32 * permil(e.v2())).floor() as i32;
            ctx.effect_lesson_hits(e, e.v1() + extra, ParamOpts::default())
        },
        "ExamLessonPerSearchCount" => |ctx, e, _| {
            let matches = ctx.search_count(e.search())?;
            ctx.add_parameter_opts(e.v1() + gain(matches, e.v2()), None, ParamOpts::default())
        },
        "ExamLessonDependPlayCardCountSum" => {
            |ctx, e, _| ctx.effect_lessons(e.v1() + e.v2() * ctx.effect_prior_plays(), e.count())
        }
        "ExamLessonDependStamina" => |ctx, e, _| {
            let before = ctx.stamina;
            ctx.effect_lessons(guarded_gain(before, e.v1()), e.count())?;
            if e.v2() > 0 {
                ctx.effect_set_stamina(retained(before, e.v2()));
            }
            Ok(())
        },
        "ExamLessonDependStaminaConsumptionSum" => |ctx, e, _| {
            ctx.effect_lessons(
                guarded_gain(ctx.total_consume_stamina, e.v1()),
                e.v2().max(1),
            )
        },
        "ExamLessonDependBlockConsumptionSum" => {
            |ctx, e, _| ctx.effect_lessons(gain(ctx.block_consumption_sum, e.v1()), e.v2().max(1))
        }

        // Block setters (including replacements) go through add_block so losses are accounted.
        "ExamBlock" => |ctx, e, _| ctx.add_block(ctx.calculate_add_block(e.v1(), 1.0)),
        "ExamBlockFix" => |ctx, e, _| ctx.add_block(e.v1()),
        "ExamBlockValueMultiple" => |ctx, e, _| {
            let before = ctx.block as f32;
            ctx.add_block((before * (permil(e.v1()) + 1.0) - before).ceil() as i32)
        },
        "ExamBlockAddMultipleAggressive" => |ctx, e, _| {
            let amount = ctx.calculate_add_block(e.v1(), permil(e.v2()) + 1.0);
            for _ in 0..e.count() {
                ctx.add_block(amount)?;
            }
            Ok(())
        },
        "ExamBlockDown" => |ctx, e, _| ctx.effect_set_block(retained(ctx.block, e.v1())),
        "ExamBlockPerUseCardCount" => |ctx, e, _| {
            ctx.add_block(ctx.calculate_add_block(e.v1() + e.v2() * ctx.effect_prior_plays(), 1.0))
        },
        "ExamBlockDependBlockConsumptionSum" => |ctx, e, _| {
            ctx.add_block(ctx.calculate_add_block(gain(ctx.block_consumption_sum, e.v1()), 1.0))
        },
        "ExamBlockDependExamReview" => |ctx, e, _| {
            ctx.add_block(ctx.calculate_add_block(gain(ctx.val_k(StatusKind::review), e.v1()), 1.0))
        },

        "ExamStaminaRecoverFix" => |ctx, e, _| {
            ctx.effect_recover_stamina(e.v1());
            Ok(())
        },
        "ExamStaminaRecoverAdd" => |ctx, e, _| {
            ctx.effect_recover_stamina(e.v1() * e.count());
            Ok(())
        },
        "ExamStaminaRecoverMultiple" => |ctx, e, _| {
            ctx.effect_recover_stamina(gain(ctx.max_stamina, e.v1()));
            Ok(())
        },
        "ExamStaminaDamage" => |ctx, e, _| {
            ctx.effect_set_stamina(ctx.stamina - e.v1());
            Ok(())
        },
        "ExamStaminaReduce" => |ctx, e, _| {
            let amount = (ctx.max_stamina as f32 * (permil(e.v1()) + EPS)) as i32;
            ctx.effect_reduce_stamina(amount);
            Ok(())
        },
        "ExamStaminaReduceFix" => |ctx, e, _| {
            ctx.effect_reduce_stamina(e.v1());
            Ok(())
        },

        // Scalar statuses and stance grants.
        "ExamBlockAddDown" => turn_status!(blockAddDown, 1),
        "ExamParameterBuff" => turn_status!(parameterBuff, 3),
        "ExamParameterBuffAdditive" => value_status!(parameterBuffAdditive),
        "ExamParameterBuffAdditiveFix" => value_status!(parameterBuffAddFix),
        "ExamParameterBuffMultiplePerTurn" => turn_status!(parameterBuffPerTurn, 3),
        "ExamStaminaConsumptionDown" => turn_status!(staminaConsumptionDown, 3),
        "ExamStaminaConsumptionAdd" => |ctx, e, _| {
            ctx.effect_known_status(
                "",
                0,
                or(e.turns(), 1),
                StatusKind::staminaConsumptionAdd,
            )
        },
        "ExamStaminaConsumptionDownFix" => value_status!(staminaConsumptionDownFix),
        "ExamStaminaConsumptionAddFix" => value_status!(staminaConsumptionAddFix),
        "ExamBlockRestriction" => turn_status!(blockRestriction, 0),
        "ExamStaminaRecoverRestriction" => turn_status!(staminaRecoverRestriction, 1),
        "ExamBuffConsumptionAdd" => turn_status!(buffConsumptionAdd, 1),
        "ExamAntiDebuff" => |ctx, e, _| {
            ctx.effect_status(
                e.status(),
                0,
                or(e.turns(), 999),
                "antiDebuff",
                data!({"uses":e.count()}),
            )
        },
        "ExamPlayableValueAdd" => |ctx, e, _| {
            ctx.effect_known_status(
                "",
                e.count(),
                1,
                StatusKind::playableValueAdd,
            )
        },
        "ExamFullPowerPointAdditive" => value_status!(fullPowerPointAdditive),
        "ExamFullPowerPointAdditiveFix" => value_status!(fullPowerPointAddFix),
        "ExamConcentrationLessonMultipleAdditive" => value_status!(concentrationLessonAdditive),
        "ExamFullPowerLessonMultipleAdditive" => value_status!(fullPowerLessonAdditive),
        "ExamLessonValueMultiple" => value_status!(lessonParameterMultiple),
        "ExamLessonValueMultipleDown" => value_status!(lessonMultipleDown),
        "ExamLessonBuffMultiple" => value_status!(lessonBuffMultiple),
        "ExamLessonBuffAdditive" => value_status!(lessonBuffAdditive),
        "ExamLessonBuffAdditiveFix" => value_status!(lessonBuffAddFix),
        "ExamReviewAdditive" => value_status!(reviewAdditive),
        "ExamReviewMultiple" => value_status!(reviewMultiple),
        "ExamEnthusiasticAdditive" => value_status!(enthusiasticAddFix),
        "ExamReviewCountAdd" => value_status!(reviewCountAdd),
        "ExamEnthusiasticMultiple" => value_status!(enthusiasticMultiple),
        "ExamEnthusiasticTurnAdd" => |ctx, e, _| ctx.extend_enthusiastic_turns(e.v1()),
        "ExamAggressiveAdditive" => value_status!(aggressiveAddMultiple),
        "ExamAggressiveAdditiveFix" => value_status!(aggressiveAddFix),
        "ExamGimmickParameterDebuff" => turn_status!(parameterDebuff, 0),
        "ExamGimmickSlump" => turn_status!(slump, 0),
        "ExamGimmickLessonDebuff" => value_status!(lessonDebuff),
        "ExamGimmickStartTurnCardDrawDown" => |ctx, e, _| {
            ctx.effect_known_status(e.status(), e.v1(), or(e.turns(), 1), StatusKind::drawDown)
        },
        "ExamLessonValueMultipleDependReviewOrAggressive" => |ctx, e, _| {
            let turns = or(e.turns(), 5);
            ctx.effect_known_status("", turns, turns, StatusKind::pride)
        },
        "ExamSearchPlayCardStaminaConsumptionChange" => |ctx, e, _| {
            ctx.effect_status(
                e.status(),
                e.v1(),
                e.turns(),
                "cardCostFix",
                data!({"uses":e.count(), "searchId":e.search()}),
            )
        },
        "ExamCardSearchEffectPlayCountBuff" => |ctx, e, _| {
            ctx.effect_status(
                e.status(),
                e.v1(),
                or(e.turns(), 1),
                "effectPlayCountBuff",
                data!({"uses":e.count(), "searchId":e.search()}),
            )
        },
        "ExamGimmickPlayCardLimit" => |ctx, e, _| {
            let id = e.search();
            if ctx.master.search(id).is_null() {
                return Err(format!("card restriction search {id} not in master data"));
            }
            ctx.effect_status("", 0, e.turns(), "cardPlayLimit", data!({"searchId":id}))
        },
        "ExamItemFireLimitAdd" => |ctx, e, _| {
            let limit = e.v1();
            ctx.effect_status(
                e.status(),
                limit,
                or(e.turns(), 1),
                "itemFireLimitAdd",
                Cell::Null,
            )?;
            if limit != 0 {
                ctx.add_item_fire_limit(limit);
            }
            Ok(())
        },
        "ExamStanceLock" => |ctx, e, _| {
            ctx.effect_status(
                "stanceLock",
                0,
                or(e.v1(), or(e.turns(), 1)),
                "stanceLock",
                Cell::Null,
            )
        },
        "StanceLock" => |ctx, e, _| {
            ctx.effect_status(
                "stanceLock",
                0,
                or(e.turns(), or(e.v1(), 1)),
                "stanceLock",
                Cell::Null,
            )
        },
        "ExamConcentration" => |ctx, e, _| ctx.set_stance(1, or(e.v1(), 1)).map(|_| ()),
        "ExamPreservation" => |ctx, e, _| ctx.set_stance(2, or(e.v1(), 1)).map(|_| ()),
        "ExamFullPower" => |ctx, _, _| ctx.set_stance(3, 1).map(|_| ()),
        "ExamOverPreservation" => |ctx, _, _| ctx.set_stance(4, 1).map(|_| ()),
        "ExamStanceReset" => |ctx, _, _| ctx.set_stance(0, 1).map(|_| ()),
        "ExamExtraTurn" => |ctx, _, _| {
            ctx.add_extra_turn(1);
            Ok(())
        },
        "ExamDebuffRecover" => |ctx, e, _| {
            ctx.recover_debuffs(e.v1());
            Ok(())
        },

        // Gauge changes: preserve the specific consumption and modifier lanes.
        "ExamReview" => |ctx, e, _| ctx.add_review(e.v1() * e.count(), &Cell::Null),
        "ExamReviewReduce" => |ctx, e, _| {
            let amount = e.v1();
            ctx.add_review(-amount, &SKIP_MODIFIERS)?;
            ctx.consume_review(amount);
            Ok(())
        },
        "ExamAggressiveValueMultiple" => |ctx, e, _| {
            ctx.add_enthusiastic(
                gain(ctx.status_value("enthusiastic"), e.v1()),
                &SKIP_MODIFIERS,
            )
        },
        "ExamAggressiveReduce" => |ctx, e, _| ctx.add_aggressive(-e.v1()),
        "ExamCardPlayAggressive" => |ctx, e, _| {
            ctx.add_aggressive(e.v1() * e.count())?;
            let active = ctx.active_enchant();
            if active.is_null() || active.rule().encore {
                ctx.flush_aggressive_hooks()?;
                ctx.tick_triggers("ProduceExamPhaseType_ExamAggressiveUpInterval", &Cell::Null)?;
            }
            Ok(())
        },
        "ExamFullPowerPoint" => |ctx, e, _| ctx.add_full_power_point(e.v1()),
        "ExamFullPowerPointReduce" => |ctx, e, _| {
            if ctx.config.settings.full_power_point_reduce_cancel_disable != 0 {
                ctx.consume_full_power_point(e.v1());
            } else {
                ctx.reduce_full_power_point(e.v1());
            }
            Ok(())
        },
        "ExamFullPowerPointReduceCancellable" => |ctx, e, _| {
            for _ in 0..e.count().max(1) {
                ctx.reduce_full_power_point(e.v1());
            }
            Ok(())
        },
        "ExamLessonBuff" => |ctx, e, _| ctx.add_concentration(e.v1() * e.count()),
        "ExamLessonBuffReduce" => |ctx, e, _| {
            ctx.set_concentration((ctx.status_value("concentration") - e.v1()).max(0));
            Ok(())
        },
        "ExamParameterBuffReduce" => |ctx, e, _| {
            ctx.reduce_status_turns("parameterBuff", e.v1());
            Ok(())
        },
        "ExamParameterBuffMultiplePerTurnReduce" => |ctx, e, _| {
            ctx.reduce_status_turns("parameterBuffPerTurn", e.v1());
            Ok(())
        },
        "ExamParameterBuffDependLessonBuff" => |ctx, e, _| {
            let before = ctx.status_value("concentration");
            ctx.effect_status(
                e.status(),
                0,
                guarded_gain(before, e.v1()),
                "parameterBuff",
                Cell::Null,
            )?;
            if e.v2() > 0 {
                ctx.set_concentration(retained(before, e.v2()));
            }
            Ok(())
        },
        "ExamLessonBuffPerSearchCount" => |ctx, e, _| {
            let matches = ctx.search_count(e.search())?;
            ctx.add_concentration(gain(matches, e.v2()))
        },
        "ExamReviewValueMultiple" => |ctx, e, _| {
            let before = ctx.status_value("review");
            if before > 0 {
                ctx.add_review(gain(before, e.v1()), &SKIP_MODIFIERS)?;
            }
            Ok(())
        },
        "ExamReviewDependExamBlock" => |ctx, e, _| {
            let before = ctx.block;
            let amount = guarded_gain(before, e.v1());
            for _ in 0..e.raw_count() {
                ctx.add_review(amount, &Cell::Null)?;
            }
            ctx.effect_set_block(retained(before, e.v2()))
        },
        "ExamReviewDependExamCardPlayAggressive" => |ctx, e, _| {
            let before = ctx.status_value("enthusiastic");
            let amount = guarded_gain(before, e.v1());
            for _ in 0..e.raw_count() {
                ctx.add_review(amount, &Cell::Null)?;
            }
            ctx.set_status_value("enthusiastic", retained(before, e.v2()), None);
            Ok(())
        },
        "ExamLessonAddMultipleLessonBuff" => |ctx, e, _| {
            let before = ctx.status_value("concentration");
            if before > 0 {
                let product = i64::from(before) * i64::from(e.v1());
                ctx.add_concentration_skip_modifiers((product as f32 / 1000.0).ceil() as i32)?;
            }
            Ok(())
        },
        "ExamReviewDependReviewConsumptionSum" => {
            |ctx, e, _| ctx.add_review(gain(ctx.review_consumption_sum, e.v1()), &Cell::Null)
        }
        "ExamReviewPerSearchCount" => |ctx, e, _| {
            let matches = ctx.search_count(e.search())?;
            ctx.add_review(e.v1() + gain(matches, e.v2()), &Cell::Null)
        },
        "ExamLessonBuffDependParameterBuff" => |ctx, e, _| {
            let before = ctx.status_turns("parameterBuff");
            let amount = guarded_gain(before, e.v1());
            if amount > 0 {
                ctx.add_concentration(amount)?;
            }
            if e.v2() > 0 {
                ctx.set_status_turns("parameterBuff", retained(before, e.v2()));
            }
            Ok(())
        },

        "ExamStatusEnchant" => |ctx, e, _| {
            let limit = e.raw_count();
            ctx.effect_register(
                e.status(),
                EnchantOptions {
                    effect_turn: e.turns(),
                    charges: (limit > 0).then_some(limit),
                    ..Default::default()
                },
            )
        },
        "ExamStatusEnchantEncore" => |ctx, e, card| {
            ctx.effect_register(
                e.status(),
                EnchantOptions {
                    card,
                    card_provided: card.is_some(),
                    encore: true,
                    charges: Some(e.count()),
                    per_turn_limit: e.v1(),
                    effect_turn: e.turns(),
                    ..Default::default()
                },
            )
        },
        "ExamCardDraw" => |ctx, e, _| ctx.draw(e.card_count(), &Cell::Null),
        "ExamCardUpgrade" => |ctx, e, _| ctx.upgrade_hand(e.search(), e.row),
        "ExamCardDuplicate" | "ExamCardCreateSearch" => {
            |ctx, e, _| ctx.create_copies(e.search(), e.card_count(), e.row)
        }
        "ExamCardCreateId" => |ctx, e, _| ctx.create_cards_by_id(e.row),
        "ExamCardMove" => |ctx, e, _| {
            let id = e.search();
            if id.is_empty() {
                return ctx.move_played_card(e.position());
            }
            let search = ctx.master.search(id);
            if search.is_null() {
                return ctx.unmodeled(&format!("card move search {id} not in master data"));
            }
            let explicit = or(n(&e.row["pickCountMax"]), n(&e.row["pickCountMin"]));
            let count = if explicit > 0 {
                explicit
            } else {
                n(&search["limitCount"]).max(0)
            };
            let picked = ctx.pick_cards(id, count, e.row)?;
            ctx.move_cards(&picked, e.position(), &ROLL_UPGRADES)
        },
        "ExamCardShuffleDeckGrave" => |ctx, _, _| ctx.shuffle_grave_into_deck(),
        "ExamCardShuffleDeckLost" => |ctx, _, _| ctx.shuffle_lost_into_deck(),
        "ExamHandGraveCountCardDraw" => |ctx, e, _| {
            if e.v1() != 0 {
                return ctx.unmodeled(
                    "ExamHandGraveCountCardDraw with effectValue1 != 0 (grave-side branch)",
                );
            }
            ctx.hand_to_grave_and_draw()
        },
        "ExamAddGrowEffect" => |ctx, e, _| {
            ctx.add_grow_effects(
                e.search(),
                e.field("produceCardGrowEffectIds", "ProduceCardGrowEffectIds"),
                e.row,
                false,
            )
        },
        "ExamForcePlayCardSearch" | "ExamForcePlayCardSearchWithCost" => |ctx, e, _| {
            let free = !e.ty().ends_with("WithCost");
            if free && e.v1() != 0 {
                ctx.effect_set_stamina(ctx.stamina - e.v1());
            }
            let source = ctx.active_enchant().rule().card;
            ctx.force_play_search(e.search(), free, source, e.row)
        },
        "ExamEffectPerSearchCount" => |ctx, e, _| {
            let inner = e.single_inner();
            if s(inner).is_empty() {
                return ctx.unmodeled("ExamEffectPerSearchCount without a chain effect");
            }
            let matches = ctx.search_count(e.search())?;
            for _ in 0..matches {
                ctx.run_chain(std::slice::from_ref(inner))?;
            }
            Ok(())
        },
        "ExamEffectTimer" => {
            |ctx, e, _| ctx.effect_timer(e, "turnStart", or(e.turns(), e.v1()).max(1))
        }
        "ExamEffectTimerEndTurn" => |ctx, e, _| ctx.effect_timer(e, "turnEnd", e.v1()),
        "ExamChainEffect" | "ExamChainEffectPerPassedTurn" | "ExamChainEffectPerRemainTurn" => {
            |ctx, e, _| {
                if e.chain().is_empty() {
                    return ctx.unmodeled(&format!("{} without chain effects", e.ty()));
                }
                ctx.run_chain(e.chain())
            }
        }
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_block_conversion_differs_between_hosted_and_native() {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
        // The ++ card converts 1300 permil without consuming block.
        let row = data!({"effectType":"ExamLessonDependBlock","effectValue1":1300,"effectCount":1});
        for (hosted, block, expected) in [(true, 0, 0), (false, 0, 12), (true, 3, 16), (false, 3, 16)] {
            let mut e = Engine::empty(master.clone(), &mut data!({"hostedAudition":hosted}));
            e.set_status_value("concentration", 12, None);
            e.block = block;
            e.execute_view((&row).into(), None).unwrap();
            assert_eq!((e.score_of(), e.block), (expected, block), "hosted={hosted}, block={block}");
        }
    }

    #[test]
    fn repeated_lesson_rounds_each_hit_and_clips_after_its_attribute_change() {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
        let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
        let lesson = data!({"effectType":"ExamLesson","effectValue1":2,"effectCount":3});
        let mut split = Engine::empty(master.clone(), &mut data!({"turnPermils":[1500]}));
        split.turn = 1;
        split.execute_view((&lesson).into(), None).unwrap();
        assert_eq!((split.parameter.vocal,split.parameter.dance,split.parameter.visual,split.turn_score), (3,3,3,9));

        let weighted = data!({"effectType":"ExamLesson","effectValue1":3,"effectCount":3});
        for (defer, raw, score) in [(false,6,12),(true,9,15)] {
            let mut b = Engine::empty(master.clone(), &mut data!({"turnPermils":[1500],"turnTargets":["dance"],"judgeWeights":{"dance":2000}}));
            b.turn = 1; b.limit_border = 12; b.x.defer_score_limit = defer;
            let result = b.execute_view((&weighted).into(), None);
            assert_eq!(result, if defer { Ok(()) } else { Err(SCORE_LIMIT.into()) });
            assert_eq!((b.parameter.dance,b.judge_parameter,b.score_by_attr.dance,b.turn_score,b.score_of()), (raw,raw,6,6,score));
        }
    }
}
