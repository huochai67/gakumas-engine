use crate::*;

// Each operation in the native multiplier chain rounds to System.Single.
const EPS: f32 = 1e-4;
fn p(x: i32) -> f32 {
    x as f32 / 1000.0
}
fn ceil(x: f32) -> i32 {
    x.ceil() as i32
}
fn rnd(x: f64) -> i32 {
    (x + 0.5).floor() as i32
}
fn nz(x: i32, fallback: i32) -> i32 {
    if x == 0 {
        fallback
    } else {
        x
    }
}
fn field(j: &Cell, k: &str) -> i32 {
    n(&j[k])
}
fn grow_sum(base: i32, grows: &[Cell], suffix: &str) -> i32 {
    base + grows
        .iter()
        .filter(|g| s(&g["growType"]).ends_with(suffix))
        .map(|g| field(g, "value"))
        .sum::<i32>()
}

pub fn status_kind_of(row: &Cell, hint: &str) -> String {
    let raw = ["statusType", "effectType", "examStatusEffectType", "id"]
        .iter()
        .map(|k| s(&row[*k]))
        .find(|v| !v.is_empty())
        .unwrap_or(hint);
    let key = raw.to_ascii_lowercase();
    if key.contains("parameterbuffmultipleperturn") || key.contains("好調効果量増加") {
        return "parameterBuffPerTurn".into();
    }
    if key.contains("parameterbuffadditivefix") {
        return "parameterBuffAddFix".into();
    }
    if key.contains("parameterbuffadditive") || key.contains("好調増加量") {
        return "parameterBuffAdditive".into();
    }
    if key.contains("parameterbuff") || key.contains("goodcondition") || key.contains("好調") {
        return "parameterBuff".into();
    }
    if key.contains("fullpowerpointadditivefix") {
        return "fullPowerPointAddFix".into();
    }
    if key.contains("fullpowerpointadditive") || key.contains("全力値増加量") {
        return "fullPowerPointAdditive".into();
    }
    if key.contains("lessonbuffadditive") || key.contains("集中増加量") {
        return "lessonBuffAdditive".into();
    }
    if key.contains("reviewadditive") || key.contains("好印象増加量") {
        return "reviewAdditive".into();
    }
    if key.contains("fullpower") || key.contains("絶好調") {
        return "fullPower".into();
    }
    if key.contains("concentration") || key.contains("集中") {
        return "concentration".into();
    }
    if key.contains("staminaconsumptionadddown") || key.contains("消費体力増加減少") {
        return "staminaConsumptionAddDown".into();
    }
    if key.contains("staminaconsumptiondownadd") || key.contains("消費体力減少増加") {
        return "staminaConsumptionDownAdd".into();
    }
    if key.contains("staminaconsumptionaddfix") {
        return "staminaConsumptionAddFix".into();
    }
    if key.contains("staminareducechange") {
        return "staminaReduceChange".into();
    }
    if key.contains("buffconsumptionadd") || key.contains("バフ消費増加") {
        return "buffConsumptionAdd".into();
    }
    if key.contains("buffconsumptiondown") || key.contains("バフ消費減少") {
        return "buffConsumptionDown".into();
    }
    if key.contains("staminaconsumptionadd") || key.contains("消費体力増加") {
        return "staminaConsumptionAdd".into();
    }
    if key.contains("staminaconsumptiondown") || key.contains("消費体力減少") {
        return "staminaConsumptionDown".into();
    }
    if key.contains("playablevalueadd") || key.contains("使用数追加") {
        return "playableValueAdd".into();
    }
    if key.contains("preservation") || key.contains("温存") {
        return "preservation".into();
    }
    if key.contains("blockrestriction") || key.contains("元気獲得禁止") {
        return "blockRestriction".into();
    }
    if key.contains("blockadddownrestriction") {
        return "blockAddDownRestriction".into();
    }
    if key.contains("blockadddownfix") {
        return "blockAddDownFix".into();
    }
    if key.contains("blockadddown") || key.contains("元気増加量ダウン") {
        return "blockAddDown".into();
    }
    if key.contains("aggressiveadditivemultiple") || key.contains("やる気獲得量") {
        return "aggressiveAddMultiple".into();
    }
    if key.contains("aggressiveadditivefix") {
        return "aggressiveAddFix".into();
    }
    if key.contains("aggressive") || key.contains("やる気") {
        return "enthusiastic".into();
    }
    if key.contains("enthusiastic") || key.contains("熱意") {
        return "zeal".into();
    }
    if key.contains("antidebuff") || key.contains("低下状態無効") {
        return "antiDebuff".into();
    }
    if raw.is_empty() {
        "unknown".into()
    } else {
        format!("unknown:{raw}")
    }
}
#[derive(Copy, Clone, Default)]
pub(crate) struct ParamOpts {
    pub fixed: bool,
    pub ignore_gimmick_zeal: bool,
    pub parameter_buff_scale: Option<f32>,
    pub enthusiastic_scale: Option<f32>,
    pub concentration_scale: Option<f32>,
    pub full_power_scale: Option<f32>,
}

impl ParamOpts {
    #[inline]
    pub(crate) fn from_cell(opts: &Cell) -> Self {
        if opts.is_null() {
            return Self::default();
        }
        Self {
            fixed: b(&opts["fixedParameter"]),
            ignore_gimmick_zeal: b(&opts["ignoreGimmickZeal"]),
            parameter_buff_scale: opts["parameterBuffScale"].as_f64().map(|x| x as f32),
            enthusiastic_scale: opts["enthusiasticScale"].as_f64().map(|x| x as f32),
            concentration_scale: opts["concentrationScale"].as_f64().map(|x| x as f32),
            full_power_scale: opts["fullPowerScale"].as_f64().map(|x| x as f32),
        }
    }
}

impl Engine {
    pub fn is_lesson_value_effect(&self, ty: &str) -> bool {
        matches!(
            ty.strip_prefix("ProduceExamEffectType_").unwrap_or(ty),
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
        )
    }
    pub fn is_debuff_status(&self, k: &str) -> bool {
        matches!(
            k,
            "staminaConsumptionAdd"
                | "staminaConsumptionAddFix"
                | "blockRestriction"
                | "blockAddDown"
                | "blockAddDownFix"
                | "staminaRecoverRestriction"
                | "lessonDebuff"
                | "parameterDebuff"
                | "slump"
                | "lessonMultipleDown"
                | "stanceLock"
                | "cardPlayLimit"
                | "drawDown"
                | "buffConsumptionAdd"
                | "stanceLockConcentration"
                | "stanceLockFullPower"
                | "stanceLockPreservation"
        )
    }
    #[inline(always)]
    pub(crate) fn has_k(&self, k: StatusKind) -> bool {
        self.statuses.has_k(k)
    }
    #[inline(always)]
    pub(crate) fn count_k(&self, k: StatusKind) -> i32 {
        self.statuses.count_k(k)
    }
    #[inline(always)]
    pub(crate) fn val_k(&self, k: StatusKind) -> i32 {
        self.statuses.value_k(k)
    }
    #[inline(always)]
    pub(crate) fn turns_k(&self, k: StatusKind) -> i32 {
        self.statuses.turns_k(k)
    }
    #[inline(always)]
    pub(crate) fn mult_k(&self, k: StatusKind, live: bool) -> f32 {
        self.statuses.multiple_k(k, live)
    }
    pub fn count_statuses(&self, k: &str) -> i32 {
        self.statuses.count(k)
    }
    pub fn has(&self, k: &str) -> bool {
        self.statuses.has(k)
    }
    pub fn status_value(&self, k: &str) -> i32 {
        self.statuses.value(k)
    }
    pub fn status_turns(&self, k: &str) -> i32 {
        self.statuses.turns(k)
    }
    fn start_grant(&self) -> bool {
        (self.x.in_turn_boundary && !self.x.in_turn_end)
            || self.x.in_turn_start
            || self.x.turn_start_stance_transition
    }
    pub(crate) fn set_val_k(&mut self, k: StatusKind, value: i32, turns: Option<i32>) {
        if k == StatusKind::playableValueAdd {
            if self.has_k(k) {
                if let Some(i) = self.statuses.iter().position(|x| x.is_k(k)) {
                    self.statuses.update_k(k, |rows| {
                        if value <= 0 {
                            rows.remove(i);
                        } else {
                            let x = &mut rows[i];
                            x.set_value(value);
                            if let Some(t) = turns {
                                x.set_turns(t);
                            }
                        }
                    });
                }
            } else if value > 0 {
                self.statuses.push(Status::new_k(
                    k,
                    value,
                    turns.unwrap_or(1),
                    Some(i64::from(self.turn)),
                ));
            }
            return;
        }
        let early = self.start_grant();
        let turn = self.turn;
        let dur = turns.unwrap_or(999);
        if self.has_k(k) {
            let audit = self.audit;
            self.statuses.update_k(k, |rows| {
                let mut old = 0;
                let mut grant = None;
                let mut last_idx = None;
                for (idx, x) in rows.iter_mut().enumerate() {
                    if x.is_k(k) {
                        old = x.value();
                        x.set_value(0);
                        grant = x.granted_turn_i64();
                        last_idx = Some(idx);
                    }
                }
                if value > 0 && old <= 0 {
                    grant = Some((turn - i32::from(early)) as i64);
                }
                if !audit {
                    if let Some(li) = last_idx {
                        let x = &mut rows[li];
                        if x.is_canonical_simple() {
                            x.set_value(value);
                            x.set_turns(dur);
                            if let Some(g) = grant {
                                x.set_granted_turn(g);
                            }
                            return;
                        }
                    }
                }
                rows.push(Status::new_k(k, value, dur, grant));
            });
        } else {
            let grant = (value > 0).then(|| (turn - i32::from(early)) as i64);
            self.statuses.push(Status::new_k(k, value, dur, grant));
        }
    }
    pub fn set_status_value(&mut self, k: &str, value: i32, turns: Option<i32>) {
        if let Some(kind) = StatusKind::parse(k) {
            self.set_val_k(kind, value, turns);
            return;
        }
        let early = self.start_grant();
        let turn = self.turn;
        let dur = turns.unwrap_or(999);
        if self.has(k) {
            self.statuses.update_kind(k, |rows| {
                let mut old = 0;
                let mut grant = None;
                for x in rows.iter_mut() {
                    if x.is_kind(k) {
                        old = x.value();
                        x.set_value(0);
                        grant = x.granted_turn_i64();
                    }
                }
                if value > 0 && old <= 0 {
                    grant = Some((turn - i32::from(early)) as i64);
                }
                rows.push(Status::new(k, k, value, dur, grant));
            });
        } else {
            let grant = (value > 0).then(|| (turn - i32::from(early)) as i64);
            self.statuses.push(Status::new(k, k, value, dur, grant));
        }
    }
    pub fn reduce_status_turns(&mut self, k: &str, turns: i32) {
        let mut left = turns.max(0);
        let other_expired = self
            .statuses
            .iter()
            .any(|x| !x.is_kind(k) && x.turns_non_null() && x.turns() <= 0);
        if other_expired {
            for x in self
                .statuses
                .through_last_mut(|x| left > 0 && x.is_kind(k) && x.turns_non_null())
                .iter_mut()
                .rev()
            {
                if left <= 0 {
                    break;
                }
                if x.is_kind(k) && x.turns_non_null() {
                    let take = left.min(x.turns());
                    x.set_turns(x.turns() + -take);
                    left -= take;
                }
            }
            self.statuses
                .retain(|x| !x.turns_non_null() || x.turns() > 0);
            return;
        }
        if left <= 0 || !self.has(k) {
            return;
        }
        let has_match = self
            .statuses
            .iter()
            .any(|x| x.is_kind(k) && x.turns_non_null());
        if !has_match {
            return;
        }
        self.statuses.update_kind(k, |rows| {
            for x in rows.iter_mut().rev() {
                if left <= 0 {
                    break;
                }
                if x.is_kind(k) && x.turns_non_null() {
                    let take = left.min(x.turns());
                    x.set_turns(x.turns() + -take);
                    left -= take;
                }
            }
            rows.retain(|x| !x.turns_non_null() || x.turns() > 0);
        });
    }
    pub fn set_status_turns(&mut self, k: &str, t: i32) {
        if !self.has(k) {
            return;
        }
        if t <= 0 {
            self.statuses.retain_kind(k, |x| !x.is_kind(k));
        } else {
            self.statuses.update_kind(k, |rows| {
                for x in rows.iter_mut() {
                    if x.is_kind(k) {
                        x.set_turns(t);
                    }
                }
            });
        }
    }
    pub fn extend_status_enchant(&mut self, k: &str, t: i32) {
        if !self.has(k) {
            return;
        }
        self.statuses.update_kind(k, |rows| {
            for x in rows.iter_mut() {
                if x.is_kind(k) {
                    x.set_turns(x.turns() + t);
                }
            }
        });
    }
    pub fn tick_statuses(&mut self) {
        self.statuses.tick_and_retain(self.turn);
    }
    pub fn recover_debuffs(&mut self, amount: i32) -> i32 {
        let mut removed = 0;
        for i in (0..self.statuses.len()).rev() {
            if self.is_debuff_status(self.statuses[i].kind()) {
                self.statuses.remove(i);
                removed += 1;
                if removed == amount {
                    break;
                }
            }
        }
        removed
    }
    pub fn debuff_blocks(&self) -> i64 {
        if self.count_k(StatusKind::antiDebuff) == 0 { return 0; }
        self.statuses.iter().map(Status::debuff_blocks).sum()
    }
    pub fn try_block_debuff(&mut self, _kind: &str, _id: &str) -> bool {
        if self.count_k(StatusKind::antiDebuff) == 0 {
            return false;
        }
        if let Some((i, stock)) = self.statuses.iter().enumerate().find_map(|(i, row)| {
            let stock = row.debuff_blocks();
            (stock != 0).then_some((i, stock))
        }) {
            let uses = stock - 1;
            self.statuses.update_k(StatusKind::antiDebuff, |rows| {
                if uses == 0 {
                    rows.remove(i);
                } else {
                    rows[i].set_uses(uses);
                }
            });
            true
        } else {
            false
        }
    }
    pub fn add_item_fire_limit(&mut self, add: i32) -> i32 {
        let mut changed = 0;
        if add != 0 {
            for x in &mut self.enchantments {
                if x.rule().from_item {
                    if let Some(charges) = &mut x.charges {
                        *charges += add;
                        changed += 1;
                    }
                }
            }
        }
        changed
    }
    pub(crate) fn apply_known_status(
        &mut self,
        id: &str,
        value: i32,
        turns: i32,
        kind: StatusKind,
        item_grant: bool,
    ) -> R {
        let (amount, raw) = if id.is_empty() {
            (value, turns)
        } else {
            let row = self.master.enchant(id);
            if row.is_null() {
                (value, turns)
            } else {
                let a = nz(value, nz(field(row, "effectValue1"), field(row, "value")));
                let r = if turns != 0 || kind == StatusKind::parameterBuff {
                    turns
                } else {
                    nz(field(row, "effectTurn"), field(row, "turn"))
                };
                (a, r)
            }
        };
        let mut duration = if raw > 0 || (raw == 0 && kind == StatusKind::parameterBuff) {
            raw
        } else {
            999
        };
        if kind == StatusKind::playableValueAdd {
            self.playable_value_add_add(amount, &Cell::Null);
            return Ok(());
        }
        if kind.is_debuff() && self.try_block_debuff(kind.name(), id) {
            return Ok(());
        }
        match kind {
            StatusKind::parameterBuff
            | StatusKind::parameterBuffPerTurn
            | StatusKind::staminaConsumptionDown
            | StatusKind::staminaConsumptionAdd
            | StatusKind::blockRestriction
            | StatusKind::stanceLock
            | StatusKind::cardPlayLimit => {
                if duration < 900 {
                    if kind == StatusKind::parameterBuff {
                        duration = ceil(
                            ((self.val_k(StatusKind::parameterBuffAddFix)
                                + self.metamorphose_buff_add())
                                as f32
                                + duration as f32)
                                * self.mult_k(StatusKind::parameterBuffAdditive, false),
                        )
                        .max(0);
                    } else if kind == StatusKind::parameterBuffPerTurn {
                        duration = (duration + self.metamorphose_buff_add()).max(0);
                    }
                }
                if duration == 0 {
                    return Ok(());
                }
                if self.statuses.update_first_k(
                    kind,
                    |x| {
                        x.is_k(kind)
                            && if kind == StatusKind::cardPlayLimit {
                                x.matches_search_id(&Cell::Null)
                            } else {
                                x.turns() > 0
                            }
                    },
                    |x| x.set_turns(x.turns() + duration),
                ) {
                    if kind == StatusKind::parameterBuff && !item_grant {
                        self.fire_status_change_triggers("parameter_buff", duration)?;
                    }
                    return Ok(());
                }
            }
            StatusKind::enthusiasticAddFix | StatusKind::fullPowerPointAdditive => {
                if self.statuses.update_first_k(
                    kind,
                    |x| x.is_k(kind) && x.turns() == duration,
                    |x| x.set_value(x.value() + amount),
                ) {
                    return Ok(());
                }
            }
            StatusKind::lessonBuffMultiple
            | StatusKind::reviewMultiple
            | StatusKind::reviewAdditive
            | StatusKind::enthusiasticMultiple
            | StatusKind::reviewCountAdd
            | StatusKind::aggressiveAddMultiple
            | StatusKind::lessonBuffAddFix
            | StatusKind::lessonBuffAdditive
            | StatusKind::aggressiveAddFix
            | StatusKind::fullPowerLessonAdditive
            | StatusKind::concentrationLessonAdditive
            | StatusKind::lessonParameterMultiple => {
                if self.statuses.update_last_k(
                    kind,
                    |x| {
                        x.is_k(kind)
                            && (x.turns() == duration || (x.turns() >= 900 && duration >= 900))
                    },
                    |x| x.set_value(x.value() + amount),
                ) {
                    return Ok(());
                }
            }
            _ => {}
        }
        let mut status = if id.is_empty() || id == kind.name() {
            Status::new_k(kind, amount, duration, Some(i64::from(self.turn)))
        } else {
            Status::new(id, kind.name(), amount, duration, Some(i64::from(self.turn)))
        };
        if self.start_grant() {
            status.mark_turn_start();
        }
        if item_grant {
            status.mark_item_grant();
        }
        self.statuses.push(status);
        if kind == StatusKind::parameterBuff && !item_grant {
            self.fire_status_change_triggers("parameter_buff", duration)?;
        }
        Ok(())
    }
    pub fn apply_status_enchant(
        &mut self,
        id: &str,
        value: i32,
        turns: i32,
        hint: &str,
        extra: &Cell,
    ) -> R {
        let row = if id.is_empty() || id == hint {
            &Cell::Null
        } else {
            self.master.enchant(id)
        };
        let derived;
        let k = if hint.is_empty() {
            derived = status_kind_of(row, id);
            &derived[..]
        } else {
            hint
        };
        let amount = nz(value, nz(field(row, "effectValue1"), field(row, "value")));
        let raw = if turns != 0 || k == "parameterBuff" {
            turns
        } else {
            nz(field(row, "effectTurn"), field(row, "turn"))
        };
        let mut duration = if raw > 0 || (raw == 0 && k == "parameterBuff") {
            raw
        } else {
            999
        };
        let snapshot = b(&extra["snapshot"]);
        if !snapshot {
            if k == "playableValueAdd" {
                self.playable_value_add_add(amount, &Cell::Null);
                return Ok(());
            }
            if self.is_debuff_status(k) && self.try_block_debuff(k, id) {
                return Ok(());
            }
            if k == "cardCostFix" {
                let search_id = &extra["searchId"];
                let add_uses = field(extra, "uses");
                if self.has(k)
                    && self.statuses.update_last_of_kind(
                        k,
                        |x| {
                            x.is_kind(k)
                                && x.value() == amount
                                && x.matches_search_id(search_id)
                                && (!x.uses_truthy() || x.used() < x.uses())
                                && (x.turns() == duration || (x.turns() >= 900 && duration >= 900))
                        },
                        |x| x.set_uses(i64::from(x.uses() + add_uses)),
                    )
                {
                    return Ok(());
                }
            } else if matches!(
                k,
                "parameterBuff"
                    | "parameterBuffPerTurn"
                    | "staminaConsumptionDown"
                    | "staminaConsumptionAdd"
                    | "blockRestriction"
                    | "stanceLock"
                    | "cardPlayLimit"
            ) {
                if duration < 900 {
                    if k == "parameterBuff" {
                        duration = ceil(
                            ((self.status_value("parameterBuffAddFix")
                                + self.metamorphose_buff_add())
                                as f32
                                + duration as f32)
                                * self.status_additive_multiple("parameterBuffAdditive"),
                        )
                        .max(0);
                    } else if k == "parameterBuffPerTurn" {
                        duration = (duration + self.metamorphose_buff_add()).max(0);
                    }
                }
                if duration == 0 {
                    return Ok(());
                }
                let search_id = &extra["searchId"];
                if self.has(k)
                    && self.statuses.update_first_of_kind(
                        k,
                        |x| {
                            x.is_kind(k)
                                && if k == "cardPlayLimit" {
                                    x.matches_search_id(search_id)
                                } else {
                                    x.turns() > 0
                                }
                        },
                        |x| x.set_turns(x.turns() + duration),
                    )
                {
                    if k == "parameterBuff" && !b(&extra["itemGrant"]) {
                        self.fire_status_change_triggers("parameter_buff", duration)?;
                    }
                    return Ok(());
                }
            } else if matches!(k, "enthusiasticAddFix" | "fullPowerPointAdditive") {
                if self.has(k)
                    && self.statuses.update_first_of_kind(
                        k,
                        |x| x.is_kind(k) && x.turns() == duration,
                        |x| x.set_value(x.value() + amount),
                    )
                {
                    return Ok(());
                }
            } else if matches!(
                k,
                "lessonBuffMultiple"
                    | "reviewMultiple"
                    | "reviewAdditive"
                    | "enthusiasticMultiple"
                    | "reviewCountAdd"
                    | "aggressiveAddMultiple"
                    | "lessonBuffAddFix"
                    | "lessonBuffAdditive"
                    | "aggressiveAddFix"
                    | "fullPowerLessonAdditive"
                    | "concentrationLessonAdditive"
                    | "lessonParameterMultiple"
            ) {
                if self.has(k)
                    && self.statuses.update_last_of_kind(
                        k,
                        |x| {
                            x.is_kind(k)
                                && (x.turns() == duration || (x.turns() >= 900 && duration >= 900))
                        },
                        |x| x.set_value(x.value() + amount),
                    )
                {
                    return Ok(());
                }
            }
        }
        let grant = self.turn - i32::from(b(&extra["tickOnGrant"]));
        let mut status = Status::new(
            if id.is_empty() { k } else { id },
            k,
            amount,
            duration,
            Some(i64::from(grant)),
        );
        if !snapshot && (self.start_grant() || b(&extra["turnStartGrant"])) {
            status.mark_turn_start();
        }
        status.overlay(extra);
        self.statuses.push(status);
        if !snapshot && k == "parameterBuff" && !b(&extra["itemGrant"]) {
            self.fire_status_change_triggers("parameter_buff", duration)?;
        }
        Ok(())
    }
    pub fn spend_playable_value_add(&mut self, amount: i32) -> bool {
        let mut left = amount.max(0);
        if left > 0 && self.has_k(StatusKind::playableValueAdd) {
            self.statuses.update_k(StatusKind::playableValueAdd, |rows| {
                for x in rows.iter_mut().rev() {
                    if left <= 0 {
                        break;
                    }
                    if x.is_k(StatusKind::playableValueAdd) {
                        let take = left.min(x.value());
                        x.set_value(x.value() + -take);
                        left -= take;
                    }
                }
                rows.retain(|x| !x.is_k(StatusKind::playableValueAdd) || x.value() > 0);
            });
        }
        left <= 0
    }
    pub fn playable_value_add_add(&mut self, mut add: i32, opts: &Cell) {
        if add == 0 {
            return;
        }
        if self.audit {
            let e = self.active_enchant();
            let src = if e.is_null() {
                ""
            } else if e.rule().card_provided {
                "card"
            } else {
                "item"
            };
            self.audit_log.push(data!([
                "playable-value-add",
                add,
                self.turn,
                self.x.current_effect_id.as_str(),
                src,
                (!e.is_null()).then(|| e.rule().trigger_id.as_ref()),
                if self.x.in_turn_start { "ts" } else { "" }
            ]));
        }
        if add > 0 && self.base_plays_spent >= self.play_per_turn {
            self.base_plays_spent = (self.base_plays_spent - 1).max(0);
            add -= 1;
        }
        if add == 0 {
            return;
        }
        if self.statuses.update_first_k(
            StatusKind::playableValueAdd,
            |x| x.is_k(StatusKind::playableValueAdd) && x.value() > 0,
            |x| x.set_value(x.value() + add),
        ) {
            return;
        }
        let early = self.x.turn_start_stance_transition
            || self.x.in_turn_start
            || self.x.in_turn_start_sequence
            || self.x.in_turn_boundary
            || b(&opts["turnStartGrant"]);
        self.set_val_k(StatusKind::playableValueAdd, add, Some(1));
        if early {
            self.statuses.update_first_k(
                StatusKind::playableValueAdd,
                |x| x.is_k(StatusKind::playableValueAdd),
                |x| x.mark_turn_start(),
            );
        }
    }
    pub fn playable_this_turn(&self) -> i32 {
        self.play_count
            + (self.play_per_turn - self.base_plays_spent).max(0)
            + self.val_k(StatusKind::playableValueAdd)
    }
    pub fn status_additive_multiple(&self, k: &str) -> f32 {
        self.statuses.multiple(k, false)
    }
    #[inline]
    pub fn lesson_buff_multiple(&self) -> f32 {
        self.mult_k(StatusKind::lessonBuffMultiple, true)
    }
    #[inline]
    pub fn lesson_add_multiple(&self) -> f32 {
        self.mult_k(StatusKind::lessonParameterMultiple, false)
    }
    #[inline]
    pub fn lesson_add_multiple_down(&self) -> f32 {
        p(self.val_k(StatusKind::lessonMultipleDown))
    }
    #[inline]
    pub fn aggressive_add_multiple(&self) -> f32 {
        self.mult_k(StatusKind::aggressiveAddMultiple, false)
    }
    #[inline]
    pub fn review_additive_multiple(&self) -> f32 {
        self.mult_k(StatusKind::reviewAdditive, false)
    }
    #[inline]
    pub fn concentration_additive_multiple(&self) -> f32 {
        self.mult_k(StatusKind::lessonBuffAdditive, false)
    }
    #[inline]
    pub fn full_power_point_additive_multiple(&self) -> f32 {
        self.mult_k(StatusKind::fullPowerPointAdditive, false)
    }
    #[inline]
    pub fn metamorphose_buff_add(&self) -> i32 {
        if self.has_k(StatusKind::metamorphoseBefore) {
            self.config.settings.metamorphose_before_buff_value_add
        } else if self.has_k(StatusKind::metamorphoseAfter) {
            -self.config.settings.metamorphose_after_buff_value_reduce
        } else {
            0
        }
    }
    pub fn calculate_add_block(&self, value: i32, rate: f32) -> i32 {
        if value < 1 || self.has_k(StatusKind::blockRestriction) {
            return 0;
        }
        let eag = self.val_k(StatusKind::enthusiastic) - self.x.deferred_aggressive;
        let mut add = value + ceil(eag as f32 * rate);
        if add > 0 && !self.has_k(StatusKind::blockAddDownRestriction) {
            let down = self.config.settings.block_add_down_permil;
            if down != 0 && self.has_k(StatusKind::blockAddDown) {
                add -= (add as f32 * ((1000.0 - down as f32) / 1000.0) + EPS).floor() as i32;
            }
            add -= self.val_k(StatusKind::blockAddDownFix).max(0);
        }
        add.max(0)
    }
    pub fn add_block(&mut self, d: i32) -> R {
        let before = self.block;
        self.block = (before + d).max(0);
        if d < 0 {
            self.block_consumption_sum += before - self.block;
        }
        if self.block > before {
            self.fire_status_change_triggers("block", self.block - before)?;
        }
        Ok(())
    }
    fn note_batch_aggressive(&mut self, raw: i32, add: i32) {
        if self.x.batch_depth == 0 {
            return;
        }
        let v = match self.config.delay_mode.as_ref() {
            "off" | "" => 0,
            "raw" => raw,
            "bonus" => add - raw,
            _ => add,
        };
        if v > 0 {
            self.x.batch_aggressive += v
        }
    }
    pub fn run_aggressive_batch<T>(&mut self, f: impl FnOnce(&mut Self) -> R<T>) -> R<T> {
        self.x.batch_depth += 1;
        let r = f(self);
        self.x.batch_depth -= 1;
        if self.x.batch_depth == 0 {
            let add = self.x.batch_aggressive;
            if add > 0 {
                self.x.deferred_aggressive = add
            }
            self.x.batch_aggressive = 0;
        }
        r
    }
    pub fn flush_aggressive_hooks(&mut self) -> R {
        if !self.x.aggressive_pending || self.x.in_aggressive_dispatch {
            return Ok(());
        }
        self.x.aggressive_pending = false;
        self.x.in_aggressive_dispatch = true;
        let result = self.run_aggressive_batch(|e| {
            e.apply_turn_gimmicks("onAggressive", e.turn, None)?;
            e.fire_status_change_triggers("card_play_aggressive", 0)
        });
        self.x.in_aggressive_dispatch = false;
        self.x.aggressive_pending = false;
        result
    }
    pub fn add_aggressive(&mut self, v: i32) -> R {
        let add = ceil(
            (self.val_k(StatusKind::aggressiveAddFix) as f32 + v as f32)
                * self.aggressive_add_multiple(),
        );
        self.set_val_k(
            StatusKind::enthusiastic,
            (self.val_k(StatusKind::enthusiastic) + add).max(0),
            None,
        );
        self.note_batch_aggressive(v, add);
        if self.active_enchant().is_null() {
            self.x.aggressive_pending = true
        }
        Ok(())
    }
    pub fn consume_aggressive(&mut self, v: i32) -> i32 {
        if v <= 0 {
            return 0;
        }
        let before = self.val_k(StatusKind::enthusiastic);
        self.set_val_k(StatusKind::enthusiastic, (before - v).max(0), None);
        v.min(before)
    }
    pub fn add_enthusiastic(&mut self, v: i32, opts: &Cell) -> R {
        let add = if b(&opts["skipModifiers"]) {
            v
        } else {
            let flat = v as f32
                + self.val_k(StatusKind::enthusiasticAddFix) as f32
                + self.val_k(StatusKind::aggressiveAddFix) as f32;
            ceil(
                flat * (self.mult_k(StatusKind::enthusiasticMultiple, false)
                    + p(self.val_k(StatusKind::aggressiveAddMultiple))),
            )
        };
        if add != 0 {
            if b(&opts["gimmick"]) {
                self.gimmick_enthusiastic += add;
                self.gimmick_zeal += add;
            } else {
                self.set_val_k(
                    StatusKind::enthusiastic,
                    (self.val_k(StatusKind::enthusiastic) + add).max(0),
                    None,
                );
                self.note_batch_aggressive(v, add);
                if !self.active_enchant().rule().from_item {
                    self.x.aggressive_pending = true
                }
            }
        }
        Ok(())
    }
    pub fn add_review(&mut self, v: i32, opts: &Cell) -> R {
        let add = if b(&opts["skipModifiers"]) {
            v
        } else {
            ceil(
                (self.val_k(StatusKind::reviewAddFix) as f32 + v as f32)
                    * self.review_additive_multiple(),
            )
        };
        self.set_val_k(StatusKind::review, (self.val_k(StatusKind::review) + add).max(0), None);
        if add > 0 {
            self.fire_status_change_triggers("review", add)?;
        }
        Ok(())
    }
    pub fn consume_review(&mut self, v: i32) -> i32 {
        let v = v.max(0);
        self.review_consumption_sum += v;
        v
    }
    pub fn add_concentration(&mut self, v: i32) -> R {
        let operand = v + self.metamorphose_buff_add();
        let add = ceil(
            (self.val_k(StatusKind::lessonBuffAddFix) as f32 + operand as f32)
                * self.concentration_additive_multiple(),
        )
        .max(0);
        self.add_concentration_skip_modifiers(add)
    }
    pub fn add_concentration_skip_modifiers(&mut self, add: i32) -> R {
        self.set_concentration(self.val_k(StatusKind::concentration) + add);
        if add > 0 {
            self.fire_status_change_triggers("lesson_buff", add)?;
        }
        Ok(())
    }
    pub fn set_concentration(&mut self, v: i32) {
        self.set_val_k(StatusKind::concentration, v.max(0), None)
    }
    pub fn flush_concentration(&mut self) {
        if let Some(value) = self.x.pending_concentration.take() {
            self.set_concentration(value);
        }
    }
    pub fn add_full_power_point(&mut self, v: i32) -> R {
        let gain = ceil(
            (self.val_k(StatusKind::fullPowerPointAddFix) as f32 + v as f32)
                * self.full_power_point_additive_multiple(),
        );
        let before = self.full_power_point;
        self.full_power_point = (before + gain).max(0);
        self.full_power_point_sum += self.full_power_point - before;
        if gain > 0 {
            self.fire_status_change_triggers("full_power_point", gain)?;
        }
        Ok(())
    }
    pub fn consume_full_power_point(&mut self, v: i32) {
        self.full_power_point = (self.full_power_point - v).max(0)
    }
    pub fn reduce_full_power_point(&mut self, v: i32) -> bool {
        if self.try_block_debuff("fullPowerPointReduce", "") || self.full_power_point <= 0 {
            false
        } else {
            self.consume_full_power_point(v);
            true
        }
    }
    pub fn full_power_point_payout_additive(&mut self) -> i32 {
        let last = self.x.full_power_payout_additive_paid_turn;
        if self.stance.ty != 3 || last == Some(self.turn) || last == Some(self.turn - 1) {
            return 0;
        }
        let v = self.status_value("fullPowerPointAdditive");
        if v != 0 {
            self.x.full_power_payout_additive_paid_turn = Some(self.turn);
        }
        v
    }
    pub fn set_stance(&mut self, t: i32, step: i32) -> R<bool> {
        let cur = self.stance.ty;
        let cur_step = self.stance.step;
        let locked = self.has("stanceLock");
        let suppress = self.x.suppress_boundary_full_power_exit_phase;
        let expiry = cur == 3 && t == 0 && suppress;
        if (t == cur && cur_step >= 2)
            || (cur == 4 && t == 2)
            || (locked && !expiry)
            || (cur == 3 && matches!(t, 1 | 2 | 4))
            || (t == 1 && self.status_value("stanceLockConcentration") > 0)
            || (t == 3 && self.status_value("stanceLockFullPower") > 0)
            || (matches!(t, 2 | 4) && self.status_value("stanceLockPreservation") > 0)
        {
            return Ok(false);
        }
        if matches!(cur, 2 | 4) && !matches!(t, 2 | 4) {
            let before = self.status_value("enthusiastic");
            let rules = &self.config.settings;
            let (plays, block, zeal) = match (cur, cur_step) {
                (4, _) => (
                    rules.over_preservation_release_playable_value_add,
                    rules.over_preservation_release_block_add,
                    rules.over_preservation_release_enthusiastic,
                ),
                (_, 2..) => (
                    rules.preservation_release_playable_value_add2,
                    rules.preservation_release_block_add2,
                    rules.preservation_release_enthusiastic2,
                ),
                _ => (
                    rules.preservation_release_playable_value_add1,
                    rules.preservation_release_block_add1,
                    rules.preservation_release_enthusiastic1,
                ),
            };
            self.playable_value_add_add(plays, &Cell::Null);
            self.add_block(block)?;
            if cur != 4 || t != 3 {
                self.add_enthusiastic(zeal, &data!({"gimmick":true}))?;
            }
            let gain = self.status_value("enthusiastic") - before;
            self.gimmick_enthusiastic += gain;
            self.gimmick_zeal += gain;
        }
        if cur == 3
            && t != 3
            && self.full_power_point >= self.config.settings.full_power_auto_entry
            && !(expiry && (locked || self.status_value("stanceLockFullPower") > 0))
        {
            self.consume_full_power_point(self.config.settings.full_power_consume_on_leave);
        }
        if t != 3 {
            self.x.full_power_payout_additive_paid = false
        }
        self.stance.ty = t;
        self.stance.step = if matches!(t, 1 | 2) {
            (step + i32::from(cur == t)).min(2)
        } else {
            1
        };
        if t == 3 {
            self.playable_value_add_add(
                self.config.settings.full_power_playable_value_add,
                &Cell::Null,
            )
        }
        if cur == 4 && t == 3 {
            self.add_grow_effects(
                if self.config.hosted_audition { "p_card_search-deck_all" } else { "p_card_search-active_skill-deck_all" },
                &data!(["g_effect-lesson_add-10"]),
                &Cell::Null,
                false,
            )?;
        }
        self.x.pending_concentration = None;
        let entry = t == 3 || (t == 1 && cur != 1) || (matches!(t, 2 | 4) && !matches!(cur, 2 | 4));
        if entry {
            let playing = self.x.playing.is_some();
            let cnt = &mut self.stance_change_count;
            cnt.add("total", 1);
            if playing {
                cnt.add("cardDriven", 1)
            }
            if t == 4 {
                cnt.add("overPreservation", 1)
            }
            cnt.add(
                match t {
                    1 => "concentration",
                    3 => "fullPower",
                    _ => "preservation",
                },
                1,
            );
        }
        if t != 0 {
            self.fire_stance_enchants(t, cur, entry)?;
        }
        if cur == 3 && t != 3 && !suppress {
            self.fire_phase_enchants(
                &["ProduceExamPhaseType_ExamStanceChangeFromFullPower"],
                &Cell::Null,
            )?;
        }
        Ok(true)
    }
    fn stance_base_permil(&self) -> i32 {
        match (self.stance.ty, self.stance.step) {
            (1, 2..) => {
                self.config
                    .settings
                    .concentration_lesson_value_multiple_permil2
            }
            (1, _) => {
                self.config
                    .settings
                    .concentration_lesson_value_multiple_permil1
            }
            (2, 2..) => {
                self.config
                    .settings
                    .preservation_lesson_value_multiple_permil2
            }
            (2, _) => {
                self.config
                    .settings
                    .preservation_lesson_value_multiple_permil1
            }
            (3, _) => self.config.settings.full_power_lesson_value_multiple_permil,
            (4, _) => {
                self.config
                    .settings
                    .over_preservation_lesson_value_multiple_permil
            }
            _ => 1000,
        }
    }
    fn stance_additive(&self) -> i32 {
        match self.stance.ty {
            1 => self.val_k(StatusKind::concentrationLessonAdditive),
            3 => self.val_k(StatusKind::fullPowerLessonAdditive),
            _ => 0,
        }
    }
    pub fn stance_factor_permil(&self) -> i32 {
        self.stance_base_permil() + self.stance_additive()
    }
    fn pride_settings(&self) -> (i32, i32, i32) {
        (
            nz(
                self.config
                    .settings
                    .lesson_value_multiple_depend_review_or_aggressive_multiple_permil,
                20,
            ),
            nz(
                self.config
                    .settings
                    .lesson_value_multiple_depend_review_or_aggressive_max_permil,
                500,
            ),
            self.val_k(StatusKind::review)
                .min(self.val_k(StatusKind::enthusiastic)),
        )
    }
    pub fn lesson_permil(&self) -> i32 {
        let mut v = 1000 + self.val_k(StatusKind::lessonParameterMultiple)
            - self.val_k(StatusKind::lessonMultipleDown);
        if self.has_k(StatusKind::pride) {
            let (per, cap, g) = self.pride_settings();
            v += (g * per).min(cap);
        }
        v
    }
    pub fn parameter_multiplier(&self) -> f32 {
        let mut m = 1000;
        if self.has_k(StatusKind::parameterBuff) {
            m = self.config.settings.parameter_buff_permil;
            if self.has_k(StatusKind::parameterBuffPerTurn) {
                m += self.turns_k(StatusKind::parameterBuff)
                    * self.config.settings.parameter_buff_multiple_per_turn_permil;
            }
        }
        m = rnd(m as f64 * self.lesson_permil() as f64 / 1000.0);
        rnd(m as f64 * self.stance_factor_permil() as f64 / 1000.0) as f32
    }
    pub(crate) fn lesson_hits(&self, base_count: i32) -> i32 {
        base_count
            + self.x.effect_source_card.map_or(0, |c| {
                let card = self.card(c);
                grow_sum(card.lesson_hit_add(), card.added_grows(), "LessonCountAdd")
            })
    }
    pub fn ceil_permil(&self, v: i32, permil: i32) -> i32 {
        ceil(v as f32 * p(permil) - EPS)
    }
    pub fn permil_for_turn(&self, turn: i32) -> i32 {
        let tp = &self.config.turn_permils;
        tp.get(turn.wrapping_sub(1) as usize)
            .copied()
            .flatten()
            .unwrap_or_else(|| tp.last().map_or(1000, |v| v.unwrap_or_default()))
    }
    pub fn best_permil(&self) -> i32 {
        nz(
            self.config
                .turn_permils
                .iter()
                .map(|v| v.unwrap_or_default())
                .max()
                .unwrap_or(0)
                .max(0),
            1000,
        )
    }
    pub fn current_target_parameter(&self) -> Option<&str> {
        let t = &self.config.turn_targets;
        if t.is_empty() {
            None
        } else {
            let i = self.turn.saturating_sub(1).max(0) as usize;
            // Hosted keeps the last published attribute on extra turns, as it does
            // the permil. This also controls which supports get to consume an RNG roll.
            let i = if i < t.len() { i } else if self.config.extend_last_target { t.len() - 1 } else { i % t.len() };
            t[i].as_deref()
        }
    }
    fn turn_scoring(&self) -> bool {
        self.config.turn_scoring
    }
    pub fn score_of(&self) -> i32 {
        let score = if self.turn_scoring() {
            self.turn_score
        } else {
            self.judge_parameter
        };
        let Some(weights) = &self.config.judge_weights else {
            return score;
        };
        let mut v = score as f64;
        for (k, &weight) in ["vocal", "dance", "visual"].into_iter().zip(weights) {
            v += f64::from(self.parameter.get(k)) * weight;
        }
        rnd(v)
    }
    pub fn is_finished(&self) -> bool {
        self.turn > self.limit_turn
            || (self.limit_border > 0 && self.score_of() >= self.limit_border)
    }
    pub fn limit_score_gain(&self, v: i32) -> i32 {
        if self.limit_border > 0 {
            v.min((self.limit_border - self.score_of()).max(0))
        } else {
            v
        }
    }
    pub fn check_score_limit(&self) -> R {
        if !self.x.defer_score_limit
            && self.limit_border > 0
            && self.score_of() >= self.limit_border
        {
            Err(SCORE_LIMIT.into())
        } else {
            Ok(())
        }
    }
    pub fn is_card_play_restricted(&self, c: C) -> R<bool> {
        if !self.has_k(StatusKind::cardPlayLimit) {
            return Ok(false);
        }
        for x in &self.statuses {
            if x.is_k(StatusKind::cardPlayLimit) {
                let id = x.search_id();
                let search = self.master.search_view(id);
                if search.row.is_null() {
                    return Err(format!("card restriction search {id} not in master data"));
                }
                if search.matches(&self.master, self.card(c))? {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }
    pub fn add_extra_turn(&mut self, v: i32) {
        self.limit_turn += nz(v, 1)
    }
    pub fn add_block_percent_parameter(&mut self, permil: i32) -> R<i32> {
        if self.block <= 0 {
            return Ok(0);
        }
        let gain = self.ceil_permil(self.block, permil);
        if gain <= 0 {
            return Ok(0);
        }
        self.add_parameter(gain, None, &Cell::Null)?;
        Ok(gain)
    }
    pub fn review_payout_amount(&self) -> i32 {
        let v = self.val_k(StatusKind::review);
        if v <= 0 {
            return 0;
        }
        self.ceil_permil(
            self.calculate_adding_parameter(
                ceil(v as f32 * self.mult_k(StatusKind::reviewMultiple, true)),
                &Cell::Null,
            ),
            self.permil_for_turn(self.turn),
        )
    }
    pub fn calculate_adding_parameter(&self, v: i32, opts: &Cell) -> i32 {
        self.calculate_adding_parameter_opts(v, ParamOpts::from_cell(opts))
    }
    pub(crate) fn calculate_adding_parameter_opts(&self, v: i32, opts: ParamOpts) -> i32 {
        if opts.fixed {
            return v;
        }
        if self.has_k(StatusKind::slump) {
            return 0;
        }
        let mut buff = 1.0;
        if self.has_k(StatusKind::parameterBuff) {
            buff = p(self.config.settings.parameter_buff_permil) - 1.0;
            if self.has_k(StatusKind::parameterBuffPerTurn) {
                buff += p(self.config.settings.parameter_buff_multiple_per_turn_permil
                    * self.turns_k(StatusKind::parameterBuff));
            }
            if let Some(scale) = opts.parameter_buff_scale {
                buff *= scale;
            }
            buff += 1.0;
        }
        let debuff = if self.has_k(StatusKind::parameterDebuff) {
            p(self.config.settings.gimmick_parameter_debuff_permil)
        } else {
            1.0
        };
        let src = self.x.effect_source_card;
        let value_add = if src == self.x.playing && !self.x.non_lesson_source {
            src.map_or(0, |c| {
                let card = self.card(c);
                if card.added_grows().is_empty() {
                    card.lesson_value_add()
                } else {
                    grow_sum(card.lesson_value_add(), card.added_grows(), "LessonAdd")
                }
            })
        } else {
            0
        };
        let mut zeal = self.val_k(StatusKind::zeal);
        if !opts.ignore_gimmick_zeal {
            zeal += self.gimmick_zeal;
        }
        if let Some(scale) = opts.enthusiastic_scale {
            zeal = ceil(zeal as f32 * scale)
        }
        let base = (ceil(self.val_k(StatusKind::concentration) as f32 * self.lesson_buff_multiple())
            as i64
            + zeal as i64
            - self.val_k(StatusKind::lessonDebuff) as i64
            + v as i64
            + value_add as i64)
            .max(0) as f32;
        let pride = if self.has_k(StatusKind::pride) {
            let (per, cap, g) = self.pride_settings();
            p(cap).min(p(per) * g as f32)
        } else {
            0.0
        };
        let down_guard = (1.0 - self.lesson_add_multiple_down()).max(0.0);
        let stance = if matches!(self.stance.ty, 1 | 3) {
            let s_scale = if self.stance.ty == 1 {
                opts.concentration_scale.unwrap_or(1.0)
            } else {
                opts.full_power_scale.unwrap_or(1.0)
            };
            s_scale * (p(self.stance_additive()) + (p(self.stance_base_permil()) - 1.0)) + 1.0
        } else {
            p(self.stance_base_permil())
        };
        let mut prod =
            base * buff * debuff * (pride + self.lesson_add_multiple()) * down_guard * stance;
        if self.has_k(StatusKind::metamorphoseBefore) {
            prod *= p(1000
                - self
                    .config
                    .settings
                    .metamorphose_before_parameter_down_permil);
        } else if self.has_k(StatusKind::metamorphoseAfter) {
            prod *= p(1000 + self.config.settings.metamorphose_after_parameter_up_permil);
        }
        ceil(prod - EPS)
    }
    pub fn add_parameter(&mut self, v: i32, ty: Option<&str>, opts: &Cell) -> R {
        self.add_parameter_opts(v, ty, ParamOpts::from_cell(opts))
    }
    pub(crate) fn add_parameter_opts(&mut self, v: i32, ty: Option<&str>, opts: ParamOpts) -> R {
        let mut gain = self.calculate_adding_parameter_opts(v, opts);
        let turns = self.turn_scoring();
        if !turns {
            gain = self.limit_score_gain(gain)
        }
        let own = self.config.route_own;
        let ty = ty.filter(|s| !s.is_empty());
        let target = if own {
            ty.or(self.current_target_parameter())
        } else {
            self.current_target_parameter()
                .filter(|s| !s.is_empty())
                .or(ty)
        };
        let attr = match target {
            Some("vocal") => "vocal",
            Some("dance") => "dance",
            Some("visual") => "visual",
            _ => "",
        };
        let attr_permil = target.map_or(0, |k| self.config.attribute_permil(k));
        if attr.is_empty() {
            let each = rnd(gain as f64 / 3.0);
            for k in ["vocal", "dance", "visual"] {
                self.parameter.add(k, each);
            }
        } else {
            self.parameter.add(attr, gain)
        }
        self.judge_parameter += gain;
        if turns {
            let turn = self.permil_for_turn(self.turn);
            let factor = if own {
                nz(attr_permil, turn)
            } else {
                nz(turn, attr_permil)
            };
            let add = self.limit_score_gain(self.ceil_permil(gain, factor));
            self.turn_score += add;
            if !attr.is_empty() {
                self.score_by_attr.add(attr, add)
            }
        }
        self.check_score_limit()
    }
    pub fn add_score(&mut self, amount: i32) -> R {
        let value = self.limit_score_gain(amount);
        self.judge_parameter += value;
        if self.turn_scoring() {
            self.turn_score += value;
            let k = match self.current_target_parameter() {
                Some("vocal") => "vocal",
                Some("dance") => "dance",
                Some("visual") => "visual",
                _ => "",
            };
            if !k.is_empty() {
                self.score_by_attr.add(k, value);
            }
        }
        self.check_score_limit()
    }
}

#[cfg(test)]
mod extra_turn_tests {
    use super::*;

    #[test]
    fn extra_turns_keep_the_closing_attribute_under_hosted_rules() {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
        let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
        for hosted in [false, true] {
            let mut b = Engine::empty(master.clone(), &mut data!({"turnTargets":["visual","vocal","dance"],
                "turnPermils":[1000,2000,3000],"extendLastTurnTarget":hosted}));
            b.limit_turn = 3;
            b.add_extra_turn(2);
            b.turn = 4;
            b.add_score(10).unwrap();
            b.turn = 5;
            b.add_score(11).unwrap();
            assert_eq!([b.score_by_attr.visual,b.score_by_attr.vocal,b.score_by_attr.dance],
                if hosted { [0,0,21] } else { [10,11,0] });
        }
    }

    #[test]
    fn lesson_heal_spends_a_charge_only_on_an_admitted_subject_and_stamina() {
        let mut t = data!({});
        for &k in crate::master_pack::REQUIRED_TABLES { t[k] = data!([]); }
        t["ProduceExamTrigger"] = data!([{"id":"low-lesson_dance","phaseTypes":["ProduceExamPhaseType_ExamStartTurn"],
            "lessonType":"ProduceStepLessonType_LessonDance","fieldStatusTypes":["ProduceExamFieldStatusType_StaminaLessMultiple"],"fieldStatusValues":[500]}]);
        t["ProduceExamStatusEnchant"] = data!([{"id":"restore","produceExamTriggerId":"low-lesson_dance","produceExamEffectIds":["heal"]}]);
        t["ProduceExamEffect"] = data!([{"id":"heal","effectType":"ExamStaminaRecoverMultiple","effectValue1":150}]);
        let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":t})).unwrap());
        for (targets, extend, turn, hp, heals) in [
            (data!(["visual","dance"]), true, 3, 18, true),  // repeat the last, not the first
            (data!(["dance","visual"]), true, 3, 9, false),
            (data!(["visual","dance"]), true, 3, 19, false),
            (data!(["dance","visual"]), false, 3, 9, false), // native scoring may wrap; this gate must not
            (data!(["visual","dance"]), false, 2, 18, true),
            (data!(["dance"]), true, 0, 9, false),
            (data!(["dance",null]), true, 3, 9, false),
            (data!([]), true, 1, 9, false),
        ] {
            let mut b = Engine::empty(Arc::clone(&master), &mut data!({"turnTargets":targets,"extendLastTurnTarget":extend}));
            b.max_stamina = 37;
            b.stamina = hp;
            b.turn = turn;
            let item = b.register_enchant("restore", &data!({"charges":1})).unwrap().unwrap();
            b.fire_turn_start_enchants(&Cell::Null).unwrap();
            assert_eq!(b.stamina, hp + if heals { 6 } else { 0 });
            assert_eq!(b.enchantments[item].remaining_uses(), Some(i32::from(!heals)));
            if heals {
                b.turn += 1;
                b.stamina = 2;
                b.fire_turn_start_enchants(&Cell::Null).unwrap();
                assert_eq!(b.stamina, 2);
            }
        }
    }
}
