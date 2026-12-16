use super::*;
use crate::sim::master::*;
use crate::sim::observer::SimObserver;
use crate::sim::select::SelectDriver;
use crate::sim::state::*;

impl<O: SimObserver, S: SelectDriver> SimCore<O, S> {
    #[inline]
    pub(super) fn card_accepts_grow(&self, c: u16, kind: GrowKind) -> bool {
        let fc = self.card_ref(c);
        let fm = self.fm();
        let form = fm.forms[fc.form_idx as usize];
        match kind {
            GrowKind::CostAdd | GrowKind::CostReduce => {
                form.cost_type == COST_STAMINA && form.force_stamina <= 0
            }
            GrowKind::CostPenetrateAdd | GrowKind::CostPenetrateReduce => {
                form.cost_type == COST_STAMINA && form.force_stamina > 0
            }
            GrowKind::BlockAdd
            | GrowKind::BlockReduce
            | GrowKind::LessonAdd
            | GrowKind::LessonReduce
            | GrowKind::LessonCountAdd
            | GrowKind::LessonCountReduce => {
                let own = match kind {
                    GrowKind::BlockAdd | GrowKind::BlockReduce => form.flags & FORM_HAS_BLOCK != 0,
                    GrowKind::LessonCountAdd | GrowKind::LessonCountReduce => {
                        let mask = if self.round.exam_rules.direct_lesson_count_only {
                            FORM_HAS_LESSON_EFFECT
                        } else {
                            FORM_ACCEPTS_LESSON_COUNT
                        };
                        form.status_bits & mask != 0
                    }
                    _ => form.status_bits & FORM_ACCEPTS_LESSON_VALUE != 0,
                };
                if own { return true; }
                if fc.custom_plays_len > 0 {
                    let rs = fc.custom_plays_start as usize;
                    let re = rs + fc.custom_plays_len as usize;
                    for rule in &self.round.custom_play_rules[rs..re] {
                        if rule.kind == 0 && rule.effect_idx != NONE16 {
                            let ei = rule.effect_idx as usize;
                            let accepts = match kind {
                                GrowKind::BlockAdd | GrowKind::BlockReduce => fm.effects[ei].op == EffectOp::ExamBlock,
                                GrowKind::LessonCountAdd | GrowKind::LessonCountReduce => {
                                    if self.round.exam_rules.direct_lesson_count_only {
                                        fm.effects[ei].op.is_lesson_effect()
                                    } else {
                                        fm.effect_meta[ei].lesson_count_target
                                    }
                                }
                                _ => fm.effects[ei].op.is_lesson_source(),
                            };
                            if accepts {
                                return true;
                            }
                        }
                    }
                }
                false
            }
            _ => true,
        }
    }

    pub(crate) fn apply_grow_to_card(&mut self, c: u16, gid: u16) -> FR {
        self.grant_grow(c, gid, false)
    }

    pub(super) fn grant_grow(&mut self, c: u16, gid: u16, self_grant: bool) -> FR {
        let g = self.fm().grows[gid as usize];
        let accepts = self_grant || self.card_accepts_grow(c, g.kind);
        // The label is granted immediately. Only the owned operand waits until the
        // playing card finishes. External block grants require an actual target.
        if self.round.hosted_audition && (accepts || !matches!(g.kind, GrowKind::BlockAdd | GrowKind::BlockReduce)) {
            if O::ENABLED {
                self.observer.on_grow_granted(c, gid);
            }
            if g.groups_len > 0 || g.play_effect_idx != NONE16 {
                self.record_dyn_search_grow(c, gid, g);
            }
        }
        if !accepts {
            return Ok(());
        }
        if self.playing_card() == c {
            self.push_pending_grow(c, gid, self_grant);
            return Ok(());
        }
        self.apply_granted_operand(c, gid, self_grant)
    }

    pub(super) fn apply_granted_operand(&mut self, c: u16, gid: u16, self_grant: bool) -> FR {
        let g = self.fm().grows[gid as usize];
        {
            let cm = self.card_mut(c);
            let cnt = (cm.added_grow_count & GROW_COUNT_MASK)
                .saturating_add(1)
                .min(GROW_COUNT_MASK);
            cm.added_grow_count = (cm.added_grow_count & GROW_CUSTOM_LESSON_UNAPPLIED) | cnt;
        }
        if O::ENABLED {
            self.observer.on_grow_applied(c, gid, self_grant);
        }
        match g.kind {
            GrowKind::LessonAdd => {
                let cm = self.card_mut(c);
                cm.granted_lesson_value = cm.granted_lesson_value.saturating_add(g.value as i16);
            }
            GrowKind::LessonCountAdd => {
                let cm = self.card_mut(c);
                cm.granted_lesson_hits = cm.granted_lesson_hits.saturating_add(g.value as i8);
            }
            GrowKind::LessonReduce
            | GrowKind::LessonCountReduce
            | GrowKind::ReviewReduce
            | GrowKind::AggressiveReduce
            | GrowKind::LessonBuffReduce
            | GrowKind::FullPowerPointReduce => {
                self.ensure_overflow().post_play_grows.push((c, gid));
            }
            GrowKind::CostReduce | GrowKind::CostAdd => {
                let fi = self.card_ref(c).form_idx as usize;
                let form = self.fm().forms[fi];
                if form.cost_type == COST_STAMINA && form.force_stamina <= 0 {
                    let cm = self.card_mut(c);
                    if g.kind == GrowKind::CostReduce {
                        cm.cost_stam_delta = cm.cost_stam_delta.saturating_sub(g.value as i8);
                    } else {
                        cm.cost_stam_delta = cm.cost_stam_delta.saturating_add(g.value as i8);
                    }
                }
            }
            GrowKind::CostPenetrateReduce | GrowKind::CostPenetrateAdd => {
                let fi = self.card_ref(c).form_idx as usize;
                let form = self.fm().forms[fi];
                if form.cost_type == COST_STAMINA && form.force_stamina > 0 {
                    let cm = self.card_mut(c);
                    if g.kind == GrowKind::CostPenetrateReduce {
                        cm.cost_pen_reduce = cm.cost_pen_reduce.saturating_add(g.value as i8);
                    } else {
                        cm.cost_pen_reduce = cm.cost_pen_reduce.saturating_sub(g.value as i8);
                    }
                }
            }
            GrowKind::CostReviewReduce => { let cm = self.card_mut(c); cm.cost_review_reduce = cm.cost_review_reduce.saturating_add(g.value as i8); }
            GrowKind::CostReviewAdd => { let cm = self.card_mut(c); cm.cost_review_reduce = cm.cost_review_reduce.saturating_sub(g.value as i8); }
            GrowKind::CostLessonBuffReduce => { let cm = self.card_mut(c); cm.cost_conc_reduce = cm.cost_conc_reduce.saturating_add(g.value as i8); }
            GrowKind::CostLessonBuffAdd => { let cm = self.card_mut(c); cm.cost_conc_reduce = cm.cost_conc_reduce.saturating_sub(g.value as i8); }
            GrowKind::CostAggressiveReduce => { let cm = self.card_mut(c); cm.cost_aggr_reduce = cm.cost_aggr_reduce.saturating_add(g.value as i8); }
            GrowKind::CostAggressiveAdd => { let cm = self.card_mut(c); cm.cost_aggr_reduce = cm.cost_aggr_reduce.saturating_sub(g.value as i8); }
            GrowKind::CostParameterBuffReduce => { let cm = self.card_mut(c); cm.cost_good_reduce = cm.cost_good_reduce.saturating_add(g.value as i8); }
            GrowKind::CostParameterBuffAdd => { let cm = self.card_mut(c); cm.cost_good_reduce = cm.cost_good_reduce.saturating_sub(g.value as i8); }
            GrowKind::CostParameterBuffPerTurnReduce => { let cm = self.card_mut(c); cm.cost_excl_reduce = cm.cost_excl_reduce.saturating_add(g.value as i8); }
            GrowKind::CostFullPowerPointReduce => { let cm = self.card_mut(c); cm.cost_fpp_delta = cm.cost_fpp_delta.saturating_sub(g.value as i8); }
            GrowKind::CostFullPowerPointAdd => { let cm = self.card_mut(c); cm.cost_fpp_delta = cm.cost_fpp_delta.saturating_add(g.value as i8); }
            GrowKind::BlockAdd => {
                let card = *self.card_ref(c);
                let fi = card.form_idx as usize;
                let fl = card.flags;
                let cs = card.custom_plays_start as usize;
                let cl = card.custom_plays_len as usize;
                let fm = self.fm();
                let has_blk = (fm.forms[fi].flags & FORM_HAS_BLOCK) != 0
                    || ((fl & CARD_HAS_CUSTOM_PLAYS) != 0
                        && (self.round.custom_play_rules[cs..cs + cl]
                            .iter()
                            .any(|r| r.kind == 0 && fm.effects[r.effect_idx as usize].op == EffectOp::ExamBlock)
                            || self.overflow.as_deref().is_some_and(|o| {
                                o.dyn_play_rules.iter().any(|&(hc, r)| {
                                    hc == c && r.kind == 0 && fm.effects[r.effect_idx as usize].op == EffectOp::ExamBlock
                                })
                            })));
                if has_blk {
                    self.card_mut(c).block_add += g.value as i16;
                }
            }
            GrowKind::BlockReduce => {}
            GrowKind::ReviewAdd => self.card_mut(c).review_add += g.value as i16,
            GrowKind::AggressiveAdd => self.card_mut(c).aggr_add += g.value as i16,
            GrowKind::LessonBuffAdd => self.card_mut(c).conc_add += g.value as i16,
            GrowKind::FullPowerPointAdd => self.card_mut(c).fpp_add += g.value as i16,
            GrowKind::LessonDependAggressiveAdd => self.card_mut(c).dep_aggr_add += g.value as i16,
            GrowKind::Duration(target, sign) => {
                let old = self.card_ref(c).duration_profile;
                let profile = std::sync::Arc::make_mut(&mut self.round)
                    .extend_duration(old, target.modifier(sign, g.value));
                self.card_mut(c).duration_profile = profile;
            }
            GrowKind::InitialAdd => {
                self.card_mut(c).flags |= CARD_INITIAL_GROW | CARD_HAS_SEARCH_GROW;
            }
            // Engine::add_grow_effects / grant_self_grows emit `{growType, value, effectId: ""}`
            // without target/effect/trigger/enchant IDs; EffectAdd/EffectChange/PlayTriggerChange/
            // PlayEffectTriggerChange/CardStatusEnchantChange only take effect from customizeGrowEffectIds
            // (compiled at import). Keep runtime apply_grow_to_card strictly aligned with Engine.
            GrowKind::PlayTriggerChange
            | GrowKind::EffectAdd
            | GrowKind::EffectChange
            | GrowKind::PlayEffectTriggerChange
            | GrowKind::CardStatusEnchantChange => {}
            _ => {}
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    pub(super) fn record_dyn_search_grow(&mut self, c: u16, gid: u16, g: FastGrow) {
        // Only spill into OverflowState if this grow actually introduces a play effect or
        // an effectGroupId not already present on the card's base play effects.
        let adds_new = if g.play_effect_idx != NONE16 {
            true
        } else {
            let fm = self.fm();
            let form = fm.forms[self.card_ref(c).form_idx as usize];
            let ps = form.plays_start as usize;
            let pl = form.plays_len as usize;
            let g_groups = &fm.groups[g.groups_start as usize..g.groups_start as usize + g.groups_len as usize];
            g_groups.iter().any(|want| {
                !fm.play_links[ps..ps + pl].iter().any(|link| {
                    let eidx = link.effect_idx;
                    if eidx == NONE16 || (eidx & EFF_INLINE_BIT) != 0 {
                        return false;
                    }
                    let em = fm.effect_meta[eidx as usize];
                    let e_groups = &fm.groups[em.groups_start as usize..em.groups_start as usize + em.groups_len as usize];
                    e_groups.contains(want)
                })
            })
        };
        if adds_new {
            self.card_mut(c).flags |= CARD_HAS_SEARCH_GROW;
            self.ensure_overflow().dyn_search_grows.push((c, gid));
        }
    }

}
