use crate::{n, Cell, Stance, C};
use std::collections::VecDeque;
use std::sync::Arc;

#[derive(Clone, Copy)]
pub(crate) struct ForcePlay {
    pub(crate) card: C,
    pub(crate) free: bool,
    pub(crate) command_owned: bool,
}

pub(crate) struct MoveTarget {
    pub(crate) id: Arc<str>,
    pub(crate) subscription: i32,
}

// Capture choices once; nested plays and branch forks need independent cursors over
// the same ordered targets. An absent capture is not an explicitly empty selection.
#[derive(Clone, Default)]
pub(crate) struct MoveTargets {
    targets: Arc<[MoveTarget]>,
    cursor: usize,
}
impl MoveTargets {
    pub(crate) fn capture(rows: &Cell) -> Option<Self> {
        let targets = rows
            .as_array()?
            .iter()
            .map(|row| MoveTarget {
                id: match &row["id"] {
                    Cell::String(id) => Arc::clone(id),
                    _ => Arc::from(""),
                },
                subscription: n(&row["subscription"]),
            })
            .collect();
        Some(Self { targets, cursor: 0 })
    }
    pub(crate) fn as_slice(&self) -> &[MoveTarget] {
        &self.targets[self.cursor..]
    }
    pub(crate) fn consume(&mut self, count: usize) {
        self.cursor += count;
    }
}

#[derive(Clone, Default)]
pub(crate) struct Context {
    pub(crate) effect_stance: Option<Stance>,
    pub(crate) non_lesson_source: bool,
    pub(crate) active_enchant: Option<usize>,
    pub(crate) aggressive_pending: bool,
    pub(crate) auto_ended: bool,
    pub(crate) batch_aggressive: i32,
    pub(crate) batch_depth: i32,
    pub(crate) scheduled_source: Option<Arc<str>>,
    pub(crate) defer_score_limit: bool,
    pub(crate) deferred_aggressive: i32,
    pub(crate) deferred_play_after: Vec<(C, C)>,
    pub(crate) effect_gate_block: Option<i32>,
    pub(crate) effect_gate_concentration: Option<i32>,
    pub(crate) effect_gate_enthusiastic: Option<i32>,
    pub(crate) effect_gate_full_power_point: Option<i32>,
    pub(crate) effect_gate_review: Option<i32>,
    pub(crate) effect_source_card: Option<C>,
    pub(crate) effect_stamina_reduced: bool,
    pub(crate) full_power_payout_additive_paid: bool,
    pub(crate) full_power_payout_additive_paid_turn: Option<i32>,
    pub(crate) gimmick_aggressive: i32,
    pub(crate) hold_release_targets: Option<MoveTargets>,
    pub(crate) move_targets: Option<MoveTargets>,
    pub(crate) in_aggressive_dispatch: bool,
    pub(crate) in_gimmick: bool,
    pub(crate) in_play_card: bool,
    pub(crate) in_scheduled: bool,
    pub(crate) in_status_change: bool,
    pub(crate) in_turn_boundary: bool,
    pub(crate) in_turn_end: bool,
    pub(crate) in_turn_start: bool,
    pub(crate) in_turn_start_sequence: bool,
    pub(crate) native_created_cards: Arc<Vec<Cell>>,
    pub(crate) native_created_cursor: usize,
    pub(crate) native_created_missing: Vec<Cell>,
    pub(crate) native_created_used: usize,
    pub(crate) native_history_cursor: i32,
    pub(crate) native_history_ended: bool,
    pub(crate) next_uid: i32,
    pub(crate) passive_depth: i32,
    pub(crate) pending_concentration: Option<i32>,
    pub(crate) pending_force_plays: VecDeque<ForcePlay>,
    pub(crate) pending_grows: Vec<(C, Cell)>,
    pub(crate) pending_hand_arrivals: Vec<C>,
    pub(crate) phase_queue: Vec<usize>,
    pub(crate) playing: Option<C>,
    pub(crate) pre_payment_stamina: Option<i32>,
    pub(crate) require_native_created_identity: bool,
    pub(crate) resolving_play_triggers: bool,
    pub(crate) setup_dynamic_grows_from_initial: bool,
    pub(crate) spare_search_cards: Vec<C>,
    pub(crate) suppress_boundary_full_power_exit_phase: bool,
    pub(crate) deck_audit: u8,
    pub(crate) in_support_upgrade_roll: bool,
    pub(crate) trigger_phase: Option<&'static str>,
    pub(crate) turn_start_limit_turn: Option<i32>,
    pub(crate) turn_start_stance_transition: bool,
    pub(crate) turn_used_support_cards: Vec<Cell>,
    pub(crate) using_drink: bool,
    pub(crate) condition_blocked: i32,
    pub(crate) current_effect_id: String,
    pub(crate) gimmick_done: Vec<bool>,
    pub(crate) gimmick_turn_fired: Vec<bool>,
    pub(crate) gimmick_uses: Vec<Option<i32>>,
    pub(crate) last_played_card: Option<C>,
    pub(crate) native_created_applied: bool,
    pub(crate) growth_armed: bool,

    pub(crate) choices_by_play: crate::replay::ChoicesByPlay,
    pub(crate) history_actions: crate::replay::History,

    // Keep wire-shaped diagnostic payloads lossless until the snapshot is emitted.
    pub(crate) terminal_effect_state: Cell,
    pub(crate) customization_warnings: Vec<Cell>,
    pub(crate) unsupported_drinks: Vec<Cell>,
    pub(crate) unsupported_grows: Vec<Cell>,
    pub(crate) unsupported_items: Vec<Cell>,
}

impl Context {
    pub(crate) fn reset_from(&mut self, src: &Self) {
        self.effect_stance = src.effect_stance;
        self.non_lesson_source = src.non_lesson_source;
        self.active_enchant = src.active_enchant;
        self.aggressive_pending = src.aggressive_pending;
        self.auto_ended = src.auto_ended;
        self.batch_aggressive = src.batch_aggressive;
        self.batch_depth = src.batch_depth;
        self.scheduled_source.clone_from(&src.scheduled_source);
        self.defer_score_limit = src.defer_score_limit;
        self.deferred_aggressive = src.deferred_aggressive;
        self.deferred_play_after.clone_from(&src.deferred_play_after);
        self.effect_gate_block = src.effect_gate_block;
        self.effect_gate_concentration = src.effect_gate_concentration;
        self.effect_gate_enthusiastic = src.effect_gate_enthusiastic;
        self.effect_gate_full_power_point = src.effect_gate_full_power_point;
        self.effect_gate_review = src.effect_gate_review;
        self.effect_source_card = src.effect_source_card;
        self.effect_stamina_reduced = src.effect_stamina_reduced;
        self.full_power_payout_additive_paid = src.full_power_payout_additive_paid;
        self.full_power_payout_additive_paid_turn = src.full_power_payout_additive_paid_turn;
        self.gimmick_aggressive = src.gimmick_aggressive;
        self.hold_release_targets.clone_from(&src.hold_release_targets);
        self.move_targets.clone_from(&src.move_targets);
        self.in_aggressive_dispatch = src.in_aggressive_dispatch;
        self.in_gimmick = src.in_gimmick;
        self.in_play_card = src.in_play_card;
        self.in_scheduled = src.in_scheduled;
        self.in_status_change = src.in_status_change;
        self.in_turn_boundary = src.in_turn_boundary;
        self.in_turn_end = src.in_turn_end;
        self.in_turn_start = src.in_turn_start;
        self.in_turn_start_sequence = src.in_turn_start_sequence;
        if !Arc::ptr_eq(&self.native_created_cards, &src.native_created_cards) {
            self.native_created_cards = Arc::clone(&src.native_created_cards);
        }
        self.native_created_cursor = src.native_created_cursor;
        self.native_created_missing.clone_from(&src.native_created_missing);
        self.native_created_used = src.native_created_used;
        self.native_history_cursor = src.native_history_cursor;
        self.native_history_ended = src.native_history_ended;
        self.next_uid = src.next_uid;
        self.passive_depth = src.passive_depth;
        self.pending_concentration = src.pending_concentration;
        self.pending_force_plays.clone_from(&src.pending_force_plays);
        self.pending_grows.clone_from(&src.pending_grows);
        self.pending_hand_arrivals.clone_from(&src.pending_hand_arrivals);
        self.phase_queue.clone_from(&src.phase_queue);
        self.playing = src.playing;
        self.pre_payment_stamina = src.pre_payment_stamina;
        self.require_native_created_identity = src.require_native_created_identity;
        self.resolving_play_triggers = src.resolving_play_triggers;
        self.setup_dynamic_grows_from_initial = src.setup_dynamic_grows_from_initial;
        self.spare_search_cards.clone_from(&src.spare_search_cards);
        self.suppress_boundary_full_power_exit_phase = src.suppress_boundary_full_power_exit_phase;
        self.deck_audit = src.deck_audit;
        self.in_support_upgrade_roll = src.in_support_upgrade_roll;
        self.trigger_phase = src.trigger_phase;
        self.turn_start_limit_turn = src.turn_start_limit_turn;
        self.turn_start_stance_transition = src.turn_start_stance_transition;
        self.turn_used_support_cards.clone_from(&src.turn_used_support_cards);
        self.using_drink = src.using_drink;
        self.condition_blocked = src.condition_blocked;
        self.current_effect_id.clone_from(&src.current_effect_id);
        self.gimmick_done.clone_from(&src.gimmick_done);
        self.gimmick_turn_fired.clone_from(&src.gimmick_turn_fired);
        self.gimmick_uses.clone_from(&src.gimmick_uses);
        self.last_played_card = src.last_played_card;
        self.native_created_applied = src.native_created_applied;
        self.growth_armed = src.growth_armed;
        self.choices_by_play.clone_from(&src.choices_by_play);
        self.history_actions.clone_from(&src.history_actions);
        if !(self.terminal_effect_state.is_null() && src.terminal_effect_state.is_null()) {
            self.terminal_effect_state = src.terminal_effect_state.clone();
        }
        self.customization_warnings.clone_from(&src.customization_warnings);
        self.unsupported_drinks.clone_from(&src.unsupported_drinks);
        self.unsupported_grows.clone_from(&src.unsupported_grows);
        self.unsupported_items.clone_from(&src.unsupported_items);
    }
}
