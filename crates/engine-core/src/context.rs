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

    pub(crate) choices_by_play: crate::replay::ChoicesByPlay,
    pub(crate) history_actions: crate::replay::History,

    // Keep wire-shaped diagnostic payloads lossless until the snapshot is emitted.
    pub(crate) terminal_effect_state: Cell,
    pub(crate) customization_warnings: Vec<Cell>,
    pub(crate) unsupported_drinks: Vec<Cell>,
    pub(crate) unsupported_grows: Vec<Cell>,
    pub(crate) unsupported_items: Vec<Cell>,
}
