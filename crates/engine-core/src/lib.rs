//! Deterministic, in-process Gakumas exam simulation core, native MasterPack (.gkmp)
//! loader/compiler, and multi-threaded GNRPA/PIMC solver.
#[cfg(feature = "native-profile")]
pub mod native_profile;
macro_rules! native_span {
    ($phase:ident) => {
        #[cfg(feature = "native-profile")]
        let _native_scope = crate::native_profile::enter(crate::native_profile::Phase::$phase);
    };
}

pub mod audit_setup;
pub mod native_auto;
mod bootstrap;
mod card;
mod config;
mod context;
pub mod data;
mod enchant_state;
pub mod sim;
pub use sim as fast;
mod master;
pub mod master_pack;
mod master_views;
mod model;
pub mod nn;
mod replay;
pub mod search;
mod selection;
mod status;
mod wire;

pub use card::Card;
pub use config::Config;
pub use data::{Cell, Fields};
pub use enchant_state::{Enchant, Enchantments, ObservedEncores};
pub use master::Master;
pub use master_pack::{MasterPackHeader, MASTER_PACK_MAGIC, MASTER_PACK_VERSION};
pub use master_views::CardCosts;
pub use model::{
    Attr, Drink, Engine, Played, Pools, Stance, StanceCounts, WireOverlay, DECK_AUDIT_DREW,
    DECK_AUDIT_HAND_AFTER_DRAW, DECK_AUDIT_NONTOP, DECK_AUDIT_RNG,
};
pub use search::open::{
    OpenAction, OpenBoardSnapshot, OpenCard, OpenDecision, OpenDecisionSource, OpenDrink,
    OpenGnrpaSession, OpenGrowEffect, OpenGrowthProgress, OpenItem, OpenStatusCounters, OpenSupportCard,
};
pub use search::{SearchObjective, SolveOptions};
pub use status::{Status, StatusList};
use std::sync::Arc;

pub type R<T = ()> = Result<T, String>;
/// Per-exam physical card handle. It remains stable when a card moves or upgrades.
pub type C = usize;

#[inline]
pub fn n(v: &Cell) -> i32 {
    match v {
        Cell::Number(i) => i
            .as_i64()
            .map(|v| v as i32)
            .unwrap_or_else(|| i.as_f64().unwrap_or(0.) as i64 as i32),
        Cell::Bool(v) => *v as i32,
        Cell::String(s) => s.parse::<i64>().map(|v| v as i32).unwrap_or(0),
        _ => 0,
    }
}
#[inline]
pub fn s(v: &Cell) -> &str {
    v.as_str().unwrap_or("")
}
#[inline]
pub fn b(v: &Cell) -> bool {
    match v {
        Cell::Null => false,
        Cell::Bool(b) => *b,
        Cell::Number(n) => n.as_f64() != Some(0.),
        Cell::String(s) => !s.is_empty(),
        _ => true,
    }
}
#[inline]
pub fn arr(v: &Cell) -> &[Cell] {
    v.as_array().map(Vec::as_slice).unwrap_or_default()
}
/// Move a wire field without rebuilding its shared layout. All call sites treat a
/// consumed field as null and drop the input document after hydration.
pub(crate) fn take_field(row: &mut Cell, key: &str) -> Cell {
    row.get_mut(key).map_or(Cell::Null, Cell::take)
}
#[inline]
pub fn tail(v: &str) -> &str {
    v.split_once('_').map_or(v, |(_, suffix)| suffix)
}
pub fn refs<'a>(v: &'a Cell, key: &str) -> Vec<&'a str> {
    let list = if let Some(a) = v.as_array() {
        a.as_slice()
    } else {
        std::slice::from_ref(v)
    };
    list.iter()
        .filter_map(|v| {
            v.as_str().filter(|s| !s.is_empty()).or_else(|| {
                [key, "__ref", "id"]
                    .into_iter()
                    .find_map(|k| v[k].as_str().filter(|s| !s.is_empty()))
            })
        })
        .collect()
}
