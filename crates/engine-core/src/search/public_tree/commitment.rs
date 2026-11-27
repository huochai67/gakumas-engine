//! Cross-screen intent contains only public faces and their turn of validity.
use super::{contingent::graph::{movement, Move}, sequence::Line};
use crate::{nn::NnVocab, Engine};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct Suffix {
    turn: i32,
    moves: [Option<Move>; 2],
}

// An exhausted drink may still occupy a slot, but it is not an observable option.
fn face(v: &NnVocab, b: &Engine, code: i32) -> Option<Move> {
    if code < -1 && b.drinks.get((-2_i64 - i64::from(code)) as usize)?.uses <= 0 { return None; }
    movement(v, b, code)
}

fn matches(v: &NnVocab, b: &Engine, code: i32, wanted: Move) -> bool {
    match wanted {
        Move::Pass => code == -1,
        Move::Drink(_) if code >= -1 => false,
        Move::Card { .. } if code < 0 => false,
        _ => face(v, b, code) == Some(wanted),
    }
}

// A future play need not be legal yet. Check uniqueness across the original
// visible hand or active inventory, not merely the currently playable subset.
fn mint(v: &NnVocab, b: &Engine, key: i32) -> Option<Move> {
    let wanted = face(v, b, key)?;
    let other = |code| code != key && matches(v, b, code, wanted);
    let duplicate = match wanted {
        Move::Pass => false,
        Move::Card { .. } => (0..b.pools.hand.len() as i32).any(other),
        Move::Drink(_) => (0..b.drinks.len() as i32).map(|i| -2-i).any(other),
    };
    (!duplicate).then_some(wanted)
}

impl Suffix {
    pub(super) fn from_line(v: &NnVocab, b: &Engine, line: Line) -> Self {
        Self::from_keys(v, b, line.keys())
    }

    fn from_keys(v: &NnVocab, b: &Engine, keys: [Option<i32>; 2]) -> Self {
        let Some(first) = keys[0].and_then(|k| mint(v, b, k)) else { return Self::default(); };
        Self { turn: b.turn, moves: [Some(first), keys[1].and_then(|k| mint(v, b, k))] }
    }

    pub(super) fn len(self) -> u8 { u8::from(self.moves[0].is_some()) + u8::from(self.moves[1].is_some()) }
    pub(super) fn clear(&mut self) { *self = Self::default(); }

    // Consume first, including on failure: an extinct intent can never revive on a later draw.
    fn resolve(&mut self, v: &NnVocab, b: &Engine, legal: &[i32]) -> Result<usize, &'static str> {
        let Self { turn, moves: [first, second] } = std::mem::take(self);
        let wanted = first.ok_or("empty")?;
        if turn != b.turn { return Err("turn"); }
        if legal.len() < 2 { return Err("forced"); }
        let mut found = None;
        for (i, &code) in legal.iter().enumerate() {
            if matches(v, b, code, wanted) && found.replace(i).is_some() { return Err("ambiguous"); }
        }
        let index = found.ok_or("absent")?;
        if second.is_some() { *self = Self { turn, moves: [second, None] }; }
        Ok(index)
    }

    pub(super) fn common_prefix(self, other: Self) -> u8 {
        if self.turn != other.turn { return 0; }
        self.moves.iter().zip(other.moves.iter()).take_while(|(a, b)| a.is_some() && a == b).count() as u8
    }

    pub(super) fn take(&mut self, v: &NnVocab, b: &Engine, legal: &[i32]) -> Option<i32> {
        self.resolve(v, b, legal).ok().map(|index| legal[index])
    }
}

#[derive(Clone, Default)]
pub struct Pending(Suffix);

pub(super) struct Received {
    pub(super) status: &'static str,
    pub(super) candidate: Option<(usize, Suffix)>,
}

impl Default for Received {
    fn default() -> Self { Self { status: "empty", candidate: None } }
}

impl Pending {
    pub fn clear(&mut self) { self.0.clear(); }

    pub(super) fn store(&mut self, s: Suffix) -> u8 { self.0 = s; s.len() }

    pub(super) fn receive(&mut self, v: &NnVocab, b: &Engine, legal: &[i32]) -> Received {
        let mut intent = std::mem::take(&mut self.0);
        match intent.resolve(v, b, legal) {
            Ok(i) => Received { status: "match", candidate: Some((i, intent)) },
            Err(status) => Received { status, candidate: None },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{data, Drink, Master};
    use std::sync::Arc;

    fn board() -> (NnVocab, Engine) {
        let mut tables = data!({});
        for &k in crate::master_pack::REQUIRED_TABLES { tables[k] = data!([]); }
        tables["ProduceCard"] = data!([{"id":"a","upgradeCount":0}]);
        tables["ProduceDrink"] = data!([{"id":"tea"},{"id":"water"}]);
        let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
        let vocab = NnVocab::from_master(&master);
        let mut b = Engine::empty(master, &mut data!({}));
        b.turn = 2;
        for (path, value) in [(1, 5), (2, 5), (1, 8)] {
            let card = b.add_card(data!({"id":"a","customizeCount":1,"customizePath":path,
                "addedGrows":[{"growType":"LessonAdd","value":value}]}));
            b.pools.hand.push(card);
        }
        for upgrade in [0, 1] {
            let card = b.add_card(data!({"id":"a","upgradeCount":upgrade}));
            b.pools.deck.push(card);
        }
        for id in ["tea", "water", "tea"] { b.drinks.push(Drink::new(data!(id)).unwrap()); }
        b.drinks[2].uses = 0;
        (vocab, b)
    }

    #[test]
    fn portable_pair_tracks_public_form_and_active_drink_not_slots_or_hidden_deal() {
        let (v, mut b) = board();
        let mut pending = Pending::default();
        let suffix = Suffix::from_keys(&v, &b, [Some(0), Some(-2)]);
        assert_eq!(pending.store(suffix), 2);
        b.pools.deck.reverse();
        b.future_deck.push(b.pools.deck.clone());
        assert_eq!(Suffix::from_keys(&v, &b, [Some(0), Some(-2)]), suffix);
        b.pools.hand.rotate_left(1);
        b.drinks.swap(0, 1);
        let r = pending.receive(&v, &b, &[1, -1, 0, 2, -3, -2]);
        assert_eq!(r.status, "match");
        let (index, mut tail) = r.candidate.unwrap();
        assert_eq!(index, 3);
        assert_eq!(tail.take(&v, &b, &[-4, -2, -1, -3]), Some(-3));
        assert_eq!(tail, Suffix::default());
        assert_eq!(pending.receive(&v, &b, &[2, -1]).status, "empty");
    }

    #[test]
    fn mint_requires_observable_unique_prefix_but_preserves_independent_head() {
        let (v, mut b) = board();
        b.drinks[2].uses = 1;
        for key in [Some(-2), Some(10), None] {
            assert_eq!(Suffix::from_keys(&v, &b, [key, Some(-1)]), Suffix::default());
        }
        let mut short = Suffix::from_keys(&v, &b, [Some(-1), Some(-2)]);
        assert_eq!(short.len(), 1);
        assert_eq!(short.take(&v, &b, &[0, -1]), Some(-1));
        assert_eq!(short, Suffix::default());
    }

    #[test]
    fn rejected_intent_never_rebinds() {
        let (v, mut b) = board();
        let original = Suffix::from_keys(&v, &b, [Some(-2), Some(-1)]);
        b.drinks[2].uses = 1;
        for (menu, expected) in [(&[-2, -4, -1][..], "ambiguous"), (&[-3, -1], "absent"), (&[-2], "forced")] {
            let mut pending = Pending(original);
            assert_eq!(pending.receive(&v, &b, menu).status, expected);
            assert_eq!(pending.receive(&v, &b, &[-1, -2]).status, "empty");
            let mut suffix = original;
            assert_eq!(suffix.take(&v, &b, menu), None);
            assert_eq!(suffix.take(&v, &b, &[-1, -2]), None);
        }
        let mut pending = Pending(original);
        b.turn += 1;
        assert_eq!(pending.receive(&v, &b, &[-1, -2]).status, "turn");
        pending.store(Suffix::from_keys(&v, &b, [Some(-1), None]));
        pending.clear();
        assert_eq!(pending.receive(&v, &b, &[-1, -2]).status, "empty");
    }
}
