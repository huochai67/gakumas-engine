//! Finite, vocabulary-bound rollout offsets. Nothing here changes legality,
//! game state, Select answers, terminal ranking, or the NRPA update rule.
use super::*;
use crate::nn::NnVocab;
use std::{fs::File, io::BufReader, path::Path};

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Fit {
    format: String,
    vocab_hash: String,
    n_cards: usize,
    n_drinks: usize,
    offsets: [Vec<f64>; 3],
}

impl Fit {
    fn validate(&self, vocab: &NnVocab) -> R<()> {
        if self.format != "gk-rollout-prior-v1" { return Err("unsupported rollout prior format".into()); }
        if self.vocab_hash != format!("{:016x}", vocab.vocab_hash)
            || self.n_cards != vocab.n_cards || self.n_drinks != vocab.n_drinks {
            return Err("rollout prior vocabulary does not match master".into());
        }
        for row in &self.offsets {
            if row.len() != self.n_cards + self.n_drinks + 1 { return Err("invalid rollout prior width".into()); }
            if row.iter().any(|x| !(-1.5..=1.5).contains(x)) { return Err("rollout prior offset outside [-1.5, 1.5]".into()); }
            if row[0] != 0.0 || row[self.n_cards] != 0.0 { return Err("rollout prior UNK offsets must be zero".into()); }
        }
        Ok(())
    }
}

pub struct CorpusPrior<'a> {
    vocab: &'a NnVocab,
    offsets: [Vec<f32>; 3],
}

impl<'a> CorpusPrior<'a> {
    pub fn load(path: &Path, vocab: &'a NnVocab) -> R<Self> {
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let fit: Fit = serde_json::from_reader(BufReader::new(file)).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::bind(fit, vocab)
    }

    fn bind(fit: Fit, vocab: &'a NnVocab) -> R<Self> {
        fit.validate(vocab)?;
        Ok(Self { vocab,
            offsets: fit.offsets.map(|row| row.into_iter().map(|v| v as f32).collect()) })
    }
}

fn phase(b: &Engine) -> usize {
    let limit = b.limit_turn.max(1);
    let turn = b.turn.clamp(1, limit);
    if limit - turn <= 1 { 2 } else if turn <= limit / 2 { 0 } else { 1 }
}

struct PriorPath<'a> {
    prior: &'a CorpusPrior<'a>,
    cards: Vec<u16>,      // physical card handle -> vocabulary ID
    drinks: Vec<usize>,   // fixed inventory slot -> offset column; consumption only changes uses
}

impl<'a> PriorPath<'a> {
    fn new(root: &Engine, prior: &'a CorpusPrior<'a>) -> Self {
        let cards = root.cards.iter().map(|c| prior.vocab.card_idx(c.id())).collect();
        let drinks = root.drinks.iter().map(|d| prior.vocab.n_cards + usize::from(prior.vocab.drink_idx(d.id()))).collect();
        Self { prior, cards, drinks }
    }

    fn index_generated(&mut self, b: &Engine) {
        self.cards.extend(b.cards[self.cards.len()..].iter().map(|c| self.prior.vocab.card_idx(c.id())));
    }

    fn offset(&self, row: &[f32], b: &Engine, action: i32) -> f32 {
        let column = match action {
            -1 => row.len() - 1,
            a if a >= 0 => usize::from(self.cards[b.pools.hand[a as usize]]),
            a => self.drinks[(-2 - a) as usize],
        };
        row[column]
    }
}

impl RolloutPath for PriorPath<'_> {
    type Position = Engine;
    fn start(&mut self, root: &Engine) -> Engine {
        // A handle appended in one rollout can denote a different card in its sibling.
        self.cards.truncate(root.cards.len());
        DirectPath.start(root)
    }
    fn board<'a>(&'a self, b: &'a Engine) -> &'a Engine { b }
    fn step(&mut self, b: &mut Engine, act: i32) -> R<Vec<Vec<usize>>> { DirectPath.step(b, act) }
    fn choose<const PHASE: bool>(&mut self, b: &mut Engine, actions: &mut Vec<i32>, filter: Option<&[i32]>,
        policy: &PolicyMap, prng: &mut u32, inv_temp: f32, extra: &impl Fn(&Engine, i32) -> f32) -> Option<i32> {
        let has_card = action_menu(b, actions, filter);
        if actions.len() > 1 && has_card && self.cards.len() < b.cards.len() { self.index_generated(b); }
        let row = &self.prior.offsets[phase(b)];
        let offset = |b: &Engine, a| extra(b, a) + self.offset(row, b, a);
        draw_action(actions, || action_options::<PHASE>(b, actions, has_card, &offset), policy, prng, inv_temp)
    }
}

pub(super) fn search(root: &Engine, legal: &[i32], bound: impl NrpaBound, tape: u32, level: u8, inner: usize, alpha: f32,
                     prior: &CorpusPrior<'_>) -> (BestLine, SearchStats) {
    search_world_path::<false, 1>(root, tape, bound, level, inner, alpha, Some(legal), None, &mut PriorPath::new(root, prior))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root_and_fit() -> (Engine, NnVocab, Fit) {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceCard"] = data!([{"id":"a"},{"id":"b"}]);
        tables["ProduceDrink"] = data!([{"id":"juice"}]);
        let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
        let vocab = NnVocab::from_master(&master);
        let fit = Fit { format: "gk-rollout-prior-v1".into(), vocab_hash: format!("{:016x}", vocab.vocab_hash),
            n_cards: vocab.n_cards, n_drinks: vocab.n_drinks, offsets: std::array::from_fn(|_| vec![0.0, 0.25, 0.5, 0.0, 0.75, 1.0]) };
        (Engine::empty(master, &mut data!({})), vocab, fit)
    }

    #[test]
    fn rejects_incompatible_or_out_of_contract_offsets() {
        let (_, vocab, mut fit) = root_and_fit();
        fit.vocab_hash = format!("{:016x}", vocab.vocab_hash ^ 1);
        assert!(fit.validate(&vocab).is_err());
        fit.vocab_hash = format!("{:016x}", vocab.vocab_hash);
        fit.n_drinks += 1;
        assert!(fit.validate(&vocab).is_err());
        fit.n_drinks -= 1;
        fit.offsets[2][vocab.n_cards] = 0.25;
        assert!(fit.validate(&vocab).is_err());
        fit.offsets[2][vocab.n_cards] = 0.0;
        fit.offsets[0][1] = 1.500000001;
        assert!(fit.validate(&vocab).is_err());
    }

    #[test]
    fn resolves_live_cards_drinks_and_phase_not_menu_positions() {
        let (mut root, vocab, fit) = root_and_fit();
        let prior = CorpusPrior::bind(fit, &vocab).unwrap();
        let a = root.add_card(data!({"id":"a"}));
        let b = root.add_card(data!({"id":"b"}));
        root.pools.hand.extend([b, a]);
        root.drinks.push(Drink::new(data!("unknown")).unwrap());
        root.drinks.push(Drink::new(data!("juice")).unwrap());
        let mut path = PriorPath::new(&root, &prior);
        let row = &prior.offsets[0];
        assert_eq!([1, -3, 0, -2, -1].map(|action| path.offset(row, &root, action)), [0.25, 0.75, 0.5, 0.0, 1.0]);
        for (id, expected) in [("a", 0.25), ("unknown", 0.0)] {
            let mut fork = path.start(&root);
            let h = fork.add_card(data!({"id":id}));
            fork.pools.hand.push(h);
            path.index_generated(&fork);
            assert_eq!(path.offset(row, &fork, 2), expected);
        }
        for (turn, limit, stage) in [(3, 6, 0), (4, 6, 1), (5, 6, 2), (6, 6, 2), (1, 2, 2)] {
            root.turn = turn; root.limit_turn = limit;
            assert_eq!(phase(&root), stage);
        }
    }

    #[test]
    fn timed_rollouts_respect_the_learned_drink_or_pass_tradeoff() {
        let root = score_drink_test_root();
        let vocab = NnVocab::from_master(&root.master);
        let earned = |drink_bias: f32| {
            let prior = CorpusPrior { vocab: &vocab, offsets: std::array::from_fn(|_| vec![0.0, 0.0, drink_bias, -drink_bias]) };
            let mut path = PriorPath::new(&root, &prior);
            let mut stats = SearchStats { rollouts: 0, steps: 0 };
            let mut tape = 0x1234_5678;
            let policy = PolicyMap::default();
            let deadline = Instant::now() + Duration::from_secs(1);
            (0..32).map(|_| nrpa_batches::<false, 1>(0, &policy, &root, &mut tape, deadline, 20, 0.8,
                Some(&[-1, -2]), &mut stats, &mut path).rank.score).sum::<i32>()
        };
        assert!(earned(1.5) > earned(-1.5));
    }
}
