//! Fixed complete routes, not a beam. All designs are fixed before scoring and
//! share the same physical teacher/Select policy. They differ only in which
//! three independently addressed phase components a complete route receives.
use super::*;

const DONORS: usize = 6;
const N: usize = DONORS * DONORS;
type Triple = [u8; 3];
type Field = [Triple; N];

fn period(first: i32, span: i64, turn: i32) -> usize {
    (3 * (i64::from(turn) - i64::from(first)).max(0) / span).min(2) as usize
}

fn fields(tape: u32) -> [Field; 3] {
    let paired = std::array::from_fn(|i| {
        let (r, c) = (i / DONORS, i % DONORS);
        [r as u8, c as u8, ((r+c) % DONORS) as u8]
    });
    let mut marginal: Field = std::array::from_fn(|i| [(i % DONORS) as u8; 3]);
    for h in 0..3 {
        for i in (1..N).rev() {
            let j = Draw::new(tape ^ 0x4553_706d, (h*N+i) as u64).anchor(i+1).unwrap();
            let tmp = marginal[i][h];
            marginal[i][h] = marginal[j][h];
            marginal[j][h] = tmp;
        }
    }
    [paired, marginal, std::array::from_fn(|i| [i as u8; 3])]
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Price {
    fresh: bool, donors: Triple, rank: Option<[i32; 4]>, first: Option<i32>, first_selects: Vec<Vec<usize>>,
    // Bit p records an actual multi-action decision in phase p, not just an assigned policy.
    choice_mask: u8, steps: u64, verify_commands: usize, verify_prompts: usize,
}

struct Panel<'a> {
    root: &'a Engine, legal: &'a [i32], nn: &'a NnGuidance<'a>, span: i64, tape: u32,
}

impl Panel<'_> {
    fn price(&self, fresh: bool, donors: Triple, leaf: &mut playout::Leaf) -> Price {
        let root = self.root;
        // The role, phase and donor occupy disjoint addresses, including for the fresh control.
        let keys: [u64; 3] = std::array::from_fn(|h| {
            let address = (u64::from(self.tape) << 32) | (u64::from(fresh) << 16) | ((h as u64) << 8) | u64::from(donors[h]);
            mix(address ^ 0x4553_5f70_6861_7365)
        });
        let phase = |t| period(root.turn, self.span, t);
        let gene = |t: i32| mix(keys[phase(t)] ^ mix(u64::from(t as u32)));
        let mut stats = SearchStats { steps: 0, rollouts: 0 };
        let rank = leaf.play(root, Some(self.legal), 0, self.nn, gene, StepCap(u64::MAX), &mut stats);
        let choice_mask = leaf.choice_turns.iter().fold(0, |mask, &t| mask | (1 << phase(t)));
        let (mut verify_commands, mut verify_prompts) = (0, 0);
        let rank = rank.filter(|q| {
            leaf.commands.first().is_some_and(|c| self.legal.contains(&c.action)) &&
            Guide::follow(root, &leaf.commands, |_| {
                verify_prompts += leaf.commands[verify_commands].selects.len();
                verify_commands += 1;
            }) == Some(*q)
        });
        let first = rank.and_then(|_| leaf.commands.first_mut());
        Price { fresh, donors, rank:rank.map(|r| [r.score, r.drinks_remaining, r.stamina, r.neg_turn]),
            first:first.as_ref().map(|c| c.action), first_selects:first.map(|c| std::mem::take(&mut c.selects)).unwrap_or_default(),
            choice_mask, steps:stats.steps, verify_commands, verify_prompts }
    }
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Arm { method: &'static str, price_ids: Vec<usize>, winner_slot: Option<usize> }

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Sample { initial_turn: i32, planned_turns: i64, prices: Vec<Price>, arms: Vec<Arm> }

pub fn measure(root: &Engine, public: &[i32], tape: u32, hold: Option<usize>, nn: &NnGuidance<'_>) -> R<Sample> {
    let _hold = AutoDeckHoldGuard::set(hold);
    reset_picks(tape);
    let legal = checked_menu(&mut root.clone(), public)?;
    let span = (i64::from(root.limit_turn) - i64::from(root.turn) + 1).max(1);
    let panel = Panel { root, legal:&legal, nn, span, tape };
    let mut leaf = playout::Leaf::default();
    let mut physical: [Option<usize>; N*DONORS] = [None; N*DONORS];
    let mut prices = Vec::with_capacity(3*N);
    let mut arms = Vec::with_capacity(3);
    for (method, field) in ["paired", "marginal", "fresh"].into_iter().zip(fields(tape)) {
        let mut price_ids = Vec::with_capacity(N);
        let (mut best, mut winner_slot) = (None, None);
        for donors in field {
            let id = if method == "fresh" {
                prices.push(panel.price(true, donors, &mut leaf));
                prices.len()-1
            } else {
                let [a,b,c] = donors.map(usize::from);
                *physical[(a*DONORS+b)*DONORS+c].get_or_insert_with(|| {
                    prices.push(panel.price(false, donors, &mut leaf));
                    prices.len()-1
                })
            };
            if prices[id].rank > best {
                best = prices[id].rank;
                winner_slot = Some(price_ids.len());
            }
            price_ids.push(id);
        }
        arms.push(Arm { method, price_ids, winner_slot });
    }
    Ok(Sample { initial_turn:root.turn, planned_turns:span, prices, arms })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_design_covers_every_pair_not_merely_the_margins() {
        let [paired, marginal, _] = fields(9);
        for (a,b) in [(0,1), (1,2), (0,2)] {
            let mut count = [[0; DONORS]; DONORS];
            for t in paired { count[t[a] as usize][t[b] as usize] += 1; }
            assert_eq!(count, [[1; DONORS]; DONORS]);
        }
        for h in 0..3 {
            let mut count = [0; DONORS];
            for t in marginal { count[t[h] as usize] += 1; }
            assert_eq!(count, [DONORS; DONORS]);
        }
        assert_ne!(fields(10)[1], marginal);
    }

    #[test]
    fn extra_turns_stay_in_the_original_late_strategy() {
        assert_eq!([3, 4, 5, 6, 7, 8, 11].map(|t| period(3, 6, t)), [0,0,1,1,2,2,2]);
        assert_eq!(period(1, 1, 1), 0);
        assert_eq!(period(1, 1, 2), 2);
    }
}
