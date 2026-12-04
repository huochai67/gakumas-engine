//! Switch between two already-paid EC policies at actual turn boundaries. A
//! terminal bid belongs to one exact replayed guide, ordinal, and donor policy.
use super::*;
use std::collections::{hash_map::Entry, HashMap};

pub mod clock;
mod playout;
use playout::{Playout, Policy, Quoted, Work};

#[derive(Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
enum Sweep { Joint, OneSwitch, HeadOnly, TapeOnly }

impl Sweep {
    fn pair(self, founders: [Policy; 2], origin: usize) -> [Policy; 2] {
        let home = founders[origin];
        let other = founders[1 - origin];
        [home, match self {
            Self::Joint | Self::OneSwitch => other,
            Self::HeadOnly => Policy { id: home.id, ..other },
            Self::TapeOnly => Policy { narrow: home.narrow, ..other },
        }]
    }
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct PathSummary {
    guide: usize, score: i32, first: i32, first_selects: Vec<Vec<usize>>, commands: usize, prompts: usize,
}

impl PathSummary {
    fn new(id: usize, g: &Guide) -> Self {
        let first = &g.commands[0]; // Guide::replay requires a legal first command, even for a forced menu.
        Self { guide: id, score: g.rank.score, first: first.action, first_selects: first.selects.clone(),
            commands: g.commands.len(), prompts: g.commands.iter().map(|c| c.selects.len()).sum() }
    }
}

#[derive(serde::Serialize)]
struct Founder { #[serde(flatten)] path: PathSummary, policy: Policy, work: Work }

#[derive(serde::Serialize)]
struct Arm {
    method: Sweep, origin: usize, #[serde(flatten)] path: PathSummary, accepted: Vec<usize>, offers: Vec<usize>,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Offer { source: usize, pivot: usize, turn: i32, policy: Policy, score: Option<i32>, improved_guide: Option<usize>, work: Work }

#[derive(serde::Serialize)]
pub struct Sample { founders: [Founder; 2], arms: Vec<Arm>, offers: Vec<Offer> }

#[derive(Default)]
struct Ledger {
    guides: Vec<Guide>, offers: Vec<Offer>, index: HashMap<(usize, usize, Policy), usize>,
}

impl Ledger {
    fn offer(&mut self, source: usize, pivot: usize, policy: Policy,
             quote: &mut impl FnMut(&Guide, usize, Policy) -> R<Quoted>) -> R<usize> {
        let vacant = match self.index.entry((source, pivot, policy)) {
            Entry::Occupied(e) => return Ok(*e.get()),
            Entry::Vacant(e) => e,
        };
        let parent = &self.guides[source];
        let turn = parent.before[pivot].turn;
        let Quoted { rank, guide, work } = quote(parent, pivot, policy)?;
        // Keep precisely the audited strict score gains. Secondary rank fields
        // certify the terminal, but must never buy a role swap on a score tie.
        if guide.as_ref().map(|g| g.rank) != rank.filter(|r| r.score > parent.rank.score) {
            return Err("switch bid and replayed improvement disagree".into());
        }
        let improved_guide = guide.map(|g| { let id = self.guides.len(); self.guides.push(g); id });
        let id = self.offers.len();
        self.offers.push(Offer { source, pivot, turn, policy, score: rank.map(|r| r.score), improved_guide, work });
        vacant.insert(id);
        Ok(id)
    }

    fn sweep(&mut self, method: Sweep, origin: usize, founders: [Policy; 2],
             quote: &mut impl FnMut(&Guide, usize, Policy) -> R<Quoted>) -> R<Arm> {
        let pair = method.pair(founders, origin);
        let (mut source, mut best, mut donor) = (origin, origin, 1);
        let (mut offers, mut accepted) = (Vec::new(), Vec::new());
        let mut pivot = 1; // the root action and all of its ordered Selects are irrevocable
        while pivot < self.guides[source].before.len() {
            let before = &self.guides[source].before;
            if before[pivot].turn > before[pivot - 1].turn {
                let id = self.offer(source, pivot, pair[donor], quote)?;
                offers.push(id); // charge this logical arm even for a cached/unpriced bid
                if let Some(g) = self.offers[id].improved_guide.filter(|&g| self.guides[g].rank.score > self.guides[best].rank.score) {
                    best = g;
                    if method == Sweep::OneSwitch {
                        accepted.clear(); // report only the best single splice off the unchanged founder
                    } else {
                        source = g;
                        donor ^= 1;
                    }
                    accepted.push(id);
                }
            }
            // The prefix through the pre-command state was preserved, not the
            // remaining ordinal-to-turn mapping. Read the next state from source.
            pivot += 1;
        }
        Ok(Arm { method, origin, path: PathSummary::new(best, &self.guides[best]), accepted, offers })
    }
}

fn check_teacher(nn: &NnGuidance<'_>) -> R {
    if !nn.net.has_cascade() || nn.net.has_actor_switch() || !nn.net.has_adv_head || nn.net.vocab_hash != nn.vocab.vocab_hash
        || (nn.net.n_cards, nn.net.n_drinks, nn.net.n_enchs) != (nn.vocab.n_cards, nn.vocab.n_drinks, nn.vocab.n_enchs) {
        return Err("policy-switch needs the original bound GKCT and public vocabulary".into());
    }
    Ok(())
}

pub fn measure(root: &Engine, public: &[i32], tape: u32, ids: [usize; 2], hold: Option<usize>, nn: &NnGuidance<'_>) -> R<Sample> {
    check_teacher(nn)?;
    let _hold = AutoDeckHoldGuard::set(hold);
    reset_picks(tape);
    let legal = checked_menu(&mut DirectPath.start(root), public)?;
    let policies = [Policy { narrow: false, id: ids[0] }, Policy { narrow: true, id: ids[1] }];
    let mut playout = Playout::default();
    let mut ledger = Ledger::default();
    let mut recreate = |policy: Policy| -> R<Founder> {
        let Quoted { rank, guide, work } = playout.quote(root, &legal, nn, tape, None, policy)?;
        let g = guide.filter(|g| Some(g.rank) == rank).ok_or_else(|| format!("missing strictly replayed founder {policy:?}"))?;
        let path = PathSummary::new(ledger.guides.len(), &g);
        ledger.guides.push(g);
        Ok(Founder { path, policy, work })
    };
    let founders = [recreate(policies[0])?, recreate(policies[1])?];
    let mut arms = Vec::with_capacity(8);
    let mut quote = |g: &Guide, i, p| playout.quote(root, &legal, nn, tape, Some((g, i)), p);
    for method in [Sweep::Joint, Sweep::OneSwitch, Sweep::HeadOnly, Sweep::TapeOnly] {
        for origin in 0..2 {
            arms.push(ledger.sweep(method, origin, policies, &mut quote)?);
        }
    }
    Ok(Sample { founders, arms, offers: ledger.offers })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn score_tie_keeps_role_and_strict_splice_moves_the_next_turn_boundary() {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceDrink"] = data!([{"id":"one","produceDrinkEffectIds":["gain"]},
            {"id":"two","produceDrinkEffectIds":["gain","gain"]}]);
        tables["ProduceExamEffect"] = data!([{"id":"gain","effectType":"ExamAggressive","effectValue1":75,"effectCount":1}]);
        let master = Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap();
        let mut root = Engine::empty(Arc::new(master), &mut data!({}));
        root.turn = 1; root.limit_turn = 5;
        for id in ["one", "two", "one"] { root.drinks.push(Drink::new(data!(id)).unwrap()); }

        // Two real terminal routes: spend singles on turns 2 and 5, or one
        // double on turn 3. The double wins the secondary rank at the same score.
        let replay = |from: Option<(&Guide, usize)>, policy: Policy| {
            let (turn, mut commands) = from.map_or_else(|| (root.turn, Vec::new()), |(g, i)|
                (g.before[i].turn, g.commands[..i].to_vec()));
            let cmd = |action| RecordedCommand { action, selects: Vec::new() };
            for t in turn..=root.limit_turn {
                match (policy.narrow, t) {
                    (false, 2) => commands.push(cmd(-2)), (true, 3) => commands.push(cmd(-3)),
                    (false, 5) => commands.push(cmd(-4)), _ => (),
                }
                commands.push(cmd(-1));
            }
            Guide::replay(&root, &[-1], commands).unwrap()
        };
        let [full, narrow] = [Policy { narrow: false, id: 2 }, Policy { narrow: true, id: 5 }];
        let policies = [full, narrow];
        let mut book = Ledger::default();
        for p in policies { book.guides.push(replay(None, p)); }
        assert_eq!((book.guides[0].rank.score, book.guides[1].rank.score), (150, 150));
        assert!(book.guides[1].rank > book.guides[0].rank);
        let mut physical = 0;
        let mut quote = |parent: &Guide, pivot, policy| {
            physical += 1;
            let g = replay(Some((parent, pivot)), policy);
            let work = Work { verify_commands: g.commands.len(), ..Work::default() };
            Ok(Quoted { rank: Some(g.rank), guide: (g.rank.score > parent.rank.score).then_some(g), work })
        };
        let joint = book.sweep(Sweep::Joint, 0, policies, &mut quote).unwrap();
        let once = book.sweep(Sweep::OneSwitch, 0, policies, &mut quote).unwrap();
        assert_eq!(physical, 6); // four logical offers apiece, sharing the first two
        assert_eq!(&joint.offers[..2], &once.offers[..2]);
        assert_eq!(joint.accepted, [joint.offers[1], joint.offers[2]]);
        assert_eq!(once.accepted, [once.offers[1]]);
        let sites = |arm: &Arm| arm.offers.iter().map(|&id| { let o = &book.offers[id]; (o.turn, o.pivot, o.policy) }).collect::<Vec<_>>();
        assert_eq!(sites(&joint), [(2, 1, narrow), (3, 3, narrow), (4, 5, full), (5, 6, narrow)]);
        assert_eq!(sites(&once), [(2, 1, narrow), (3, 3, narrow), (4, 4, narrow), (5, 5, narrow)]);
        assert_eq!((joint.path.score, once.path.score), (300, 225));
        assert_eq!((joint.path.first, once.path.first), (-1, -1));
        for origin in 0..2 {
            let p = policies[origin]; let q = policies[1 - origin];
            assert_eq!(Sweep::HeadOnly.pair(policies, origin), [p, Policy { narrow: q.narrow, ..p }]);
            assert_eq!(Sweep::TapeOnly.pair(policies, origin), [p, Policy { id: q.id, ..p }]);
        }
    }
}
