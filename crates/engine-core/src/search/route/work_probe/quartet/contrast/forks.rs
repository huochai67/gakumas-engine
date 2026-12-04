use super::*;

#[derive(Clone, Copy, PartialEq, Eq, serde::Serialize)]
struct Key { pivot: usize, action: i32, replica: usize }

impl Key {
    // mix is a permutation fixing zero. These nonzero addresses separate all
    // (pivot, replica) streams for this parent from one another and from DY.
    // Action and method deliberately do not participate in the random address.
    fn stream(self, parent_key: u64) -> u64 {
        parent_key ^ mix(0xeed4_36f9_a73b_2000 + 2 * self.pivot as u64 + self.replica as u64)
    }
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Price {
    #[serde(flatten)] key: Key,
    #[serde(rename = "score", serialize_with = "raw_score")] rank: Option<LineRank>,
    first: Option<i32>, first_selects: Option<Vec<Vec<usize>>>,
    search_commands: usize, verify_commands: usize, verify_prompts: usize, compact_calls: usize,
}

fn raw_score<S: serde::Serializer>(rank: &Option<LineRank>, s: S) -> Result<S::Ok, S::Error> {
    serde::Serialize::serialize(&rank.map(|r| r.score), s)
}

impl Price {
    fn unpaid(key: Key) -> Self {
        Self { key, rank: None, first: None, first_selects: None, search_commands: 0,
            verify_commands: 0, verify_prompts: 0, compact_calls: 0 }
    }

    // Re-execute from the initial public board, not from the splice. Comparing
    // actual ordered answers even on commands promising zero prompts prevents
    // an implicit hosted Hold or a repaired invalid hint from passing the audit.
    fn verify(&mut self, root: &Engine, legal: &[i32], prefix: &[RecordedCommand], tail: &[RecordedCommand], rank: LineRank) -> bool {
        if tail.is_empty() || prefix.len() + tail.len() > LIMIT
            || !legal.contains(&prefix.first().unwrap_or(&tail[0]).action) { return false; }
        let mut b = DirectPath.start(root);
        for c in prefix.iter().chain(tail) {
            if b.is_finished() || !playable(&mut b, c.action) || !b.unsupported.is_empty() { return false; }
            PICKS.with_borrow_mut(|p| { p.actual.clear(); p.hint.clone_from(&c.selects); p.rng = 1; });
            self.verify_commands += 1;
            let ok = b.step(c.action).is_ok();
            let exact = PICKS.with_borrow_mut(|p| {
                self.verify_prompts += p.actual.len();
                let matches = p.actual == c.selects;
                p.hint.clear(); p.actual.clear();
                matches
            });
            if !ok || !exact || !b.unsupported.is_empty() { return false; }
        }
        b.is_finished() && LineRank::of(&b) == rank
    }
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Arm { method: &'static str, keys: Vec<usize>, score: i32, first: i32, first_selects: Vec<Vec<usize>> }

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct ForkReport { prices: Vec<Price>, arms: Vec<Arm> }

struct Family<'a> {
    root: &'a Engine, legal: &'a [i32], guide: &'a Guide, parent_key: u64,
    menu: Vec<i32>, tail: Vec<RecordedCommand>,
}

impl Family<'_> {
    fn quote(&mut self, key: Key, compact: &mut impl FnMut(&mut Engine, &[i32], &mut usize) -> Option<[i32; 2]>) -> Price {
        let mut p = Price::unpaid(key);
        let mut b = DirectPath.start(&self.guide.before[key.pivot]);
        let stream = key.stream(self.parent_key);
        self.tail.clear();
        for ordinal in key.pivot..LIMIT {
            if b.is_finished() || !b.unsupported.is_empty() { break; }
            let menu = if ordinal == 0 { self.legal } else {
                if !legal_menu(&mut b, &mut self.menu).1 || !b.unsupported.is_empty() { break; }
                &self.menu[..]
            };
            let (draw, select_seed) = event(stream, ordinal);
            let action = if ordinal == key.pivot {
                if !menu.contains(&key.action) { break; }
                key.action
            } else { match menu {
                [] => break,
                &[only] => only,
                _ => {
                    let Some(pair) = compact(&mut b, menu, &mut p.compact_calls) else { break; };
                    if !b.unsupported.is_empty() { break; }
                    pick(1, draw, pair) // both replicas noisy, including on a greedy parent
                }
            } };
            p.search_commands += 1;
            // On the pivot too: reset hints, draw from this live command's own
            // Select stream, and capture however many ordered prompts it fired.
            let Ok(c) = live_command(&mut b, action, select_seed) else { break; };
            self.tail.push(c);
            if b.is_finished() {
                let rank = LineRank::of(&b);
                let prefix = &self.guide.commands[..key.pivot];
                if p.verify(self.root, self.legal, prefix, &self.tail, rank) {
                    p.rank = Some(rank);
                    let (action, selects) = if let Some(first) = prefix.first() {
                        (first.action, first.selects.clone())
                    } else {
                        (self.tail[0].action, std::mem::take(&mut self.tail[0].selects))
                    };
                    p.first = Some(action); p.first_selects = Some(selects);
                }
                break;
            }
        }
        p
    }
}

fn evaluate_with(root: &Engine, legal: &[i32], parent_key: u64, src: &source::Source,
                 mut compact: impl FnMut(&mut Engine, &[i32], &mut usize) -> Option<[i32; 2]>) -> R<ForkReport> {
    let parent = src.guide.commands.first().filter(|c| legal.contains(&c.action)).ok_or("missing legal original parent")?;
    let mut family = Family { root, legal, guide: &src.guide, parent_key, menu: Vec::new(), tail: Vec::new() };
    let mut prices: Vec<Price> = Vec::new();
    let mut arms = Vec::with_capacity(4);
    let roles: [(&str, &[usize], fn(&source::Site) -> i32); 4] = [
        ("contrast", &src.contrast, |s| s.full_first), ("runner", &src.contrast, |s| s.narrow_second),
        ("stay", &src.contrast, |s| s.parent), ("uncertain", &src.uncertain, |s| s.narrow_second),
    ];
    for (method, selected, nominee) in roles {
        let mut keys = Vec::with_capacity(2 * selected.len());
        let mut best = None;
        let mut rank = src.guide.rank;
        for &i in selected {
            let site = &src.sites[i];
            for replica in 0..2 {
                let key = Key { pivot: site.pivot, action: nominee(site), replica };
                let k = prices.iter().position(|p| p.key == key).unwrap_or_else(|| {
                    prices.push(family.quote(key, &mut compact)); prices.len() - 1
                });
                keys.push(k); // each arm owns its logical work, even for a shared or unpaid fork
                if let Some(r) = prices[k].rank.filter(|&r| r > rank) { rank = r; best = Some(k); }
            }
        }
        let (first, selects) = match best {
            Some(k) => (prices[k].first.unwrap(), prices[k].first_selects.as_ref().unwrap()),
            None => (parent.action, &parent.selects),
        };
        arms.push(Arm { method, keys, score: rank.score, first, first_selects: selects.clone() });
    }
    Ok(ForkReport { prices, arms })
}

pub(super) fn evaluate(root: &Engine, legal: &[i32], tape: u32, parent_id: usize, nn: &NnGuidance<'_>, source: &source::Source) -> R<ForkReport> {
    let mut ws = PolicyWorkspace::default();
    evaluate_with(root, legal, path_key(tape, parent_id), source, |b, menu, calls| {
        let bids = nn.net.probe_cascade_scores(nn.vocab, b, menu, false, &mut ws)?;
        *calls += 1; // the compact trunk ran even if bid validation fails
        price(menu, bids, &mut None).ok()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::route::tests::juice_root;

    fn cmd(action: i32) -> RecordedCommand { RecordedCommand { action, selects: Vec::new() } }
    fn no_bid(_: &mut Engine, _: &[i32], _: &mut usize) -> Option<[i32; 2]> { panic!("expected only forced successors") }

    #[test]
    fn rejoined_root_prices_are_shared_only_on_identical_keys() {
        let mut root = juice_root(); root.drinks.push(Drink::new(data!("juice")).unwrap());
        let legal = [-3, -1]; // -2 is absent initially but physical after drinking -3
        let guide = Guide::replay(&root, &legal, vec![cmd(-3), cmd(-1)]).unwrap();
        let mut src = source::Source { guide, sites: vec![source::Site { pivot: 1, turn: 1, parent: -1,
            narrow_second: -2, full_first: -2, full_advantage: 1., narrow_gap: 0. }],
            contrast: vec![0], uncertain: vec![0], compact_calls: 0, full_calls: 0 };
        let report = evaluate_with(&root, &legal, path_key(5, 0), &src, no_bid).unwrap();
        assert_eq!(report.prices.len(), 4);
        for (i, p) in report.prices.iter().enumerate() {
            assert_eq!((p.key.pivot, p.key.replica), (1, i % 2));
            assert_eq!((p.first, p.first_selects.as_deref()), (Some(-3), Some([].as_slice())));
            assert_eq!((p.verify_commands, p.verify_prompts, p.compact_calls), (p.search_commands + 1, 0, 0));
            assert_eq!(p.search_commands, if i < 2 { 2 } else { 1 });
        }
        for arm in &report.arms {
            let stay = arm.method == "stay";
            assert_eq!(arm.keys, if stay { [2, 3] } else { [0, 1] });
            assert_eq!((arm.score, arm.first), (if stay { 75 } else { 150 }, -3));
        }
        src.contrast.clear(); src.uncertain.clear();
        let empty = evaluate_with(&root, &legal, path_key(5, 0), &src, no_bid).unwrap();
        assert!(empty.prices.is_empty());
        assert!(empty.arms.iter().all(|a| a.keys.is_empty() && a.score == 75 && a.first == -3));
    }

    #[test]
    fn masked_and_truncated_branches_do_not_borrow_a_terminal_price() {
        let mut root = juice_root(); root.drinks[0].uses = LIMIT as i32;
        let mut line = vec![cmd(-2); LIMIT - 1]; line.push(cmd(-1));
        let guide = Guide::replay(&root, &[-2], line).unwrap();
        let mut f = Family { root: &root, legal: &[-2], guide: &guide, parent_key: path_key(8, 3), menu: vec![], tail: vec![] };
        let masked = f.quote(Key { pivot: 0, action: -1, replica: 0 }, &mut no_bid);
        assert_eq!((masked.rank, masked.search_commands, masked.verify_commands), (None, 0, 0));
        let truncated = f.quote(Key { pivot: LIMIT - 1, action: -2, replica: 0 }, &mut no_bid);
        assert_eq!((truncated.rank, truncated.first, truncated.first_selects, truncated.search_commands, truncated.verify_commands),
            (None, None, None, 1, 0));
        let paid = f.quote(Key { pivot: LIMIT - 1, action: -1, replica: 0 }, &mut no_bid);
        assert_eq!((paid.rank, paid.search_commands, paid.verify_commands), (Some(guide.rank), 1, LIMIT));
    }

    #[test]
    fn stay_redraws_ordered_selects_and_equal_rank_keeps_parent_answers() {
        let mut tables = data!({});
        for &n in crate::master_pack::REQUIRED_TABLES { tables[n] = data!([]); }
        tables["ProduceDrink"] = data!([{"id":"twice","produceDrinkEffectIds":["lose","lose"]}]);
        tables["ProduceCardSearch"] = data!([{"id":"d","cardPositionType":"ProduceCardPositionType_Deck"}]);
        tables["ProduceExamEffect"] = data!([{"id":"lose","effectType":"ExamCardMove","produceCardSearchId":"d",
            "movePositionType":"ProduceCardMovePositionType_Lost","pickRangeType":"Select","pickCountMin":1,"pickCountMax":1,"effectCount":1}]);
        tables["ProduceCard"] = data!([{"id":"blank"}]);
        let master = Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap();
        let mut root = Engine::empty(Arc::new(master), &mut data!({})); root.turn = 1; root.limit_turn = 1;
        root.drinks.push(Drink::new(data!("twice")).unwrap());
        for _ in 0..3 { let c = root.add_card(data!({"id":"blank"})); root.pools.deck.push(c); }
        let parent_key = path_key(12, 0);
        let key = Key { pivot: 0, action: -2, replica: 0 };
        assert_ne!(key.stream(parent_key), parent_key);
        assert_ne!(key.stream(parent_key), Key { replica: 1, ..key }.stream(parent_key));
        assert_eq!(key.stream(parent_key), Key { action: -1, ..key }.stream(parent_key));
        let fresh = live_command(&mut DirectPath.start(&root), -2, event(key.stream(parent_key), 0).1).unwrap();
        assert_eq!(fresh.selects.len(), 2);
        let mut parent = fresh.clone(); parent.selects[0][0] = (parent.selects[0][0] + 1) % 3;
        let guide = Guide::replay(&root, &[-2], vec![parent.clone(), cmd(-1)]).unwrap();
        let src = source::Source { guide, sites: vec![source::Site { pivot: 0, turn: 1, parent: -2,
            narrow_second: -1, full_first: -1, full_advantage: 1., narrow_gap: 0. }],
            contrast: vec![0], uncertain: vec![0], compact_calls: 0, full_calls: 0 };
        PICKS.with_borrow_mut(|p| p.hint.clone_from(&parent.selects));
        let report = evaluate_with(&root, &[-2], parent_key, &src, no_bid).unwrap();
        let stay = report.arms.iter().find(|a| a.method == "stay").unwrap();
        let p = &report.prices[stay.keys[0]];
        assert_eq!((p.rank, p.first, p.verify_prompts), (Some(src.guide.rank), Some(-2), 2));
        assert_eq!(p.first_selects.as_ref().unwrap(), &fresh.selects);
        assert_eq!(stay.first_selects, parent.selects);
        let mut audit = Price::unpaid(key);
        let mut short = fresh; short.selects.pop();
        assert!(!audit.verify(&root, &[-2], &[], &[short, cmd(-1)], src.guide.rank));
        assert_eq!((audit.verify_commands, audit.verify_prompts), (1, 2));
    }
}
