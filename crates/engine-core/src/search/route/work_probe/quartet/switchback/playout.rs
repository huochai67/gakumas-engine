use super::*;

#[derive(Clone, Copy, Eq, PartialEq, Hash, Debug, serde::Serialize)]
pub(super) struct Policy {
    pub(super) narrow: bool,
    pub(super) id: usize,
}

#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Work {
    pub(super) search_commands: usize,
    pub(super) verify_commands: usize,
    pub(super) verify_prompts: usize,
    pub(super) full_calls: usize,
    pub(super) narrow_calls: usize,
}

impl std::ops::AddAssign for Work {
    fn add_assign(&mut self, rhs: Self) {
        self.search_commands += rhs.search_commands;
        self.verify_commands += rhs.verify_commands;
        self.verify_prompts += rhs.verify_prompts;
        self.full_calls += rhs.full_calls;
        self.narrow_calls += rhs.narrow_calls;
    }
}

#[derive(Default)]
pub(super) struct Quoted {
    pub(super) rank: Option<LineRank>,
    pub(super) guide: Option<Guide>,
    pub(super) work: Work,
}

#[derive(Default)]
pub(super) struct Bid {
    pub(super) rank: Option<LineRank>,
    // A single seam only needs commands. A recurrent winner also needs the
    // verified before-states to continue at boundaries of this new line.
    pub(super) improved: Option<(Vec<RecordedCommand>, Vec<Engine>)>,
    pub(super) work: Work,
}

#[derive(Default)]
pub(super) struct Playout {
    native: Vec<i32>,
    tail: Vec<RecordedCommand>,
    ws: PolicyWorkspace,
}

impl Playout {
    pub(super) fn quote(&mut self, root: &Engine, legal: &[i32], nn: &NnGuidance<'_>, tape: u32,
                        from: Option<(&Guide, usize)>, policy: Policy) -> R<Quoted> {
        let bid = self.quote_until(root, legal, nn, tape, from, policy, from.map(|(g, _)| g.rank), true, None)?;
        let guide = bid.improved.map(|(commands, before)| Guide { commands, before, rank: bid.rank.unwrap() });
        Ok(Quoted { rank: bid.rank, guide, work: bid.work })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn quote_until(&mut self, root: &Engine, legal: &[i32], nn: &NnGuidance<'_>, tape: u32,
                              from: Option<(&Guide, usize)>, policy: Policy, incumbent: Option<LineRank>,
                              checkpoints: bool, until: Option<Instant>) -> R<Bid> {
        self.tail.clear();
        let (start, prefix) = match from {
            None => (root, &[][..]),
            Some((g, i)) => (g.before.get(i).ok_or("invalid policy pivot")?, &g.commands[..i]),
        };
        let mut q = Bid::default();
        if expired(until) { return Ok(q); }
        let mut b = DirectPath.start(start);
        let key = path_key(tape, policy.id);
        for ordinal in prefix.len()..LIMIT {
            if expired(until) || b.is_finished() || !b.unsupported.is_empty() { break; }
            let menu = if ordinal == 0 { legal } else {
                if !legal_menu(&mut b, &mut self.native).1 || !b.unsupported.is_empty() { break; }
                self.native.as_slice()
            };
            // The path event belongs to the ordinal on the complete line, not
            // the suffix or the number of model calls. Forced moves can prompt.
            let (draw, seed) = event(key, ordinal);
            let action = match menu {
                [] => break,
                &[only] => only,
                _ => {
                    if expired(until) { break; }
                    let pair = if policy.narrow {
                        let Some(bids) = nn.net.probe_cascade_scores(nn.vocab, &mut b, menu, false, &mut self.ws) else { break; };
                        q.work.narrow_calls += 1;
                        price(menu, bids, &mut None)
                    } else {
                        q.work.full_calls += 1;
                        scalar(nn, &mut b, menu, &mut self.ws, &mut None)
                    };
                    let Ok(pair) = pair else { break; };
                    if !b.unsupported.is_empty() { break; }
                    pick(policy.id, draw, pair)
                }
            };
            if expired(until) { break; }
            q.work.search_commands += 1;
            let Ok(command) = live_command(&mut b, action, seed) else { break; };
            self.tail.push(command);
            if b.is_finished() {
                let observed = LineRank::of(&b);
                drop(b);
                q.pay(root, legal, prefix, &mut self.tail, incumbent, observed, checkpoints, || expired(until))?;
                break;
            }
        }
        self.tail.clear();
        if expired(until) { q.rank = None; q.improved = None; }
        Ok(q)
    }
}

impl Bid {
    // Both paths replay exactly once from the original root; only retained
    // improvements need an owning command vector and a checkpoint per command.
    #[allow(clippy::too_many_arguments)]
    fn pay(&mut self, root: &Engine, legal: &[i32], prefix: &[RecordedCommand],
           tail: &mut Vec<RecordedCommand>, incumbent: Option<LineRank>, observed: LineRank,
           checkpoints: bool, mut out_of_time: impl FnMut() -> bool) -> R {
        if out_of_time() { return Ok(()); }
        let line = prefix.iter().chain(tail.iter());
        if !line.clone().next().is_some_and(|c| legal.contains(&c.action)) {
            return Err("policy replay starts outside the public menu".into());
        }
        let retain = incumbent.is_none_or(|r| observed.score > r.score);
        let n = prefix.len() + tail.len();
        let mut before = (retain && checkpoints).then(|| Vec::with_capacity(n));
        let mut prompts = line.clone().map(|c| c.selects.len());
        // follow_while enforces command legality and exact ordered (including
        // hosted) Selects. Distinguish a clock veto from a real replay mismatch.
        let mut interrupted = false;
        let replayed = Guide::follow_while(root, line, |b| {
            if !out_of_time() {
                if let Some(v) = &mut before { v.push(b.clone()); }
                if before.is_none() || !out_of_time() {
                    self.work.verify_commands += 1;
                    self.work.verify_prompts += prompts.next().unwrap();
                    return true;
                }
            }
            interrupted = true;
            false
        });
        if interrupted { return Ok(()); }
        if replayed != Some(observed) {
            return Err(format!("strict policy replay mismatch: observed {observed:?}, replayed {replayed:?}"));
        }
        if out_of_time() { return Ok(()); } // includes destruction of the replay board
        if retain {
            let mut commands = Vec::with_capacity(n);
            commands.extend_from_slice(prefix);
            commands.append(tail);
            if out_of_time() { return Ok(()); }
            self.improved = Some((commands, before.unwrap_or_default()));
        }
        self.rank = replayed;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::route::tests::juice_root;

    #[test]
    fn tied_suffix_pays_for_prefix_and_rejects_spurious_prompt_or_rank() {
        let root = juice_root();
        let legal = [-2]; // Only the drink is public at ordinal zero; pass is legal later.
        let mut line = [-2, -1].map(|action| RecordedCommand { action, selects: vec![] });
        let rank = Guide::replay(&root, &legal, line.to_vec()).unwrap().rank;
        let mut tail = vec![line[1].clone()];
        let mut quote = Bid::default();
        quote.pay(&root, &legal, &line[..1], &mut tail, Some(rank), rank, true, || false).unwrap();
        assert_eq!(quote.rank, Some(rank));
        assert!(quote.improved.is_none());
        assert_eq!((quote.work.verify_commands, quote.work.verify_prompts), (2, 0));
        let wrong = LineRank { stamina: rank.stamina + 1, ..rank };
        assert!(Bid::default().pay(&root, &legal, &line[..1], &mut tail, Some(rank), wrong, true, || false).is_err());
        // An empty answer is still one ordered prompt. It never fired on the
        // original drink; replaying only the suffix would miss this corruption.
        line[0].selects.push(vec![]);
        assert!(Bid::default().pay(&root, &legal, &line[..1], &mut tail, Some(rank), rank, true, || false).is_err());
    }

    #[test]
    fn interrupted_terminal_replay_never_pays_even_after_the_last_command() {
        let root = juice_root();
        let legal = [-2];
        let commands = [-2, -1].map(|action| RecordedCommand { action, selects: Vec::new() });
        let rank = Guide::replay(&root, &legal, commands.to_vec()).unwrap().rank;
        // No checkpoints for one-seam retention: entry, each strict command,
        // then the post-replay cutoff. Charge work already done in both cases.
        for (expire_on, attempted) in [(3, 1), (4, 2)] {
            let mut calls = 0;
            let mut q = Bid::default();
            q.pay(&root, &legal, &commands[..1], &mut vec![commands[1].clone()], None, rank, false, || {
                calls += 1;
                calls == expire_on
            }).unwrap();
            assert_eq!(q.work.verify_commands, attempted);
            assert!(q.rank.is_none() && q.improved.is_none());
        }
    }
}
