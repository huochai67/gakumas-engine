//! Depth-first traversal in hand order. Per-search state never survives a new root.
use super::tables::{Profile, Tables};
use super::{AutoBoard, EvalScratch, Segment, Session};
use crate::R;

impl Session<'_> {
    /// Commit the whole maximum-evaluation sequence before searching again.
    /// Neither a result log nor a seed for a fresh shuffle enters this API.
    pub fn search(&mut self, board: &mut AutoBoard, check: &dyn Fn() -> R<()>) -> R<Segment> {
        check()?;
        if board.is_finished() {
            return Err("auto-play requested after exam end".into());
        }
        let mut search = Search {
            tables: self.tables,
            profile: self.profile,
            evaluation: &mut self.evaluation,
            turns: self.turns,
            max_turn: board.turn() + self.turns - 1,
            path: [0; 12],
            cards: [None; 12],
            best: Segment::default(),
            check,
        };
        search.visit(board, &mut self.scratch, 0)?;
        Ok(search.best)
    }
}

struct Search<'a> {
    tables: &'a Tables,
    profile: &'a Profile,
    evaluation: &'a mut EvalScratch,
    turns: i32,
    max_turn: i32,
    path: [i32; 12],
    cards: [Option<u16>; 12],
    best: Segment,
    check: &'a dyn Fn() -> R<()>,
}

impl Search<'_> {
    fn visit(&mut self, board: &mut AutoBoard, stack: &mut [AutoBoard], depth: usize) -> R<()> {
        if board.is_finished() || board.turn() > self.max_turn || stack.is_empty() {
            let evaluation = self.tables.evaluate(
                self.profile,
                board,
                self.evaluation,
                self.turns,
                &self.cards[..depth],
            )?;
            // GetSearchResult keeps the first maximum in hand traversal order.
            if self.best.len == 0 || evaluation > self.best.evaluation {
                self.best.len = depth;
                self.best.evaluation = evaluation;
                self.best.actions[..depth].copy_from_slice(&self.path[..depth]);
            }
            return Ok(());
        }
        let (child, rest) = stack.split_first_mut().unwrap();
        let mut played = false;
        for i in 0..=board.hand_len() {
            if i < board.hand_len() {
                if !board.can_play_card(i) {
                    continue;
                }
                played = true;
                self.path[depth] = i as i32;
                self.cards[depth] = Some(board.card_ref(board.hand_card_handle(i)).form_idx);
            } else if !played {
                self.path[depth] = -1;
                self.cards[depth] = None;
            } else {
                break;
            }
            self.best.searched_nodes += 1;
            if self.best.searched_nodes % 64 == 0 {
                (self.check)()?;
            }
            // V2 restores each child from ExamSaveData. The physical card grows
            // survive that round trip, but SetExamParameter does not save the
            // effect-draw counter. Only draws during this command reach its leaf.
            child.reset_state_from(board);
            child.observer.grows.clone_from(&board.observer.grows);
            child.observer.draws = 0;
            let action = self.path[depth];
            child.step(action).map_err(|e| {
                format!(
                    "auto-play turn {} action {action}: {e:?} {:?}",
                    board.turn(),
                    child.unmodeled()
                )
            })?;
            if child.is_unsupported() || child.unmodeled_len() > 0 {
                return Err(format!(
                    "unsupported auto-play branch: {:?}",
                    child.unmodeled()
                ));
            }
            self.visit(child, rest, depth + 1)?;
        }
        Ok(())
    }
}
