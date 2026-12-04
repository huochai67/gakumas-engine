//! The first two witnesses keep their seats. Only the third seat competes on
//! which real next-turn options the two leaders do not offer the teacher.
use super::*;

#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Work {
    eligible_layers: u64,
    attempted_looks: u64,
    interrupted_layers: u64,
    changed_thirds: u64,
    strict_promotions: u64,
    pub(super) priced_promoted_segments: u64,
}

#[derive(Clone, Copy)]
pub(super) struct Preview {
    pair: [i32; 2],       // two actual buttons, only on the board that was evaluated
    promoted_mask: u8,    // nonzero only on a strict novelty promotion
}

impl Preview {
    pub(super) fn openings(self) -> [turns::First; 4] {
        [self.pair[0], self.pair[1], self.pair[0], self.pair[1]].map(|action| turns::First { action, outside: false })
    }
    pub(super) fn promoted(self, action: i32) -> bool {
        self.pair.iter().enumerate().any(|(i, &a)| a == action && self.promoted_mask & (1 << i) != 0)
    }
}

fn uncovered(pair: [u64; 2], leaders: [[u64; 2]; 2]) -> (u8, u8) {
    let mut mask = 0u8;
    for (i, tag) in pair.iter().enumerate() {
        if leaders.iter().all(|p| !p.contains(tag)) { mask |= 1 << i; }
    }
    let count = if pair[0] == pair[1] { u8::from(mask != 0) } else { mask.count_ones() as u8 };
    (count, mask)
}

// ids[0..3] already hold the stable score leaders. Tags never merge two bids or
// change an action, and mask is a witness for the *next* physical expansion only.
fn choose(ids: &[usize], tags: &[[u64; 2]; POOL], novel: bool, score: impl Fn(usize) -> i32) -> (usize, u8) {
    let leaders = [tags[ids[0]], tags[ids[1]]];
    let base = uncovered(tags[ids[2]], leaders).0;
    let mut winner = 2;
    let mut best = (if novel { base } else { 2 - base }, score(ids[2]), std::cmp::Reverse(ids[2]));
    for (pos, &id) in ids.iter().enumerate().skip(3) {
        let n = uncovered(tags[id], leaders).0;
        let priority = (if novel { n } else { 2 - n }, score(id), std::cmp::Reverse(id));
        if priority > best { winner = pos; best = priority; }
    }
    let (n, mask) = uncovered(tags[ids[winner]], leaders);
    (winner, if n > base { mask } else { 0 })
}

pub(super) fn third(method: Method, ids: &mut [usize], offers: &[Offer], parents: &[Parent], mut seed: u64,
                    cache: &mut [Option<Preview>; POOL], work: &mut Work,
                    look: &mut impl FnMut(&Engine) -> Option<[i32; 2]>) -> bool {
    work.eligible_layers += 1;
    let (pos, promoted_mask) = if method == Method::BlindThird {
        (2 + blind_index(&mut seed, ids.len()-2), 0)
    } else {
        let mut tags = [[0; 2]; POOL];
        for &i in ids.iter() {
            let b = offers[i].next.as_ref().expect("only priced live boards can compete");
            work.attempted_looks += 1;
            let Some(pair) = look(b) else { work.interrupted_layers += 1; return false; };
            tags[i] = pair.map(|a| move_key(b, a, 0));
            cache[i] = Some(Preview { pair, promoted_mask: 0 });
        }
        choose(ids, &tags, method == Method::NovelOptions, |i| offers[i].price(&parents[offers[i].parent]).unwrap())
    };
    work.changed_thirds += u64::from(pos != 2);
    if promoted_mask != 0 {
        work.strict_promotions += 1;
        cache[ids[pos]].as_mut().unwrap().promoted_mask = promoted_mask;
    }
    ids.swap(2, pos);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_new_forms_beat_two_buttons_of_one_form_and_reverse_prefers_overlap() {
        let ids = [0, 1, 2, 3, 4];
        let mut tags = [[0; 2]; POOL];
        tags[..5].copy_from_slice(&[[10, 11], [11, 12], [10, 12], [20, 20], [20, 21]]);
        let score = |i| [100, 95, 94, 50, 40][i];
        assert_eq!(choose(&ids, &tags, true, score), (4, 3));
        assert_eq!(choose(&ids, &tags, false, score), (2, 0));
        assert_eq!(uncovered([20, 20], [tags[0], tags[1]]), (1, 3));
    }

    #[test]
    fn tied_novelty_keeps_better_price_then_earlier_offer_and_marks_only_real_buttons() {
        let ids = [1, 2, 3, 4, 0];
        let mut tags = [[1; 2]; POOL];
        tags[0] = [1, 3]; tags[4] = [1, 2];
        assert_eq!(choose(&ids, &tags, true, |i| [6, 10, 9, 8, 7][i]), (3, 2));
        assert_eq!(choose(&ids, &tags, true, |i| [7, 10, 9, 8, 7][i]), (4, 2));
        let p = Preview { pair: [5, 9], promoted_mask: 2 };
        assert!(!p.promoted(5) && p.promoted(9) && !p.promoted(1));
        assert_eq!(p.openings().map(|o| o.action), [5, 9, 5, 9]);
    }
}
