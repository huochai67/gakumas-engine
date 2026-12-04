//! Capture the public teacher input at an already sampled physical prefix. A
//! failed replay invalidates the tape; this probe never samples a replacement.
use super::*;
use crate::nn::PolicyWorkspace;

const INPUT_DIM: usize = GLOBAL_DIM + 5 * 64 + 2 * 32;

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Row {
    pub ordinal: usize,
    pub turn: i32,
    pub commands: usize,
    pub prompts: usize,
    pub boundary_score: i32,
    #[serde(serialize_with = "serialize_features")]
    pub input: [f32; INPUT_DIM],
}

// DP admitted a pre-command checkpoint from a verified terminal rollout of at
// most 120 commands. Even a 120-command *nonterminal* prefix cannot qualify.
fn checkpoint(b: &mut Engine, public: &[i32], cut_turn: i32, prefix: &[(i32, Vec<Vec<usize>>)],
              menu: &mut Vec<i32>) -> R<usize> {
    if !(1..120).contains(&prefix.len()) { return Err("need 1..119 prefix commands".into()); }
    if !public.contains(&prefix[0].0) { return Err("first command is outside the public menu".into()); }
    let mut commands = 0;
    let mut prompts = 0;
    let path = prefix.iter().map(|(action, selects)| {
        commands += 1;
        prompts += selects.len();
        (*action, selects)
    });
    follow_commands(b, path, |b| b.turn < cut_turn && b.unsupported.is_empty())
        .ok_or_else(|| format!("command {commands} is past the boundary or failed strict replay"))?;
    if b.is_finished() || b.turn != cut_turn { return Err("did not land at the live cut turn".into()); }
    if !legal_menu(b, menu).1 || !b.unsupported.is_empty() {
        return Err("unsupported checkpoint menu".into());
    }
    Ok(prompts)
}

/// Replay one price-free DP tape in acquisition order. `public` is the original
/// root mask, not a restriction on the native menu at a later checkpoint.
#[allow(clippy::type_complexity)]
pub fn capture(root: &Engine, public: &[i32], cut_turn: i32, prefixes: &[Vec<(i32, Vec<Vec<usize>>)>],
               hold: Option<usize>, nn: &NnGuidance<'_>) -> R<Vec<Row>> {
    if prefixes.len() != TRAIN + HELD { return Err("need exactly 76 original prefixes".into()); }
    if root.turn < 1 || root.audit || root.x.history_actions.recorded() {
        return Err("need a live simulation root without replay directives".into());
    }
    if cut_turn != prescribed_cut(root)? { return Err("incorrect DP prefix cut turn".into()); }
    if public.iter().enumerate().any(|(i, a)| public[..i].contains(a)) {
        return Err("duplicate action in public root menu".into());
    }
    let net = nn.net;
    if !net.has_adv_head || (net.emb_dim, net.card_hid, net.trunk_hid, net.head_hid) != (32, 64, 256, 64)
        || net.vocab_hash != nn.vocab.vocab_hash {
        return Err("need the GKNet-v2 teacher shape and matching vocabulary".into());
    }
    let _hold = AutoDeckHoldGuard::set(hold);
    let mut rows = Vec::with_capacity(prefixes.len());
    let mut ws = PolicyWorkspace::default();
    let mut menu = Vec::with_capacity(12);
    for (ordinal, prefix) in prefixes.iter().enumerate() {
        let mut board = root.clone();
        board.strict = true;
        if ordinal == 0 { checked_menu(&mut board, public)?; }
        let prompts = checkpoint(&mut board, public, cut_turn, prefix, &mut menu)
            .map_err(|e| format!("prefix {ordinal}: {e}"))?;
        let boundary_score = board.score_of();
        let input = net.public_trunk_input(nn.vocab, &mut board, &menu, &mut ws);
        if !board.unsupported.is_empty() || input.iter().any(|v| !v.is_finite()) {
            return Err(format!("prefix {ordinal}: unsupported or nonfinite public teacher input"));
        }
        rows.push(Row { ordinal, turn: board.turn, commands: prefix.len(), prompts, boundary_score,
            input: input.try_into().map_err(|_| "expected 448 teacher inputs")? });
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::route::tests::juice_root;

    #[test]
    fn inventory_requires_a_first_live_cut_and_every_command_and_answer() {
        let mut root = juice_root();
        root.limit_turn = 7;
        let cut = prescribed_cut(&root).unwrap();
        assert_eq!(cut, 3);
        let end = (-1, vec![]);
        let juice = (-2, vec![]);
        let mut menu = Vec::new();
        let mut replay = |public: &[i32], path: &[(i32, Vec<Vec<usize>>)]| {
            let mut board = root.clone();
            checkpoint(&mut board, public, cut, path, &mut menu).map(|prompts| (board.turn, board.score_of(), prompts))
        };
        assert_eq!(replay(&[-1, -2], &[juice.clone(), end.clone(), end.clone()]), Ok((3, 75, 0)));
        assert!(replay(&[-1], &[juice.clone(), end.clone(), end.clone()]).is_err());
        assert!(replay(&[-1], &[]).is_err());
        assert!(replay(&[-1], &[end.clone()]).is_err());
        assert!(replay(&[-1], &[end.clone(), end.clone(), juice.clone()]).is_err());
        assert!(replay(&[-1], &vec![end.clone(); 120]).is_err());
        let _hold = AutoDeckHoldGuard::set(Some(2));
        assert!(replay(&[-1], &[end.clone(), (-1, vec![vec![]])]).is_err());
        assert_eq!(root.drinks[0].uses, 1);
        root.limit_border = 50;
        assert!(checkpoint(&mut root, &[-2], cut, &[juice, end], &mut menu).is_err());
    }

    #[test]
    fn checkpoint_menu_preserves_unpayable_hand_cards_without_offering_them() {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceCard"] = data!([{"id":"dear","upgradeCount":0,"stamina":20}, {"id":"free","upgradeCount":0}]);
        let master = Master::from_pack(data!({"version":2,"rules":{"handLimit":5},"tables":tables})).unwrap();
        let mut board = Engine::new(Arc::new(master), data!({"skipInitialTurnStart":true,"startTurn":1,
            "limitTurn":4,"drawPerTurn":2,"stamina":2,"maxStamina":2,"deck":[{"id":"dear"},{"id":"free"}]})).unwrap();
        let mut menu = Vec::new();
        checkpoint(&mut board, &[-1], 2, &[(-1, vec![])], &mut menu).unwrap();
        assert_eq!(board.pools.hand.len(), 2);
        for (slot, &c) in board.pools.hand.iter().enumerate() {
            assert_eq!(menu.contains(&(slot as i32)), board.card(c).id() == "free");
        }
        assert!(menu.contains(&-1));
    }
}
