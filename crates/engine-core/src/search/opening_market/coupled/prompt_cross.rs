//! Cross only the root Select stream. A physical transcript has meaning on exactly
//! one board/action; its public card faces are diagnostics, never a cache key.
use super::*;

const N: usize = WORLDS.len();
const CREDITS: u64 = 2048;
type Picks = Vec<Vec<usize>>;

#[derive(Default)]
struct Charges {
    forces: Work,
    prompt_steps: u64,
    replay_steps: u64,
    new_prices: u64,
    tails: Work,
}

fn owners(picks: &[Picks; N], diagonal: usize) -> [usize; N] {
    std::array::from_fn(|s| {
        if picks[s] == picks[diagonal] { diagonal }
        else { (0..s).find(|&i| picks[i] == picks[s]).unwrap_or(s) }
    })
}

// Read the candidate faces from the unfinished fork that raised the prompt, not
// from an arena handle on the root or a previously sampled child. Never return
// the options list, including on an unexpected extra prompt.
fn prompt_receipt(error: &str, ordinal: usize, picks: &[usize]) -> R<Cell> {
    let raw = error.strip_prefix("SELECT_REQUIRED ").ok_or_else(|| format!("expected Select: {error}"))?;
    let p: Cell = serde_json::from_str(raw).map_err(|e| format!("invalid Select payload: {e}"))?;
    let number = |key: &str| p[key].as_u64().and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| format!("invalid Select {key}"));
    let candidates = p["candidates"].as_array().ok_or("invalid Select candidates")?;
    let count = candidates.len();
    let (min, max) = (number("min")?, number("max")?);
    if number("ordinal")? != ordinal || min > max || max > count || !(min..=max).contains(&picks.len()) {
        return Err(format!("invalid Select ordinal or bounds for {} picks ({min}..={max} of {count})", picks.len()));
    }
    let mut chosen = Vec::with_capacity(picks.len());
    for (i, &position) in picks.iter().enumerate() {
        let card = candidates.get(position).ok_or("Select position out of bounds")?;
        if picks[..i].contains(&position) { return Err("duplicate Select position".into()); }
        let id = card.get("id").and_then(Cell::as_str).filter(|id| !id.is_empty()).ok_or("selected card has no id")?;
        // Missing is the engine's base form; some valid wire cards retain numeric strings.
        let up = match card.get("upgradeCount") {
            None => 0,
            Some(v) => v.as_i64().and_then(|n| i32::try_from(n).ok())
                .or_else(|| v.as_str()?.parse().ok()).filter(|&n| n >= 0).ok_or("invalid selected upgradeCount")?,
        };
        chosen.push(data!([id, up]));
    }
    Ok(data!({"ordinal":ordinal,"min":min,"max":max,"count":count,"chosen":Cell::array(chosen)}))
}

struct Receipt { first_selects: Cell, prompts: Cell, price: Option<i32> }

fn replay_owner(world: &Deal, action: i32, picks: Picks, new_price: bool, work: &mut Charges) -> R<Receipt> {
    let mut prompts = Vec::with_capacity(picks.len());
    for (ordinal, answer) in picks.iter().enumerate() {
        let mut probe = world.board.clone();
        probe.select_live = false;
        work.prompt_steps += 1;
        let err = probe.step_with_selects(action, picks[..ordinal].to_vec()).err()
            .ok_or_else(|| format!("missing Select at ordinal {ordinal}"))?;
        if !probe.unsupported.is_empty() { return Err(format!("unsupported prefix at Select {ordinal}")); }
        prompts.push(prompt_receipt(&err, ordinal, answer).map_err(|e| format!("Select {ordinal}: {e}"))?);
    }
    let first_selects = data!(picks);
    let witness = new_price.then(|| RecordedCommand { action, selects: picks.clone() });
    let mut child = world.board.clone();
    child.select_live = false;
    child.select_fired = false;
    work.replay_steps += 1;
    child.step_with_selects(action, picks).map_err(|err| {
        if err.starts_with("SELECT_REQUIRED ") { "unexpected additional Select".to_owned() }
        else { format!("strict replay: {err}") }
    })?;
    if !child.unsupported.is_empty() { return Err("unsupported literal child".into()); }
    let price = if let Some(root) = witness {
        work.new_prices += 1;
        let quote = tail::<false>(&world.board, &child, std::iter::once(root), CREDITS - 1,
            world.confirm, None, &mut work.tails).ok_or("no audited terminal suffix")?;
        Some(quote.score)
    } else { None };
    Ok(Receipt { first_selects, prompts: Cell::array(prompts), price })
}

fn crossed_row(world: &Deal, diagonal: usize, arm: usize, action: i32, seeds: &[u32; N], work: &mut Charges) -> R<Cell> {
    let mut sample = |s: usize| force(&world.board, action, seeds[s], 1, &mut work.forces)
        .map(|(_, command)| command.selects).ok_or_else(|| format!("selector {}: force failed", WORLDS[s]));
    let mut picks: [Picks; N] = Default::default();
    picks[diagonal] = sample(diagonal)?;
    if !picks[diagonal].is_empty() {
        // Even [[]] fired a prompt. Only [] is independent of the selector stream.
        for s in 0..N { if s != diagonal { picks[s] = sample(s)?; } }
    }
    let owner = owners(&picks, diagonal);
    let mut receipts: [Option<Receipt>; N] = Default::default();
    for (s, transcript) in picks.into_iter().enumerate() {
        if owner[s] == s {
            receipts[s] = Some(replay_owner(world, action, transcript, s != diagonal, work)
                .map_err(|e| format!("selector {}: {e}", WORLDS[s]))?);
        }
    }
    let lanes = owner.into_iter().enumerate().map(|(s, o)| {
        let r = receipts[o].as_ref().expect("each transcript has a replayed owner");
        data!({"selector":WORLDS[s],"owner":WORLDS[o],"firstSelects":r.first_selects,"prompts":r.prompts,
            "highScore":if s == o { r.price } else { None }})
    }).collect();
    Ok(data!({"world":WORLDS[diagonal],"arm":arm,"lanes":Cell::array(lanes)}))
}

/// Offline only. The wire menu is supplied in its original order. Carries no old
/// scores: a null price on a diagonal owner denotes the previously paid EP quote.
pub fn crossed_prompt_probe(base: &Engine, actions: &[i32], worlds: usize, tape: u32) -> R<Cell> {
    if worlds != N { return Err("crossed prompt probe requires exactly three worlds".into()); }
    validate(base, actions, worlds, CREDITS)?;
    let _guard = AutoDeckHoldGuard::set(None);
    let bank = WORLDS.map(|index| deal(base, tape, index));
    let seeds = bank.each_ref().map(|d| d.select);
    let mut work = Charges::default();
    let mut rows = Vec::with_capacity(worlds * actions.len());
    for (w, world) in bank.iter().enumerate() {
        for (arm, &action) in actions.iter().enumerate() {
            rows.push(crossed_row(world, w, arm, action, &seeds, &mut work)
                .map_err(|e| format!("tape {tape} world {} arm {arm} action {action}: {e}", WORLDS[w]))?);
        }
    }
    Ok(data!({"tape":tape,"actions":actions,"worlds":WORLDS,"creditsPerCell":CREDITS,"rows":Cell::array(rows),
        "work":{"forces":work.forces.steps,"promptSteps":work.prompt_steps,"replaySteps":work.replay_steps,
        "newPrices":work.new_prices,"tailSteps":work.tails.steps,"verifyCommands":work.tails.verify,
        "verifyPrompts":work.tails.verify_prompts}}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crossed_prompt_owner_uses_ordered_physical_picks_and_prefers_diagonal() {
        let a = vec![vec![0, 1], vec![]];
        let b = vec![vec![1, 0], vec![]];
        assert_eq!(owners(&[a.clone(), b.clone(), a.clone()], 2), [2, 1, 2]);
        assert_eq!(owners(&[b.clone(), b, a], 2), [0, 0, 2]);
        assert_eq!(owners(&[vec![], vec![vec![]], vec![]], 0), [0, 1, 0]);
    }

    #[test]
    fn crossed_prompt_binds_faces_on_each_strict_prefix() {
        let mut tables = data!({});
        for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceDrink"] = data!([{"id":"twice","produceDrinkEffectIds":["discard","discard"]}]);
        tables["ProduceExamEffect"] = data!([{"id":"discard","effectType":"ExamCardMove","produceCardSearchId":"hand",
            "pickRangeType":"Select","pickCountMin":0,"pickCountMax":1,"movePositionType":"ProduceCardMovePositionType_Grave","effectCount":1}]);
        tables["ProduceCardSearch"] = data!([{"id":"hand","cardPositionType":"ProduceCardPositionType_Hand"}]);
        tables["ProduceCard"] = data!([{"id":"a"},{"id":"b","upgradeCount":1}]);
        let master = Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap();
        let mut root = Engine::empty(Arc::new(master), &mut data!({}));
        root.turn = 1;
        root.limit_turn = 2;
        root.drinks.push(Drink::new(data!("twice")).unwrap());
        for face in [data!({"id":"a"}), data!({"id":"a"}), data!({"id":"b","upgradeCount":1})] {
            let c = root.add_card(face);
            root.pools.hand.push(c);
        }
        let _guard = AutoDeckHoldGuard::set(None);
        let world = deal(&root, 13, WORLDS[0]);
        let mut work = Charges::default();
        let left = replay_owner(&world, -2, vec![vec![0], vec![1]], false, &mut work).unwrap();
        let twin = replay_owner(&world, -2, vec![vec![1], vec![1]], false, &mut work).unwrap();
        assert_ne!(left.first_selects, twin.first_selects);
        assert_eq!(left.prompts, twin.prompts);
        assert_eq!(left.prompts, data!([
            {"ordinal":0,"min":0,"max":1,"count":3,"chosen":[["a",0]]},
            {"ordinal":1,"min":0,"max":1,"count":2,"chosen":[["b",1]]}
        ]));
        let declined = replay_owner(&world, -2, vec![vec![], vec![1]], false, &mut work).unwrap();
        assert_eq!(declined.prompts[0]["chosen"], data!([]));
        assert_eq!(declined.prompts[1]["count"], data!(3));
        assert_eq!(declined.prompts[1]["chosen"], data!([["a",0]]));
        assert_eq!((work.prompt_steps, work.replay_steps, work.new_prices), (6, 3, 0));
    }

    #[test]
    fn crossed_prompt_validates_even_declined_selects() {
        let required = r#"SELECT_REQUIRED {"ordinal":0,"min":1,"max":1,"candidates":[{"id":"a"}]}"#;
        assert!(prompt_receipt(required, 0, &[]).is_err());
        let empty = r#"SELECT_REQUIRED {"ordinal":0,"min":0,"max":0,"candidates":[]}"#;
        assert!(prompt_receipt(empty, 1, &[]).is_err());
        assert!(prompt_receipt(empty, 0, &[0]).is_err());
        assert_eq!(prompt_receipt(empty, 0, &[]).unwrap(), data!({"ordinal":0,"min":0,"max":0,"count":0,"chosen":[]}));
    }

    #[test]
    fn crossed_prompt_no_prompt_costs_one_force_and_one_replay_per_row() {
        let result = crossed_prompt_probe(&score_drink_test_root(), &[-1, -2], 3, 7).unwrap();
        assert_eq!(result["work"], data!({"forces":6,"promptSteps":0,"replaySteps":6,"newPrices":0,
            "tailSteps":0,"verifyCommands":0,"verifyPrompts":0}));
        for row in arr(&result["rows"]) {
            for (lane, s) in arr(&row["lanes"]).iter().zip(WORLDS) {
                assert_eq!(lane, &data!({"selector":s,"owner":row["world"],"firstSelects":[],"prompts":[],"highScore":null}));
            }
        }
    }
}
