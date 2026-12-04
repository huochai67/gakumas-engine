//! Offline diagnosis of a saved hosted replay. Recorded commands are labels here, never policy inputs.
use super::*;

mod carry;
mod prefix_inventory;

/// Replay each command from the model available at that step. A Select is part of its parent
/// command, not an independent state transition. Results are the server's after-action fields.
pub fn check(idx: &BenchMasterIndex, loadout: &Value, replay: &Value) -> R<Value> {
    check_impl(idx, loadout, replay, ReplayModel::Legacy)
}

/// Verify the fast tracker's public-evidence contract on hosted screens, without
/// running route search or choosing a single action on the recorded episode.
pub fn check_fast(idx: &BenchMasterIndex, loadout: &Value, replay: &Value) -> R<Value> {
    check_impl(idx, loadout, replay, ReplayModel::Fast)
}

/// Public-model diagnostics: no candidate tracking; compare timer reconciliation and
/// the succeeding public observation with the actual recorded command held constant.
pub fn check_screen(idx: &BenchMasterIndex, loadout: &Value, replay: &Value) -> R<Value> {
    check_impl(idx, loadout, replay, ReplayModel::Screen)
}

// Quantities with an official screen representation. In particular UIObs "enthusiastic"
// is the total of turn-local and persistent zeal, not the simulator's "enthusiastic".
const WIRE_GAUGES: [&str; 10] = ["full_power_point", "lesson_buff", "review", "aggressive", "anti_debuff",
    "parameter_buff", "parameter_buff_multiple", "enthusiastic", "stamina_consumption_add", "stamina_consumption_down"];

fn wire_gauges(b: &Engine, hosted: bool) -> [i64; WIRE_GAUGES.len()] {
    [b.full_power_point.into(), b.status_value("concentration").into(), b.status_value("review").into(),
        b.status_value("enthusiastic").into(), b.debuff_blocks(), b.status_turns("parameterBuff").into(),
        scalar_clock::turns(b, "parameterBuffPerTurn", hosted).into(), (b.gimmick_zeal + b.status_value("zeal")).into(),
        scalar_clock::turns(b, "staminaConsumptionAdd", hosted).into(), scalar_clock::turns(b, "staminaConsumptionDown", hosted).into()]
}

fn sync_replay_tracker(idx: &BenchMasterIndex, loadout: &Value, obs: &Value, base: &Engine, tracked: &mut ObsTracker,
                       fast: bool, before_correction: impl FnOnce(&Engine)) -> bool {
    tracked.seed_tracker.sync_obs(idx, obs, loadout, base, fast.then_some(700));
    if !fast || !obs["status"].is_array() { return false; }
    if let Some(locked) = &tracked.seed_tracker.locked_engine { before_correction(locked); }
    tracked.seed_tracker.sync_public_gauges(base, obs["v"] == "uiobs.v2")
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum OpeningMethod { Market, Replies, Donors, MenuDonors, PairedRollouts, PairedFidelity, CrossedPrompts }

pub struct OpeningSearch {
    pub worlds: usize,
    pub transitions: u64,
    pub reference_transitions: u64,
    pub tapes: u8,
    pub method: OpeningMethod,
}

/// The only episode inputs to the market are the public loadout, past own commands
/// and observations up to the root. A recording may end at the unanswered root.
pub fn opening_probe(idx: &BenchMasterIndex, loadout: &Value, replay: &Value, at: usize, work: &OpeningSearch) -> R<Value> {
    let &OpeningSearch { worlds, transitions, reference_transitions, tapes, method } = work;
    let fixed = matches!(method, OpeningMethod::PairedRollouts | OpeningMethod::PairedFidelity | OpeningMethod::CrossedPrompts);
    match method {
        OpeningMethod::Donors | OpeningMethod::MenuDonors if !matches!(worlds, 4 | 6 | 8) => return Err("donor scope needs 4, 6 or 8 worlds".into()),
        OpeningMethod::Market | OpeningMethod::Replies if !(2..=4).contains(&worlds) => return Err("need 2 to 4 candidate worlds".into()),
        OpeningMethod::PairedFidelity if tapes != 3 => return Err("paired fidelity needs three planner tapes".into()),
        OpeningMethod::CrossedPrompts if tapes != 3 => return Err("crossed prompts needs three planner tapes".into()),
        _ if fixed && (worlds != 3 || transitions != 0 || reference_transitions != 0) =>
            return Err("paired probes use three proposal worlds and fixed work; omit both transition overrides".into()),
        _ => (),
    }
    if tapes == 0 || (!fixed && (transitions == 0 || reference_transitions == 0)) {
        return Err("need positive tape count, transitions and reference transitions".into());
    }
    let history = replay["steps"].as_array().and_then(|s| s.get(..=at))
        .ok_or_else(|| format!("no public screen at step {at}"))?;
    let (root, prior) = history.split_last().ok_or("empty observation history")?;
    let mut tracked = ObsTracker::default();
    tracked.public_guard.public_parent = true;
    for (i, step) in prior.iter().enumerate() {
        let obs = &step["obs"];
        let legal = obs["legal"].as_array().filter(|l| !l.is_empty())
            .ok_or_else(|| format!("step {i}: missing public legal menu"))?;
        let act = &step["action"];
        if !legal.contains(act) { return Err(format!("step {i}: missing or illegal historical command")); }
        tracked.observe(obs);
        if legal[0][0] != "select" {
            let (mut base, _, _) = hydrate_with_shadow(idx, obs, loadout, &tracked)?;
            tracked.reconcile_public_screen(idx, &mut base, obs);
            tracked.sync_shadow(&base);
        }
        tracked.record_action(obs, act);
    }
    let obs = &root["obs"];
    let menu = obs["legal"].as_array().filter(|l| !l.is_empty()).ok_or("root has no public legal menu")?;
    if menu.iter().any(|a| a[0] == "select") { return Err("root is a Select screen".into()); }
    tracked.observe(obs);
    let (mut base, codes, wire) = hydrate_with_shadow(idx, obs, loadout, &tracked)?;
    tracked.reconcile_public_screen(idx, &mut base, obs);
    if base.is_finished() { return Err("root is terminal".into()); }
    if codes.len() < 2 { return Err("need at least two physically distinct root actions".into()); }
    // Hydration folds repeated bottles into one inventory entry. Never use the
    // wire slot itself as an engine drink index, including in the displayed menu.
    let mut legal = Vec::with_capacity(codes.len());
    for &code in &codes {
        let action = wire.get(&code).ok_or("root code missing from wire menu")?;
        if crate::seedlock::obs_action_to_engine_code(&base, obs, action) != Some(code) {
            return Err("public root inventory disagrees with wire menu".into());
        }
        legal.push(serde_json::json!({"code":code, "action":action}));
    }
    use engine_core::search::opening_market;
    let market: fn(&Engine, &[i32], usize, u64, u64, u32) -> _ = match method {
        OpeningMethod::Market => opening_market::probe,
        OpeningMethod::Replies => opening_market::reply_probe,
        OpeningMethod::Donors => opening_market::donor_probe,
        OpeningMethod::MenuDonors => opening_market::menu_donor_probe,
        OpeningMethod::PairedRollouts => |base, codes, worlds, _, _, tape| opening_market::coupled_probe(base, codes, worlds, tape),
        OpeningMethod::PairedFidelity => |base, codes, worlds, _, _, tape| opening_market::paired_fidelity_probe(base, codes, worlds, tape),
        OpeningMethod::CrossedPrompts => |base, codes, worlds, _, _, tape| opening_market::crossed_prompt_probe(base, codes, worlds, tape),
    };
    let schema = match method {
        OpeningMethod::Market => "opening-market.v1", OpeningMethod::Replies => "opening-replies.v1", OpeningMethod::Donors => "opening-donors.v1",
        OpeningMethod::MenuDonors => "opening-menu-donors.v1",
        OpeningMethod::PairedRollouts => "opening-physical-draws.v1",
        OpeningMethod::PairedFidelity => "opening-paired-fidelity.v1",
        OpeningMethod::CrossedPrompts => "opening-crossed-prompts.v1",
    };
    let mut rows = Vec::with_capacity(usize::from(tapes));
    for j in 0..tapes {
        let tape = PUBLIC_TAPE_START ^ (1 + u32::from(j)).wrapping_mul(0x9e37_79b9);
        let cell = market(&base, &codes, worlds, transitions, reference_transitions, tape)?;
        let mut row = serde_json::to_value(cell).map_err(|e| e.to_string())?;
        row["tape"] = j.into();
        rows.push(row);
    }
    let mut result = serde_json::json!({"schema":schema,"id":replay["id"],"step":at,"turn":base.turn,
        "legal":legal,"worlds":worlds,"tapes":rows});
    if method == OpeningMethod::PairedRollouts {
        result["trialsPerAction"] = result["tapes"][0]["trialsPerAction"].clone();
    } else if !fixed {
        result["transitionLimit"] = transitions.into();
        result["referenceTransitions"] = reference_transitions.into();
    }
    Ok(result)
}

/// Stop before reading the selected root's recorded action, Selects or result.
/// Every method and tape receives the same certified board and public menu.
pub fn probe(idx: &BenchMasterIndex, loadout: &Value, replay: &Value, at: Option<usize>, tapes: u8,
             net: Option<&NnBundle>, work: &engine_core::search::route::work_probe::Settings<'_>,
             setup_prefixes: Option<(&std::path::Path, &std::path::Path)>) -> R<Value> {
    let inventory = match (work.method, setup_prefixes) {
        (Some("prefix-inventory"), Some((manifest, model))) if at.is_some() && tapes == 2 && net.is_none()
            && work.transitions == 0 && work.warm_transitions == 0 && work.lane_ms.is_none()
            && work.parent_paths.is_empty() && work.rollout_prior.is_none() => {
                let steps = replay["steps"].as_array().ok_or("missing prefix observations")?;
                if steps.len().checked_sub(1) != at || !steps.last().and_then(Value::as_object)
                    .is_some_and(|step| step.len() == 1 && step.contains_key("obs")) {
                    return Err("prefix-inventory needs a history ending at the unanswered --at screen".into());
                }
                Some(prefix_inventory::Capture::load(manifest, model, idx)?)
            }
        (Some("prefix-inventory"), _) | (_, Some(_)) => return Err("prefix-inventory needs --setup-prefixes, --at, --tapes 2 and a cold --nn-model without other budgets".into()),
        (_, None) => None,
    };
    let net = inventory.as_ref().map(|s| &s.teacher).or(net);
    if let Some(method @ ("belief-screen-cover" | "bank-strata")) = work.method {
        if net.is_some() || work.lane_ms.is_some() || work.warm_transitions != 0 || work.rollout_prior.is_some() {
            return Err(format!("{method} compares observations without a teacher, incumbent or team budget"));
        }
        return carry::cover(idx, loadout, replay, at.ok_or("specify the next public screen with --at")?, tapes, method == "bank-strata");
    }
    use engine_core::search::route::work_probe::stranded;
    let lane_ms = match (work.method, work.lane_ms) {
        (Some("elite-islands" | "base-team" | "early-team"), Some(ms)) if (48..=1500).contains(&ms) && net.is_some()
            && work.warm_transitions == 0 && work.rollout_prior.is_none() => Some(ms),
        (Some("elite-islands"), _) => return Err("elite-islands needs --lane-ms 48..=1500, --nn-model and a cold root".into()),
        (Some("base-team"), _) => return Err("base-team needs --lane-ms 48..=1500, --nn-model and a cold root".into()),
        (Some("early-team"), _) => return Err("early-team needs --lane-ms 48..=1500, --nn-model and a cold root".into()),
        (Some("fortified-team"), Some(1500)) if net.is_some() && work.warm_transitions == 0
            && work.rollout_prior.is_none() => Some(1500),
        (Some("fortified-team"), _) => return Err("fortified-team requires --lane-ms 1500, --nn-model and a cold root".into()),
        (Some("teacher-discrepancy"), Some(ms)) if (48..=1500).contains(&ms) && net.is_some()
            && work.warm_transitions == 0 && work.rollout_prior.is_none() => Some(ms),
        (Some("teacher-discrepancy"), _) => return Err("teacher-discrepancy needs --lane-ms 48..=1500, --nn-model and a cold root".into()),
        (Some("rank-quant"), ms @ (None | Some(200))) if at.is_some() && net.is_some() && work.transitions == 0
            && work.warm_transitions == 0 && work.rollout_prior.is_none() => ms,
        (Some("rank-quant"), _) => return Err("rank-quant needs an explicit cold teacher root and optionally --lane-ms 200".into()),
        (Some("phase-design"), None) if at.is_some() && tapes == 3 && net.is_some() && work.transitions == 0
            && work.warm_transitions == 0 && work.rollout_prior.is_none() && work.parent_paths.is_empty() => None,
        (Some("phase-design"), _) => return Err("phase-design needs --at, three tapes and a cold teacher without budget overrides".into()),
        (Some("teacher-coalescence"), ms @ (None | Some(200))) if at.is_some() && tapes == 3 && net.is_some() && work.transitions == 0
            && work.warm_transitions == 0 && work.rollout_prior.is_none() && work.parent_paths.is_empty() => ms,
        (Some("teacher-coalescence"), _) => return Err("teacher-coalescence needs --at, three tapes, a cold teacher, and optionally --lane-ms 200".into()),
        (Some("teacher-quartet"), ms @ (None | Some(200))) if net.is_some() && work.transitions == 0
            && work.warm_transitions == 0 && work.rollout_prior.is_none() => ms,
        (Some("teacher-quartet"), _) => return Err("teacher-quartet needs a cold teacher, no command budget, and optionally --lane-ms 200".into()),
        (Some("teacher-contrast"), None) if at.is_some() && net.is_some_and(|b| b.net.has_cascade()) && work.transitions == 0
            && work.warm_transitions == 0 && work.rollout_prior.is_none() && work.parent_paths.len() == usize::from(tapes) => None,
        (Some("teacher-contrast"), _) => return Err("teacher-contrast needs a bound compact teacher, an explicit root and one paid path id per tape, without other budgets".into()),
        (Some("policy-switch"), None) if at.is_some() && net.is_some_and(|b| b.net.has_cascade()) && work.transitions == 0
            && work.warm_transitions == 0 && work.rollout_prior.is_none() && work.parent_paths.len() == 2 * usize::from(tapes) => None,
        (Some("policy-switch"), Some(200)) if at.is_some() && net.is_some_and(|b| b.net.has_cascade()) && work.transitions == 0
            && work.warm_transitions == 0 && work.rollout_prior.is_none() && work.parent_paths.is_empty() => Some(200),
        (Some("policy-switch"), _) => return Err("policy-switch needs a bound teacher, --at, and either a full,narrow path pair per tape or --lane-ms 200 without paths".into()),
        (Some("routed-teacher"), Some(200)) if net.is_some_and(|b| b.net.has_cascade()) && work.transitions == 0
            && work.warm_transitions == 0 && work.rollout_prior.is_none() => Some(200),
        (Some("routed-teacher"), _) => return Err("routed-teacher needs a bound compact teacher, --lane-ms 200 and no command or warm budget".into()),
        (Some("option-frontier"), Some(200)) if at.is_some() && tapes == 3 && net.is_some()
            && work.warm_transitions == 0 && work.rollout_prior.is_none() && work.parent_paths.is_empty() => Some(200),
        (Some("option-frontier"), _) => return Err("option-frontier needs --at, --tapes 3, --nn-model and --lane-ms 200 on a cold root".into()),
        (Some("turn-calendar" | "turn-beam"), Some(200)) if net.is_some() && work.warm_transitions == 0 && work.rollout_prior.is_none() => Some(200),
        (Some(method @ ("turn-calendar" | "turn-beam")), _) => return Err(format!("{method} needs --lane-ms 200, --nn-model and a cold root; omit --transitions")),
        (Some("policy-space" | "readout-space" | "unique-space"), Some(200)) if net.is_some()
            && work.warm_transitions == 0 && work.rollout_prior.is_none() => Some(200),
        (Some("policy-space" | "readout-space" | "unique-space"), _) =>
            return Err("policy-space comparisons need --lane-ms 200, --nn-model and a cold root".into()),
        (Some("fortified-sweep"), Some(200)) if net.is_some() && work.warm_transitions == 0
            && work.rollout_prior.is_none() => Some(200),
        (Some("fortified-sweep"), _) => return Err("fortified-sweep needs --lane-ms 200, --nn-model and a cold root".into()),
        (Some("stranded-repair"), Some(stranded::LANE_MS)) if net.is_some()
            && work.warm_transitions == 0 && work.rollout_prior.is_none() => Some(stranded::LANE_MS),
        (Some("stranded-repair"), _) => return Err("stranded-repair needs --lane-ms 200, --nn-model and a cold root; omit --transitions".into()),
        (Some("separated-repair"), Some(400)) if work.transitions == 8192 && net.is_some()
            && work.warm_transitions == 0 && work.rollout_prior.is_none() => Some(400),
        (Some("separated-repair"), _) => return Err("separated-repair needs --lane-ms 400, 8192 repair commands, --nn-model and a cold root".into()),
        (Some("plateau-walk"), Some(ms)) if (48..=1500).contains(&ms) && net.is_some() && work.transitions > 0
            && work.warm_transitions == 0 && work.rollout_prior.is_none() => Some(ms),
        (Some("plateau-walk"), _) => return Err("plateau-walk needs --lane-ms 48..=1500, --nn-model, a repair budget and no warm input".into()),
        (Some("teacher-restarts-team"), Some(ms)) if (48..=1500).contains(&ms) && net.is_some()
            && work.warm_transitions == 0 && work.rollout_prior.is_none() => Some(ms),
        (Some("teacher-restarts-team"), _) => return Err("teacher-restarts-team needs --lane-ms 48..=1500, --nn-model and a cold root".into()),
        (Some("teacher-lane" | "corpus-lanes"), Some(ms)) if ms >= 48 && net.is_some() && work.warm_transitions == 0
            && (work.method == Some("corpus-lanes")) == work.rollout_prior.is_some() => Some(ms),
        (Some("teacher-lane" | "corpus-lanes"), _) => return Err("cold team comparison needs --lane-ms >= 48, --nn-model and no warm incumbent; only corpus-lanes takes --rollout-prior".into()),
        (_, Some(_)) => return Err("--lane-ms requires a timed comparison".into()),
        _ => None,
    };
    if tapes == 0 || (inventory.is_none() && lane_ms.is_none() && work.transitions == 0 && !matches!(work.method, Some("teacher-quartet" | "teacher-contrast" | "rank-quant" | "policy-switch" | "phase-design" | "teacher-coalescence"))) {
        return Err("need a positive budget and tape count".into());
    }
    let steps = replay["steps"].as_array().ok_or("need a public observation history")?;
    let tapes = if work.method == Some("tail-proof") { 1 } else { tapes };
    let mut tracked = ObsTracker::default();
    tracked.seed_tracker.online_hosted = true;
    let nn = net.map(|b| engine_core::search::NnGuidance { net: &b.net, vocab: &b.vocab,
        val_weight: default_nn_val_weight(), pol_weight: default_nn_pol_weight(), advisor: None, priority: None, prior: None });
    for (i, step) in steps.iter().enumerate() {
        let obs = &step["obs"];
        let legal = obs["legal"].as_array().filter(|v| !v.is_empty()).ok_or("missing public legal menu")?;
        tracked.observe(obs);
        if legal[0][0] != "select" {
            let (base, _, _) = hydrate_with_shadow(idx, obs, loadout, &tracked)?;
            tracked.sync_shadow(&base);
            sync_replay_tracker(idx, loadout, obs, &base, &mut tracked, true, |_| {});
            if at == Some(i) && legal.len() >= 3 && !tracked.seed_tracker.is_locked() {
                tracked.seed_tracker.finish_probe_audit(obs, Instant::now() + Duration::from_secs(8));
                if obs["status"].is_array() { tracked.seed_tracker.sync_public_gauges(&base, obs["v"] == "uiobs.v2"); }
            }
            if let Some(root) = tracked.seed_tracker.locked_engine.as_ref().filter(|_| at.is_none_or(|n| n == i)) {
                let codes = crate::seedlock::public_root_codes(root, obs, legal);
                if codes.len() >= 3 && public_guard::agrees_with_screen(root, obs) {
                    // Planner randomness, independent of the game RNG, problem and slot.
                    let stream = |j: u8| PUBLIC_TAPE_START ^ (1 + u32::from(j)).wrapping_mul(0x9e37_79b9);
                    if inventory.is_some() || matches!(work.method, Some("rule-sharing" | "guide-cross" | "time-neighbors" | "plateau-walk" | "separated-repair" | "stranded-repair"
                        | "turn-budget" | "payout-cut" | "elite-batch" | "signed-batch" | "rollout-style" | "draw-context" | "frozen-gradient" | "sampled-policy" | "elite-islands"
                        | "fortified-sweep" | "teacher-discrepancy" | "teacher-shortlist" | "teacher-margin" | "teacher-margin-control"
                        | "policy-space" | "readout-space" | "unique-space" | "consumable-card" | "prefix-value" | "turn-calendar" | "turn-beam" | "option-frontier" | "teacher-quartet" | "routed-teacher" | "teacher-contrast" | "rank-quant" | "policy-switch" | "phase-design" | "teacher-coalescence")) {
                        let menu = codes.iter().map(|&c| {
                            crate::seedlock::locked_code_to_obs_action(root, c, obs, legal)
                                .map(|action| serde_json::json!({"code":c,"action":action})).ok_or("missing public probe action")
                        }).collect::<Result<Vec<_>, _>>()?;
                        if let Some(input) = &inventory {
                            return input.measure(root, &codes, &replay["id"], i, &menu, tracked.seed_tracker.online_auto_deck_hold(), nn.as_ref().unwrap());
                        }
                        if work.method == Some("phase-design") {
                            use engine_core::search::route::work_probe::turn_calendar::design;
                            let samples = (0..tapes).map(|j| design::measure(root, &codes, stream(j),
                                tracked.seed_tracker.online_auto_deck_hold(), nn.as_ref().unwrap())).collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-phase-design.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"samples":samples}));
                        }
                        if work.method == Some("policy-switch") {
                            use engine_core::search::route::work_probe::quartet::switchback;
                            if lane_ms.is_some() {
                                let samples = (0..tapes).map(|j| switchback::clock::measure(root, &codes, stream(j), j,
                                    tracked.seed_tracker.online_auto_deck_hold(), nn.as_ref().unwrap())).collect::<R<Vec<_>>>()?;
                                return Ok(serde_json::json!({"schema":"route-policy-switch-clock.v1","id":replay["id"],"step":i,
                                    "turn":root.turn,"menu":menu,"laneMs":lane_ms,"samples":samples}));
                            }
                            let samples = work.parent_paths.chunks_exact(2).zip(0..tapes).map(|(ids, j)|
                                switchback::measure(root, &codes, stream(j), [ids[0], ids[1]],
                                    tracked.seed_tracker.online_auto_deck_hold(), nn.as_ref().unwrap())).collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-policy-switch.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"samples":samples}));
                        }
                        if work.method == Some("rank-quant") {
                            use engine_core::search::route::work_probe::quartet::rank_quant;
                            if lane_ms.is_some() {
                                let samples = (0..tapes).map(|j| rank_quant::clock::measure(root, &codes, stream(j), j,
                                    tracked.seed_tracker.online_auto_deck_hold(), nn.as_ref().unwrap())).collect::<R<Vec<_>>>()?;
                                return Ok(serde_json::json!({"schema":"route-rank-quant-clock.v1","id":replay["id"],
                                    "step":i,"turn":root.turn,"menu":menu,"laneMs":lane_ms,"samples":samples}));
                            }
                            let samples = (0..tapes).map(|j| rank_quant::measure(root, &codes, stream(j),
                                tracked.seed_tracker.online_auto_deck_hold(), nn.as_ref().unwrap())).collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-rank-quant.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"samples":samples}));
                        }
                        if work.method == Some("teacher-contrast") {
                            use engine_core::search::route::work_probe::quartet::contrast;
                            let samples = (0..tapes).map(|j| contrast::measure(root, &codes, stream(j), work.parent_paths[usize::from(j)],
                                tracked.seed_tracker.online_auto_deck_hold(), nn.as_ref().unwrap())).collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-teacher-contrast.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"replicas":2,"samples":samples}));
                        }
                        if work.method == Some("routed-teacher") {
                            use engine_core::search::route::work_probe::quartet::routed;
                            let samples = (0..tapes).map(|j| routed::measure(root, &codes, stream(j), j,
                                tracked.seed_tracker.online_auto_deck_hold(), nn.as_ref().unwrap())).collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-routed-teacher.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"laneMs":lane_ms,"samples":samples}));
                        }
                        if work.method == Some("teacher-coalescence") {
                            use engine_core::search::route::work_probe::quartet::{coalescence, PATHS};
                            if let Some(ms) = lane_ms {
                                let samples = (0..tapes).map(|j| coalescence::repair_clock::measure(root, &codes, stream(j), j,
                                    tracked.seed_tracker.online_auto_deck_hold(), nn.as_ref().unwrap())).collect::<R<Vec<_>>>()?;
                                return Ok(serde_json::json!({"schema":"route-teacher-coalescence-repair.v1","id":replay["id"],"step":i,
                                    "turn":root.turn,"menu":menu,"laneMs":ms,"pathsPerArm":PATHS,"samples":samples}));
                            }
                            let samples = (0..tapes).map(|j| coalescence::measure(root, &codes, stream(j), j,
                                tracked.seed_tracker.online_auto_deck_hold(), nn.as_ref().unwrap())).collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-teacher-coalescence.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"pathsPerArm":PATHS,"samples":samples}));
                        }
                        if work.method == Some("teacher-quartet") {
                            use engine_core::search::route::work_probe::quartet;
                            let samples = (0..tapes).map(|j| quartet::measure(root, &codes, stream(j), j,
                                tracked.seed_tracker.online_auto_deck_hold(), nn.as_ref().unwrap(), lane_ms.is_some())).collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-teacher-quartet.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"laneMs":lane_ms,"pathsPerArm":lane_ms.is_none().then_some(quartet::PATHS),"samples":samples}));
                        }
                        if let Some(method @ ("turn-beam" | "option-frontier")) = work.method {
                            use engine_core::search::route::work_probe::turn_beam;
                            let frontier = method == "option-frontier";
                            let samples = (0..tapes).map(|j| turn_beam::measure(root, &codes, stream(j), j,
                                tracked.seed_tracker.online_auto_deck_hold(), nn.as_ref().unwrap(), frontier)).collect::<R<Vec<_>>>()?;
                            let schema = if frontier { "route-option-frontier.v1" } else { "route-turn-beam.v1" };
                            return Ok(serde_json::json!({"schema":schema,"id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"laneMs":turn_beam::LANE_MS,"samples":samples}));
                        }
                        if work.method == Some("turn-calendar") {
                            use engine_core::search::route::work_probe::turn_calendar;
                            let samples = (0..tapes).map(|j| turn_calendar::measure(root, &codes, stream(j), j,
                                tracked.seed_tracker.online_auto_deck_hold(), nn.as_ref().unwrap())).collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-turn-calendar.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"laneMs":turn_calendar::LANE_MS,"samples":samples}));
                        }
                        if let Some(family @ ("policy-space" | "readout-space" | "unique-space")) = work.method {
                            use engine_core::search::route::work_probe::policy_space;
                            let samples = (0..tapes).map(|j| policy_space::measure(root, &codes, stream(j), j,
                                tracked.seed_tracker.online_auto_deck_hold(), nn.as_ref().unwrap(),
                                family != "unique-space", family != "readout-space")).collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-policy-space.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"laneMs":policy_space::LANE_MS,"samples":samples}));
                        }
                        if work.method == Some("payout-cut") {
                            use engine_core::search::route::work_probe::payout;
                            if work.warm_transitions != 0 || work.rollout_prior.is_some() { return Err("payout-cut supplies its own warm route".into()); }
                            let g = nn.as_ref().ok_or("payout-cut needs --nn-model")?;
                            let samples = (0..tapes).map(|j| payout::measure(root, &codes, stream(j), j,
                                tracked.seed_tracker.online_auto_deck_hold(), g)).collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-payout-cut.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"pilotMs":payout::PILOT_MS,"laneMs":payout::LANE_MS,"samples":samples}));
                        }
                        if work.method == Some("turn-budget") {
                            if work.warm_transitions != 0 || work.rollout_prior.is_some() { return Err("turn-budget starts without an incumbent or auxiliary prior".into()); }
                            let g = nn.as_ref().ok_or("turn-budget needs --nn-model")?;
                            let samples = (0..tapes).map(|j| engine_core::search::route::work_probe::turn_budget::measure(
                                root, &codes, stream(j), j % 2 != 0, tracked.seed_tracker.online_auto_deck_hold(), g))
                                .collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-turn-budget.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"samples":samples}));
                        }
                        if work.method == Some("stranded-repair") {
                            let samples = (0..tapes).map(|j| stranded::measure(root, &codes, stream(j), j,
                                tracked.seed_tracker.online_auto_deck_hold(), nn.as_ref().unwrap())).collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-stranded-repair.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"pilotMs":stranded::PILOT_MS,"laneMs":stranded::LANE_MS,
                                "pilotThreads":engine_core::search::route::work_probe::team::THREADS,"laneThreads":1,"samples":samples}));
                        }
                        if work.method == Some("separated-repair") {
                            let ms = lane_ms.unwrap();
                            let samples = (0..tapes).map(|j| engine_core::search::route::work_probe::separated::measure(
                                root, &codes, ms, work.transitions, stream(j), j % 2 != 0, tracked.seed_tracker.online_auto_deck_hold(),
                                nn.as_ref().unwrap())).collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-separated-repair.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"pilotMs":ms,"transitionLimit":work.transitions,"samples":samples}));
                        }
                        if work.method == Some("teacher-discrepancy") {
                            let ms = lane_ms.unwrap();
                            let g = nn.as_ref().unwrap();
                            let samples = (0..tapes).map(|j| engine_core::search::route::work_probe::teacher_discrepancy::measure(
                                root, &codes, ms, stream(j), j, tracked.seed_tracker.online_auto_deck_hold(), g,
                            )).collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-teacher-discrepancy.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"laneMs":ms,"samples":samples}));
                        }
                        if work.method == Some("fortified-sweep") {
                            let ms = lane_ms.unwrap();
                            let g = nn.as_ref().unwrap();
                            let samples = (0..tapes).map(|j| engine_core::search::route::work_probe::fortified::measure(
                                root, &codes, ms, stream(j), j, tracked.seed_tracker.online_auto_deck_hold(), g))
                                .collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-fortified-sweep.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"laneMs":ms,"samples":samples}));
                        }
                        if matches!(work.method, Some("teacher-margin" | "teacher-margin-control")) {
                            if work.warm_transitions != 0 || work.rollout_prior.is_some() { return Err("teacher-margin needs a cold public root without an auxiliary prior".into()); }
                            let g = nn.as_ref().ok_or("teacher-margin needs --nn-model")?;
                            let conditional = work.method == Some("teacher-margin");
                            let samples = (0..tapes).map(|j| engine_core::search::route::work_probe::margin::measure(
                                root, &codes, work.transitions, stream(j), tracked.seed_tracker.online_auto_deck_hold(), g, conditional))
                                .collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-teacher-margin.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"conditional":conditional,"transitionLimit":work.transitions,"samples":samples}));
                        }
                        if work.method == Some("teacher-shortlist") {
                            if work.warm_transitions != 0 { return Err("teacher-shortlist needs a cold public root".into()); }
                            let g = nn.as_ref().ok_or("teacher-shortlist needs --nn-model")?;
                            let samples = (0..tapes).map(|j| engine_core::search::route::work_probe::shortlist::measure(
                                root, &codes, work.transitions, stream(j), j % 2 != 0, tracked.seed_tracker.online_auto_deck_hold(), g))
                                .collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-teacher-shortlist.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"transitionLimit":work.transitions,"samples":samples}));
                        }
                        if work.method == Some("elite-islands") {
                            let ms = lane_ms.unwrap();
                            let samples = (0..tapes).map(|j| engine_core::search::route::work_probe::islands::measure(
                                root, &codes, ms, stream(j), j % 2 != 0, tracked.seed_tracker.online_auto_deck_hold(),
                                nn.as_ref().unwrap())).collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-elite-islands.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"threads":16,"budgetMs":ms,"samples":samples}));
                        }
                        if work.method == Some("plateau-walk") {
                            let ms = lane_ms.unwrap();
                            let samples = (0..tapes).map(|j| engine_core::search::route::work_probe::plateau::measure(
                                root, &codes, ms, work.transitions, stream(j), j % 2 != 0, tracked.seed_tracker.online_auto_deck_hold(),
                                nn.as_ref().unwrap())).collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-plateau.v1","id":replay["id"],"step":i,"turn":root.turn,
                                "menu":menu,"pilotMs":ms,"transitionLimit":work.transitions,"samples":samples}));
                        }
                        if nn.is_some() { return Err("these comparisons use ordinary NRPA without a teacher".into()); }
                        if work.method == Some("signed-batch") {
                            if work.warm_transitions != 0 || work.rollout_prior.is_some() { return Err("signed-batch needs a cold root without priors".into()); }
                            let samples = (0..tapes).map(|j| engine_core::search::route::work_probe::signed_batch::measure(
                                root, &codes, work.transitions, stream(j), j, tracked.seed_tracker.online_auto_deck_hold())).collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-signed-batch.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"transitionLimit":work.transitions,"samples":samples}));
                        }
                        if work.method == Some("prefix-value") {
                            if tapes != 2 || work.transitions != 8192 || work.warm_transitions != 0 || work.rollout_prior.is_some() {
                                return Err("prefix-value needs --tapes 2, 8192 collection commands, a cold root and no rollout prior".into());
                            }
                            let samples = (0..tapes).map(|j| engine_core::search::route::work_probe::prefix_value::measure(
                                root, &codes, work.transitions, stream(j), tracked.seed_tracker.online_auto_deck_hold()))
                                .collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-prefix-value.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"transitionLimit":work.transitions,"samples":samples}));
                        }
                        if work.method == Some("consumable-card") {
                            if work.warm_transitions != 0 || work.rollout_prior.is_some() { return Err("consumable-card needs a cold ordinary policy".into()); }
                            let samples = (0..tapes).map(|j| engine_core::search::route::work_probe::consumable_card::measure(
                                root, &codes, work.transitions, stream(j), j, tracked.seed_tracker.online_auto_deck_hold()))
                                .collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"consumable-card.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"transitionLimit":work.transitions,"samples":samples}));
                        }
                        if work.method == Some("draw-context") {
                            if lane_ms.is_some() || work.warm_transitions != 0 || work.rollout_prior.is_some() {
                                return Err("draw-context starts with an empty policy and a fixed command budget".into());
                            }
                            let samples = (0..tapes).map(|j| engine_core::search::route::work_probe::draw_context::measure(
                                root, &codes, work.transitions, stream(j), j, tracked.seed_tracker.online_auto_deck_hold()))
                                .collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-draw-context.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"transitionLimit":work.transitions,"samples":samples}));
                        }
                        if work.method == Some("frozen-gradient") {
                            if work.warm_transitions != 0 || work.rollout_prior.is_some() { return Err("frozen-gradient needs a cold ordinary policy".into()); }
                            let samples = (0..tapes).map(|j| engine_core::search::route::work_probe::frozen_gradient::measure(
                                root, &codes, work.transitions, stream(j), j, tracked.seed_tracker.online_auto_deck_hold()))
                                .collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-frozen-gradient.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"transitionLimit":work.transitions,"samples":samples}));
                        }
                        if work.method == Some("elite-batch") {
                            if work.warm_transitions != 0 || work.rollout_prior.is_some() {
                                return Err("elite-batch needs a cold public root without an auxiliary prior".into());
                            }
                            let samples = (0..tapes).map(|j| engine_core::search::route::work_probe::elite_batch::measure(
                                root, &codes, work.transitions, stream(j), j % 2 != 0, tracked.seed_tracker.online_auto_deck_hold()))
                                .collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-elite-batch.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"transitionLimit":work.transitions,"samples":samples}));
                        }
                        if work.method == Some("rollout-style") {
                            if nn.is_some() || work.warm_transitions != 0 || work.rollout_prior.is_some() {
                                return Err("rollout-style compares two cold samplers without a teacher or auxiliary prior".into());
                            }
                            let samples = (0..tapes).map(|j| engine_core::search::route::work_probe::rollout_style::measure(
                                root,&codes,work.transitions,stream(j),j % 2 != 0,tracked.seed_tracker.online_auto_deck_hold())).collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-rollout-style.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"transitionLimit":work.transitions,"samples":samples}));
                        }
                        if work.method == Some("sampled-policy") {
                            if work.warm_transitions != 0 || work.rollout_prior.is_some() { return Err("sampled-policy supplies its own pilot".into()); }
                            let samples = (0..tapes).map(|j| engine_core::search::route::work_probe::sampled_policy::measure(
                                root, &codes, work.transitions, stream(j), j % 2 != 0, tracked.seed_tracker.online_auto_deck_hold()))
                                .collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-sampled-policy.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"transitionLimit":work.transitions,"samples":samples}));
                        }
                        if work.method == Some("time-neighbors") {
                            if work.warm_transitions != 0 { return Err("time-neighbors needs a cold root".into()); }
                            let samples = (0..tapes).map(|j| engine_core::search::route::work_probe::neighbors::measure(
                                root, &codes, work.transitions, stream(j), j % 2 != 0,
                                tracked.seed_tracker.online_auto_deck_hold())).collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-time-neighbors.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"transitionLimit":work.transitions,"samples":samples}));
                        }
                        if work.method == Some("guide-cross") {
                            let samples = (0..tapes).map(|j| engine_core::search::route::work_probe::crossover::measure(
                                root, &codes, work.warm_transitions, work.transitions, stream(j), j % 2 != 0,
                                tracked.seed_tracker.online_auto_deck_hold())).collect::<R<Vec<_>>>()?;
                            return Ok(serde_json::json!({"schema":"route-guide-cross.v1","id":replay["id"],"step":i,
                                "turn":root.turn,"menu":menu,"warmTransitions":work.warm_transitions,
                                "repairTransitions":work.transitions,"samples":samples}));
                        }
                        if work.warm_transitions != 0 { return Err("rule-sharing uses cold ordinary NRPA".into()); }
                        let report = engine_core::search::route::work_probe::sharing::measure(root, &codes,
                            work.sharing_pack.ok_or("missing rule-sharing pack")?, work.transitions, (0..tapes).map(stream),
                            tracked.seed_tracker.online_auto_deck_hold())?;
                        return Ok(serde_json::json!({"schema":"route-rule-sharing.v1","id":replay["id"],"step":i,
                            "turn":root.turn,"menu":menu,"transitionLimitPerLane":work.transitions,"report":report}));
                    }
                    if work.method == Some("step-profile") {
                        if nn.is_some() || work.warm_transitions != 0 { return Err("step-profile measures cold ordinary NRPA without a teacher".into()); }
                        let mut rows = Vec::with_capacity(usize::from(tapes));
                        for j in 0..tapes {
                            let sample = engine_core::search::route::work_probe::profile::measure(root, &codes, work.transitions,
                                stream(j), j % 2 != 0, tracked.seed_tracker.online_auto_deck_hold())?;
                            let action = crate::seedlock::locked_code_to_obs_action(root, sample.first, obs, legal)
                                .ok_or("profiled first move is absent on the wire")?;
                            let mut row = serde_json::to_value(sample).map_err(|e| e.to_string())?;
                            row["tape"] = j.into();
                            row["action"] = action;
                            rows.push(row);
                        }
                        return Ok(serde_json::json!({"schema":"route-step-profile.v1","id":replay["id"],"step":i,
                            "turn":root.turn,"legal":codes.len(),"transitionLimit":work.transitions,"samples":rows}));
                    }
                    if let Some(ms) = lane_ms {
                        use engine_core::search::route::work_probe::team;
                        use engine_core::search::route::ColdLanes;
                        let early = work.method == Some("early-team");
                        let restarts = work.method == Some("teacher-restarts-team");
                        let single = early || work.method == Some("base-team");
                        let fortified = work.method == Some("fortified-team");
                        let count = if fortified { 3 } else if single { 1 } else { 2 };
                        let mut rows = Vec::with_capacity(count * usize::from(tapes));
                        for j in 0..tapes {
                            let mut order = [ColdLanes::Base; 3];
                            if fortified {
                                order = [ColdLanes::Base, ColdLanes::EarlyRepair, ColdLanes::Fortified];
                                order.rotate_left(usize::from(j % 3));
                            } else if single {
                                if early { order[0] = ColdLanes::EarlyRepair; }
                            } else {
                                order[1] = if restarts { ColdLanes::TeacherRestarts } else {
                                    work.rollout_prior.map_or(ColdLanes::ExtraTeacher, ColdLanes::Corpus)
                                };
                                if j % 2 != 0 { order.swap(0, 1); }
                            }
                            for &cold in &order[..count] {
                                let sample = team::measure(root, &codes, ms, stream(j), cold,
                                    tracked.seed_tracker.online_auto_deck_hold(), nn.as_ref().unwrap(), single)?;
                                let action = crate::seedlock::locked_code_to_obs_action(root, sample.first, obs, legal)
                                    .ok_or("verified team route has no public first action")?;
                                let mut row = serde_json::to_value(sample).map_err(|e| e.to_string())?;
                                row["action"] = action;
                                row["tape"] = j.into();
                                if restarts { row["teacherRestarts"] = matches!(cold, ColdLanes::TeacherRestarts).into(); }
                                if fortified {
                                    row["coldArm"] = match cold { ColdLanes::Fortified => "fortified", ColdLanes::EarlyRepair => "early", _ => "base" }.into();
                                }
                                rows.push(row);
                            }
                        }
                        let schema = if fortified { "route-fortified-team.v1" } else { "route-team.v1" };
                        return Ok(serde_json::json!({"schema":schema,"id":replay["id"],"step":i,"turn":root.turn,
                            "remainingTurns":root.limit_turn-root.turn,"legal":codes.len(),"budgetMs":ms,"threads":team::THREADS,
                            "level":team::LEVEL,"inner":team::INNER,"samples":rows}));
                    }
                    if work.method == Some("child-value") {
                        if work.warm_transitions != 0 || tapes != 1 { return Err("child-value needs one cold deterministic forecast (--tapes 1)".into()); }
                        let begin = Instant::now();
                        let values = engine_core::search::route::work_probe::passive::child_values(root, &codes, work.transitions,
                            tracked.seed_tracker.online_auto_deck_hold(), nn.as_ref().ok_or("child-value needs --nn-model")?)?;
                        let ms = begin.elapsed().as_secs_f64() * 1000.0;
                        let mut arms = Vec::with_capacity(values.len());
                        for v in values {
                            let action = crate::seedlock::locked_code_to_obs_action(root, v.action, obs, legal).ok_or("child forecast missing on the wire")?;
                            arms.push(serde_json::json!({"action":action,"immediate":v.immediate,"terminal":v.terminal,"logValue":v.log_value}));
                        }
                        return Ok(serde_json::json!({"schema":"route-child-value.v1","id":replay["id"],"step":i,"turn":root.turn,
                            "forecastMs":ms,"commands":arms.len(),"arms":arms}));
                    }
                    if work.method == Some("passive-market") {
                        if work.warm_transitions != 0 { return Err("passive-market needs cold reference searches".into()); }
                        let market = engine_core::search::route::work_probe::passive::evaluate(root, &codes, work.transitions,
                            (0..tapes).map(stream), tracked.seed_tracker.online_auto_deck_hold(), nn.as_ref().ok_or("passive-market needs --nn-model")?)?;
                        let mut arms = Vec::with_capacity(market.arms.len());
                        for a in market.arms {
                            let action = crate::seedlock::locked_code_to_obs_action(root, a.action, obs, legal).ok_or("candidate missing on the wire")?;
                            arms.push(serde_json::json!({"action":action,"teacher":a.teacher,"immediate":a.immediate,"passive":a.passive,
                                "previewCommands":a.preview_commands,"references":a.references}));
                        }
                        return Ok(serde_json::json!({"schema":"route-passive.v1","id":replay["id"],"step":i,"turn":root.turn,
                            "transitionLimit":work.transitions,"discoveryWork":market.discovery_work,"discoveryMs":market.discovery_ms,
                            "teacherMs":market.teacher_ms,"referenceCapPerArm":market.reference_cap,"arms":arms}));
                    }
                    let n = match work.method {
                        Some("prefix-reuse") => 4, Some("branch-credit" | "choice-budget" | "prefix-teacher") => 3,
                        Some("suffix-prior" | "last-credit" | "corpus-prior") => 2, Some("leaf-audit") => 12, Some(_) => 1,
                        None if work.warm_transitions != 0 => 2, None if nn.is_some() => 3, None => 4,
                    };
                    let mut rows = Vec::with_capacity(usize::from(tapes) * n);
                    for j in 0..tapes {
                        let tape = stream(j);
                        let samples = engine_core::search::route::work_probe::compare(root, &codes, work, tape, j,
                            tracked.seed_tracker.online_auto_deck_hold(), nn.as_ref())?;
                        for s in samples {
                            let action = s.first.map(|a| crate::seedlock::locked_code_to_obs_action(root, a, obs, legal)
                                .ok_or("validated first move is absent on the wire")).transpose()?;
                            let mut row = serde_json::json!({"method":s.method,"tape":j,"score":s.score,"action":action,
                                "transitions":s.transitions,"rollouts":s.rollouts,"verifyCommands":s.verify_commands,"searchMs":s.search_ms});
                            if let Some(proven) = s.exhaustive { row["exhaustive"] = proven.into(); }
                            if let Some(n) = s.branch_comparisons { row["branchComparisons"] = n.into(); }
                            if let Some((hits, nodes, barriers)) = s.prefix_reuse {
                                row["prefixReuse"] = serde_json::json!({"hits":hits,"nodes":nodes,"barriers":barriers});
                            }
                            if let Some((menus, draws, ms)) = s.exact_teacher {
                                row["exactTeacher"] = serde_json::json!({"menus":menus,"draws":draws,"ms":ms});
                            }
                            if let Some(work) = s.refund { row["refund"] = serde_json::json!(work); }
                            if let Some((menus, ms)) = s.suffix_fit { row["suffixFit"] = serde_json::json!({"menus":menus,"extraMs":ms}); }
                            if let Some(l) = s.leaf {
                                row["leaf"] = serde_json::json!({"index":l.index,"originalScore":l.original,"pivot":l.pivot,
                                    "tailSteps":l.tail_steps,"tailVerify":l.tail_verify,"tailReplayed":l.replayed});
                            }
                            if let Some(w) = s.setup {
                                row["setup"] = serde_json::json!({"score":w.score, "transitions":w.transitions,
                                    "verifyCommands":w.verify_commands, "ms":w.ms});
                            }
                            if let Some(c) = s.credit {
                                row["credit"] = serde_json::json!({"menus":c.menus,"pilotSteps":c.pilot_steps,"pilotScore":c.pilot_score});
                            }
                            rows.push(row);
                        }
                    }
                    return Ok(serde_json::json!({"schema":"route-work.v1","id":replay["id"],"step":i,"turn":root.turn,
                        "legal":codes.len(),"startingScore":root.score_of(),"transitionLimit":work.transitions,"samples":rows}));
                }
            }
        }
        if at == Some(i) { return Err(format!("step {i} has no certified three-action root")); }
        if tracked.seed_tracker.failed { return Err(format!("public evidence contradicted the tracker at step {i}")); }
        let act = &step["action"];
        if !legal.contains(act) { return Err(format!("missing or illegal historical command at step {i}")); }
        tracked.record_action(obs, act);
    }
    Err("no eligible certified root in the supplied history".into())
}

fn finite_model(b: &Engine) -> Vec<[i32; 2]> {
    let mut v: Vec<_> = b.statuses.iter().filter(|s| s.is_kind("lessonParameterMultiple") && (1..900).contains(&s.turns()))
        .map(|s| [s.value(),s.turns()]).collect();
    v.sort_unstable(); v
}

fn finite_wire(obs: &Value) -> Option<Vec<Value>> {
    let mut finite = Vec::new();
    for row in obs["pcount"].as_array()? {
        let [key, value, uses, turns] = row.as_array()?.as_slice() else { return None };
        key.as_str()?; value.as_i64()?; uses.as_i64()?;
        if turns.as_i64()? > 0 { finite.push(row.clone()); }
    }
    Some(finite)
}

// Offline counterfactual, never a Select answer. Run the engine's own automatic
// drink resolution from the untouched *public* parent, before inspecting the
// next screen. Keep the strict interface error even if this forecast matches.
fn unprompted_drink(parent: &Engine, code: i32, next: Option<&Value>) -> Option<Value> {
    let mut trial = parent.clone();
    trial.step(code).ok()?;
    if !trial.unsupported.is_empty() { return None; }
    let hold: Vec<_> = trial.pools.hold.iter().map(|&h| {
        let c = trial.card_at(h); (c.id(),c.upgrade_count())
    }).collect();
    let matches = next.map(|obs| public_guard::agrees_with_screen(&trial,obs)
        && [("score",trial.score_of()),("stamina",trial.stamina),("block",trial.block),("plays",trial.play_count)]
            .iter().all(|&(name,v)| obs["num"][name].as_i64() == Some(i64::from(v)))
        && [("hold",&trial.pools.hold),("deck",&trial.pools.deck),("grave",&trial.pools.grave),("lost",&trial.pools.lost)]
            .iter().all(|&(name,pile)| obs[name].as_array().is_some_and(|visible| public_guard::same_faces(visible,pile.iter().map(|&h| {
                let c=trial.card_at(h); (c.id(),c.upgrade_count())
            })))));
    Some(serde_json::json!({"score":trial.score_of(),"stamina":trial.stamina,"block":trial.block,
        "holdFaces":hold,"nextFacePoolsAndCountersMatch":matches}))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReplayModel { Legacy, Fast, Screen }

fn check_impl(idx: &BenchMasterIndex, loadout: &Value, replay: &Value, mode: ReplayModel) -> R<Value> {
    let screen = mode == ReplayModel::Screen;
    let steps = replay["steps"].as_array().filter(|v| !v.is_empty()).ok_or("need a full replay with steps, not a route summary")?;
    let mut tracked = ObsTracker::default();
    tracked.seed_tracker.online_hosted = !screen;
    tracked.public_guard.public_parent = screen;
    let mut rows = Vec::new();
    let mut i = 0;
    while i < steps.len() {
        let s = &steps[i];
        let obs = &s["obs"];
        let act = &s["action"];
        if !obs.is_object() || act[0].as_str().is_none_or(|op| op == "select") {
            return Err(format!("step {i}: missing observation or parent action"));
        }
        tracked.observe(obs);
        if screen {
            tracked.grant_ages.observe(obs);
            tracked.power_history.observe(obs);
        }
        let (mut base, _, _) = hydrate_with_shadow(idx, obs, loadout, &tracked)?;
        let rebound = screen && tracked.apply_revealed_choice(&mut base, obs);
        let encores = if screen { tracked.bind_public_encores(&mut base) } else { 0 };
        let pre_repeat = if screen && finite_wire(obs).is_some_and(|r| !r.is_empty()) {
            Some(base.statuses.iter().filter(|st| st.is_kind("effectPlayCountBuff")).cloned().collect::<Vec<_>>())
        } else { None };
        let charges = if screen { idx.visible_charges.apply(&mut base, obs, tracked.shadow_engine.as_ref()) } else { 0 };
        let repeats = if charges != 0 { finite_repeats(&base) } else { 0 };
        let prior_power = base.full_power_point_sum;
        let power_floor = if screen { tracked.power_history.apply(&mut base, obs) } else { 0 };
        tracked.sync_shadow(&base);
        let before_timers = if screen && visible_timers::reconcile(&mut base, obs, &idx.visible_timers) {
            tracked.shadow_engine.replace(base.clone())
        } else { None };
        // Both forecasts see precisely the same hydrated board, visible timers
        // and own command. Only the date of the witnessed finite grant differs.
        let before_grant = (screen && tracked.grant_ages.active()).then(|| base.clone());
        let grants = if screen { tracked.grant_ages.apply(&mut base) } else { 0 };
        if grants != 0 { tracked.sync_shadow(&base); }
        let mut prior_gauges = None;
        let hosted_clock = obs["v"] == "uiobs.v2";
        let gauge_changed = !screen && sync_replay_tracker(idx, loadout, obs, &base, &mut tracked,
            mode == ReplayModel::Fast, |e| prior_gauges = Some(wire_gauges(e, hosted_clock)));
        // Diagnose the same replay-valid proposals available to live play. Do not
        // promote a price-only world or feed a recorded future action to the search.
        let mut proposals = if mode == ReplayModel::Fast && !tracked.seed_tracker.is_locked() {
            tracked.seed_tracker.public_worlds(&base, 16, PUBLIC_TAPE_START.wrapping_add(i as u32),
                Instant::now() + Duration::from_millis(100))
        } else { Vec::new() };
        let priced = proposals.len();
        let mut public_probe = Some(base);
        let (mut model, source) = match &tracked.seed_tracker.locked_engine {
            Some(e) => (e.clone(), if tracked.seed_tracker.reanchor_count == 0 { "locked" } else { "reanchored" }),
            None if priced == 1 && tracked.seed_tracker.can_price_witness(&proposals[0], 0) =>
                (proposals.pop().unwrap(), "price-witness"),
            None => (public_probe.take().unwrap(), if screen { "screen-unordered" }
                else if mode == ReplayModel::Fast && tracked.seed_tracker.failed { "retired" } else { "public-unordered" }),
        };
        let code = crate::seedlock::obs_action_to_engine_code(&model, obs, act)
            .ok_or_else(|| format!("step {i}: cannot map {act}"))?;
        let mut end = i + 1;
        let mut choices = Vec::new();
        while end < steps.len() && steps[end]["action"][0] == "select" {
            choices.push(serde_json::from_value(steps[end]["action"][1].clone()).map_err(|e| format!("step {end}: {e}"))?);
            end += 1;
        }
        let mut row = serde_json::json!({"i": i, "turn": obs["exam"]["turn"], "action": act, "source": source});
        if mode == ReplayModel::Fast { row["pricedWorlds"] = priced.into(); }
        if mode == ReplayModel::Fast && source == "locked" {
            // Compare even plays the original agent did not send. Predicate
            // errors are unknown, never a negative vote or a tracker input.
            let mut trial = model.clone();
            let admits: Vec<_> = (0..trial.pools.hand.len()).map(|slot| trial.can_play_card(slot).ok()).collect();
            row["nativeHandPlayable"] = admits.into();
        }
        if gauge_changed { row["publicGaugesCorrected"] = true.into(); }
        if let Some(prior) = prior_gauges {
            let current = wire_gauges(&model, hosted_clock);
            let deltas: serde_json::Map<_, _> = WIRE_GAUGES.iter().zip(prior).zip(current)
                .filter_map(|((&name, a), b)| (a != b).then(|| (name.to_owned(), serde_json::json!([a,b])))).collect();
            if !deltas.is_empty() { row["publicGaugeChanges"] = Value::Object(deltas); }
        }
        if charges != 0 { row["visibleChargeRows"] = charges.into(); }
        if power_floor > 0 {
            row["publicPowerSum"] = serde_json::json!([prior_power, model.full_power_point_sum]);
            let mut raw = model.clone();
            raw.full_power_point_sum = prior_power;
            if raw.step_with_selects(code, choices.clone()).is_ok() { row["beforePowerScore"] = raw.score_of().into(); }
        }
        let old_repeat = pre_repeat.filter(|_| repeats != 0).and_then(|previous| {
            row["publicFiniteRepeats"] = repeats.into();
            let mut raw = model.clone();
            raw.statuses.retain(|st| !st.is_kind("effectPlayCountBuff"));
            for st in previous { raw.statuses.push(st); }
            raw.step_with_selects(code, choices.clone()).ok()?;
            row["beforeRepeatScore"] = raw.score_of().into();
            // The forecast is for the AFTER screen, including when the command ended a turn.
            let next_obs = &steps.get(end)?["obs"];
            Some((visible_charges::finite_forecast(&raw, next_obs)?, raw.score_of()))
        });
        if encores != 0 { row["boundEncores"] = encores.into(); }
        if rebound { row["pastHoldResolved"] = Value::Bool(true); }
        if grants != 0 { row["witnessedGrantAges"] = grants.into(); }
        let old_grant = before_grant.filter(|_| grants != 0).and_then(|mut raw| {
            raw.step_with_selects(code,choices.clone()).ok()?;
            Some((finite_model(&raw),raw.score_of()))
        });
        let after = &steps[end - 1]["result"]["after"];
        if let Some(mut raw) = before_timers {
            row["timerCounts"] = serde_json::json!([raw.scheduled.len(), model.scheduled.len()]);
            if raw.step_with_selects(code, choices.clone()).is_ok() { row["beforeTimerScore"] = raw.score_of().into(); }
        }
        if let Some(mut public) = public_probe {
            // Compare with a fresh public-state reconstruction. Its deck is unordered:
            // this is useful for scoring a final conversion, not for attributing a draw.
            let mut status_drift = serde_json::Map::new();
            if let Some(states) = obs["status"].as_array() {
                for st in states {
                    let Some(name) = st[0].as_str() else { continue; };
                    let Some(spec) = status_spec(name) else { continue; };
                    let total = |e: &Engine| if spec.duration_kind {
                        scalar_clock::turns(e, spec.kind, hosted_clock)
                    } else if spec.kind == "zeal" {
                        e.status_value("zeal") + e.gimmick_zeal
                    } else {
                        e.status_value(spec.kind)
                    };
                    let (a, b) = (total(&model), total(&public));
                    if a != b { status_drift.insert(name.to_owned(), serde_json::json!([a, b])); }
                }
            }
            if !status_drift.is_empty() { row["rootStatusDrift"] = Value::Object(status_drift); }
            // One-step counterfactual on the *same* locked board, not the unordered public
            // reconstruction. Keep tracking the original command history for comparable rows.
            if let Some(raw) = tracked.seed_tracker.locked_engine.as_ref() {
                if obs["status"].is_array() && crate::seedlock::correct_public_gauges(&mut model, &public, hosted_clock) {
                    match model.step_with_selects(code, choices.clone()) {
                        Ok(_) => row["gaugeSyncedScore"] = model.score_of().into(),
                        Err(e) => row["gaugeSyncError"] = Value::String(e),
                    }
                    model.clone_from(raw);
                }
            }
            if let Some(pc) = crate::seedlock::obs_action_to_engine_code(&public, obs, act) {
                if public.step_with_selects(pc, choices.clone()).is_ok() {
                    row["publicOnlyScore"] = public.score_of().into();
                }
            }
        }
        // A hydrated unordered board has synthetic card handles, not the
        // loadout's physical tie breakers. Forecast silent holds only from
        // replay-valid boards, without looking at the following observation.
        let outcome = if choices.is_empty() && matches!(source, "locked" | "price-witness") {
            if let Some(n) = tracked.seed_tracker.online_auto_deck_hold() {
                engine_core::search::replay_hosted_command(&mut model, code, n, None).map(|used| {
                    if used.ranked_hold { row["hostedImplicitHold"] = true.into(); }
                    if used.forced { row["hostedForcedSelect"] = true.into(); }
                })
            } else { model.step_with_selects(code, choices) }
        } else { model.step_with_selects(code, choices) };
        if let Err(e) = outcome {
            if screen && end == i+1 && code < -1 && e.starts_with("SELECT_REQUIRED ") {
                if let Some(forecast) = tracked.shadow_engine.as_ref()
                    .and_then(|p| unprompted_drink(p,code,steps.get(end).map(|s| &s["obs"]))) {
                    row["nativeUnpromptedDrink"] = forecast;
                }
            }
            row["error"] = Value::String(e);
        } else {
            let certified = mode == ReplayModel::Fast && matches!(source, "locked" | "price-witness");
            if screen || certified {
                // A screen-only forecast is explicitly labelled as such; neither
                // forecast may read or be corrected with the subsequent observation.
                row["nextPublicGauges"] = WIRE_GAUGES.iter().zip(wire_gauges(&model, hosted_clock))
                    .map(|(&name,v)| (name.to_owned(), Value::from(v))).collect::<serde_json::Map<_,_>>().into();
            }
            if certified {
                if let Some(next) = steps.get(end) {
                    if let Some(diff) = crate::seedlock::public_face_difference(&model, &next["obs"]) {
                        row["nextFaceDifference"] = diff;
                    }
                }
            }
            if screen {
                if let Some(next) = steps.get(end) {
                    let obs = &next["obs"];
                    let matched = public_guard::agrees_with_screen(&model, obs);
                    row["nextScreenAgrees"] = matched.into();
                    if !matched {
                        let hand = obs["hand"].as_array().is_some_and(|h| public_guard::same_faces(h,model.pools.hand.iter().map(|&c| {
                            let face=model.card_at(c); (face.id(),face.upgrade_count())
                        })));
                        row["nextScreenEvidence"] = serde_json::json!({"handFacesMatch":hand,
                            "turn":[model.turn,obs["exam"]["turn"]],"deckCount":[model.pools.deck.len(),obs["deck"].as_array().map(Vec::len)]});
                    }
                    if let Some((old, score)) = &old_repeat {
                        if let (Some(forecast), Some(actual)) = (visible_charges::finite_forecast(&model, &next["obs"]), finite_wire(&next["obs"])) {
                            row["finiteRepeatForecast"] = serde_json::json!({"before":old, "after":forecast, "observed":actual,
                                "beforeScore":score, "changedTurn":model.turn != obs["exam"]["turn"].as_i64().unwrap_or(0) as i32});
                        }
                    }
                    if let Some((old,old_score)) = &old_grant {
                        if let Some(observed) = visible_grants::finite_screen(&next["obs"]) {
                            row["finiteGrantForecast"] = serde_json::json!({"before":old,"after":finite_model(&model),
                                "observed":observed,"beforeScore":old_score,"changedTurn":model.turn != obs["exam"]["turn"].as_i64().unwrap_or(0) as i32});
                        }
                    }
                }
            }
            for (name, prediction) in [("score", model.score_of()), ("stamina", model.stamina), ("block", model.block)] {
                let observed = after[name].as_i64().ok_or_else(|| format!("step {}: missing result.after.{name}", end - 1))?;
                row[name] = serde_json::json!({"predicted": prediction, "observed": observed, "diff": i64::from(prediction) - observed});
            }
        }
        rows.push(row);
        tracked.record_action(obs, act);
        for select in &steps[i + 1..end] {
            tracked.observe(&select["obs"]);
            tracked.record_action(&select["obs"], &select["action"]);
        }
        i = end;
    }
    Ok(serde_json::json!({"id": replay["id"], "commands": rows}))
}

#[cfg(test)]
mod opening_tests {
    use super::*;
    use engine_core::{data, master_pack::REQUIRED_TABLES, Master};
    use serde_json::json;

    #[test]
    fn opening_probe_is_prefix_causal_and_compacts_bottles() {
        let mut tables = data!({});
        for &name in REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceDrink"] = data!([
            {"id":"juice","produceDrinkEffectIds":["gain"]},
            {"id":"tea","produceDrinkEffectIds":["gain"]}
        ]);
        tables["ProduceExamEffect"] = data!([{"id":"gain","effectType":"ExamLesson","effectValue1":75,"effectCount":1}]);
        let idx = BenchMasterIndex::build(std::sync::Arc::new(Master::from_pack(data!({"version":2,"tables":tables,"rules":{}})).unwrap()));
        let root = json!({"exam":{"turn":1,"limit":1,"types":[1],"permil":[1000,1000,1000],"plan":2},
            "num":{"score":75,"stamina":20,"max_stamina":20,"block":0,"plays":0,"playable":1},
            "hand":[],"deck":[],"grave":[],"lost":[],"hold":[],"status":[],
            "drinks":["juice","juice","tea"],"legal":[["drink",0],["drink",1],["drink",2],["end"]]});
        let mut earlier = root.clone();
        earlier["num"]["score"] = json!(0);
        earlier["drinks"] = json!(["juice","juice","tea","tea"]);
        earlier["legal"].as_array_mut().unwrap().push(json!(["drink",3]));
        let truncated = json!({"id":"own","steps":[{"obs":earlier,"action":["drink",3]},{"obs":root}]});
        let run = |r: &Value, method| opening_probe(&idx, &json!({}), r, 1, &OpeningSearch {
            worlds: if matches!(method, OpeningMethod::Donors | OpeningMethod::MenuDonors) { 4 } else { 2 },
            transitions: 128, reference_transitions: 32, tapes: 1, method,
        });
        let price = run(&truncated, OpeningMethod::Market).unwrap();
        assert_eq!(price["legal"], json!([{"code":-2,"action":["drink",0]},
            {"code":-3,"action":["drink",2]},{"code":-1,"action":["end"]}]));

        let mut full = truncated.clone();
        full["steps"][1]["action"] = json!(["end"]);
        full["steps"][1]["result"] = json!({"after":{"score":999999}});
        full["steps"].as_array_mut().unwrap().push(json!({"obs":null,"action":null}));
        assert_eq!(run(&full, OpeningMethod::Market).unwrap(), price);
        for method in [OpeningMethod::Replies, OpeningMethod::Donors, OpeningMethod::MenuDonors] {
            let result = run(&truncated, method).unwrap();
            assert_eq!(result["legal"], price["legal"]);
            assert_eq!(run(&full, method).unwrap(), result);
        }

        full["steps"][1]["obs"]["legal"] = json!([["drink",0],["drink",1]]);
        assert!(run(&full, OpeningMethod::Market).unwrap_err().contains("distinct"));
        full["steps"][1]["obs"]["legal"] = json!([["select",[0]],["select",[1]]]);
        assert!(run(&full, OpeningMethod::Market).unwrap_err().contains("Select"));
    }
}
