// Policy path regressions: keep the snapshot API as the numerical oracle.
use super::*;

// Deterministic synthetic weights in the actual serialized tensor order.
fn numbers(n: usize) -> impl Iterator<Item = f32> {
    let mut x = 0x31415927u32;
    (0..n).map(move |_| {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        ((x >> 8) as f32 / 8388608.0 - 1.0) * 0.125
    })
}

fn net_bytes(v: &NnVocab, adv: bool, dims: [usize; 4]) -> Vec<u8> {
    let [ed, ch, th, hh] = dims;
    let mut blob = (if adv { GKNN2_MAGIC } else { GKNN_MAGIC }).to_vec();
    for n in [v.n_cards, v.n_drinks, v.n_enchs] { blob.extend((n as u32).to_le_bytes()); }
    blob.extend(v.vocab_hash.to_le_bytes());
    for n in dims { blob.extend((n as u32).to_le_bytes()); }
    let fc = |i: usize, o: usize| (i + 1) * o;
    let ln = |d: usize| 2 * d;
    let n = (v.n_cards + v.n_drinks + v.n_enchs) * ed
        + fc(ed + CARD_FEAT_DIM, ch) + fc(ed + DRINK_AUX_DIM, ch) + ch
        + fc(GLOBAL_DIM + ch * 5 + ed * 2, th) + ln(th)
        + 4 * (fc(th, th) + ln(th))
        + fc(th, hh) + fc(hh, 1) + fc(th, hh) + fc(ch, hh) + fc(hh, if adv { 2 } else { 1 });
    for w in numbers(n) { blob.extend(w.to_le_bytes()); }
    blob
}

fn net(v: &NnVocab, adv: bool, dims: [usize; 4]) -> GkNet {
    GkNet::from_reader(&net_bytes(v, adv, dims)[..], Path::new("synthetic.gknn"), Some(v.vocab_hash)).unwrap()
}

fn fixture() -> (Engine, NnVocab) {
    let mut tables = data!({});
    for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
    tables["ProduceCard"] = data!([
        {"id":"a","upgradeCount":0,"category":"Mental"},
        {"id":"a","upgradeCount":1,"category":"Active"},
        {"id":"b","upgradeCount":0,"category":"Trouble"}
    ]);
    tables["ProduceDrink"] = data!([{"id":"water"}]);
    tables["ProduceExamStatusEnchant"] = data!([{"id":"aura"}]);
    let master = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
    let vocab = NnVocab::from_master(&master);
    let mut b = Engine::empty(master, &mut data!({}));
    b.turn = 3;
    b.limit_turn = 8;
    b.max_stamina = 40;
    b.stamina = 9;
    b.play_count = 2;
    let a0 = b.add_card(data!({"id":"a","upgradeCount":1,"lessonValueAdd":14}));
    let a1 = b.add_card(data!({"id":"a","upgradeCount":2}));
    let unknown = b.add_card(data!({"id":"unknown"}));
    b.pools.hand = vec![a0, a1, unknown];
    for i in 0..16 {
        let c = b.add_card(data!({"id":"b","lessonValueAdd":i}));
        match i % 5 {
            0 => b.pools.hold.push(c),
            1 => b.pools.grave.push(c),
            _ => b.pools.deck.push(c),
        }
    }
    let mut d = Drink::new(data!("water")).unwrap();
    d.uses = 3;
    b.drinks.push(d);
    b.drinks.push(Drink::new(data!("unknown")).unwrap());
    for id in ["aura", "", "unknown"] {
        let rule = crate::enchant_state::EnchantRule { id: id.into(), ..Default::default() };
        b.enchantments.push(Enchant::new(rule, 1, None));
    }
    (b, vocab)
}

#[test]
fn packed_matvec_preserves_scalar_accumulation() {
    for (in_dim, out_dim) in [(13, 3), (32, 16), (17, 19), (7, 8)] {
        let x: Vec<_> = numbers(in_dim).collect();
        let w: Vec<_> = numbers(in_dim * out_dim).collect();
        let b: Vec<_> = numbers(out_dim).collect();
        let reference: Vec<_> = w.chunks_exact(in_dim).zip(&b).map(|(row, &b)| {
            row.iter().zip(&x).fold(b, |sum, (&w, &x)| sum + w * x)
        }).collect();
        let layer = LinearLayer::from_rows(in_dim, out_dim, w, b);
        let mut out = vec![0.0; out_dim];
        layer.forward(&x, &mut out);
        assert_eq!(reference, out);
    }
}

fn reference(net: &GkNet, vocab: &NnVocab, b: &mut Engine, legal: &[i32], val: f32, pol: f32) -> Vec<f32> {
    let snapshot = vocab.extract_state(b, Some(legal));
    let (logits, advs, _) = net.forward_v2(&snapshot);
    logits.iter().zip(advs).map(|(&l, a)| pol * l + if net.has_adv_head { val * a } else { 0.0 }).collect()
}

#[test]
fn reading_coupon_features_does_not_change_the_next_play() {
    let mut tables = data!({});
    for &name in crate::master_pack::REQUIRED_TABLES { tables[name] = data!([]); }
    tables["ProduceCard"] = data!([{"id":"pay","upgradeCount":0,"stamina":5}]);
    tables["ProduceCardSearch"] = data!([{"id":"lot","cardPositionType":"DeckAll","orderType":"Random","limitCount":1}]);
    let m = Arc::new(Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap());
    let vocab = NnVocab::from_master(&m);
    let net = net(&vocab, true, [7, 11, 19, 9]);
    let mut root = Engine::new(m, data!({"skipInitialTurnStart":true,"startTurn":1,"limitTurn":3,
        "stamina":20,"maxStamina":20,"initialHand":[{"id":"pay"},{"id":"pay"}]})).unwrap();
    root.auto_end_turn = false;
    root.rng = 67;
    root.statuses.push(Status::from_cell(&data!({"kind":"cardCostFix","searchId":"lot","turns":999,"uses":1,"value":0})));
    let mut expected = root.clone();
    expected.step(0).unwrap();
    assert_ne!(expected.rng, root.rng); // actual payment really did use the random search
    for snapshot in [false, true] {
        let mut observed = root.clone();
        if snapshot {
            vocab.extract_state(&mut observed, None);
        } else {
            net.action_scores(&vocab, &mut observed, &[0, 1, -1], 1., 0.1, &mut PolicyWorkspace::default());
        }
        observed.step(0).unwrap();
        assert_eq!((observed.stamina, observed.block, observed.rng), (expected.stamina, expected.block, expected.rng));
        assert_eq!(observed.pools.hand, expected.pools.hand);
    }
}

#[test]
fn action_scores_match_snapshot_both_formats_and_reused_workspace() {
    let (board, vocab) = fixture();
    let mut ws = PolicyWorkspace::default();
    for adv in [false, true] {
        let mut board = board.clone();
        let net = net(&vocab, adv, [7, 11, 19, 9]);
        for empty in [false, true] {
            if empty {
                board.pools = Pools::default();
                board.drinks.clear();
                board.enchantments = Enchantments::default();
            }
            for legal in [&[-3, 2, 0, -2, -1, 0][..], &[1, -1], &[99, i32::MIN, 256], &[]] {
                let value = net.forward_v2(&vocab.extract_state(&mut board, Some(legal))).2;
                assert_eq!(net.public_log_value(&vocab, &mut board, legal, &mut ws), value);
                for (val, pol) in [(0.0, 1.0), (1.0, 0.0), (14.0, -0.25)] {
                    let expected = reference(&net, &vocab, &mut board, legal, val, pol);
                    let actual = net.action_scores(&vocab, &mut board, legal, val, pol, &mut ws);
                    assert_eq!(actual, expected, "adv={adv} empty={empty} legal={legal:?}");
                }
            }
        }
    }
}

#[test]
fn inventory_teacher_input_masks_only_hand_pools() {
    let (mut board, vocab) = fixture();
    let net = net(&vocab, true, [7, 11, 19, 9]);
    let mut ws = PolicyWorkspace::default();
    let globals = NnVocab::global_features(&board);
    let masked = net.public_trunk_input(&vocab, &mut board, &[-1], &mut ws).to_vec();
    let playable = net.public_trunk_input(&vocab, &mut board, &[-1, 0, 1, 2], &mut ws);
    assert_eq!(playable.len(), GLOBAL_DIM + 5 * net.card_hid + 2 * net.emb_dim);
    assert_eq!(&masked[..GLOBAL_DIM], &globals);
    assert_eq!(&playable[..GLOBAL_DIM], &globals);
    let max = GLOBAL_DIM + net.card_hid;
    let deck = max + net.card_hid;
    assert_ne!(&masked[GLOBAL_DIM..max], &playable[GLOBAL_DIM..max]);
    assert_ne!(&masked[max..deck], &playable[max..deck]);
    assert_eq!(&masked[deck..], &playable[deck..]);
}

#[test]
fn four_policy_matches_every_ordinary_bid_on_distinct_public_menus() {
    let (board, vocab) = fixture();
    let mut boards: [Engine; 4] = std::array::from_fn(|i| {
        let mut b = board.clone();
        b.turn = [3, 4, 5, 6][i];
        b.stamina = [9, 12, 15, 18][i];
        b.pools.deck.truncate(2 * i);
        b.pools.hand.rotate_left(i % 3);
        b
    });
    let teacher = net(&vocab, true, [32, 64, 256, 64]);
    let menus: [&[i32]; 4] = [&[-1, 0], &[1, -3, -1], &[-2, 2, 0, -1], &[-3, 0, -2, 1, -1]];
    let mut ws: [PolicyWorkspace; 4] = Default::default();
    assert!(!net(&vocab, true, [16, 64, 256, 64]).supports_four_policy());
    assert!(!net(&vocab, false, [32, 64, 256, 64]).supports_four_policy());
    if !packed_avx::four_available() {
        assert!(teacher.action_scores_four(&vocab, boards.each_mut(), menus, 1., 0.1, &mut ws).is_none());
        return;
    }
    assert!(teacher.supports_four_policy());
    let mut ordinary: [PolicyWorkspace; 4] = Default::default();
    for w in &mut ws {
        w.size_trunk(320); // Previously used by a wider model.
        w.used_teacher = true;
        w.switch_conflict = true;
        w.switch_used = true;
        w.switch_choice = Some(-1);
        w.switch_original_raw_choice = Some(0);
    }
    for shift in 0..4 {
        boards.rotate_left(1);
        let menus: [_; 4] = std::array::from_fn(|i| menus[(i + shift) % 4]);
        let expect: [Vec<u32>; 4] = std::array::from_fn(|i| teacher.action_scores(
            &vocab, &mut boards[i].clone(), menus[i], 1., 0.1, &mut ordinary[i],
        ).iter().map(|s| s.to_bits()).collect());
        let got = teacher.action_scores_four(&vocab, boards.each_mut(), menus, 1., 0.1, &mut ws).unwrap();
        for (i, scores) in got.into_iter().enumerate() {
            assert!(scores.iter().map(|s| s.to_bits()).eq(expect[i].iter().copied()), "lane {i}, pass {shift}");
        }
        assert!(ws.iter().all(|w| !w.used_teacher() && !w.switch_conflict() && !w.switch_used()
            && w.switch_choice().is_none() && w.switch_original_raw_choice().is_none()));
    }
    for invalid in [&[][..], &[-1], &[0, 0], &[0, 256], &[-4, -1]] {
        let mut bad = menus;
        bad[2] = invalid;
        assert!(teacher.action_scores_four(&vocab, boards.each_mut(), bad, 1., 0.1, &mut ws).is_none());
    }
}

#[test]
fn actor_baked_scores_match_ordinary_policy_and_reverse_conflicting_arms() {
    use actor::DIM;
    let (mut board, vocab) = fixture();
    let mut net = net(&vocab, true, [7, 11, 256, DIM]);
    let legal = [0, -2]; // hand card vs. drink, both through their actual encoders
    let mut ws = PolicyWorkspace::default();
    let mut rows = Vec::new();
    net.actor_features(&vocab, &mut board, &legal, &mut ws, &mut rows);
    // Construct conflicting logit and advantage rankings on the fixture.
    // Normalize so that their pairwise gaps are +1.0 and -0.05 respectively.
    let mut diff: [f64; DIM] = std::array::from_fn(|i|
        f64::from(rows[0].hidden[i]) - f64::from(rows[1].hidden[i]));
    diff[DIM - 1] = 0.0;
    let norm2 = diff.iter().map(|d| d * d).sum::<f64>();
    assert!(norm2 > 0.0);
    for (i, d) in diff.iter_mut().enumerate() {
        *d /= norm2;
        net.pol_out.weight[i] = *d as f32;
        net.pol_out.weight[DIM + i] = (-0.05 * *d) as f32;
    }
    net.actor_features(&vocab, &mut board, &legal, &mut ws, &mut rows);
    let head = net.actor_head().unwrap();
    let zero = head.baked_adv(&[0.0; DIM]);
    let original = net.action_scores(&vocab, &mut board, &legal, 0.20, 0.02, &mut ws);
    assert!(original[0] > original[1]);
    assert!(rows[0].logit > rows[1].logit);
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(row.raw.to_bits(), original[i].to_bits());
        assert_eq!(head.score(row, &zero).to_bits(), original[i].to_bits());
    }
    let fused = head.fused();
    for i in 0..DIM {
        assert_eq!(zero[i].to_bits(), net.pol_out.weight[DIM + i].to_bits());
        assert_eq!(fused[i], 0.02 * f64::from(net.pol_out.weight[i]) + 0.20 * f64::from(zero[i]));
    }
    let adv_only = net.action_scores(&vocab, &mut board, &legal, 1.0, 0.0, &mut ws);
    assert!(adv_only[0] < adv_only[1]);
    let baked = head.baked_adv(&diff.map(|d| -0.03 * d));
    net.pol_out.weight[DIM..].copy_from_slice(&baked);
    let changed = net.action_scores(&vocab, &mut board, &legal, 0.20, 0.02, &mut ws);
    assert!(changed[0] < changed[1]);
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(head.score(row, &baked).to_bits(), changed[i].to_bits());
    }
}

#[test]
fn probe_readout_matches_raw_teacher_and_can_select_a_stable_third_face() {
    let (mut b, vocab) = fixture();
    let mut net = net(&vocab, true, [7, 11, 256, actor::DIM]);
    let mut ws = PolicyWorkspace::default();
    let zero = [0.; actor::DIM];
    assert!(net.probe_readout_step(&vocab).unwrap() > 0.);
    for menu in [&[-2, 1, -1, 0][..], &[1, -3], &[-1]] {
        let bids = net.action_scores(&vocab, &mut b, menu, 1., 0.1, &mut ws);
        let first = (1..bids.len()).fold(0, |i, j| if bids[j] > bids[i] { j } else { i });
        for delta in [None, Some(&zero)] {
            assert_eq!(net.probe_readout_pick(&vocab, &mut b, menu, &mut ws, delta), Some((menu[first], 0)));
        }
    }
    for menu in [&[][..], &[256], &[-4]] {
        assert_eq!(net.probe_readout_pick(&vocab, &mut b, menu, &mut ws, None), None);
    }

    // Two separately legal copies of the same card tie, followed by a drink.
    // Flatten the reference bid, then favor only the drink by its real feature difference.
    b.pools.hand[1] = b.pools.hand[0];
    let menu = [1, 0, -2];
    net.pol_out.weight.fill(0.);
    let mut rows = Vec::new();
    net.actor_features(&vocab, &mut b, &menu, &mut ws, &mut rows);
    let delta = std::array::from_fn(|i| rows[2].hidden[i] - rows[0].hidden[i]);
    assert_eq!(net.probe_readout_pick(&vocab, &mut b, &menu, &mut ws, Some(&zero)), Some((1, 0)));
    assert_eq!(net.probe_readout_pick(&vocab, &mut b, &menu, &mut ws, Some(&delta)), Some((-2, 2)));
}

#[test]
fn reloading_other_encoder_weights_never_reuses_the_first_models_embeddings() {
    let (mut board, vocab) = fixture();
    let a = net(&vocab, true, [7, 11, 19, 9]);
    let mut b = net(&vocab, true, [7, 11, 19, 9]);
    b.card_enc.bias[0] += 3.25;
    let legal = [0, 1, -1];
    let mut ws = PolicyWorkspace::default();
    let old = a.action_scores(&vocab, &mut board, &legal, 0.2, 0.02, &mut ws).to_vec();
    let expected = reference(&b, &vocab, &mut board, &legal, 0.2, 0.02);
    assert_ne!(old, expected);
    assert_eq!(b.action_scores(&vocab, &mut board, &legal, 0.2, 0.02, &mut ws), expected);
}

// Real files: one full teacher, one standalone narrow oracle with the exact
// same action head, and a GKCT containing only the narrow trunk/projection.
fn cascade_bytes(v: &NnVocab) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    use sha2::{Digest, Sha256};
    let (ed, ch, width, hh) = (7, 11, 8, 9);
    let teacher = net_bytes(v, true, [ed, ch, 19, hh]);
    let mut narrow = net_bytes(v, true, [ed, ch, width, hh]);
    let shared_head_bytes = 4 * ((ch + 1) * hh + (hh + 1) * 2);
    let head = narrow.len() - shared_head_bytes;
    narrow[head..].copy_from_slice(&teacher[teacher.len() - shared_head_bytes..]);
    let prefix = (v.n_cards + v.n_drinks + v.n_enchs) * ed
        + (ed + CARD_FEAT_DIM + 1) * ch + (ed + DRINK_AUX_DIM + 1) * ch + ch;
    let trunk_start = 44 + 4 * prefix;
    let pol_start = head - 4 * (width + 1) * hh;
    let trunk_end = pol_start - 4 * ((width + 1) * hh + hh + 1);
    let mut blob = b"GKCT0001".to_vec();
    blob.extend(Sha256::digest(&teacher));
    blob.extend(v.vocab_hash.to_le_bytes());
    for x in [0.2f32, 0.02, 0.0] { blob.extend(x.to_le_bytes()); }
    blob.extend((width as u32).to_le_bytes());
    blob.extend_from_slice(&narrow[trunk_start..trunk_end]);
    blob.extend_from_slice(&narrow[pol_start..head]);
    (teacher, narrow, blob)
}

fn with_model_files(f: impl FnOnce(&Path, &Path)) {
    use std::{fs, time::{SystemTime, UNIX_EPOCH}};
    let dir = std::env::temp_dir().join(format!("gkct-{}-{}-{}", std::process::id(),
        std::thread::current().name().unwrap_or("test").replace(':', "_"),
        SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()));
    fs::create_dir(&dir).unwrap();
    f(&dir.join("teacher.gknn"), &dir.join("compact.gkct"));
    fs::remove_dir_all(dir).unwrap();
}

// Independent direct-mode oracle: extract a snapshot, call the standalone
// network, and blend *after* its normal log-softmax. Also return rollout bids.
fn cross_oracle(net: &GkNet, vocab: &NnVocab, b: &mut Engine, legal: &[i32]) -> (i32, i32, Vec<f32>) {
    let (logits, adv, _) = net.forward_v2(&vocab.extract_state(b, Some(legal)));
    let logp = GkNet::log_softmax(&logits);
    let bids: Vec<_> = logits.iter().zip(&adv).map(|(&l, &a)| 0.02 * l + 0.20 * a).collect();
    let mut root = 0;
    let mut greedy = 0;
    let score = |i: usize| 0.20 * adv[i] + 0.02 * logp[i];
    for i in 1..legal.len() {
        if score(i) > score(root) { root = i; }
        if bids[i] > bids[greedy] { greedy = i; }
    }
    (legal[root], legal[greedy], bids)
}

#[test]
#[cfg(target_arch = "x86_64")]
fn rank_quant_requires_bound_native_menus_and_guards_only_the_winning_gap() {
    if !std::is_x86_feature_detected!("avx2") { return; }
    let (mut b, mut v) = fixture();
    b.drinks.push(b.drinks[0].clone());
    b.drinks.push(b.drinks[1].clone());
    let mut net = net(&v, true, [32, 64, 256, actor::DIM]);
    let mut ws = PolicyWorkspace::default();
    let slate = [-3, 0, -2, -1, 1];
    assert_eq!(net.probe_rank_quant(&v, &mut b, &slate, &mut ws), None);
    net.enable_quant_rollout().unwrap();
    for menu in [&[][..], &[-1], &[0, 0], &[-2, -2], &[256, 0], &[3, 0], &[i32::MIN, -1]] {
        assert_eq!(net.probe_rank_quant(&v, &mut b, menu, &mut ws), None);
    }
    v.vocab_hash ^= 1;
    assert_eq!(net.probe_rank_quant(&v, &mut b, &slate, &mut ws), None);
    v.vocab_hash ^= 1;
    v.n_drinks += 1;
    assert_eq!(net.probe_rank_quant(&v, &mut b, &slate, &mut ws), None);
    v.n_drinks -= 1;

    // A small but nonzero winning gap must return BOTH exact original bids' ranks.
    for w in net.pol_out.weight.iter_mut().chain(&mut net.pol_out.bias) { *w /= 1024.; }
    let bids = reference(&net, &v, &mut b, &slate, 0.20, 0.02);
    let mut order = [0, 1, 2, 3, 4];
    order.sort_by(|&l, &r| bids[r].partial_cmp(&bids[l]).unwrap());
    assert!(bids[order[0]] > bids[order[1]]);
    assert_eq!(net.probe_rank_quant(&v, &mut b, &slate, &mut ws),
               Some(([slate[order[0]], slate[order[1]]], true)));

    // Enlarge the winning gap, then add a tied runner. A second-to-third
    // guard would defer here; the frozen first-gap rule must stay fast.
    for w in net.pol_out.weight.iter_mut().chain(&mut net.pol_out.bias) { *w *= 1024. * 65536.; }
    let ([winner, runner], deferred) = net.probe_rank_quant(&v, &mut b, &[-2, -3], &mut ws).unwrap();
    assert!(!deferred);
    let twin = runner - 2;
    assert_eq!(net.probe_rank_quant(&v, &mut b, &[twin, winner, runner], &mut ws), Some(([winner, twin], false)));
    assert_eq!(net.probe_rank_quant(&v, &mut b, &[twin, runner], &mut ws), Some(([twin, runner], true)));
    net.pol_out.bias[1] = f32::NAN;
    assert_eq!(net.probe_rank_quant(&v, &mut b, &slate, &mut ws), None);
}

#[test]
#[cfg(target_arch = "x86_64")]
fn guarded_raw_rollouts_resolve_duplicate_top_faces_and_return_the_requested_exact_heads() {
    if !std::is_x86_feature_detected!("avx2") { return; }
    let (mut b, v) = fixture();
    b.drinks.push(b.drinks[0].clone());
    let bytes = net_bytes(&v, true, [32,64,256,64]);
    with_model_files(|teacher, alternate| {
        let mut other = bytes.clone();
        let at = other.len() - 4 * (actor::DIM + 2);
        for raw in other[at..at + 4 * actor::DIM].chunks_exact_mut(4) {
            let w = f32::from_le_bytes(raw[..].try_into().unwrap());
            raw.copy_from_slice(&(-w).to_le_bytes());
        }
        std::fs::write(teacher, &bytes).unwrap();
        std::fs::write(alternate, other).unwrap();
        let (mut net, actor) = GkNet::load_cross_actor(teacher, alternate, v.vocab_hash, 0.20, 0.02).unwrap();
        let mut ws = PolicyWorkspace::default();
        net.enable_quant_rollout().unwrap();
        // The same schedule must not change its action when another schedule
        // is removed from a shared physical path. Include a guard strictly
        // between the two raw margins, not only all-fast/all-exact masks.
        let slate=[1,-3,2,-2,0,-1];
        let q=actor.quant_greedy(Heads::Both,&net,&v,&mut b,&slate,&mut ws,-1.).unwrap();
        for menu in [&slate[..], &[-4, -2], &[-2, -4]] {
            let guarded = actor.quant_greedy(Heads::Original, &net, &v, &mut b, menu, &mut ws, 0.002).unwrap();
            let (pair, deferred) = net.probe_rank_quant(&v, &mut b, menu, &mut ws).unwrap();
            assert_eq!((pair[0], deferred), (guarded.actions[0], guarded.deferred));
            if deferred {
                let (_, _, bids) = cross_oracle(&net, &v, &mut b, menu);
                let mut order: Vec<_> = (0..menu.len()).collect();
                order.sort_by(|&l, &r| bids[r].partial_cmp(&bids[l]).unwrap());
                assert_eq!(pair, [menu[order[0]], menu[order[1]]]);
            }
        }
        let middle=(q.gaps[0]+q.gaps[1])*0.5;
        assert!(q.gaps[0].min(q.gaps[1])<middle && middle<q.gaps[0].max(q.gaps[1]));
        for guard in [-1.,0.,middle,f32::MAX] {
            let both=actor.quant_scheduled(Heads::Both,&net,&v,&mut b,&slate,&mut ws,guard).unwrap();
            let singles=[Heads::Original,Heads::Alternate].map(|h|
                actor.quant_greedy(h,&net,&v,&mut b,&slate,&mut ws,guard).unwrap());
            assert_eq!(both.actions,[singles[0].actions[0],singles[1].actions[0]]);
            assert_eq!(both.deferred,singles.iter().any(|d| d.deferred));
            if guard==middle { assert_ne!(singles[0].deferred,singles[1].deferred); }
        }
        for which in [Heads::Original, Heads::Alternate, Heads::Both] {
            let tie = [-4,-2];
            let raw = actor.quant_greedy(which, &net, &v, &mut b, &tie, &mut ws, -1.).unwrap();
            assert_eq!((raw.actions, raw.gaps, raw.deferred), ([-4;2],[0.;2],false));
            let near = actor.quant_greedy(which, &net, &v, &mut b, &tie, &mut ws, 0.).unwrap();
            assert_eq!((near.actions, near.deferred), ([-4;2],true));
            let legal = [1,-3,2,-2,0,-1];
            let exact = actor.greedy(which, &net, &v, &mut b, &legal, &mut ws).unwrap();
            let all = actor.quant_greedy(which, &net, &v, &mut b, &legal, &mut ws, f32::MAX).unwrap();
            assert_eq!((all.actions,all.deferred),(exact,true));
        }
    });
}

#[test]
fn crossed_roots_and_raw_continuations_match_standalone_checkpoints() {
    use actor::DIM;
    let (mut b, vocab) = fixture();
    // Two distinct action codes with exactly the same encoded drink.
    b.drinks.push(b.drinks[0].clone());
    let mut base = net_bytes(&vocab, true, [7, 11, 256, DIM]);
    let start = base.len() - 4 * (2 * DIM + 2);
    let mut ws = PolicyWorkspace::default();
    let mut basis = Vec::new();
    GkNet::from_reader(base.as_slice(), Path::new("basis"), Some(vocab.vocab_hash)).unwrap()
        .actor_features(&vocab, &mut b, &[0, -2], &mut ws, &mut basis);
    // Construct opposite advantage gaps (+1 / -1) on a real hand vs drink
    // decision with an opposing shared logit gap (-1).
    let diff = |i: usize| basis[0].hidden[i] - basis[1].hidden[i];
    let k = (0..DIM).max_by(|&i, &j| diff(i).abs().total_cmp(&diff(j).abs())).unwrap();
    assert_ne!(diff(k), 0.);
    let w = 1. / diff(k);
    base[start..].fill(0);
    let p = start + 4 * k;
    let a = p + 4 * DIM;
    base[p..p + 4].copy_from_slice(&(-w).to_le_bytes());
    base[a..a + 4].copy_from_slice(&w.to_le_bytes());
    with_model_files(|teacher, alternate| {
        for bias in [0.125f32, 1e20] {
            // With the large common logit the raw blend rounds to an exact
            // tie, but the independently normalized direct roots still split.
            let end = base.len();
            base[end - 8..end - 4].copy_from_slice(&bias.to_le_bytes());
            let mut other = base.clone();
            other[a..a + 4].copy_from_slice(&(-w).to_le_bytes());
            std::fs::write(teacher, &base).unwrap();
            std::fs::write(alternate, other).unwrap();
            let (mut net, actor) = GkNet::load_cross_actor(teacher, alternate, vocab.vocab_hash, 0.20, 0.02).unwrap();
            let original = GkNet::load(teacher, Some(vocab.vocab_hash)).unwrap();
            let rival = GkNet::load(alternate, Some(vocab.vocab_hash)).unwrap();
            let back_to_original = actor.specialized(net.actor_head().unwrap().baked_adv(&[0.; DIM])).unwrap();
            assert_eq!(back_to_original.digests().1, actor.digests().0);
            assert_ne!(back_to_original.digests().1, actor.digests().1);
            for legal in [&[-2, 0][..], &[0, -2], &[-4, -2], &[-2, -4], &[-1], &[-1, 2, -3, 1, 0, -2]] {
                let (r0, g0, bids) = cross_oracle(&original, &vocab, &mut b, legal);
                let (r1, g1, alt_bids) = cross_oracle(&rival, &vocab, &mut b, legal);
                let mut priors = vec![f32::NAN; legal.len()];
                assert_eq!(actor.roots(&net, &vocab, &mut b, legal, &mut ws, Some(&mut priors)), Some([r0, r1]));
                assert_eq!(back_to_original.roots_with_reference(&actor, &net, &vocab, &mut b, legal, &mut ws),
                    Some(([r0, r0], r1)));
                if legal.len() > 1 {
                    let mut x = [f32::NAN; search_premium::INPUT];
                    assert_eq!(actor.greedy_with_premium_features(Heads::Both, &net, &vocab, &mut b, legal, &mut ws, &mut x),
                        Some([g0, g1]));
                    assert!(x.iter().all(|f| f.is_finite()));
                    let globals = NnVocab::global_features(&b);
                    assert_eq!(&x[DIM..], &search_premium::GLOBALS.map(|i| globals[i]));
                }
                for (head, raw, other, scores) in [(0, g0, g1, &bids), (1, g1, g0, &alt_bids)] {
                    let cues = actor.program_cues(&net, &vocab, &mut b, legal, head, &mut ws).unwrap();
                    let mut order = (0..legal.len()).collect::<Vec<_>>();
                    order.sort_by(|&i, &j| scores[j].total_cmp(&scores[i]));
                    assert_eq!(&cues[..3], &[raw, other, legal[order[1.min(order.len() - 1)]]]);
                    assert_eq!(cues[5], order.iter().map(|&i| legal[i]).find(|&a| a < -1).unwrap_or(raw));
                    assert_eq!(cues[6], if legal.contains(&-1) { -1 } else { raw });
                }
                assert!(priors.iter().zip(bids).all(|(&ours, theirs)| ours.to_bits() == theirs.to_bits()));
                for (which, expected) in [(Heads::Original, [g0; 2]), (Heads::Alternate, [g1; 2]), (Heads::Both, [g0, g1])] {
                    assert_eq!(actor.greedy(which, &net, &vocab, &mut b, legal, &mut ws), Some(expected));
                }
                if legal.len() == 2 && legal.contains(&0) {
                    assert_eq!([r0, r1], [0, -2]);
                    assert_eq!([g0, g1], if bias < 1. { [0, -2] } else { [legal[0]; 2] });
                }
                if legal.contains(&-4) { assert_eq!([r0, r1, g0, g1], [legal[0]; 4]); }
            }
            assert!(actor.roots(&original, &vocab, &mut b, &[0, -2], &mut ws, None).is_none());
            assert!(actor.roots(&net, &vocab, &mut b, &[], &mut ws, None).is_none());
            let path = teacher.with_extension("switch.json");
            let mut weights = vec![0.0; 208];
            weights[77] = 1.0;
            weights[65] = -1.0; // alternate drink, but only when the alternate raw margin is small
            let (t, a) = actor.digests();
            std::fs::write(&path, switch_spec(t, a, vocab.vocab_hash, weights).to_string()).unwrap();
            let legal = [0, -2, -4]; // alternate's best and runner-up are tied
            let mut x = [f32::NAN; actor::SWITCH_INPUT];
            assert_eq!(actor.roots_for_switch_label(&net, &vocab, &mut b, &legal, &mut ws, &mut x), Some([0, -2]));
            let mut rows = Vec::new();
            original.actor_features(&vocab, &mut b, &legal, &mut ws, &mut rows);
            let (_, original_raw, orig_bids) = cross_oracle(&original, &vocab, &mut b, &legal);
            let (_, _, alt_bids) = cross_oracle(&rival, &vocab, &mut b, &legal);
            let globals = NnVocab::global_features(&b);
            for i in 0..DIM { assert_eq!(x[i], rows[1].hidden[i] - rows[0].hidden[i]); }
            for (arm, bids) in [&orig_bids, &alt_bids].into_iter().enumerate() {
                assert_eq!(x[64 + arm], ((bids[1] - bids[0]) / 0.05).clamp(-4., 4.));
                let mut ranked = bids.to_vec();
                ranked.sort_by(|a, b| b.total_cmp(a));
                assert_eq!(x[78 + arm], ((ranked[0] - ranked[1]) / 0.05).clamp(0., 4.));
            }
            assert_eq!(x[66..74], [0, 1, 13, 24, 18, 21, 27, 32].map(|i| globals[i]));
            assert_eq!(x[74..78], [1., 0., 0., 1.]);
            x.fill(f32::NAN);
            assert_eq!(actor.roots_for_switch_label(&net, &vocab, &mut b, &[-4, -2], &mut ws, &mut x), Some([-4; 2]));
            assert!(x.iter().all(|v| v.is_nan()));
            net.attach_actor_switch(actor, &path).unwrap();
            assert!(net.has_actor_switch());
            let accepted = bias > 1.;
            let expected = if accepted { &alt_bids } else { &orig_bids };
            assert_eq!(net.action_scores(&vocab, &mut b, &legal, 0.20, 0.02, &mut ws), expected.as_slice());
            assert!(ws.switch_conflict());
            assert_eq!(ws.switch_used(), accepted);
            assert_eq!(ws.switch_choice(), Some(if accepted { -2 } else { 0 }));
            assert_eq!(ws.switch_original_raw_choice(), accepted.then_some(original_raw));
            // Independently normalized direct choice survives even when all raw blends tie.
            if bias > 1. { assert_eq!(alt_bids[0], alt_bids[1]); }
            for (menu, val, choice) in [(&[-4, -2][..], 0.20, Some(-4)), (&[-1][..], 0.20, Some(-1)),
                                        (&legal[..], 0.21, None), (&[256][..], 0.20, None), (&[][..], 0.20, None)] {
                let fallback = original.action_scores(&vocab, &mut b, menu, val, 0.02, &mut PolicyWorkspace::default()).to_vec();
                assert_eq!(net.action_scores(&vocab, &mut b, menu, val, 0.02, &mut ws), fallback.as_slice());
                assert!(!ws.switch_conflict() && !ws.switch_used());
                assert_eq!(ws.switch_choice(), choice);
                assert_eq!(ws.switch_original_raw_choice(), None);
            }
            // Inject an invalid alternate activation without corrupting the original.
            // Neither the label route nor deployment may price that menu.
            net.actor_switch.as_deref_mut().unwrap().actor.alternate[0] = f32::NAN;
            assert!(net.actor_switch.as_deref().unwrap().actor.roots_for_switch_label(
                &net, &vocab, &mut b, &legal, &mut ws, &mut x).is_none());
            assert_eq!(net.action_scores(&vocab, &mut b, &legal, 0.20, 0.02, &mut ws), orig_bids.as_slice());
            assert!(!ws.switch_used() && !ws.switch_conflict());
            assert_eq!(ws.switch_choice(), None);
            assert_eq!(ws.switch_original_raw_choice(), None);
        }
    });
}

fn switch_spec(teacher: &str, alternate: &str, vocab_hash: u64, weights: Vec<f32>) -> serde_json::Value {
    serde_json::json!({
        "format": "GKSW0001", "schema": "public-switch80x208-v1", "confirmed": true,
        "teacher_sha256": teacher, "alternate_sha256": alternate, "vocab_hash": vocab_hash,
        "val_weight": 0.20, "pol_weight": 0.02, "weights": weights, "bias": 0.0, "threshold": 0.05
    })
}

#[test]
fn switch_artifact_binding_and_numerical_expansion() {
    use sha2::{Digest, Sha256};
    let (_, v) = fixture();
    let base = net_bytes(&v, true, [7, 11, 256, actor::DIM]);
    let mut other = base.clone();
    let row = other.len() - 4 * (actor::DIM + 2);
    other[row] ^= 1;
    let t = format!("{:x}", Sha256::digest(&base));
    let a = format!("{:x}", Sha256::digest(&other));
    with_model_files(|teacher, alternate| {
        std::fs::write(teacher, &base).unwrap();
        std::fs::write(alternate, &other).unwrap();
        let load = || GkNet::load_cross_actor(teacher, alternate, v.vocab_hash, 0.20, 0.02).unwrap();
        let path = teacher.with_extension("switch.json");
        let weights: Vec<_> = numbers(208).collect();
        let valid = switch_spec(&t, &a, v.vocab_hash, weights.clone());
        use serde_json::json;
        for (field, bad) in [
            ("teacher_sha256", json!(a)), ("alternate_sha256", json!(t)), ("vocab_hash", json!(v.vocab_hash ^ 1)),
            ("format", json!("GKSW0000")), ("schema", json!("other")), ("confirmed", json!(false)),
            ("val_weight", json!(0.2 + 0.01)), ("pol_weight", json!(0.0)), ("threshold", json!(0.026)),
            ("bias", json!(1e100)), ("weights", json!(vec![0.; 207])), ("weights", json!(vec![0.; 209])),
            ("weights", json!(vec![1e100; 208])),
        ] {
            let (mut net, actor) = load();
            let mut spec = valid.clone();
            spec[field] = bad;
            std::fs::write(&path, spec.to_string()).unwrap();
            assert!(net.attach_actor_switch(actor, &path).is_err(), "{field}");
            assert!(!net.has_actor_switch());
        }
        let (mut net, actor) = load();
        assert_eq!(actor.digests(), (t.as_str(), a.as_str()));
        let mut unbound = GkNet::load(teacher, None).unwrap();
        let (_, wrong) = load();
        std::fs::write(&path, valid.to_string()).unwrap();
        assert!(unbound.attach_actor_switch(wrong, &path).is_err());
        // A file replacement after load cannot rebind hashes to the wrong bytes.
        std::fs::write(alternate, &base).unwrap();
        net.attach_actor_switch(actor, &path).unwrap();
        let gate = net.actor_switch.as_deref().unwrap();
        let mut checks = [false; 2];
        for sample in 0..64 {
            let x: [f32; actor::SWITCH_INPUT] = std::array::from_fn(|i| ((i * 11 + sample * 7) % 37) as f32 / 18. - 1.);
            let mut expanded = x.to_vec();
            expanded.extend(x[..64].iter().map(|&h| h * (2. * x[66] - 1.)));
            expanded.extend(x[..64].iter().map(|&h| h * (x[77] - x[75])));
            let expected = weights.iter().zip(expanded).fold(0.0f32, |acc, (&w, v)| acc + w * v) > 0.05;
            assert_eq!(gate.selects_alternate(&x), expected);
            checks[usize::from(expected)] = true;
        }
        assert_eq!(checks, [true; 2]);
        let (mut net, actor) = load();
        let (t, a) = actor.digests();
        let mut equality = switch_spec(t, a, v.vocab_hash, vec![0.; 208]);
        equality["bias"] = json!(0.05);
        std::fs::write(&path, equality.to_string()).unwrap();
        net.attach_actor_switch(actor, &path).unwrap();
        assert!(!net.actor_switch.as_deref().unwrap().selects_alternate(&[0.; actor::SWITCH_INPUT]));
    });
}

#[test]
fn crossed_loader_rejects_wrong_or_partial_shared_weights() {
    use actor::DIM;
    let (_, v) = fixture();
    let base = net_bytes(&v, true, [7, 11, 256, DIM]);
    let row = base.len() - 4 * (DIM + 2);
    with_model_files(|teacher, alternate| {
        let load = |hash, val, pol| GkNet::load_cross_actor(teacher, alternate, hash, val, pol);
        std::fs::write(teacher, &base).unwrap();
        std::fs::write(alternate, &base).unwrap();
        assert!(load(v.vocab_hash, 0.20, 0.02).is_ok());
        assert!(load(v.vocab_hash ^ 1, 0.20, 0.02).is_err());
        assert!(load(v.vocab_hash, 0.21, 0.02).is_err());
        assert!(load(v.vocab_hash, 0.20, 0.0).is_err());
        let reject = |bytes: &[u8]| {
            std::fs::write(alternate, bytes).unwrap();
            assert!(load(v.vocab_hash, 0.20, 0.02).is_err());
        };
        let mut bad = base.clone();
        // Magic, vocab count/hash, width, encoder, final logit row, both biases.
        for at in [0, 8, 20, 40, 44, row - 1, base.len() - 8, base.len() - 4] {
            bad[at] ^= 1;
            reject(&bad);
            bad[at] ^= 1;
        }
        bad[row..row + 4].copy_from_slice(&f32::INFINITY.to_le_bytes());
        reject(&bad);
        reject(&base[..base.len() - 1]);
        // Even matching trailing bytes or a matching nonfinite shared tensor
        // must be refused: relative equality alone isn't a model validation.
        bad = base.clone();
        bad.push(0);
        reject(&bad);
        std::fs::write(teacher, &bad).unwrap();
        reject(&bad);
        bad.pop();
        bad[44..48].copy_from_slice(&f32::NAN.to_le_bytes());
        std::fs::write(teacher, &bad).unwrap();
        reject(&bad);
        for incompatible in [net_bytes(&v, false, [7, 11, 256, DIM]), net_bytes(&v, true, [7, 11, 32, DIM])] {
            std::fs::write(teacher, &incompatible).unwrap();
            reject(&incompatible);
        }
    });
}

#[test]
fn cascade_scores_use_exact_shared_heads_and_clear_route_each_decision() {
    let (mut b, v) = fixture();
    let (base, narrow, mut artifact) = cascade_bytes(&v);
    with_model_files(|teacher, compact| {
        std::fs::write(teacher, &base).unwrap();
        let full = GkNet::load(teacher, Some(v.vocab_hash)).unwrap();
        let small = GkNet::from_reader(narrow.as_slice(), teacher, Some(v.vocab_hash)).unwrap();
        assert!(!small.has_cascade());
        let load = |bytes: &[u8]| {
            std::fs::write(compact, bytes).unwrap();
            GkNet::load_cascade(teacher, compact, v.vocab_hash, 0.2, 0.02).unwrap()
        };
        let gate = load(&artifact);
        assert!(gate.has_cascade());
        let legal = [0, -1, -2, 2];
        let state = v.extract_state(&mut b, Some(&legal));
        assert_eq!(gate.forward_v2(&state), full.forward_v2(&state));
        let cheap = reference(&small, &v, &mut b, &legal, 0.2, 0.02);
        let expert = reference(&full, &v, &mut b, &legal, 0.2, 0.02);
        assert_ne!(cheap, expert);
        let mut ws = PolicyWorkspace::default();
        assert_eq!(gate.action_scores(&v, &mut b, &legal, 0.2, 0.02, &mut ws), cheap);
        assert!(!ws.used_teacher());

        // Two copies of one legal face tie exactly, even at threshold zero.
        let tie = [0, 0];
        let expected = reference(&full, &v, &mut b, &tie, 0.2, 0.02);
        assert_eq!(gate.action_scores(&v, &mut b, &tie, 0.2, 0.02, &mut ws), expected);
        assert!(ws.used_teacher());
        assert!(gate.action_scores(&v, &mut b, &[], 0.2, 0.02, &mut ws).is_empty());
        assert!(!ws.used_teacher());

        // The exact f32 boundary defers; one representable step below accepts.
        let mut sorted = cheap.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let gap = sorted[0] - sorted[1];
        assert!(gap > 0.0);
        artifact[56..60].copy_from_slice(&f32::from_bits(gap.to_bits() - 1).to_le_bytes());
        let below = load(&artifact);
        assert_eq!(below.action_scores(&v, &mut b, &legal, 0.2, 0.02, &mut ws), cheap);
        assert!(!ws.used_teacher());
        artifact[56..60].copy_from_slice(&gap.to_le_bytes());
        let mut boundary = load(&artifact);
        assert_eq!(boundary.action_scores(&v, &mut b, &legal, 0.2, 0.02, &mut ws), expert);
        assert!(ws.used_teacher());
        let expected = reference(&small, &v, &mut b, &[-1], 0.2, 0.02);
        assert_eq!(boundary.action_scores(&v, &mut b, &[-1], 0.2, 0.02, &mut ws), expected);
        assert!(!ws.used_teacher());
        let expected = reference(&full, &v, &mut b, &legal, 1.0, 0.0);
        assert_eq!(boundary.action_scores(&v, &mut b, &legal, 1.0, 0.0, &mut ws), expected);
        assert!(ws.used_teacher());
        let expected = reference(&full, &v, &mut b, &[99], 0.2, 0.02);
        assert_eq!(boundary.action_scores(&v, &mut b, &[99], 0.2, 0.02, &mut ws), expected);
        assert!(ws.used_teacher());

        // Even a singleton must not authorize a nonfinite cheap score.
        boundary.cascade.as_mut().unwrap().pol_state.bias[0] = f32::NAN;
        let expected = reference(&full, &v, &mut b, &[-1], 0.2, 0.02);
        assert_eq!(boundary.action_scores(&v, &mut b, &[-1], 0.2, 0.02, &mut ws), expected);
        assert!(ws.used_teacher());
        full.action_scores(&v, &mut b, &legal, 0.2, 0.02, &mut ws);
        assert!(!ws.used_teacher());
    });
}

#[test]
fn probe_cascade_scores_force_calibrated_heads_and_reject_invalid_menus() {
    let (mut b, mut v) = fixture();
    let (base, narrow, artifact) = cascade_bytes(&v);
    with_model_files(|teacher, compact| {
        std::fs::write(teacher, &base).unwrap();
        std::fs::write(compact, &artifact).unwrap();
        let gate = GkNet::load_cascade(teacher, compact, v.vocab_hash, 0.2, 0.02).unwrap();
        let full = GkNet::load(teacher, Some(v.vocab_hash)).unwrap();
        let small = GkNet::from_reader(&narrow[..], teacher, Some(v.vocab_hash)).unwrap();
        let mut ws = PolicyWorkspace::default();
        // Separate physical positions with identical cards force a native fallback at threshold zero.
        let duplicate = b.add_card(data!({"id":"a","upgradeCount":1,"lessonValueAdd":14}));
        b.pools.hand.push(duplicate);
        for legal in [&[-3, 2, -1, 0, -2][..], &[3, 0], &[-1]] {
            let expert = reference(&full, &v, &mut b, legal, 0.2, 0.02);
            let cheap = reference(&small, &v, &mut b, legal, 0.2, 0.02);
            if legal == [3, 0] {
                assert_ne!(cheap, expert);
                assert_eq!(gate.action_scores(&v, &mut b, legal, 0.2, 0.02, &mut ws), expert);
                assert!(ws.used_teacher());
            }
            for (force_full, expected) in [(false, cheap), (true, expert)] {
                let got = gate.probe_cascade_scores(&v, &mut b, legal, force_full, &mut ws).unwrap();
                assert!(got.iter().map(|s| s.to_bits()).eq(expected.iter().map(|s| s.to_bits())));
                assert_eq!(ws.used_teacher(), force_full);
            }
            let route = reference(&full, &v, &mut b, legal, 1.0, 0.1);
            assert_eq!(gate.action_scores(&v, &mut b, legal, 1.0, 0.1, &mut ws), route);
            assert!(ws.used_teacher());
        }
        for invalid in [&[][..], &[0, 4], &[256], &[-4], &[i32::MIN]] {
            assert!(gate.probe_cascade_scores(&v, &mut b, invalid, true, &mut ws).is_none());
            assert!(!ws.used_teacher());
        }
        assert!(full.probe_cascade_scores(&v, &mut b, &[-1], true, &mut ws).is_none());
        v.vocab_hash ^= 1;
        assert!(gate.probe_cascade_scores(&v, &mut b, &[-1], false, &mut ws).is_none());
        v.vocab_hash ^= 1;
        v.n_cards += 1;
        assert!(gate.probe_cascade_scores(&v, &mut b, &[-1], true, &mut ws).is_none());
        assert!(!ws.used_teacher());
    });
}

#[test]
fn cascade_rejects_unbound_and_malformed_files() {
    use sha2::{Digest, Sha256};
    let (_, v) = fixture();
    let (base, _, blob) = cascade_bytes(&v);
    with_model_files(|teacher, compact| {
        std::fs::write(teacher, &base).unwrap();
        std::fs::write(compact, &blob).unwrap();
        assert!(GkNet::load_cascade(teacher, compact, v.vocab_hash, 0.2, 0.0).is_err());
        assert!(GkNet::load_cascade(teacher, compact, v.vocab_hash ^ 1, 0.2, 0.02).is_err());
        let reject = |bytes: &[u8]| {
            std::fs::write(compact, bytes).unwrap();
            assert!(GkNet::load_cascade(teacher, compact, v.vocab_hash, 0.2, 0.02).is_err());
        };
        for (offset, value) in [(0, 0), (8, u32::MAX), (40, u32::MAX),
            (48, 0.2f32.to_bits() + 1), (52, 0), (56, f32::NAN.to_bits()), (56, (-1.0f32).to_bits()),
            (60, 0), (60, 19), (60, u32::MAX), (64, f32::INFINITY.to_bits()),
            (blob.len() - 4, f32::NAN.to_bits())] {
            let mut bad = blob.clone();
            bad[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            reject(&bad);
        }
        reject(&blob[..blob.len() - 1]);
        let mut trailing = blob.clone();
        trailing.push(0);
        reject(&trailing);
        for mut bad in [base[..base.len() - 1].to_vec(), [base.as_slice(), &[0]].concat(),
                        net_bytes(&v, false, [7, 11, 19, 9]), base.clone()] {
            if bad.len() == base.len() { bad[44..48].copy_from_slice(&f32::NAN.to_le_bytes()); }
            let mut bound = blob.clone();
            bound[8..40].copy_from_slice(&Sha256::digest(&bad));
            std::fs::write(teacher, &bad).unwrap();
            reject(&bound);
        }
    });
}

#[test]
fn policy_uses_pool_multisets_not_deck_positions() {
    let (mut b, vocab) = fixture();
    let net = net(&vocab, true, [7, 11, 19, 9]);
    let mut ws = PolicyWorkspace::default();
    let legal = [-1, -2, 0, 2];
    let before = net.action_scores(&vocab, &mut b, &legal, 3.0, 1.0, &mut ws).to_vec();
    b.pools.deck.reverse();
    b.pools.grave.reverse();
    b.pools.hold.reverse();
    let after = net.action_scores(&vocab, &mut b, &legal, 3.0, 1.0, &mut ws);
    for (&a, &z) in before.iter().zip(after) { assert!((a - z).abs() < 2e-6); }
}

#[test]
#[ignore = "local release-mode microbenchmark, no timing assertion"]
fn public_policy_timing() {
    use std::{hint::black_box, time::Instant};
    let (mut b, vocab) = fixture();
    let net = net(&vocab, true, [32, 64, 256, 64]);
    let mut ws = PolicyWorkspace::default();
    let legal = [2, -2, 0, -1];
    let expected = reference(&net, &vocab, &mut b, &legal, 5.0, 1.0);
    assert_eq!(net.action_scores(&vocab, &mut b, &legal, 5.0, 1.0, &mut ws), expected);
    let t = Instant::now();
    for _ in 0..128 { black_box(reference(&net, &vocab, &mut b, &legal, 5.0, 1.0)); }
    let full = t.elapsed();
    let t = Instant::now();
    for _ in 0..128 { black_box(net.action_scores(&vocab, &mut b, &legal, 5.0, 1.0, &mut ws)); }
    eprintln!("128 synthetic public decisions, same kernels: extract+full+blend {full:?}, fused {:?}", t.elapsed());
}

// Same public board, legal faces, pooled widths and output head. Only the
// state trunk changes, exactly as in the compressed GKNN0002. This measures
// fused inference, not rollout throughput or expected game score.
#[test]
#[ignore = "local release-mode matched policy width timing"]
fn public_policy_width_timing() {
    use std::{hint::black_box, time::Instant};
    let (mut b, v) = fixture();
    let nets = [net(&v,true,[32,64,256,64]), net(&v,true,[32,64,64,64])];
    let mut ws = [PolicyWorkspace::default(), PolicyWorkspace::default()];
    let legal = [2,-2,0,-1];
    let mut elapsed = [[0u128; 9]; 2];
    for (n,s) in nets.iter().zip(&mut ws) { black_box(n.action_scores(&v,&mut b,&legal,0.20,0.02,s)); }
    for round in 0..9 {
        for i in [round % 2,1-round % 2] {
            let start = Instant::now();
            for _ in 0..128 { black_box(nets[i].action_scores(&v,&mut b,&legal,0.20,0.02,&mut ws[i])); }
            elapsed[i][round] = start.elapsed().as_nanos();
        }
    }
    for timings in &mut elapsed { timings.sort_unstable(); }
    eprintln!("public-width-128 teacher_ns={} compact_ns={} ratio={:.4}",elapsed[0][4],elapsed[1][4],
        elapsed[0][4] as f64 / elapsed[1][4] as f64);
}

#[test]
fn public_card_profiles_resolve_upgrade_fallback_and_unknown() {
    let (mut b, vocab) = fixture();
    let st = vocab.extract_state(&mut b, Some(&[0, 2]));
    assert_eq!(st.hand_ids, [vocab.card_idx("a"), vocab.card_idx("a"), 0]);
    assert_eq!(&st.hand_feats[0][..3], &[1.0, 0.0, 0.0]); // upgraded Active form
    assert_eq!(&st.hand_feats[1][..3], &[0.0, 1.0, 0.0]); // level 2 falls back to base
    assert_eq!(&st.hand_feats[2][..CARD_STATIC_DIM], &[0.0; CARD_STATIC_DIM]);
    assert_eq!(st.hand_feats.iter().map(|f| f[27]).collect::<Vec<_>>(), [1.0, 0.0, 1.0]);
}
