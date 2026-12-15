"""Offline checks for the paired score and forecast reports."""
import io
import json
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

if __package__:
    from . import seedlock_opening as opening, seedlock_view as view
    from . import seedlock_pgo as pgo, seedlock_replays as replays, seedlock_report as report
    from . import train_seed_prior as prior
else:
    import seedlock_opening as opening
    import seedlock_view as view
    import seedlock_pgo as pgo
    import seedlock_replays as replays
    import seedlock_report as report
    import train_seed_prior as prior


class Prior(unittest.TestCase):
    search = Path(__file__).resolve().parents[1] / "crates/engine-core/src/search"

    def test_deployed_feature_contract(self):
        with (self.search / "prior.tsv").open(encoding="utf-8") as weights:
            self.assertEqual(weights.readline().rstrip(), prior.MODEL_HEADER)

    @staticmethod
    def sample(columns, case, card_id=1, drink_id=1):
        # Pack the exact public fields checked by NnVocab::extract_state in Rust.
        g = [0.] * 64
        for i, value in zip(columns, case["global"]):
            g[i] = value
        n = case["hand"]
        row = struct.pack("<64f8B3f", *g, n, 0, 0, 0, 1, 0, 3, 1, 0, 0, 1)
        row += struct.pack("<H", card_id) * n + bytes((n - 1) * 112)
        row += struct.pack("<80x2f24x", *case["card"])
        # Drink, last hand slot, end. Position in the menu is not a hand index.
        return row + struct.pack("<H3B3H3B", drink_id, 1, 0, 2, drink_id, card_id, 0, 0, n - 1, 0)

    def test_training_features_match_shared_boundaries(self):
        fixture = json.loads((self.search / "prior_cases.json").read_text(encoding="utf-8"))
        columns, cases = fixture["columns"], fixture["cases"]
        rows = [self.sample(columns, case) for case in cases]
        rows += [self.sample(columns, cases[0], card_id=0), self.sample(columns, cases[0], drink_id=0)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prior.gkds"
            path.write_bytes(struct.pack("<8sIIIQQ", b"GKDS0001", 2, 2, 1, 42, len(rows)) + b"".join(rows))
            decoded = list(prior.samples(path, [["card"], ["drink"], []], 42))
        self.assertEqual(len(decoded), len(cases))  # Neither UNK may alias a trained ID.
        for case, (ctx, menu, chosen) in zip(cases, decoded):
            with self.subTest(turn=case["turn"]):
                self.assertEqual(ctx + [menu[chosen][1]], case["features"])
                self.assertEqual(menu, [(2, 30), (1, case["features"][-1]), (0, 30)])
                self.assertEqual(chosen, 1)


class Opening(unittest.TestCase):
    def test_prefix_ends_before_action_without_labels_or_future(self):
        selected = dict(obs={"turn": 1}, action=["select", [0]], result=3)
        source = dict(id="x", score=2000, seed=42, steps=[
            dict(obs={}, action=["play", 1]), selected, dict(obs={"turn": 2}, action=["end"]),
            dict(obs={"turn": 3}, action=["play", 2])])
        prefix = opening.truncate(source, 2)
        self.assertEqual(prefix, dict(id="x", steps=[
            dict(obs={}, action=["play", 1]), dict(obs={"turn": 1}, action=["select", [0]]),
            dict(obs={"turn": 2})]))
        self.assertEqual(opening.truncate(source, 0), dict(id="x", steps=[dict(obs={})]))
        for step in (-1, 4):
            with self.assertRaises(ValueError):
                opening.truncate(source, step)

    @staticmethod
    def quote(rows):
        return dict(schema="opening-prices.v1", hindsight=False, actions=[["play", 0], ["end"]],
                    worlds=len(rows), estimates=rows)

    def test_value_of_information_and_held_out_evaluation(self):
        hi, lo = [100, 100], [25, 25]
        shared = opening.summarize(self.quote([[hi, hi], [lo, hi]]))
        self.assertEqual(shared, dict(worlds=2, actions=2, solves=8, shared=1, pooled=1., cross=1.))
        conflict = opening.summarize(self.quote([[hi, lo], [lo, hi]]))
        self.assertEqual((conflict["shared"], conflict["pooled"], conflict["cross"]), (0, .5, .5))
        # The best action can reverse between two calls. Clipping this ratio
        # to one would overstate the benefit of learning the hidden deal.
        flip = [[100, 25], [25, 100]]
        noise = opening.summarize(self.quote([flip, flip[::-1]]))
        self.assertEqual((noise["shared"], noise["pooled"], noise["cross"]), (1, 1., 2.))
        uneven = [[[50, 60], [70, 45]], [[95, 65], [30, 20]]]
        swapped = [[cell[::-1] for cell in row] for row in uneven]
        self.assertEqual(opening.summarize(self.quote(uneven)), opening.summarize(self.quote(swapped)))

    def test_grid_must_cover_every_action_and_world_twice(self):
        hi = [100, 100]
        ok = self.quote([[hi, hi], [hi, hi]])
        for edits in (dict(worlds=1), dict(schema="other"), dict(hindsight=True), dict(worlds=3),
                      dict(actions=[["end"]]), dict(estimates=[[hi, hi], [hi]])):
            with self.assertRaises(ValueError):
                opening.summarize(dict(ok, **edits))
        for pair in ([1], [0, 1], [True, 2], [1, None], [1, 2, 3]):
            with self.assertRaises(ValueError):
                opening.summarize(self.quote([[hi, hi], [pair, hi]]))


class Reports(unittest.TestCase):
    def test_pgo_uses_disjoint_noncore_local_inputs_and_requires_complete_results(self):
        problems = [dict(id=k, core=k == "core", tags=dict(mechanic="stance"))
                    for k in ("core", "a", "b", "no_seed")]
        cases = [dict(id=k, slot=i, seed=i + 1 if k != "no_seed" else 0)
                 for i, k in enumerate(("core", "no_seed", "a", "a", "b"))]
        blind, visible = pgo.batches({"problems": problems}, cases)
        self.assertEqual((blind, visible), ([cases[2]], [cases[-1]]))
        with self.assertRaises(ValueError):
            pgo.batches(problems, cases[:-1])
        result = dict(blind[0], errors=0, illegal=0, finished=True)
        pgo.check_results([result], blind)
        for edits in (dict(errors=1), dict(illegal=1), dict(finished=False), dict(seed=1)):
            with self.assertRaises(ValueError):
                pgo.check_results([dict(result, **edits)], blind)

    def test_local_sheet_checks_seeds_complete_replay_and_clocks(self):
        k = ("x", 1)
        game = dict(id="x", slot=1, seed=12345, elapsed_ms=5000.062, finished=True, plan="p", stage="s",
                    score=7, steps=4, errors=0, illegal=0)
        case = dict(id="x", slot=1, seed=12345)
        replay = dict(schema="local-blind-trace.v1", score=7, steps=4)
        with tempfile.TemporaryDirectory() as root, redirect_stdout(io.StringIO()):
            source, dest = Path(root) / "base.csv", Path(root) / "new.csv"
            source.write_text("id,slot,plan,stage,v11_score,v11_ms\nx,1,p,s,9,8100\n", encoding="utf-8")

            def export(g=game, cases=None, judged=replay):
                report.extend_local_sheet(source, dest, "v20_5", {k: g}, cases or [case], {k: judged})

            for change in (dict(seed=88), dict(finished=False), dict(errors=1), dict(illegal=1),
                           dict(openRequestMs=3), dict(stage="other"), dict(elapsed_ms=float("nan"))):
                with self.assertRaises(ValueError):
                    export(g=dict(game, **change))
            with self.assertRaises(ValueError):
                export(cases=[case, case])
            for change in (dict(steps=3), dict(score=6), dict(schema="other")):
                with self.assertRaises(ValueError):
                    export(judged=dict(replay, **change))
            self.assertFalse(dest.exists())
            export()
            self.assertEqual(dest.read_text(encoding="utf-8").splitlines()[1], "x,1,p,s,9,8100,7,5000.062")
            self.assertEqual(view.series(dest, True)["versions"], ["v11", "v20_5"])

    def test_extended_sheet_keeps_time_and_prefix_but_drops_actions_and_secrets(self):
        k = ("x", 1)
        stats = dict(firstLockTurn=2, firstPlanScore=9, lastPlanScore=10,
                     beforePlanMs=20.0, agreementAtSearch=3)
        receipts = {k: dict(seedSearch=stats, elapsed_ms=500., openRequestMs=100.,
                            stepRequestMs=[30., 50.], stepMs=[20., 300.],
                            ponder=dict(overlapMs=15.), finished=True, over_steps=0, score=10,
                            evalId="private", seed=0)}
        server = {k: dict(score=10, route="p0 d1", decisions=2)}
        reference = {k: dict(score=11, route="p0 p2", decisions=2)}
        with tempfile.TemporaryDirectory() as root, redirect_stdout(io.StringIO()):
            source = Path(root) / "in.csv"
            dest = Path(root) / "out.csv"
            source.write_text("id,slot,reference\nx,1,11\n", encoding="utf-8")
            report.extend_sheet(source, dest, "v-test", receipts, server, reference)
            text = dest.read_text(encoding="utf-8")
            self.assertEqual(text.splitlines()[1], "x,1,11,10,335,500,2,0,0,1,1,3,180,15")
            self.assertIn("v-test_http_ms,v-test_overlap_ms", text)
            self.assertNotIn("private", text)
            with self.assertRaises(FileExistsError):
                report.extend_sheet(source, dest, "v-test", receipts, server, reference)
            with self.assertRaises(ValueError):
                report.extend_sheet(dest, source, "v-test", receipts, server, reference)
            with self.assertRaises(ValueError):
                report.extend_sheet(source, dest, "v-test", receipts, server, server)

            del stats["agreementAtSearch"]
            plain = Path(root) / "legacy.csv"
            report.extend_sheet(source, plain, "v-old", receipts, server, reference)
            text = plain.read_text(encoding="utf-8")
            self.assertNotIn("agreement_at_search", text)
            self.assertEqual(text.splitlines()[1], "x,1,11,10,335,500,2,0,0,1,1,180,15")
            for overlap in (-0.01, 181):
                receipts[k]["ponder"]["overlapMs"] = overlap
                with self.assertRaisesRegex(ValueError, "inconsistent hosted clocks"):
                    report.extend_sheet(source, plain, "v-old", receipts, server, reference)

    def test_quoted_continuations_require_prior_lock_and_identical_replay_prefixes(self):
        raw = dict(id="x", step=3, lockedAtStep=2, score=200, budgetMs=150, hindsight=False)
        def quote(**edits):
            return replays.checked_quote(("run", "x", 1), 3, 150, dict(raw, **edits))
        result = quote()
        for edits in [dict(lockedAtStep=4), dict(id="y"), dict(step=4), dict(score=None),
                      dict(hindsight=True), dict(budgetMs=200)]:
            with self.assertRaises(ValueError):
                quote(**edits)
        report.check_pair(("x", 1), result, dict(result, budgetMs=500))
        for other in [dict(result, replayRun="other"), dict(result, step=2), dict(id="x", score=200)]:
            with self.assertRaises(ValueError):
                report.check_pair(("x", 1), result, other)

    def test_prefix_requires_unique_length_within_rounding_error(self):
        row = {"seedSearch": {"firstPlanScore": 0, "beforePlanMs": 1.008},
               "stepMs": [.5, .5, 3.]}
        self.assertEqual(report.opening_length(row), 2)
        row["stepMs"].insert(2, .01)
        self.assertIsNone(report.opening_length(row))
        row["seedSearch"]["beforePlanMs"] = 0
        self.assertEqual(report.opening_length(row), 0)
        row["seedSearch"]["firstPlanScore"] = None
        self.assertIsNone(report.opening_length(row))

    def test_both_verified_prefixes_must_match_until_later_first_plan(self):
        key = ("x", 0)
        def receipt(t, **more):
            return {key: dict(seedSearch=dict(firstPlanScore=99, beforePlanMs=t, **more),
                              score=99, elapsed_ms=500, stepMs=[10., 20., 30.])}
        a, b = receipt(10., agreementAtSearch=1), receipt(30.)
        server = {key: dict(decisions=3, route="p0 d1 p0", score=99)}
        ref = {key: dict(decisions=3, route="p0 d2 p0", score=102)}
        self.assertEqual(report.prefix_match(key, a, server, ref), (1, 1))
        self.assertEqual(report.prefix_match(key, a, server, ref, b), (2, 0))
        self.assertEqual(report.prefix_match(key, b, ref, server, a), (2, 0))
        ref[key]["route"] = "p0 d1 p1"
        self.assertEqual(report.prefix_match(key, a, server, ref, b), (2, 1))
        out = io.StringIO()
        with redirect_stdout(out):
            report.compare_openings([key], a, server, ref, b)
        self.assertIn("equal-prefix/first", out.getvalue())
        self.assertIn("mean compute=0.500s", out.getvalue())
        b[key]["seedSearch"]["firstPlanScore"] = None
        self.assertEqual(report.prefix_match(key, a, server, ref, b), (None, None))

    def test_journal_allows_retry_only_after_an_incomplete_attempt(self):
        ok = dict(id="x", slot=0, evalId="a", openRequestMs=1., finished=True, score=5)
        incomplete = dict(ok, finished=False, score=0)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "receipt.jsonl"

            def read(*rows):
                path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
                with redirect_stdout(io.StringIO()):
                    return report.read(path)

            self.assertEqual(read(incomplete, ok), {("x", 0): ok})
            with self.assertRaises(ValueError):
                read(ok, ok)
            with self.assertRaises(ValueError):
                read(ok, incomplete)
            with self.assertRaises(ValueError):
                read(incomplete, dict(ok, evalId="b"))

    def test_view_requires_all_versions_and_consistent_request_clocks(self):
        header = "id,slot,mechanic,reference,v11,v11_compute_ms,v11_wall_ms"
        item = "A,0,review,20,19,175,400"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sheet.csv"

            def series(tags="", times=""):
                path.write_text(f"{header}{tags}\n{item}{times}\n", encoding="utf-8")
                return view.series(path, False)

            self.assertEqual(report.sheet_ms(5000.062), 5000.062)
            self.assertEqual(report.sheet_ms(5000.0), 5000)
            self.assertFalse(series()["transport"])
            tags = ",v11_http_ms,v11_overlap_ms"
            item = "A,0,review,20,19,175.062,5000.062"
            precise = series(tags, ",4880.1,55.1")
            self.assertGreater(precise["cases"][0][2]["v11"][2], 5000)
            item = "A,0,review,20,19,175,400"
            rows = series(tags, ",280,55")
            self.assertTrue(rows["transport"])
            self.assertEqual(rows["cases"][0][2]["v11"], [19, 175, 400, None, 280, 55])
            self.assertFalse(series(tags + ",v12_score,v12_compute_ms,v12_wall_ms",
                                    ",280,55,22,30,255")["transport"])
            for value in (",410,185", ",280,17", ",222,-3"):
                with self.assertRaises(ValueError):
                    series(tags, value)

    def test_local_trace_checks_every_step_and_excludes_the_first_plan(self):
        k = ("x", 0)
        receipt = dict(seed=27, score=110, steps=3, stepMs=[5.01, 20., 0.1], rollouts=107)
        basic = dict(id="x", slot=0, turn=1)
        first = dict(basic, step=0, action=["play", 1], meta={}, elapsedMs=5.005, rollouts=7)
        second = dict(basic, step=1, action=["drink", 0], meta=dict(planScore=110, lockTurn=1),
                      elapsedMs=20.004, rollouts=100)
        last = dict(basic, step=2, action=["end"], meta=dict(planScore=110, lockTurn=1),
                    elapsedMs=.1, rollouts=0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "local.jsonl"

            def check(*steps, row=receipt):
                path.write_text("".join(json.dumps(x) + "\n" for x in steps), encoding="utf-8")
                return report.local_traces({k: row}, path)[k]

            t = check(first, second, last)
            self.assertEqual(t["opening"], [["play", 1]])
            self.assertEqual((t["turn"], t["pre_rollouts"], t["last"]), (1, 7, 110))
            self.assertEqual((t["first"], t["pre_ms"]), (20.004, 5.005))
            self.assertEqual(check(dict(first, meta=dict(planScore=100, lockTurn=1)),
                                   second, last)["opening"], [])
            self.assertIsNone(check(first, dict(second, meta={}), dict(last, meta={}))["opening"])
            for changed in (dict(first, elapsedMs=5.004), dict(first, id="q"), dict(first, step=1),
                            dict(first, rollouts=6)):
                with self.assertRaises(ValueError):
                    check(changed, second, last)
            for bad in (dict(receipt, openRequestMs=20.), dict(receipt, steps=4)):
                with self.assertRaises(ValueError):
                    check(first, second, last, row=bad)
            with self.assertRaises(ValueError):
                check(first, second)
            with self.assertRaises(ValueError):
                check(first, second, last, last)

    def test_local_prefixes_include_select_order_and_length_and_require_both_plans(self):
        a = [["play", 0], ["select", [2, 0]]]
        b = [["play", 0], ["select", [0, 2]]]
        keys = range(6)
        left = {k: dict(opening=x) for k, x in enumerate([a, a, a, [], None, []])}
        right = {k: dict(opening=x) for k, x in enumerate([a, b, a[:1], [], a, None])}
        self.assertEqual(report.local_openings(keys, left, right),
                         {"same-opening": [0, 3], "other-opening": [1, 2], "unresolved": [4, 5]})

    def test_compute_includes_overlap_once(self):
        row = dict(elapsed_ms=5200., openRequestMs=200., stepRequestMs=[1000., 700.],
                   ponder=dict(overlapMs=900., attempts=2, improved=1))
        text = io.StringIO()
        with redirect_stdout(text):
            report.report_times([row])
        output = text.getvalue().splitlines()
        self.assertIn("mean 4.200s", next(x for x in output if x.startswith("compute")))
        self.assertIn("mean 5.200s", next(x for x in output if x.startswith("wall")))

    def test_background_counts_are_distinct_from_active_search_stops(self):
        timing = dict(openRequestMs=50., stepRequestMs=[80.], elapsed_ms=200.)
        prior = dict(attempts=1, improved=0, overlapMs=25.)
        new = dict(prior, pauses=1, skipped=5)
        out = io.StringIO()
        with redirect_stdout(out):
            report.report_times([dict(timing, ponder=prior), dict(timing, ponder=new)])
        self.assertIn("background pauses=1  skipped=5  receipts=1/2", out.getvalue())
        self.assertIn("attempts=2  accepted=0", out.getvalue())

    def test_first_loss_reports_observation_and_preserves_older_receipts(self):
        stats = dict(firstLockTurn=2, beforePlanMs=50., scanMs=20., retired=True, lastPlanScore=101)
        row = dict(id="x", slot=1, score=99, seedSearch=stats)
        loss = dict(step=4, turn=3, reason="public-contradiction", predictedScore=55, observedScore=51)
        out = io.StringIO()
        with redirect_stdout(out):
            report.report_times([row, dict(row, slot=2, seedSearch=dict(stats, loss=loss))])
        self.assertIn("retired=2", out.getvalue())
        self.assertIn("lost lock x#2  observation=4  turn=3", out.getvalue())
        self.assertIn("predicted=55  actual=51", out.getvalue())
        self.assertNotIn("lost lock x#1", out.getvalue())

    def test_receipts_require_complete_pairing(self):
        key = ("x", 0)
        server = {key: dict(id="x", seed_index=0, score=5, finished=True, decisions=2, over_steps=0)}
        row = dict(id="x", slot=0, score=5, finished=True, steps=2, over_steps=0,
                   openRequestMs=10., stepRequestMs=[21., 23.])
        with redirect_stdout(io.StringIO()):
            report.verify_receipts({key: row}, server)
        for override in [dict(score=6), dict(steps=1), dict(stepRequestMs=[]),
                         dict(finished=False), dict(over_steps=1)]:
            with self.assertRaises(ValueError):
                report.verify_receipts({key: dict(row, **override)}, server)
        with self.assertRaises(ValueError):
            report.verify_receipts({}, server)
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            path = Path(directory) / "full.json"
            path.write_text(json.dumps(dict(eval="run1", episodes=list(server.values()))))
            self.assertEqual(report.verified_server({key: dict(row, evalId="run1")}, path), server)
            with self.assertRaises(ValueError):
                report.verified_server({key: dict(row, evalId="run2")}, path)

    def test_retried_post_needs_a_matching_full_replay_and_clock_alignment(self):
        k = ("x", 0)
        final = dict(score=55, over_steps=0, finished=True)
        game = dict(id="x", seed_index=0, decisions=3, route="p1 p1 e", **final)
        receipt = dict(id="x", slot=0, evalId="evaluation", steps=2, stepMs=[75., 10.],
                       openRequestMs=4., stepRequestMs=[15., 3.], **final)
        steps = [dict(i=i, obs={"i": i}, action=["play", 1], token="p1",
                      client_ms=75., algo_meta=dict(planScore=55)) for i in range(2)]
        steps.append(dict(i=2, obs={"i": 2}, action=["end"], token="e",
                          client_ms=19.1, algo_meta=dict(previousPonderMs=9.1)))
        raw = dict(id="x", seed_index=0, run="run", steps=steps, route=game["route"],
                   final=dict(final, decisions=3))
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            summary = Path(folder) / "official.json"
            replay = Path(folder) / "full.json"
            summary.write_text(json.dumps(dict(eval="evaluation", run="run", episodes=[game])))
            replay.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, "step count mismatch"):
                report.verified_server({k: receipt}, summary)
            self.assertEqual(report.verified_server({k: receipt}, summary, [replay]), {k: game})
            self.assertEqual(receipt["steps"], 2)
            with self.assertRaises(ValueError):
                report.verified_server({k: receipt}, summary, [replay, replay])
            for edits in (dict(run="other"), dict(route="p1 p0 e"), dict(id="other"),
                          dict(final=dict(raw["final"], score=56)), dict(steps=steps[:2])):
                replay.write_text(json.dumps(dict(raw, **edits)))
                with self.assertRaises(ValueError):
                    report.verified_server({k: receipt}, summary, [replay])
            for change in (dict(action=["play", 0]), dict(algo_meta=dict(planScore=56)), dict(i=2),
                           dict(client_ms=76.), dict(token="p0"), dict(obs={"i": 0})):
                changed = [steps[0], dict(steps[1], **change), steps[2]]
                with self.assertRaises(ValueError):
                    report.repeated_delivery(k, receipt, game, dict(raw, steps=changed))
            with self.assertRaises(ValueError):
                report.repeated_delivery(k, dict(receipt, stepMs=[75., 10.02]), game, raw)

    def test_forecasts_use_parent_action_and_require_recorded_hand_menu(self):
        after = dict(predicted=3, observed=3)
        step = dict(action=["play", 0], obs={"hand": [{"p": 1}]})
        raw = dict(id="x", steps=[step, dict(action=["select", [0]])])
        row = dict(i=0, action=step["action"], source="locked",
                   nativeHandPlayable=[True], score=after, stamina=after, block=after)

        def result(**changes):
            return replays.audit(raw, dict(id="x", commands=[dict(row, **changes)]))

        stats, failures = result()
        self.assertFalse(failures)
        self.assertEqual(stats["menu_cards"], 1)
        self.assertEqual(result(score=dict(after, predicted=1))[1], [(0, "score")])
        self.assertEqual(result(nativeHandPlayable=[False])[1], [(0, "play 0")])
        self.assertTrue(result(source="public-unordered")[1])
        log = "opening scan complete: 12 candidates\nLOCKED on T2 via public-replay (T1_scan=51ms)"
        a = dict(id="x", commands=[dict(row, pricedWorlds=16)])
        b = dict(id="x", commands=[dict(row, pricedWorlds=14)])
        time, witness = replays.scan_result(raw, a, log)
        self.assertEqual((time, witness), (51, (12, [row])))
        self.assertEqual(witness, replays.scan_result(raw, b, log.replace("51ms", "33ms"))[1])
        self.assertNotEqual(witness, replays.scan_result(raw, b, log.replace("12 candidate", "11 candidate"))[1])
        with self.assertRaises(ValueError):
            replays.scan_result(raw, b, "")
        with self.assertRaises(ValueError):
            replays.scan_result(raw, dict(id="x", commands=[dict(row, error="forecast failed")]), log)
        with self.assertRaises(ValueError):
            result(i=1)


if __name__ == "__main__":
    unittest.main()
