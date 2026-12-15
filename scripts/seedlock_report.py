#!/usr/bin/env python3
"""Compare local gkbench eval logs or paired hosted runs, including actual episode time.

Example: python scripts/seedlock_report.py new.jsonl --base old.jsonl --trace new.trace.jsonl
Hosted JSON from gkbench_watch.py run --out can be used on either side.
Use --verify with a hosted run JSON to check local receipts against the server.
The hosted compute time subtracts HTTP and adds back simultaneous route search.
"""
import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev


def key(e):
    return e["id"], e["slot"] if "slot" in e else e["seed_index"]


def read(path):
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix == ".jsonl":
        rows = (json.loads(s) for s in text.splitlines() if s.strip())
    else:
        doc = json.loads(text)
        rows = doc["episodes"]
    result = {}
    evaluation = None
    retries = 0
    for e in rows:
        if e.get("evalId"):
            if evaluation is not None and e["evalId"] != evaluation:
                raise ValueError(f"multiple evaluation IDs in {path}")
            evaluation = e["evalId"]
        k = key(e)
        if e.get("seed", 0) and "openRequestMs" in e:
            raise ValueError(f"mixed local and hosted measurements for {k}")
        if k in result:
            # A resumed hosted run appends to its journal. Keep the last
            # attempt only when no earlier successful receipt exists.
            if (not e.get("evalId") or "openRequestMs" not in result[k]
                    or result[k].get("finished") is not False):
                raise ValueError(f"duplicate {k} in {path}")
            retries += 1
        result[k] = e
    if retries:
        print(f"{path} includes {retries} superseded incomplete attempt(s)")
    if not result:
        raise ValueError(f"empty run in {path}")
    return result


def times(values):
    if not values:
        return "unavailable"
    arr = sorted(t / 1000 for t in values)
    p50, p95 = (arr[math.ceil(p * len(arr)) - 1] for p in (.5, .95))
    return f"mean {fmean(arr):.3f}s  p50 {p50:.3f}s  p95 {p95:.3f}s  max {arr[-1]:.3f}s"


def clocks(e):
    network = e.get("openRequestMs", 0) + sum(e.get("stepRequestMs", []))
    concurrent = e.get("ponder", {}).get("overlapMs", 0)
    return e["elapsed_ms"] - network + concurrent, network, concurrent


def report_times(rows):
    rows = tuple(rows)
    compute, http, elapsed, steps, overlap = [], [], [], [], []
    for e in rows:
        if "elapsed_ms" in e:
            elapsed.append(e["elapsed_ms"])
            cost, network, concurrent = clocks(e)
            if "ponder" in e:
                overlap.append(concurrent)
            compute.append(cost)
            if "openRequestMs" in e:
                http.append(network)
        steps.extend(e.get("stepMs", []))
    if elapsed:
        print("compute  ", times(compute))
        if http:
            print("http     ", times(http))
            if overlap:
                print("overlap  ", times(overlap))
                offers = [r["ponder"] for r in rows if "ponder" in r]
                print(f"ponder   attempts={sum(x['attempts'] for x in offers)}  "
                      f"accepted={sum(x['improved'] for x in offers)}")
                counted = [x for x in offers if "pauses" in x and "skipped" in x]
                if counted:
                    print(f"background pauses={sum(x['pauses'] for x in counted)}  "
                          f"skipped={sum(x['skipped'] for x in counted)}  "
                          f"receipts={len(counted)}/{len(offers)}")
            print("wall     ", times(elapsed))
            for threshold in [3000, 5000, 10000, 15000]:
                print(f"within {threshold // 1000:2}s  "
                      f"compute={sum(t <= threshold for t in compute)}/{len(compute)}  "
                      f"wall={sum(t <= threshold for t in elapsed)}/{len(elapsed)}")
        if steps:
            print("decision ", times(steps))
    estimates = [r["searchMs"] for r in rows if "replayRun" in r]
    if estimates:
        print("replay continuation search only ", times(estimates))
    server = [e["secs"] * 1000 for e in rows if e.get("secs") is not None]
    if server:
        print("server   ", times(server))
    stats = [e["seedSearch"] for e in rows if "seedSearch" in e]
    if stats:
        locks = [s["firstLockTurn"] for s in stats if s["firstLockTurn"] is not None]
        print(f"locked={len(locks)}/{len(stats)}  "
              f"mean turn={fmean(locks) if locks else float('nan'):.2f}  "
              f"retired={sum(s['retired'] for s in stats)}")
        for row in rows:
            loss = row.get("seedSearch", {}).get("loss")
            if loss:
                name, slot = key(row)
                print(f"lost lock {name}#{slot}  observation={loss['step']}  turn={loss['turn']}  "
                      f"reason={loss['reason']}  predicted={loss['predictedScore']}  actual={loss['observedScore']}")
        print("scan     ", times([s["scanMs"] for s in stats]))
        print("before first plan ", times([s["beforePlanMs"] for s in stats]))
        planned = [r for r in rows if r.get("seedSearch", {}).get("lastPlanScore") is not None]
        exact = sum(r["score"] == r["seedSearch"]["lastPlanScore"] for r in planned)
        print(f"last plan matched={exact}/{len(planned)}  unplanned={len(stats)-len(planned)}")
        paused = [s["agreementAtSearch"] for s in stats if "agreementAtSearch" in s]
        if paused:
            print(f"independent agreement={len(paused)}/{len(stats)}  at first search={paused.count(1)}")


def repeated_delivery(k, receipt, episode, replay):
    """Account for one lost response on older clients, without editing either clock."""
    steps, final = replay["steps"], replay["final"]
    if (len(steps) != receipt["steps"] + 1 or len(steps) != episode["decisions"]
            or len(receipt["stepMs"]) != receipt["steps"]
            or final["decisions"] != len(steps)
            or any(final[f] != receipt[f] for f in ("score", "finished", "over_steps"))
            or replay["route"] != episode["route"]
            or " ".join(t["token"] for t in steps) != replay["route"]):
        raise ValueError(f"replay totals or route mismatch for {k}")

    def delivery(step):
        return step["action"], step["client_ms"], step["algo_meta"]

    duplicates = [i for i in range(1, len(steps))
                  if steps[i]["client_ms"] > 0 and steps[i]["algo_meta"]
                  and delivery(steps[i-1]) == delivery(steps[i])]
    if len(duplicates) != 1:
        raise ValueError(f"expected one unambiguous repeated command for {k}")
    duplicate = duplicates[0]
    for i, step in enumerate(steps):
        # The foreground times and client_ms are rounded independently.
        # client_ms also includes any concurrent work on the previous turn.
        ms = receipt["stepMs"][i - int(i >= duplicate)]
        elapsed = ms + step["algo_meta"].get("previousPonderMs", 0)
        if (i != step["i"] or i != step["obs"]["i"]
                or not math.isclose(step["client_ms"], elapsed, rel_tol=0, abs_tol=.010001)):
            raise ValueError(f"replay index or decision clock mismatch for {k} at {i}")
    return duplicate


def verify_receipts(receipts, server, retries=None):
    retries = retries or {}
    if not retries.keys() <= receipts.keys():
        raise ValueError("unexpected retry replay outside this run")
    if receipts.keys() != server.keys():
        raise ValueError(f"missing on server={len(receipts.keys()-server.keys())} "
                         f"missing locally={len(server.keys()-receipts.keys())}")
    for k, r in receipts.items():
        if "openRequestMs" not in r or "seed_index" not in server[k]:
            raise ValueError("verification needs a hosted receipt JSONL and server run JSON")
        for name in ["score", "finished", "over_steps"]:
            if r[name] != server[k].get(name, 0):
                raise ValueError(f"{name} mismatch for {k}")
        if len(r["stepRequestMs"]) != r["steps"]:
            raise ValueError(f"step count mismatch for {k}")
        if k in retries:
            index = repeated_delivery(k, r, server[k], retries[k])
            print(f"confirmed duplicate delivery {k} at server step {index}: "
                  f"local={r['steps']} server={server[k]['decisions']}")
        elif r["steps"] != server[k]["decisions"]:
            raise ValueError(f"step count mismatch for {k}")
    print(f"verified {len(receipts)-len(retries)} exact receipts against server episodes")
    if retries:
        print(f"separately reconciled {len(retries)} with documented duplicate delivery")


def verified_server(receipts, path, retry_paths=()):
    server = read(path)
    ids = {row["evalId"] for row in receipts.values() if row.get("evalId")}
    header = json.loads(path.read_text(encoding="utf-8-sig"))
    if ids and ids != {header.get("eval")}:
        raise ValueError("hosted receipt and server evaluation IDs differ")
    retries = {}
    for replay_path in retry_paths:
        raw = json.loads(replay_path.read_text(encoding="utf-8-sig"))
        k = key(raw)
        if (not ids or not header.get("run") or raw["run"] != header["run"] or k in retries
                or k not in receipts or receipts[k].get("evalId") != header.get("eval")):
            raise ValueError(f"wrong or duplicate retry replay for {k}")
        retries[k] = raw
    verify_receipts(receipts, server, retries)
    return server


def check_pair(k, a, b):
    if a.get("seed") != b.get("seed") and (a.get("seed") or b.get("seed")):
        raise ValueError(f"local/hosted mismatch or different local seeds for {k}")
    if "replayRun" in a or "replayRun" in b:
        if a.get("replayRun") != b.get("replayRun") or a.get("step") != b.get("step"):
            raise ValueError(f"cannot pair different replay decision points for {k}")


def compare(label, keys, a, b):
    # Match the existing CLI for zero scores. Include all scores in arithmetic
    # means and wins, but explicitly report the denominator of the log ratio.
    logs = []
    problems = defaultdict(list)
    w = t = l = 0
    for k in keys:
        x, y = a[k]["score"], b[k]["score"]
        w += x > y
        t += x == y
        l += x < y
        if x > 0 and y > 0:
            value = math.log(x / y)
            logs.append(value)
            problems[k[0]].append(value)
    geo = math.exp(fmean(logs)) if logs else float("nan")
    # Cluster the log-mean standard error by problem to allow correlated slots.
    m = len(problems)
    se = float("nan")
    if m > 1:
        mean = fmean(logs)
        se = geo * stdev(sum(v - mean for v in vs) for vs in problems.values()) * math.sqrt(m) / len(logs)
    error = f"{se:.4f}" if math.isfinite(se) else "n/a"
    av, bv = (fmean(d[k]["score"] for k in keys) for d in (a, b))
    print(f"{label:<16} n={len(keys):3}  {av:>10,.0f} / {bv:>10,.0f}  "
          f"geo={geo:.4f}  SE={error}  positives={len(logs)}  W/T/L={w}/{t}/{l}")


def opening_length(receipt):
    """Locate the first planned action in v12+ receipts, or abstain.

    beforePlanMs is the unrounded sum of all earlier decisions. stepMs is
    rounded to 0.01 ms per action. Refuse a match if rounding could change
    the answer, even when the first compatible length looks likely.
    """
    stats = receipt["seedSearch"]
    if stats["firstPlanScore"] is None:
        return None
    target = stats["beforePlanMs"]
    elapsed = 0.0
    possible = []
    for i, duration in enumerate(receipt["stepMs"]):
        if abs(target - elapsed) <= .005 * i + 1e-6:
            possible.append(i)
        elapsed += duration
    return possible[0] if len(possible) == 1 else None


def prefix_match(k, receipts, server, reference, base_receipts=None):
    if "seedSearch" not in receipts[k]:
        raise ValueError("opening analysis needs seedSearch in the hosted receipt")
    n = opening_length(receipts[k])
    if n is None:
        return None, None
    if base_receipts is not None:
        other = opening_length(base_receipts[k])
        if other is None:
            return None, None
        n = max(n, other)
    ours, theirs = server[k], reference[k]
    if any(not row.get("route") or len(row["route"].split()) != row["decisions"]
           for row in (ours, theirs)):
        raise ValueError(f"need complete route tokens for {k}")
    return n, int(ours["route"].split()[:n] == theirs["route"].split()[:n])


def sheet_ms(ms):
    # Use the clock precision of the local receipts. Whole milliseconds
    # can place a measurement just over a budget on the wrong side.
    value = round(ms, 4)
    return int(value) if value == int(value) else value


def sheet_rows(source, version, receipts):
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", version):
        raise ValueError("use an alphanumeric version name with hyphens or underscores")
    with source.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = list(reader.fieldnames or [])
    if version == "reference" or version in fields or version + "_score" in fields:
        raise ValueError(f"{version} already exists or is reserved")
    keys = [(r["id"], int(r["slot"])) for r in rows]
    if len(set(keys)) != len(keys) or set(keys) != receipts.keys():
        raise ValueError("the sheet and verified run must cover the same unique episodes")
    return fields, rows, keys


def save_sheet(output, version, fields, rows):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"exported {version} for {len(rows)} episodes to {output}")


def extend_local_sheet(source, output, version, receipts, cases, judged):
    """Append the exact case list only after independent trace-check replay."""
    fields, rows, keys = sheet_rows(source, version, receipts)
    expected = {key(e): e for e in cases}
    if len(expected) != len(cases) or expected.keys() != receipts.keys() or judged.keys() != expected.keys():
        raise ValueError("local cases, receipts and rejudged traces must have the same unique keys")
    score, ms = version + "_score", version + "_ms"
    for k, row in zip(keys, rows):
        game = receipts[k]
        check_pair(k, game, expected[k])
        if ("openRequestMs" in game or not game.get("finished") or game.get("illegal") or game.get("errors")
                or not game.get("seed") or not (0 < game["elapsed_ms"] < math.inf)):
            raise ValueError(f"need a complete local episode for {k}")
        if any(row.get(f) != game[f] for f in ("plan", "stage")):
            raise ValueError(f"local sheet plan or stage mismatch for {k}")
        replay = judged[k]
        if (replay.get("schema") != "local-blind-trace.v1" or replay.get("score") != game["score"]
                or replay.get("steps") != game["steps"]):
            raise ValueError(f"rejudged trace mismatch for {k}")
        row[score], row[ms] = game["score"], sheet_ms(game["elapsed_ms"])
    save_sheet(output, version, fields + [score, ms], rows)


def extend_sheet(source, output, version, receipts, server, reference):
    """Append one verified run without exporting private traces, keys or commands."""
    fields, rows, keys = sheet_rows(source, version, receipts)
    tags = ["score", "compute_ms", "wall_ms", "lock_turn", "plan_error", "over",
            "opening_steps", "opening_matches_reference"]
    if any("agreementAtSearch" in e.get("seedSearch", {}) for e in receipts.values()):
        tags.append("agreement_at_search")
    if any(server[k]["decisions"] != len(e["stepMs"]) for k, e in receipts.items()):
        tags.append("extra_commands")
    tags.extend(("http_ms", "overlap_ms"))
    columns = [version + "_" + tag for tag in tags]
    for k, row in zip(keys, rows):
        if k not in reference or reference[k]["score"] != int(row["reference"]):
            raise ValueError(f"wrong reference for {k}")
        e = receipts[k]
        if not e["finished"] or e.get("errors") or e.get("illegal"):
            raise ValueError(f"cannot export an incomplete game for {k}")
        n, ok = prefix_match(k, receipts, server, reference)
        stats = e["seedSearch"]
        price = stats["lastPlanScore"]
        error = price - e["score"] if price is not None else None
        compute, http, overlap = clocks(e)
        if not 0 <= overlap <= http <= e["elapsed_ms"]:
            raise ValueError(f"inconsistent hosted clocks for {k}")
        values = [e["score"], sheet_ms(compute), sheet_ms(e["elapsed_ms"]), stats["firstLockTurn"],
                  error, e["over_steps"], n, ok]
        if "agreement_at_search" in tags:
            values.append(stats.get("agreementAtSearch"))
        if "extra_commands" in tags:
            values.append(server[k]["decisions"] - len(e["stepMs"]))
        values.extend((sheet_ms(http), sheet_ms(overlap)))
        row.update(zip(columns, values))
    save_sheet(output, version, fields + columns, rows)


def compare_openings(keys, receipts, server, reference, base_receipts=None):
    """Compare routes only off-line, after the reported run is complete."""
    groups = defaultdict(list)
    for k in keys:
        n, ok = prefix_match(k, receipts, server, reference, base_receipts)
        if n is None:
            groups["unresolved"].append(k)
            continue
        groups["equal-prefix" if ok else "other-prefix"].append(k)
    for group, subset in sorted(groups.items()):
        compare(group, subset, receipts, reference)
        deficit = sum(max(0, reference[k]["score"] - receipts[k]["score"]) for k in subset)
        print(f"  sum of deficits in losing episodes={deficit:,}")
    if any("agreementAtSearch" in receipts[k]["seedSearch"] for k in keys):
        # These are observational groups. In particular, easy cases are
        # much more likely to agree early than hard cases.
        for label, subset in (("all", keys), ("equal-prefix", groups["equal-prefix"])):
            by_stop = defaultdict(list)
            for k in subset:
                n = receipts[k]["seedSearch"].get("agreementAtSearch")
                by_stop["first" if n == 1 else "later" if n else "none"].append(k)
            for when, paired in sorted(by_stop.items()):
                compare(f"{label}/{when}", paired, receipts, reference)
                cost = fmean(clocks(receipts[k])[0] for k in paired)
                wall = fmean(receipts[k]["elapsed_ms"] for k in paired)
                print(f"  mean compute={cost/1000:.3f}s  wall={wall/1000:.3f}s")


def local_traces(receipts, path):
    """Join local decision telemetry, without treating a forecast as the judge."""
    traces = {}
    for k, row in receipts.items():
        if "seed" not in row or "openRequestMs" in row or len(row.get("stepMs", [])) != row["steps"]:
            raise ValueError(f"expected local eval receipts with per-step clocks for {k}")
        traces[k] = dict(opening=[], first=None, turn=None, last=None, steps=0,
                         pre_ms=0.0, pre_rollouts=0, rollouts=0)
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            e = json.loads(line)
            k = key(e)
            if k not in traces:
                raise ValueError(f"trace has an unknown episode {k}")
            t = traces[k]
            i = t["steps"]
            if e["step"] != i or i >= receipts[k]["steps"]:
                raise ValueError(f"unexpected trace step for {k}, expected {i}")
            # eval rounds decision times to two decimal places. Match the
            # complete series to avoid pairing two runs of the same cases.
            if not math.isclose(e["elapsedMs"], receipts[k]["stepMs"][i], rel_tol=0, abs_tol=.005001):
                raise ValueError(f"decision time mismatch for {k} at step {i}")
            t["steps"] += 1
            t["rollouts"] += e["rollouts"]
            meta = e["meta"]
            if meta.get("planScore") is not None:
                t["last"] = meta["planScore"]
                if t["first"] is None:
                    t["first"] = e["elapsedMs"]
                    t["turn"] = meta.get("lockTurn") if meta.get("lockTurn") is not None else e["turn"]
            if t["first"] is None:
                t["opening"].append(e["action"])
                t["pre_ms"] += e["elapsedMs"]
                t["pre_rollouts"] += e["rollouts"]
    for k, t in traces.items():
        row = receipts[k]
        if t["steps"] != row["steps"] or t["rollouts"] != row["rollouts"]:
            raise ValueError(f"trace count mismatch for {k}")
        if t["first"] is None:
            t["opening"] = None
    return traces


def local_summary(receipts, traces):
    planned = [k for k, t in traces.items() if t["first"] is not None]
    turns = [traces[k]["turn"] for k in planned]
    matches = sum(traces[k]["last"] == receipts[k]["score"] for k in planned)
    print(f"first planned turn  n={len(turns)}  mean={fmean(turns) if turns else float('nan'):.2f}")
    print("before first plan ", times([traces[k]["pre_ms"] for k in planned]))
    print("first plan step   ", times([traces[k]["first"] for k in planned]))
    print(f"last plan matched={matches}/{len(planned)}  unplanned={len(traces)-len(planned)}  "
          f"rollouts before first plan={sum(traces[k]['pre_rollouts'] for k in planned):,}")


def local_openings(keys, candidate, baseline):
    """Compare entire local blind sequences, including Selects and length."""
    groups = defaultdict(list)
    for k in keys:
        a, b = candidate[k]["opening"], baseline[k]["opening"]
        if a is None or b is None:
            groups["unresolved"].append(k)
        else:
            groups["same-opening" if a == b else "other-opening"].append(k)
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--verify", type=Path, help="server run JSON for this candidate's receipts")
    p.add_argument("--retry-replay", type=Path, action="append", default=[],
                   help="with --verify, require full server replay proof of an older client's repeated delivery")
    p.add_argument("--openings", action="store_true",
                   help="split paired scores by matching prefixes before first plan (needs --base and --verify)")
    p.add_argument("--base-receipts", type=Path,
                   help="with --openings, verify the baseline and match up to the later first plan")
    p.add_argument("--extend-sheet", nargs=3, metavar=("CSV", "VERSION", "NEW_CSV"),
                   help="extend an offline comparison with this verified run and a fixed --base reference")
    p.add_argument("--extend-local", nargs=5, metavar=("CSV", "VERSION", "NEW_CSV", "CASES", "REJUDGED"),
                   help="append a local probe after checking the case list and trace-check output")
    p.add_argument("--trace", type=Path, help="corresponding local eval --trace JSONL")
    p.add_argument("--base-trace", type=Path,
                   help="with --trace and --base, compare local actions before each first plan")
    p.add_argument("--problems", type=Path, help="optional problem JSON for mechanic tags")
    p.add_argument("--worst", type=int, default=0, help="show N largest paired losses")
    args = p.parse_args()
    if args.retry_replay and not args.verify:
        p.error("--retry-replay requires --verify")
    if (args.openings or args.extend_sheet) and (not args.base or not args.verify):
        p.error("opening and sheet comparisons need --verify for this run and --base for the reference run")
    if args.base_receipts and (not args.openings or args.extend_sheet):
        p.error("--base-receipts requires --openings and cannot be combined with a fixed reference sheet")
    if args.base_trace and (not args.base or not args.trace):
        p.error("--base-trace requires --trace and --base")
    a = read(args.candidate)
    label = f"{args.candidate}  n={len(a)}  mean={fmean(e['score'] for e in a.values()):,.1f}"
    if any("replayRun" in e for e in a.values()):
        if not all("replayRun" in e for e in a.values()):
            raise ValueError("mixed replay estimates and game results")
        print(label, "offline continuation estimates")
    else:
        print(label, f" finished={sum(bool(e.get('finished')) for e in a.values())}  "
              f"errors={sum(e.get('errors', 0) for e in a.values())}  "
              f"illegal={sum(e.get('illegal', 0) for e in a.values())}  "
              f"over={sum(e.get('over_steps', 0) for e in a.values())}")
    report_times(a.values())
    if args.verify:
        server = verified_server(a, args.verify, args.retry_replay)
    if args.trace:
        traces = local_traces(a, args.trace)
        local_summary(a, traces)
    if args.extend_local:
        source, version, output, cases, replay = args.extend_local
        extend_local_sheet(Path(source), Path(output), version, a,
                           json.loads(Path(cases).read_text(encoding="utf-8-sig")), read(Path(replay)))
    if not args.base:
        return
    base_receipts = read(args.base_receipts) if args.base_receipts else None
    b = verified_server(base_receipts, args.base) if base_receipts is not None else read(args.base)
    keys = sorted(a.keys() & b.keys())
    if not keys:
        raise ValueError("no paired episodes")
    for k in keys:
        check_pair(k, a[k], b[k])
    print(f"paired={len(keys)}  candidate-only={len(a)-len(keys)}  baseline-only={len(b)-len(keys)}")
    compare("all", keys, a, b)
    if args.base_trace:
        prior = local_traces(b, args.base_trace)
        print("baseline local trace")
        local_summary(b, prior)
        for label, subset in sorted(local_openings(keys, traces, prior).items()):
            compare(label, subset, a, b)
    if args.openings:
        if base_receipts is not None:
            print("comparing the commands before the later first plan of the two runs")
        compare_openings(keys, a, server, b, base_receipts)
    if args.extend_sheet:
        source, version, output = args.extend_sheet
        extend_sheet(Path(source), Path(output), version, a, server, b)
    tags = {}
    if args.problems:
        problems = json.loads(args.problems.read_text(encoding="utf-8-sig"))
        if isinstance(problems, dict):
            problems = problems["problems"]
        tags = {e["id"]: e.get("tags", {}).get("mechanic") for e in problems}
    groups = defaultdict(list)
    for k in keys:
        group = (tags.get(k[0]) or a[k].get("tags", {}).get("mechanic")
                 or b[k].get("tags", {}).get("mechanic") or a[k].get("plan"))
        if group:
            groups[group].append(k)
    for group, paired in sorted(groups.items()):
        compare(group, paired, a, b)
    for k in sorted(keys, key=lambda k: a[k]["score"] - b[k]["score"])[:max(0, args.worst)]:
        x, y = a[k]["score"], b[k]["score"]
        if x < y:
            print(f"{k[0]}#{k[1]}  {x:>10,} / {y:>10,}  delta={x-y:+,}")


if __name__ == "__main__":
    main()
