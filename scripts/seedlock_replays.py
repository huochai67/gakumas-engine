#!/usr/bin/env python3
"""Check the seed player's one-step forecasts on archived hosted play.

Offline by default. Pass --fetch to download missing complete replays from
gakumas.wiki through the same client and credentials as gkbench_watch.py.
No recorded move or score from this program is an input to live search.
"""
import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path


def cases(path):
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["run"], row["id"], int(row["seed_index"])
            if not all(re.fullmatch(r"[A-Za-z0-9_-]+", part) for part in key[:2]) or key[2] < 0:
                raise ValueError(f"bad run or episode key {key}")
            if key in seen:
                raise ValueError(f"duplicate episode {key}")
            seen.add(key)
            yield key, row.get("step")
    if not seen:
        raise ValueError(f"empty replay list {path}")


def load_episode(directory, key, client):
    run, problem, slot = key
    path = directory / run / f"{problem}_s{slot}.json"
    cached = path.exists()
    if cached:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    elif client:
        status, raw = client.get_json(f"/api/runs/{run}/episodes/{problem}/{slot}",
                                      with_cookie=True, with_token=True)
        if status != 200:
            raise ValueError(f"HTTP {status} fetching {key}, full replay access is required")
    else:
        raise ValueError(f"missing {path}, use --fetch to fill the cache")
    if (not isinstance(raw, dict) or not raw.get("steps")
            or (raw.get("run"), raw.get("id"), raw.get("seed_index")) != key):
        raise ValueError(f"not a full replay for {key}")
    if not cached:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as f:
            json.dump(raw, f, ensure_ascii=False)
    return path, raw


def audit(raw, report):
    """An explicit Select belongs to the parent command in replay-check."""
    steps = raw["steps"]
    expected = [i for i, s in enumerate(steps) if s["action"][0] != "select"]
    rows = report["commands"]
    if report["id"] != raw["id"] or [r["i"] for r in rows] != expected:
        raise ValueError("replay-check did not cover the recorded commands")
    stats = Counter(episodes=1, commands=len(rows))
    errors = []
    for r in rows:
        i = r["i"]
        if r["action"] != steps[i]["action"]:
            raise ValueError(f"wrong recorded action at {i}")
        if r["source"] != "locked":
            if stats["locked"]:
                errors.append((i, "lost lock"))
                break
            continue
        stats["locked"] += 1
        for kind, tag in [("holds", "hostedImplicitHold"), ("tutors", "hostedImplicitTutor"),
                          ("corrected", "publicGaugesCorrected"), ("status_drift", "rootStatusDrift")]:
            stats[kind] += int(bool(r.get(tag)))
        if r.get("error"):
            errors.append((i, "forecast failed"))
            continue
        for name in ("score", "block", "stamina"):
            if r[name]["predicted"] != r[name]["observed"]:
                errors.append((i, name))
        if "nextFaceDifference" in r:
            errors.append((i, f'{r["nextFaceDifference"]["pile"]} faces'))
        hand = steps[i]["obs"]["hand"]
        menu = r["nativeHandPlayable"]
        if len(hand) != len(menu):
            errors.append((i, "menu length"))
        for j, (card, prediction) in enumerate(zip(hand, menu)):
            if prediction is None or "p" not in card:
                stats["unknown"] += 1
                continue
            stats["menu_cards"] += 1
            if prediction != bool(card["p"]):
                errors.append((i, f"play {j}"))
    if not stats["locked"]:
        errors.append((0, "no lock"))
    stats["errors"] = len(errors)
    return stats, errors


def checked_quote(key, step, budget, quote):
    """Track the public decision point so two benchmarks cannot pair different roots."""
    run, problem, slot = key
    if (quote["id"] != problem or quote["step"] != step or quote["hindsight"] is not False
            or not 0 <= quote["lockedAtStep"] <= step or quote["budgetMs"] != budget
            or not isinstance(quote["score"], int)):
        raise ValueError(f"unverified joint search for {key} at {step}")
    return dict(quote, slot=slot, replayRun=run)


def scan_result(raw, report, log):
    """Compare only observable forecasts. The pricing sample is time-limited."""
    stats, errors = audit(raw, report)
    timing = re.findall(r"LOCKED on T\d+ via public-replay \(T1_scan=(\d+)ms\)", log)
    size = re.findall(r"opening scan complete: (\d+) candidates", log)
    if errors or len(timing) != 1 or len(size) != 1:
        raise ValueError(f"{raw['id']} needs a complete, clean forecast and scan timings, got {stats}")
    stable = [{k: v for k, v in row.items() if k != "pricedWorlds"} for row in report["commands"]]
    return int(timing[0]), (int(size[0]), stable)


def compare_scans(args, client, qos):
    binaries = [args.compare_scan.resolve(), args.binary.resolve()]
    env = dict(os.environ, GKBENCH_OPENING_TRACE="1")
    pairs = []
    for i, (key, _) in enumerate(cases(args.cases)):
        path, raw = load_episode(args.dir, key, client)
        reference = None
        samples = [[], []]
        for n in range(args.repeats):
            for side in ((0, 1) if (i+n) % 2 == 0 else (1, 0)):
                cmd = [binaries[side], "gkbench", "replay-check", *qos, path,
                       "-p", args.problems, "-m", args.master]
                result = subprocess.run(cmd, capture_output=True, env=env, check=True)
                ms, witness = scan_result(raw, json.loads(result.stdout), result.stderr.decode("utf-8", "replace"))
                if reference is not None and witness != reference:
                    raise ValueError(f"{key} opening candidate count or public forecast differs")
                reference = witness
                samples[side].append(ms)
        old, new = map(statistics.median, samples)
        pairs.append((old, new))
        print(f"{key[1]}#{key[2]}  candidates={reference[0]}  median ms={old:g} -> {new:g}")
    old, new = map(statistics.fmean, zip(*pairs))
    print(f"verified {len(pairs)} scans  repeats={args.repeats}  mean of median ms={old:.2f} -> {new:.2f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=Path, help="CSV with run, id, seed_index and optionally step")
    p.add_argument("--dir", type=Path, default=Path("data/replays/seedlock"))
    p.add_argument("-m", "--master", type=Path, default=Path("data/master.gkmp"))
    p.add_argument("-p", "--problems", type=Path, default=Path("data/bench/hif-problems.json"))
    executable = "gakumas.exe" if sys.platform == "win32" else "gakumas"
    p.add_argument("--binary", type=Path, default=Path("target/release") / executable)
    p.add_argument("--fetch", action="store_true", help="download missing replays using gkbench_watch")
    p.add_argument("--solve-ms", type=int, help="solve one certified root per replay, in ms per root")
    p.add_argument("--compare-scan", type=Path, metavar="BASE_BINARY",
                   help="compare opening scan time, candidate count and forecasts against this executable")
    p.add_argument("--repeats", type=int, help="repetitions per binary for --compare-scan (default 3)")
    p.add_argument("-j", "--threads", type=int, default=24)
    p.add_argument("-o", "--out", type=Path, help="write verified joint search estimates to JSONL")
    args = p.parse_args()
    solve = args.solve_ms is not None
    if solve and (args.solve_ms < 1 or not 1 <= args.threads <= 32):
        p.error("joint search needs at least 1 ms and 1..32 workers")
    if args.out and not solve:
        p.error("--out is for joint search estimates, use --solve-ms")
    if args.compare_scan and solve:
        p.error("--compare-scan runs forecasts only, omit --solve-ms")
    if args.repeats is not None and (not args.compare_scan or args.repeats < 1):
        p.error("--repeats needs --compare-scan and a positive count")
    if args.cases is None:
        args.cases = Path("bench/seed-decisions.csv" if solve else "bench/seed-replays.csv")
        if args.compare_scan:
            args.cases = Path("bench/seed-scans.csv")
    client = None
    if args.fetch:
        from gkbench_watch import WikiClient
        client = WikiClient()
    qos = ["--high-qos"] if sys.platform == "win32" else []
    if args.compare_scan:
        args.repeats = args.repeats or 3
        compare_scans(args, client, qos)
        return 0
    groups = defaultdict(Counter)
    total = Counter()
    quotes = {}
    for key, raw_step in cases(args.cases):
        if solve and (not raw_step or not raw_step.isdecimal()):
            raise ValueError(f"need a zero-based step for {key}")
        if solve and key[1:] in quotes:
            raise ValueError(f"repeated problem and slot {key[1:]} in one search comparison")
        path, raw = load_episode(args.dir, key, client)
        cmd = [args.binary.resolve(), "gkbench", "replay-value" if solve else "replay-check", *qos, path,
               "-p", args.problems, "-m", args.master]
        if solve:
            cmd.extend(["--joint", "--step", raw_step, "-b", str(args.solve_ms), "-j", str(args.threads)])
        result = subprocess.run(cmd, capture_output=True)
        if result.returncode:
            raise ValueError(f"{key} failed\n{result.stderr.decode('utf-8', 'replace')[-500:]}")
        if solve:
            quote = checked_quote(key, int(raw_step), args.solve_ms, json.loads(result.stdout))
            quotes[key[1:]] = quote
            print(f"{key[1]}#{key[2]} step={raw_step}  score={quote['score']:,}  {quote['searchMs']:.2f} ms")
            continue
        stats, errors = audit(raw, json.loads(result.stdout))
        for i, reason in errors:
            print(f"{key[0]} {key[1]}#{key[2]} step {i} {reason}", file=sys.stderr)
        groups[key[0]].update(stats)
        total.update(stats)
    if solve:
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text("".join(json.dumps(q) + "\n" for q in quotes.values()), encoding="utf-8")
        print(f"verified {len(quotes)} independent continuations")
        return 0
    for label, group in [*groups.items(), ("all", total)]:
        print(label, *(f"{k}={v}" for k, v in group.items()))
    return int(bool(total["errors"]))


if __name__ == "__main__":
    sys.exit(main())
