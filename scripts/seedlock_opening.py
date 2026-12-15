#!/usr/bin/env python3
"""Estimate the value of knowing the hidden deal for one opening decision.

Each hypothesis and root action receives two separately verified searches.
The input to the CLI ends with the target observation, without its action.
No live policy imports this diagnostic or the resulting scores.
"""
import argparse
import csv
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import fmean

if __package__:
    from .seedlock_replays import cases, load_episode
else:
    from seedlock_replays import cases, load_episode


def truncate(game, step):
    moves = game["steps"]
    if not 0 <= step < len(moves):
        raise ValueError("opening step outside replay")
    prefix = [dict(obs=m["obs"], action=m["action"]) for m in moves[:step]]
    return dict(id=game["id"], steps=prefix + [dict(obs=moves[step]["obs"])])


def best(values):
    return max(range(len(values)), key=values.__getitem__)


def log_gap(train, test):
    """Select a common or per-world action on train, then score each on test."""
    common = best([fmean(col) for col in zip(*train)])
    return fmean(other[common] - other[best(row)] for row, other in zip(train, test))


def summarize(quote):
    scores = quote["estimates"]
    rows = quote["worlds"]
    width = len(quote["actions"])
    if (quote["schema"] != "opening-prices.v1" or quote["hindsight"] is not False
            or width < 2 or type(rows) is not int or not 2 <= rows <= 32 or len(scores) != rows
            or any(len(row) != width for row in scores)
            or any(len(pair) != 2 or not all(type(x) is int and x > 0 for x in pair)
                   for row in scores for pair in row)):
        raise ValueError("need two complete positive-score grids with at least two worlds and actions")
    a, b = ([[math.log(pair[i]) for pair in row] for row in scores] for i in (0, 1))
    pooled = [[math.log(max(pair)) for pair in row] for row in scores]
    ratio = math.exp(log_gap(pooled, pooled))
    cross = math.exp((log_gap(a, b) + log_gap(b, a)) / 2)
    shared = any(all(row[i] == max(row) for row in pooled) for i in range(width))
    return dict(worlds=rows, actions=width, solves=2*rows*width, shared=int(shared),
                pooled=round(ratio, 8), cross=round(cross, 8))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=Path, default=Path("bench/seed-opening17.csv"))
    p.add_argument("--dir", type=Path, default=Path("data/replays/seedlock"))
    p.add_argument("-m", "--master", type=Path, default=Path("data/master.gkmp"))
    p.add_argument("-p", "--problems", type=Path, default=Path("data/bench/hif-problems.json"))
    p.add_argument("--binary", type=Path,
                   default=Path("target/release") / ("gakumas.exe" if sys.platform == "win32" else "gakumas"))
    p.add_argument("-b", "--budget-ms", type=int, default=110, help="per world, action and repeat")
    p.add_argument("-j", "--threads", type=int, default=24)
    p.add_argument("--worlds", type=int, default=4, help="up to this many candidate worlds")
    p.add_argument("--fetch", action="store_true", help="download missing full replays using gkbench_watch")
    p.add_argument("-o", "--out", type=Path, help="new CSV of aggregate estimates without moves or deals")
    args = p.parse_args()
    if not (args.budget_ms > 0 and 1 <= args.threads <= 32 and 2 <= args.worlds <= 32):
        p.error("need a positive budget, 1..32 threads and 2..32 worlds")
    if args.out and args.out.exists():
        p.error("use a new output path")
    qos = ["--high-qos"] if sys.platform == "win32" else []
    rows = []
    client = None
    if args.fetch:
        from gkbench_watch import WikiClient
        client = WikiClient()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "prefix.json"
        for key, raw_step in cases(args.cases):
            if not raw_step or not raw_step.isdecimal():
                raise ValueError(f"need a zero-based decision step for {key}")
            step = int(raw_step)
            _, game = load_episode(args.dir, key, client)
            path.write_text(json.dumps(truncate(game, step)), encoding="utf-8")
            cmd = [args.binary.resolve(), "gkbench", "replay-value", *qos, path,
                   "-p", args.problems, "-m", args.master, "--step", str(step),
                   "-b", str(args.budget_ms), "-j", str(args.threads), "--opening-worlds", str(args.worlds)]
            result = subprocess.run(cmd, capture_output=True)
            if result.returncode:
                raise ValueError(f"{key} failed: {result.stderr.decode('utf-8', 'replace')[-360:]}")
            quote = json.loads(result.stdout)
            if (quote["id"] != key[1] or quote["step"] != step or quote["perSolveMs"] != args.budget_ms
                    or quote["worlds"] > args.worlds):
                raise ValueError(f"unexpected measurement for {key}")
            summary = summarize(quote)
            rows.append(dict(id=key[1], slot=key[2], step=step, per_solve_ms=args.budget_ms, **summary))
            print(f"{key[1]}#{key[2]} step={step} {summary}", flush=True)
    for field in ("pooled", "cross"):
        print(f"{field} ratio={math.exp(fmean(math.log(r[field]) for r in rows)):.5f}")
    print(f"common maximizer={sum(r['shared'] for r in rows)}/{len(rows)}  solves={sum(r['solves'] for r in rows)}")
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open("x", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
