#!/usr/bin/env python3
"""Build a host-native CLI using LLVM profile-guided optimization for seedlock.

Run from the project root after installing rustup's llvm-tools-preview.
Uses only explicit local non-core cases and writes to target/seed-pgo/.
The default release CLI and the allocator configuration remain unchanged.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "target" / "seed-pgo"
EXE = "gakumas.exe" if sys.platform == "win32" else "gakumas"


def batches(problems, cases):
    """Take two distinct non-core loadouts per represented mechanic."""
    if isinstance(problems, dict):
        problems = problems["problems"]
    eligible = {p["id"]: p["tags"]["mechanic"] for p in problems if p.get("core") is False}
    groups = defaultdict(dict)
    for c in cases:
        if c["id"] in eligible and 0 < c["seed"] < 2**32:
            groups[eligible[c["id"]]].setdefault(c["id"], c)
    if not groups or any(len(g) < 2 for g in groups.values()):
        raise ValueError("need two non-core problems per mechanic in the local profiling set")
    pairs = [list(groups[k].values())[:2] for k in sorted(groups)]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def check_results(rows, cases):
    def key(x):
        return x["id"], x["slot"], x["seed"]

    if (len(rows) != len(cases) or set(map(key, rows)) != set(map(key, cases))
            or not all(r["finished"] and not r["errors"] and not r["illegal"] for r in rows)):
        raise ValueError("local profiling did not finish the requested cases cleanly")


def compiler():
    def rustc(*args):
        return subprocess.check_output(["rustc", *args], cwd=ROOT, text=True).strip()
    version = rustc("-vV")
    host = next(s.split()[1] for s in version.splitlines() if s.startswith("host:"))
    name = "llvm-profdata.exe" if sys.platform == "win32" else "llvm-profdata"
    llvm = Path(rustc("--print", "sysroot")) / "lib" / "rustlib" / host / "bin" / name
    if not llvm.is_file():
        raise FileNotFoundError("install matching LLVM tools with rustup component add llvm-tools-preview")
    return host, llvm, version


def build(host, option, offline):
    # An explicit --target keeps instrumentation off host-side build scripts
    # and proc macros. Retain this repository's native CPU setting.
    env = dict(os.environ, CARGO_ENCODED_RUSTFLAGS="-Ctarget-cpu=native\x1f-Cprofile-" + option)
    cmd = ["cargo", "build", "--release", "--locked", "--target", host,
           "--target-dir", TARGET, "-p", "engine-cli"]
    if offline:
        cmd.append("--offline")
    subprocess.run(cmd, env=env, cwd=ROOT, check=True)
    return TARGET / host / "release" / EXE


def exercise(binary, work, name, cases, problems, master):
    inputs = work / (name + ".json")
    results = work / (name + ".jsonl")
    profile = work / (name + ".profraw")
    inputs.write_text(json.dumps(cases), encoding="utf-8")
    qos = ["--high-qos"] if sys.platform == "win32" else []
    args = {
        "blind": ["eval", "--mode", "seedlock-fast", "-b", "500", "--episode-ms", "1350", "-j", "4"],
        "open": ["oracle", "--route-repair", "-b", "230", "-j", "2"],
    }[name]
    cmd = [binary, "gkbench", *qos, *args, "-p", problems, "-m", master, "-c", inputs, "-o", results]
    subprocess.run(cmd, cwd=ROOT, check=True, env=dict(os.environ, LLVM_PROFILE_FILE=str(profile)))
    check_results([json.loads(s) for s in results.read_text(encoding="utf-8").splitlines()], cases)
    if not profile.is_file() or not profile.stat().st_size:
        raise RuntimeError(f"instrumented CLI did not flush {profile}")
    return profile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-p", "--problems", type=Path, default=ROOT / "data/bench/hif-problems.json")
    p.add_argument("-m", "--master", type=Path, default=ROOT / "data/master.gkmp")
    p.add_argument("--offline", action="store_true", help="pass --offline to both Cargo builds")
    args = p.parse_args()
    master = args.master.resolve(strict=True)
    problems = args.problems.resolve(strict=True)
    cases = json.loads((ROOT / "bench/seed-generated36.json").read_text(encoding="utf-8"))
    blind, visible = batches(json.loads(problems.read_text(encoding="utf-8-sig")), cases)
    host, llvm, version = compiler()
    TARGET.mkdir(parents=True, exist_ok=True)
    # Never mix raw counters from a previous build into a new profile.
    work = Path(tempfile.mkdtemp(prefix="run-", dir=TARGET))
    print(f"Writing profiling inputs and results to {work}", flush=True)
    instrumented = build(host, "generate=" + str(work), args.offline)
    profiles = [exercise(instrumented, work, "open", visible, problems, master),
                exercise(instrumented, work, "blind", blind, problems, master)]
    merged = work / "search.profdata"
    subprocess.run([llvm, "merge", "-o", merged, *profiles], check=True)
    binary = build(host, "use=" + str(merged), args.offline)
    dest = work / EXE
    shutil.copy2(binary, dest)
    sha = hashlib.sha256(dest.read_bytes()).hexdigest()
    (work / "build.txt").write_text(version + "\nSHA-256 " + sha + "\n", encoding="utf-8")
    print(f"SHA-256 {sha}\n{dest}")


if __name__ == "__main__":
    main()
