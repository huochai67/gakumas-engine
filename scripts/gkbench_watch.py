#!/usr/bin/env python3
"""
gkbench_watch.py — gakumas.wiki 看榜、逐题对比与回放拉取工具（纯标准库，零第三方依赖）

用法示例:
  # 1. 看榜（默认 hif template 榜）
  python scripts/gkbench_watch.py lb
  python scripts/gkbench_watch.py lb --sees seed --min-n 100
  python scripts/gkbench_watch.py lb --sees screen --min-n 100
  python scripts/gkbench_watch.py lb --kind fixed
  python scripts/gkbench_watch.py lb --all-runs --grep gakumas-engine

  # 2. 查看某次提交详情（支持 run_id、后缀如 8a751fdeaa1b 或 label 模糊匹配）
  python scripts/gkbench_watch.py run gkagent-ex-seed-v3
  python scripts/gkbench_watch.py run 8a751fdeaa1b

  # 3. 两份提交同题同种逐题对比（A vs B）
  python scripts/gkbench_watch.py compare 8a751fdeaa1b gkagent-ex-seed-v3

  # 4. 拉取单局/批量回放并解析步骤（fixed 公开直接拉；template 保密种子需网页 Cookie: GKBENCH_COOKIE 或 --cookie）
  python scripts/gkbench_watch.py replay oracle-30s --kind fixed --problem AS-C3Y5EFGV --seed 0 --show
  python scripts/gkbench_watch.py replay 8a751fdeaa1b --problem AS-WDKWQYW5 --seed 0 --save
  python scripts/gkbench_watch.py replay 8a751fdeaa1b --all --out data/replays/my_dev
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_BASE_URL = "https://gakumas.wiki"
REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_env_var(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if val:
        return val
    env_path = REPO_ROOT / ".env"
    if env_path.is_file():
        try:
            for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == name:
                    return v.strip().strip('"').strip("'")
        except OSError:
            pass
    return ""


class WikiClient:
    def __init__(self, base_url: str = DEFAULT_BASE_URL, cookie: str = "", token: str = ""):
        self.base_url = base_url.rstrip("/")
        self.token = token.strip() or _load_env_var("GKBENCH_TOKEN")
        raw_cookie = cookie.strip() or _load_env_var("GKBENCH_COOKIE")
        if raw_cookie:
            self.cookie = raw_cookie if "=" in raw_cookie else f"gkb_token={raw_cookie}"
        elif self.token:
            self.cookie = f"gkb_token={self.token}"
        else:
            self.cookie = ""

    def get_json(self, path: str, with_cookie: bool = False, with_token: bool = False) -> tuple[int, Any]:
        url = f"{self.base_url}/{path.lstrip('/')}"
        headers = {"User-Agent": "gkbench-watch/1.0", "Accept": "application/json"}
        if with_cookie and self.cookie:
            headers["Cookie"] = self.cookie
        if with_token and self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return resp.status, json.loads(raw)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            try:
                return e.code, json.loads(body)
            except json.JSONDecodeError:
                return e.code, {"detail": body.strip()}
        except urllib.error.URLError as e:
            return 0, {"detail": f"Network error: {e}"}


def classify_sees(row: dict[str, Any]) -> str:
    if row.get("privileged"):
        return "priv"
    if row.get("sees_seed"):
        return "seed"
    about = row.get("about") or {}
    sees = row.get("sees") or about.get("sees")
    if sees:
        return str(sees)
    return "screen"


def fmt_num(v: Any, width: int = 0) -> str:
    if v is None:
        s = "-"
    elif isinstance(v, float):
        s = f"{v:,.0f}"
    elif isinstance(v, int):
        s = f"{v:,}"
    else:
        s = str(v)
    return s.rjust(width) if width else s


def fmt_ms(v: Any) -> str:
    if v is None:
        return "-"
    try:
        return f"{float(v):.0f}"
    except (TypeError, ValueError):
        return "-"


def shorten(s: str, max_len: int) -> str:
    if len(s) <= max_len:
        return s
    return s[: max_len - 1] + "…"


def resolve_run_id(client: WikiClient, query: str, problem_set: str, kind: str | None = None) -> str:
    """Resolve an exact run_id, run_id substring/suffix, or label match (preferring most complete run)."""
    # Direct probe first if it looks like a full run id
    if len(query) >= 16 and "-" in query:
        code, data = client.get_json(f"/api/runs/{urllib.parse.quote(query, safe='')}")
        if code == 200 and isinstance(data, dict) and data.get("run"):
            return str(data["run"])

    q = query.lower()
    code, runs = client.get_json(f"/api/runs?set={urllib.parse.quote(problem_set)}")
    if code != 200 or not isinstance(runs, list):
        raise SystemExit(f"拉取 /api/runs?set={problem_set} 失败 (HTTP {code}): {runs}")

    exact_run = [r for r in runs if str(r.get("run", "")).lower() == q]
    if exact_run:
        return str(exact_run[0]["run"])

    # Filter by kind if requested
    pool = [r for r in runs if (kind is None or r.get("kind") == kind)]
    if not pool:
        pool = runs

    matches = [
        r for r in pool
        if q in str(r.get("run", "")).lower() or q in str(r.get("label", "")).lower()
    ]
    if not matches and pool is not runs:
        matches = [
            r for r in runs
            if q in str(r.get("run", "")).lower() or q in str(r.get("label", "")).lower()
        ]
    if not matches:
        raise SystemExit(f"未在 set={problem_set} 中找到匹配 '{query}' 的提交。")

    # Prefer exact label match, then most episodes, then newest finished timestamp
    matches.sort(
        key=lambda r: (
            str(r.get("label", "")).lower() == q,
            int(r.get("episodes") or 0),
            str(r.get("finished") or r.get("started") or ""),
        ),
        reverse=True,
    )
    chosen = matches[0]
    if len(matches) > 1:
        print(
            f"[匹配到 {len(matches)} 条提交，默认选最完整/最新]: "
            f"{chosen.get('run')} (label={chosen.get('label')}, ep={chosen.get('episodes')}, mean={fmt_num(chosen.get('mean_score'))})",
            file=sys.stderr,
        )
    return str(chosen["run"])


def cmd_lb(args: argparse.Namespace, client: WikiClient) -> int:
    if args.all_runs:
        code, rows = client.get_json(f"/api/runs?set={urllib.parse.quote(args.set)}")
        if code != 200 or not isinstance(rows, list):
            print(f"请求失败 HTTP {code}: {rows}", file=sys.stderr)
            return 1
        norm = []
        for r in rows:
            if args.kind and args.kind != "all" and r.get("kind") != args.kind:
                continue
            norm.append(
                {
                    "label": r.get("label") or r.get("algo") or "-",
                    "by": r.get("by") or "-",
                    "sees": classify_sees(r),
                    "n": int(r.get("episodes") or 0),
                    "problems": None,
                    "core_problems": None,
                    "mean": float(r.get("mean_score") or 0.0),
                    "step_seconds": r.get("seconds") or r.get("step_seconds"),
                    "p50_ms": None,
                    "max_ms": None,
                    "errors": None,
                    "unfinished": None,
                    "over": None,
                    "geo": None,
                    "kind": r.get("kind") or "-",
                    "run": r.get("run") or "-",
                    "finished": (r.get("finished") or "")[:16].replace("T", " "),
                }
            )
    else:
        url = f"/api/leaderboard?set={urllib.parse.quote(args.set)}&kind={urllib.parse.quote(args.kind)}"
        code, rows = client.get_json(url)
        if code != 200 or not isinstance(rows, list):
            print(f"请求失败 HTTP {code}: {rows}", file=sys.stderr)
            return 1
        norm = []
        for r in rows:
            vs = r.get("vs_oracle") or {}
            norm.append(
                {
                    "label": r.get("label") or "-",
                    "by": r.get("by") or "-",
                    "sees": classify_sees(r),
                    "n": int(r.get("n") or 0),
                    "problems": r.get("problems"),
                    "core_problems": r.get("core_problems"),
                    "seeds": r.get("seeds_per_problem"),
                    "mean": float(r.get("mean") or 0.0),
                    "step_seconds": r.get("step_seconds"),
                    "p50_ms": r.get("p50_ms"),
                    "max_ms": r.get("max_ms"),
                    "errors": r.get("errors"),
                    "unfinished": r.get("unfinished"),
                    "over": r.get("over"),
                    "geo": vs.get("geo"),
                    "kind": r.get("kind") or args.kind,
                    "run": r.get("run") or "-",
                    "finished": "",
                }
            )

    # Apply filters
    out = []
    skipped_partial = 0
    for r in norm:
        core_p = r.get("core_problems")
        prob = r.get("problems")
        if (
            not args.include_partial
            and core_p is not None
            and core_p > 0
            and (prob is None or int(prob) < int(core_p))
        ):
            skipped_partial += 1
            continue
        if args.sees != "all" and r["sees"] != args.sees:
            continue
        if r["n"] < args.min_n:
            continue
        if args.by and args.by.lower() not in str(r["by"]).lower():
            continue
        if args.grep:
            hay = f"{r['label']} {r['by']} {r['run']}".lower()
            if args.grep.lower() not in hay:
                continue
        out.append(r)

    # Sort
    if args.sort == "mean":
        out.sort(key=lambda r: r["mean"], reverse=True)
    elif args.sort == "geo":
        out.sort(key=lambda r: (r["geo"] is not None, r["geo"] or -1.0, r["mean"]), reverse=True)
    elif args.sort == "p50":
        out.sort(key=lambda r: (r["p50_ms"] is None, r["p50_ms"] or 1e18))
    elif args.sort == "n":
        out.sort(key=lambda r: (r["n"], r["mean"]), reverse=True)

    if args.json:
        print(json.dumps(out[: args.top], ensure_ascii=False, indent=2))
        return 0

    src = f"/api/runs?set={args.set}" if args.all_runs else f"/api/leaderboard?set={args.set}&kind={args.kind}"
    partial_note = f", 已剔除未跑全 {skipped_partial} 条(可加 --include-partial)" if skipped_partial else ""
    print(f"=== gakumas.wiki 榜单 [{src}] (sees={args.sees}, min_n={args.min_n}{partial_note}, 匹配 {len(out)} 条，展示前 {min(len(out), args.top)}) ===")
    header = (
        f"{'#':>3}  {'Label':<32} {'By':<14} {'Sees':<6} {'Prob':>7} {'N':>5} "
        f"{'Step':>4} {'Mean Score':>11} {'Geo':>6} {'p50ms':>6} {'Err/Ov':>6}  {'Run ID'}"
    )
    print(header)
    print("-" * len(header))
    for i, r in enumerate(out[: args.top], 1):
        prob, core_p = r.get("problems"), r.get("core_problems")
        if prob is not None and core_p:
            prob_s = f"{prob}/{core_p}"
        elif prob is not None:
            prob_s = str(prob)
        else:
            prob_s = "-"
        step_s = f"{r['step_seconds']}s" if r.get("step_seconds") is not None else "-"
        geo_s = f"{r['geo']:.3f}" if r.get("geo") is not None else "-"
        eo_s = f"{r['errors']}/{r['over']}" if r.get("errors") is not None else "-"
        print(
            f"{i:>3}  {shorten(str(r['label']), 32):<32} {shorten(str(r['by']), 14):<14} "
            f"{r['sees']:<6} {prob_s:>7} {r['n']:>5} {step_s:>4} {fmt_num(r['mean'], 11)} "
            f"{geo_s:>6} {fmt_ms(r.get('p50_ms')):>6} {eo_s:>6}  {r['run']}"
        )
    return 0


def cmd_run(args: argparse.Namespace, client: WikiClient) -> int:
    run_id = resolve_run_id(client, args.run, args.set, args.kind)
    code, data = client.get_json(f"/api/runs/{urllib.parse.quote(run_id, safe='')}")
    if code != 200 or not isinstance(data, dict):
        print(f"拉取 run 失败 HTTP {code}: {data}", file=sys.stderr)
        return 1

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已保存完整 run JSON 到: {out_p}")

    eps: list[dict[str, Any]] = data.get("episodes") or []
    if args.problem:
        want = {p.strip().upper() for p in args.problem.split(",") if p.strip()}
        eps = [e for e in eps if str(e.get("id", "")).upper() in want]
    if args.seed is not None:
        eps = [e for e in eps if int(e.get("seed_index", -1)) == args.seed]

    if args.sort == "score":
        eps.sort(key=lambda e: int(e.get("score") or 0), reverse=True)
    elif args.sort == "score_asc":
        eps.sort(key=lambda e: int(e.get("score") or 0))
    else:
        eps.sort(key=lambda e: (str(e.get("id", "")), int(e.get("seed_index", 0))))

    if args.json:
        print(json.dumps({"run": data.get("run"), "label": data.get("label"), "episodes": eps}, ensure_ascii=False, indent=2))
        return 0

    print(f"=== Run: {data.get('run')} ===")
    print(
        f"  label={data.get('label')} | by={data.get('by')} | sees={classify_sees(data)} "
        f"| kind={data.get('kind')} | mode={data.get('mode')} | step_s={data.get('step_seconds')}"
    )
    print(
        f"  mean={fmt_num(data.get('mean_score'))} | total_ep={len(data.get('episodes') or [])} "
        f"| finished={data.get('finished')} | params={json.dumps(data.get('params'), ensure_ascii=False)}"
    )
    if not eps:
        print("  (无匹配对局)")
        return 0

    print(f"\n{'Problem':<12} {'S':>2} {'Score':>10} {'Round':<6} {'Mechanic':<11} {'Dec':>3} {'Secs':>6} {'Ov':>2}  {'Route'}")
    print("-" * 100)
    for e in eps[: args.limit]:
        tags = e.get("tags") or {}
        route = str(e.get("route") or "")
        print(
            f"{str(e.get('id','')):<12} {int(e.get('seed_index',0)):>2} {fmt_num(e.get('score'), 10)} "
            f"{str(tags.get('round','-')):<6} {shorten(str(tags.get('mechanic','-')), 11):<11} "
            f"{int(e.get('decisions') or 0):>3} {float(e.get('secs') or 0):>6.1f} "
            f"{int(e.get('over_steps') or 0):>2}  {shorten(route, 48)}"
        )
    if len(eps) > args.limit:
        print(f"... 共 {len(eps)} 局，已展示前 {args.limit} 局（可用 --limit 调大）")
    return 0


def cmd_compare(args: argparse.Namespace, client: WikiClient) -> int:
    run_a = resolve_run_id(client, args.run_a, args.set, args.kind)
    run_b = resolve_run_id(client, args.run_b, args.set, args.kind)
    ca, da = client.get_json(f"/api/runs/{urllib.parse.quote(run_a, safe='')}")
    cb, db = client.get_json(f"/api/runs/{urllib.parse.quote(run_b, safe='')}")
    if ca != 200 or cb != 200:
        print(f"拉取失败: A={ca}, B={cb}", file=sys.stderr)
        return 1

    map_a = {(e["id"], int(e.get("seed_index", 0))): e for e in (da.get("episodes") or [])}
    map_b = {(e["id"], int(e.get("seed_index", 0))): e for e in (db.get("episodes") or [])}
    keys = sorted(set(map_a) & set(map_b))
    if args.problem:
        want = {p.strip().upper() for p in args.problem.split(",") if p.strip()}
        keys = [k for k in keys if k[0].upper() in want]

    if not keys:
        print(f"两者没有重叠的 (problem, seed_index) 对局！(A={len(map_a)}, B={len(map_b)})")
        return 1

    rows = []
    wins = losses = ties = 0
    log_ratios = []
    sum_a = sum_b = 0
    for pid, sd in keys:
        ea, eb = map_a[(pid, sd)], map_b[(pid, sd)]
        sa, sb = int(ea.get("score") or 0), int(eb.get("score") or 0)
        sum_a += sa
        sum_b += sb
        diff = sa - sb
        ratio = (sa / sb) if sb > 0 else (1.0 if sa == 0 else float("inf"))
        if sa > 0 and sb > 0:
            log_ratios.append(math.log(sa / sb))
        if sa > sb:
            wins += 1
        elif sa < sb:
            losses += 1
        else:
            ties += 1
        tags = ea.get("tags") or eb.get("tags") or {}
        rows.append((pid, sd, sa, sb, diff, ratio, tags.get("round", "-"), tags.get("mechanic", "-")))

    if args.sort == "diff":
        rows.sort(key=lambda x: x[4], reverse=True)
    elif args.sort == "diff_asc":
        rows.sort(key=lambda x: x[4])
    elif args.sort == "ratio":
        rows.sort(key=lambda x: x[5], reverse=True)
    elif args.sort == "ratio_asc":
        rows.sort(key=lambda x: x[5])

    n = len(rows)
    mean_a, mean_b = sum_a / n, sum_b / n
    pct = ((mean_a / mean_b) - 1.0) * 100.0 if mean_b > 0 else 0.0
    geo = math.exp(sum(log_ratios) / len(log_ratios)) if log_ratios else 0.0

    print(f"=== 同题同种对比 ({n} 局重叠) ===")
    print(f"  A: {da.get('label')} ({run_a})")
    print(f"  B: {db.get('label')} ({run_b})")
    print(
        f"  Mean: A={mean_a:,.1f} vs B={mean_b:,.1f} ({mean_a - mean_b:+,.1f} / {pct:+.2f}%) | "
        f"Geo(A/B)={geo:.4f} | W-L-T={wins}-{losses}-{ties}"
    )
    print(f"\n{'Problem':<12} {'S':>2} {'Round':<6} {'Mechanic':<10} {'Score A':>10} {'Score B':>10} {'Diff (A-B)':>11} {'Ratio':>7}")
    print("-" * 78)
    for pid, sd, sa, sb, diff, ratio, rnd, mech in rows[: args.limit]:
        r_str = f"{ratio:.3f}x" if math.isfinite(ratio) else "inf"
        print(
            f"{pid:<12} {sd:>2} {str(rnd):<6} {shorten(str(mech), 10):<10} "
            f"{sa:>10,} {sb:>10,} {diff:>+11,} {r_str:>7}"
        )
    if len(rows) > args.limit:
        print(f"... 共 {len(rows)} 局，已展示前 {args.limit} 局（可用 --limit 调大）")
    return 0


def print_replay_steps(rep: dict[str, Any], max_steps: int = 200) -> None:
    fin = rep.get("final") or {}
    tags = rep.get("tags") or {}
    print(
        f"=== Replay {rep.get('id')}#s{rep.get('seed_index')} | run={rep.get('run')} | "
        f"score={fmt_num(fin.get('score', rep.get('score')))} | "
        f"round={tags.get('round','-')} mech={tags.get('mechanic','-')} ==="
    )
    if rep.get("route"):
        print(f"  route: {rep['route']}")
    steps = rep.get("steps")
    if not isinstance(steps, list) or not steps:
        print("  (当前数据不含逐步 steps，仅包含汇总 route/types/score)")
        if rep.get("types"):
            tmap = {1: "Vo", 2: "Da", 3: "Vi"}
            print("  types:", " ".join(tmap.get(int(x), str(x)) for x in rep["types"]))
        return

    print(f"  steps: {len(steps)} 步")
    for st in steps[:max_steps]:
        i = st.get("i", "?")
        act = st.get("action")
        obs = st.get("obs") or {}
        ex = obs.get("exam") or {}
        nm = obs.get("num") or {}
        turn = ex.get("turn", "?")
        sc = nm.get("score", "?")
        stam = nm.get("stamina", "?")
        mstam = nm.get("max_stamina", "?")
        blk = nm.get("block", 0)
        hand = [f"{c.get('id','').split('_')[-1]}+{c.get('u',0)}" for c in (obs.get("hand") or [])]
        cpu = st.get("cpu_ms")
        cpu_s = f"{float(cpu):.0f}ms" if cpu is not None else "-"
        print(f"  #{i:>2} T{turn:<2} sc={str(sc):>8} st={stam}/{mstam:<2} bk={blk:<3} {cpu_s:>6} act={json.dumps(act):<16} hand={hand}")
    if len(steps) > max_steps:
        print(f"  ... 共 {len(steps)} 步，已截断至前 {max_steps} 步")


def cmd_replay(args: argparse.Namespace, client: WikiClient) -> int:
    run_id = resolve_run_id(client, args.run, args.set, args.kind)
    code, run_data = client.get_json(f"/api/runs/{urllib.parse.quote(run_id, safe='')}")
    if code != 200 or not isinstance(run_data, dict):
        print(f"拉取 run 失败 HTTP {code}: {run_data}", file=sys.stderr)
        return 1

    eps: list[dict[str, Any]] = run_data.get("episodes") or []
    if args.problem:
        want = {p.strip().upper() for p in args.problem.split(",") if p.strip()}
        eps = [e for e in eps if str(e.get("id", "")).upper() in want]
    if args.seed is not None:
        eps = [e for e in eps if int(e.get("seed_index", -1)) == args.seed]

    if not eps:
        print("未找到匹配的对局。", file=sys.stderr)
        return 1

    if not args.all and len(eps) > 1 and not args.problem:
        print(f"该提交共有 {len(eps)} 局，默认拉第 1 局 ({eps[0]['id']}#s{eps[0].get('seed_index',0)})；如需批量拉取请加 --all 或指定 --problem。", file=sys.stderr)
        eps = eps[:1]

    safe_run = re.sub(r"[^A-Za-z0-9_.\-]+", "_", run_id)[:64]
    out_dir: Path | None = None
    out_single_file: Path | None = None
    if args.out:
        p = Path(args.out)
        if len(eps) == 1 and p.suffix.lower() == ".json":
            out_single_file = p
        else:
            out_dir = p
    elif args.save or args.all:
        out_dir = REPO_ROOT / "data" / "replays" / safe_run

    full_ok = 0
    fallback_cnt = 0
    for ep in eps:
        pid = str(ep["id"])
        sd = int(ep.get("seed_index", 0))
        ep_path = f"/api/runs/{urllib.parse.quote(run_id, safe='')}/episodes/{urllib.parse.quote(pid, safe='')}/{sd}"
        st, rep = client.get_json(ep_path, with_cookie=True, with_token=True)
        if st == 200 and isinstance(rep, dict):
            full_ok += 1
            payload = rep
            kind_note = f"full-steps ({len(rep.get('steps') or [])} steps)"
        else:
            fallback_cnt += 1
            detail_msg = rep.get("detail") if isinstance(rep, dict) else str(rep)
            print(
                f"[提示] {pid}#s{sd} 逐步回放接口返回 HTTP {st}: {detail_msg}",
                file=sys.stderr,
            )
            if st == 403 and not client.cookie:
                print(
                    "       -> 保密种子(template)逐步回放需要登录凭据（设置环境变量 GKBENCH_TOKEN / GKBENCH_COOKIE，或传 --cookie，脚本会自动拼装 Cookie: gkb_token=<token>）；已自动降级输出公开 route/score 摘要。",
                    file=sys.stderr,
                )
            payload = {
                "run": run_id,
                "label": run_data.get("label"),
                "kind": run_data.get("kind"),
                "sees": classify_sees(run_data),
                "step_replay_http_status": st,
                "step_replay_detail": detail_msg,
                **ep,
            }
            kind_note = "summary-only (route+types)"

        if out_single_file is not None:
            out_single_file.parent.mkdir(parents=True, exist_ok=True)
            out_single_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[saved] {pid}#s{sd} ({kind_note}) -> {out_single_file}")
        elif out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            fp = out_dir / f"{pid}_s{sd}.json"
            fp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[saved] {pid}#s{sd} ({kind_note}) -> {fp}")

        if args.show or (out_single_file is None and out_dir is None):
            print_replay_steps(payload, max_steps=args.max_steps)

    if len(eps) > 1:
        print(f"完成：共 {len(eps)} 局（完整逐步回放 {full_ok} 局，公开摘要降级 {fallback_cnt} 局）。")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="gakumas.wiki 看榜、逐题对比与回放拉取脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--base-url", default=DEFAULT_BASE_URL, help="服务端地址 (默认 https://gakumas.wiki)")
    p.add_argument("--set", default="hif", help="题集: hif | nia | hajime (默认 hif)")
    p.add_argument("--cookie", default="", help="网页登录 Cookie（用于拉取 template 保密种子逐步回放，也可通过 GKBENCH_COOKIE 环境变量传入）")

    sub = p.add_subparsers(dest="cmd")

    # lb
    p_lb = sub.add_parser("lb", help="查看排行榜")
    p_lb.add_argument("--kind", default="template", choices=["template", "fixed", "all"], help="榜单类型 (默认 template)")
    p_lb.add_argument("--sees", default="all", choices=["all", "seed", "screen", "priv"], help="视野过滤 (默认 all)")
    p_lb.add_argument("--min-n", type=int, default=0, help="最少局数过滤 (如 100)")
    p_lb.add_argument("--by", default="", help="按作者过滤")
    p_lb.add_argument("--grep", default="", help="按 label/by/run 关键字过滤")
    p_lb.add_argument("--sort", default="mean", choices=["mean", "geo", "p50", "n"], help="排序字段 (默认 mean)")
    p_lb.add_argument("--top", type=int, default=25, help="显示前 N 条 (默认 25)")
    p_lb.add_argument("--include-partial", action="store_true", help="包含未跑全核心题单 (problems < core_problems) 的提交")
    p_lb.add_argument("--all-runs", action="store_true", help="查询 /api/runs（包含 dev 与未上榜提交）")
    p_lb.add_argument("--json", action="store_true", help="输出 JSON")

    # run
    p_run = sub.add_parser("run", help="查看某次提交的逐题得分与出牌路径")
    p_run.add_argument("run", help="run_id、后缀（如 8a751fdeaa1b）或 label 关键字")
    p_run.add_argument("--kind", default=None, choices=["template", "fixed"], help="限定提交类型")
    p_run.add_argument("--problem", default="", help="逗号分隔题目 ID 过滤")
    p_run.add_argument("--seed", type=int, default=None, help="按 seed_index 过滤")
    p_run.add_argument("--sort", default="id", choices=["id", "score", "score_asc"], help="排序方式")
    p_run.add_argument("--limit", type=int, default=60, help="最多显示局数 (默认 60)")
    p_run.add_argument("--out", default="", help="导出完整 run JSON 到文件")
    p_run.add_argument("--json", action="store_true", help="输出 JSON")

    # compare
    p_cmp = sub.add_parser("compare", help="同题同种逐题对比两次提交 (A vs B)")
    p_cmp.add_argument("run_a", help="提交 A（run_id 或关键字）")
    p_cmp.add_argument("run_b", help="提交 B（run_id 或关键字）")
    p_cmp.add_argument("--kind", default=None, choices=["template", "fixed"], help="限定提交类型")
    p_cmp.add_argument("--problem", default="", help="逗号分隔题目 ID 过滤")
    p_cmp.add_argument("--sort", default="diff", choices=["diff", "diff_asc", "ratio", "ratio_asc", "id"], help="排序方式")
    p_cmp.add_argument("--limit", type=int, default=60, help="最多显示局数 (默认 60)")

    # replay
    p_rep = sub.add_parser("replay", help="拉取单局或批量回放")
    p_rep.add_argument("run", help="run_id、后缀或 label 关键字")
    p_rep.add_argument("--kind", default=None, choices=["template", "fixed"], help="限定提交类型")
    p_rep.add_argument("--problem", default="", help="逗号分隔题目 ID（如 AS-WDKWQYW5,AS-P8ZJTXNA）")
    p_rep.add_argument("--seed", type=int, default=None, help="指定 seed_index（如 0）")
    p_rep.add_argument("--all", action="store_true", help="批量拉取该提交下的全部匹配对局")
    p_rep.add_argument("--save", action="store_true", help="保存到默认目录 data/replays/<run>/")
    p_rep.add_argument("--out", default="", help="输出 JSON 文件路径（单局）或输出目录（批量）")
    p_rep.add_argument("--show", action="store_true", help="在终端打印逐步出牌详情")
    p_rep.add_argument("--max-steps", type=int, default=200, help="终端打印最大步数 (默认 200)")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.cmd:
        args = parser.parse_args(["lb"])

    client = WikiClient(base_url=args.base_url, cookie=args.cookie)
    if args.cmd == "lb":
        return cmd_lb(args, client)
    if args.cmd == "run":
        return cmd_run(args, client)
    if args.cmd == "compare":
        return cmd_compare(args, client)
    if args.cmd == "replay":
        return cmd_replay(args, client)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
