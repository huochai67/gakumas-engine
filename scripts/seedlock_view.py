"""Build a self-contained, offline comparison from the handoff's CSV files."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTES = ROOT / "docs/notes"


def series(path, local):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    if not rows or len({(r["id"], r["slot"]) for r in rows}) != len(rows):
        raise ValueError(f"empty or duplicate cases in {path}")
    names = [n[:-6] for n in fields if n.endswith("_score")]
    if not local:
        names = ["reference", "v11"] + names
    data = []
    for row in rows:
        stats = {}
        for name in names:
            key = name + "_score"
            ms = name + ("_ms" if local else "_compute_ms")
            stats[name] = [int(row.get(key, row.get(name))), float(row[ms]) if ms in row else None,
                           float(row[name + "_wall_ms"]) if name + "_wall_ms" in row else None]
            if stats[name][0] <= 0:
                raise ValueError("this plot requires positive scores for all paired log ratios")
            if name + "_lock_turn" in row:
                stats[name].append({
                    tag: int(row[name + "_" + tag]) if row[name + "_" + tag] else None
                    for tag in ("lock_turn", "plan_error", "over", "opening_steps", "opening_matches_reference")
                })
                if name + "_extra_commands" in row:
                    stats[name][-1]["extra"] = int(row[name + "_extra_commands"])
                if name + "_agreement_at_search" in row:
                    value = row[name + "_agreement_at_search"]
                    stats[name][-1]["agreement"] = int(value) if value else None
            elif name + "_pause_turn" in row:
                stats[name].append({
                    tag: int(row[name + "_" + tag]) if row[name + "_" + tag] else None
                    for tag in ("pause_turn", "plan_error")
                })
            if name + "_http_ms" in row:
                http, overlap = float(row[name + "_http_ms"]), float(row[name + "_overlap_ms"])
                _, compute, wall = stats[name][:3]
                if not (0 <= overlap <= min(http, compute) and max(http, compute) <= wall
                        and abs(compute + http - overlap - wall) <= 2):
                    raise ValueError(f"inconsistent clocks for {name} in {path}")
                if len(stats[name]) == 3:
                    stats[name].append(None)
                stats[name].extend([http, overlap])
        data.append([row["id"] + "#" + row["slot"], row.get("plan", row.get("mechanic")), stats])
    transport = not local and all(len(data[0][2][k]) >= 6 for k in names if k != "reference")
    return dict(versions=names, cases=data, transport=transport)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-o", "--out", type=Path, default=ROOT / "data/seedlock-results.html")
    p.add_argument("--hosted", type=Path, default=NOTES / "seedlock-hosted.csv",
                   help="use another complete sheet from seedlock_report.py --extend-sheet")
    args = p.parse_args()
    datasets = [series(args.hosted, False), series(NOTES / "seedlock-probe.csv", True),
                series(NOTES / "seedlock-clock.csv", True)]
    payload = json.dumps(datasets, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    if template.count("__DATA__") != 1:
        raise ValueError("missing comparison template")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(template.replace("__DATA__", payload), encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
