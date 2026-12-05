"""Summarize results/grid into per-route and per-cell tables.

    python eval/summarize.py results/grid
writes routes.csv, summary.csv and summary.md next to the results and prints the table.
Driving score (DS) = route completion (RC) x infraction penalty, from the course leaderboard.
"""
import csv
import json
import os
import sys
from collections import defaultdict

ORDER_V = ["rgb", "gt_explicit", "vfm_explicit", "vfm_implicit", "hybrid"]
ORDER_C = ["id", "town", "weather", "time", "traffic"]


def main(root):
    rows = []
    for variant in sorted(os.listdir(root)):
        folder = os.path.join(root, variant)
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if not name.endswith(".json"):
                continue
            cond = name[:-5]
            try:
                records = json.load(open(os.path.join(folder, name)))["_checkpoint"]["records"]
            except (ValueError, KeyError):
                continue
            for r in records:
                inf = r["infractions"]
                rows.append({
                    "variant": variant, "condition": cond, "route": r["route_id"], "status": r["status"],
                    "DS": round(r["scores"]["score_composed"], 2), "RC": round(r["scores"]["score_route"], 2),
                    "penalty": round(r["scores"]["score_penalty"], 3),
                    "collisions": sum(len(inf.get(k, [])) for k in
                                      ("collisions_layout", "collisions_pedestrian", "collisions_vehicle")),
                    "red_light": len(inf.get("red_light", [])),
                    "route_dev": len(inf.get("route_dev", [])),
                    "timeout": len(inf.get("route_timeout", [])),
                    "blocked": len(inf.get("vehicle_blocked", [])),
                    "length_m": round(r.get("meta", {}).get("route_length", 0.0), 1),
                })
    if not rows:
        sys.exit("no results under " + root)
    with open(os.path.join(root, "routes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    cells = defaultdict(list)
    for r in rows:
        cells[(r["variant"], r["condition"])].append(r)
    variants = [v for v in ORDER_V if any(k[0] == v for k in cells)] + \
        sorted({k[0] for k in cells} - set(ORDER_V))
    conds = [c for c in ORDER_C if any(k[1] == c for k in cells)] + \
        sorted({k[1] for k in cells} - set(ORDER_C))
    summary = []
    for v in variants:
        for c in conds:
            rs = cells.get((v, c))
            if not rs:
                continue
            n = len(rs)
            summary.append({"variant": v, "condition": c, "routes": n,
                            "DS": round(sum(r["DS"] for r in rs) / n, 1),
                            "RC": round(sum(r["RC"] for r in rs) / n, 1),
                            "collisions_per_route": round(sum(r["collisions"] for r in rs) / n, 2),
                            "red_light_per_route": round(sum(r["red_light"] for r in rs) / n, 2)})
    with open(os.path.join(root, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    lookup = {(s["variant"], s["condition"]): s for s in summary}
    lines = []
    for metric in ("DS", "RC"):
        lines.append("\n%s (mean over routes; n = routes)\n" % metric)
        lines.append("| variant | " + " | ".join(conds) + " |")
        lines.append("|---|" + "---|" * len(conds))
        for v in variants:
            cells_txt = []
            for c in conds:
                s = lookup.get((v, c))
                cells_txt.append("%.1f (n=%d)" % (s[metric], s["routes"]) if s else "-")
            lines.append("| %s | %s |" % (v, " | ".join(cells_txt)))
    text = "\n".join(lines)
    open(os.path.join(root, "summary.md"), "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join("results", "grid"))
