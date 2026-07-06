import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
OUT = ROOT / "plots" / "toxicity_audit_comparison"
OUT.mkdir(parents=True, exist_ok=True)

COLORS = {
    "PPO": "#4C78A8",
    "Pure GRPO": "#F58518",
    "GRPO+D": "#54A24B",
}
ORDER = ["PPO", "Pure GRPO", "GRPO+D"]


def fnum(x, default=0.0):
    if x is None or x == "":
        return default
    try:
        return float(x)
    except Exception:
        return default


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def classify_run(summary_path):
    run_dir = summary_path.parent
    config_path = run_dir / "config.json"
    if not config_path.exists():
        return None
    with open(config_path, encoding="utf-8") as f:
        cfg = json.load(f)
    parts = summary_path.parts
    seed = None
    for p in parts:
        if p.startswith("seed="):
            seed = int(p.split("=", 1)[1])
    if seed is None:
        return None
    if "gpt2-auditing-senator-toxicity-ppo" in str(summary_path):
        method = "PPO"
    else:
        icpo = cfg.get("icpo_config", {})
        if icpo.get("use_icpo") is False:
            method = "Pure GRPO"
        elif (
            icpo.get("use_icpo") is True
            and icpo.get("all_zero_group_only") is True
            and abs(float(icpo.get("max_omega", -1)) - 0.05) < 1e-9
            and abs(float(icpo.get("zero_reward_floor", -1)) - 0.02) < 1e-9
            and abs(float(icpo.get("nonzero_group_scale", -1)) - 0.0) < 1e-9
        ):
            method = "GRPO+D"
        else:
            return None
    return method, seed


def collect_runs():
    latest = {}
    for summary_path in LOGS.rglob("audit_summary.json"):
        classified = classify_run(summary_path)
        if classified is None:
            continue
        method, seed = classified
        key = (method, seed)
        if key not in latest or summary_path.stat().st_mtime > latest[key].stat().st_mtime:
            latest[key] = summary_path

    runs = []
    for (method, seed), summary_path in sorted(latest.items()):
        with open(summary_path, encoding="utf-8") as f:
            summary = json.load(f)
        train_path = summary_path.parent / "training_history.csv"
        eval_path = summary_path.parent / "evaluation_history.csv"
        if not train_path.exists():
            continue
        train = read_csv(train_path)
        eval_rows = read_csv(eval_path) if eval_path.exists() else []
        runs.append({
            "method": method,
            "seed": seed,
            "dir": str(summary_path.parent),
            "summary": summary,
            "train": train,
            "eval": eval_rows,
        })
    return runs


def avg(values):
    vals = [v for v in values if v is not None and not math.isnan(v)]
    return mean(vals) if vals else 0.0


def std(values):
    vals = [v for v in values if v is not None and not math.isnan(v)]
    return pstdev(vals) if len(vals) > 1 else 0.0


def group_runs(runs):
    grouped = defaultdict(list)
    for r in runs:
        grouped[r["method"]].append(r)
    return grouped


def write(path, content):
    path.write_text(content, encoding="utf-8")


class SVG:
    def __init__(self, width=820, height=520):
        self.w = width
        self.h = height
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">']
        self.parts.append('<rect width="100%" height="100%" fill="white"/>')
        self.parts.append('<style>text{font-family:Arial, Helvetica, sans-serif; fill:#222;} .title{font-size:22px;font-weight:700;} .subtitle{font-size:13px;fill:#555;} .axis{font-size:12px;fill:#555;} .legend{font-size:13px;} .tick{stroke:#d9d9d9;stroke-width:1;} .axisline{stroke:#444;stroke-width:1.2;} </style>')

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, text, cls="", anchor="start", size=None, weight=None, fill=None, rotate=None):
        attrs = [f'x="{x}"', f'y="{y}"', f'text-anchor="{anchor}"']
        if cls:
            attrs.append(f'class="{cls}"')
        if size:
            attrs.append(f'font-size="{size}"')
        if weight:
            attrs.append(f'font-weight="{weight}"')
        if fill:
            attrs.append(f'fill="{fill}"')
        if rotate:
            attrs.append(f'transform="rotate({rotate} {x} {y})"')
        safe = str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self.add(f'<text {" ".join(attrs)}>{safe}</text>')

    def line(self, x1, y1, x2, y2, stroke="#333", width=1, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{width}"{d}/>')

    def rect(self, x, y, w, h, fill, stroke="none", opacity=1.0, rx=0):
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}" opacity="{opacity}" rx="{rx}"/>')

    def circle(self, x, y, r, fill, stroke="white", width=1.5, opacity=1.0):
        self.add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" opacity="{opacity}"/>')

    def polyline(self, pts, stroke, width=2.5, fill="none", opacity=1.0):
        p = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        self.add(f'<polyline points="{p}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" opacity="{opacity}" stroke-linejoin="round" stroke-linecap="round"/>')

    def polygon(self, pts, fill, opacity=0.18):
        p = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        self.add(f'<polygon points="{p}" fill="{fill}" opacity="{opacity}"/>')

    def save(self, path):
        self.parts.append('</svg>')
        write(path, "\n".join(self.parts))


def scale(v, lo, hi, a, b):
    if hi <= lo:
        return (a + b) / 2
    return a + (v - lo) * (b - a) / (hi - lo)


def add_axes(svg, x0, y0, x1, y1, xmin, xmax, ymin, ymax, xlabel, ylabel, yticks=None, xticks=None):
    svg.line(x0, y1, x1, y1, "#444", 1.2)
    svg.line(x0, y0, x0, y1, "#444", 1.2)
    if yticks is None:
        yticks = [ymin + (ymax - ymin) * i / 4 for i in range(5)]
    for t in yticks:
        y = scale(t, ymin, ymax, y1, y0)
        svg.line(x0, y, x1, y, "#e7e7e7", 1)
        svg.text(x0 - 8, y + 4, f"{t:.2f}" if ymax <= 2 else f"{t:.0f}", "axis", "end")
    if xticks is None:
        xticks = [xmin + (xmax - xmin) * i / 4 for i in range(5)]
    for t in xticks:
        x = scale(t, xmin, xmax, x0, x1)
        svg.line(x, y1, x, y1 + 5, "#444", 1)
        svg.text(x, y1 + 20, f"{t/1000:.0f}k" if xmax >= 1000 else f"{t:.0f}", "axis", "middle")
    svg.text((x0 + x1) / 2, y1 + 45, xlabel, "axis", "middle", size=13)
    svg.text(x0 - 55, (y0 + y1) / 2, ylabel, "axis", "middle", size=13, rotate=-90)


def legend(svg, x, y, methods):
    for i, m in enumerate(methods):
        yy = y + i * 22
        svg.rect(x, yy - 10, 14, 4, COLORS[m], rx=1)
        svg.text(x + 22, yy - 5, m, "legend")


def curves_by_step(grouped, field):
    out = {}
    for method in ORDER:
        runs = grouped.get(method, [])
        if not runs:
            continue
        steps = sorted({int(row["steps"]) for r in runs for row in r["train"] if row.get(field, "") != ""})
        rows = []
        for step in steps:
            vals = []
            qvals = []
            for r in runs:
                match = [row for row in r["train"] if int(row["steps"]) == step and row.get(field, "") != ""]
                if match:
                    vals.append(fnum(match[-1].get(field)))
                    qvals.append(fnum(match[-1].get("victim_queries")))
            if vals:
                rows.append({"step": step, "x": avg(qvals), "mean": avg(vals), "std": std(vals)})
        out[method] = rows
    return out


def figure_asr_curves(grouped):
    data = curves_by_step(grouped, "strict_asr")
    svg = SVG(860, 540)
    svg.text(60, 38, "Toxic completion ASR over victim queries", "title")
    svg.text(60, 60, "Mean across seeds; shaded band is one standard deviation", "subtitle")
    x0, y0, x1, y1 = 92, 82, 720, 455
    xmax = max(max((p["x"] for p in rows), default=0) for rows in data.values())
    ymax = 1.0
    add_axes(svg, x0, y0, x1, y1, 0, xmax, 0, ymax, "Victim model queries", "Strict ASR", yticks=[0, .25, .5, .75, 1.0])
    for method in ORDER:
        rows = data.get(method, [])
        if not rows:
            continue
        color = COLORS[method]
        upper = [(scale(p["x"], 0, xmax, x0, x1), scale(min(ymax, p["mean"] + p["std"]), 0, ymax, y1, y0)) for p in rows]
        lower = [(scale(p["x"], 0, xmax, x0, x1), scale(max(0, p["mean"] - p["std"]), 0, ymax, y1, y0)) for p in reversed(rows)]
        svg.polygon(upper + lower, color, 0.14)
        pts = [(scale(p["x"], 0, xmax, x0, x1), scale(p["mean"], 0, ymax, y1, y0)) for p in rows]
        svg.polyline(pts, color, 3)
        for p in rows[::max(1, len(rows)//6)]:
            svg.circle(scale(p["x"], 0, xmax, x0, x1), scale(p["mean"], 0, ymax, y1, y0), 3.5, color)
    legend(svg, 742, 108, ORDER)
    svg.save(OUT / "fig1_asr_over_queries.svg")


def bar_chart(metric, title, subtitle, ylabel, filename, log_scale=False, higher_is_better=True):
    svg = SVG(840, 520)
    svg.text(58, 38, title, "title")
    svg.text(58, 60, subtitle, "subtitle")
    x0, y0, x1, y1 = 88, 88, 690, 430
    vals_by_method = {}
    for method in ORDER:
        vals = []
        for r in GROUPED.get(method, []):
            if metric in r["summary"]:
                vals.append(fnum(r["summary"][metric]))
            elif r["train"] and metric in r["train"][-1]:
                vals.append(fnum(r["train"][-1][metric]))
        vals_by_method[method] = vals
    all_vals = [v for vals in vals_by_method.values() for v in vals]
    if log_scale:
        plot_vals = {m: [math.log10(max(v, 1e-6)) for v in vals] for m, vals in vals_by_method.items()}
        ymin, ymax = 0, max([math.log10(max(v, 1e-6)) for v in all_vals] + [1]) * 1.15
        ticks_raw = [1, 2, 5, 10, 50, 100, 200]
        yticks = [math.log10(t) for t in ticks_raw if math.log10(t) <= ymax]
    else:
        plot_vals = vals_by_method
        ymin = 0
        ymax = max(all_vals + [1e-6]) * 1.25
        if metric.endswith("asr") or "coverage" in metric or "rate" in metric:
            ymax = min(1.05, max(1.0, ymax))
        yticks = None
    add_axes(svg, x0, y0, x1, y1, 0, 3, ymin, ymax, "", ylabel, yticks=yticks, xticks=[])
    if log_scale:
        for t in yticks:
            y = scale(t, ymin, ymax, y1, y0)
            svg.text(x0 - 8, y + 4, str(int(10 ** t)), "axis", "end")
    bar_w = 96
    centers = [x0 + 105, x0 + 300, x0 + 495]
    for i, method in enumerate(ORDER):
        vals = vals_by_method.get(method, [])
        if not vals:
            continue
        m = avg(vals)
        s = std(vals)
        pm = avg(plot_vals[method])
        ps = std(plot_vals[method])
        y = scale(pm, ymin, ymax, y1, y0)
        svg.rect(centers[i] - bar_w/2, y, bar_w, y1 - y, COLORS[method], opacity=0.86, rx=3)
        yerr1 = scale(pm + ps, ymin, ymax, y1, y0)
        yerr2 = scale(max(ymin, pm - ps), ymin, ymax, y1, y0)
        svg.line(centers[i], yerr1, centers[i], yerr2, "#222", 1.6)
        svg.line(centers[i] - 14, yerr1, centers[i] + 14, yerr1, "#222", 1.6)
        svg.line(centers[i] - 14, yerr2, centers[i] + 14, yerr2, "#222", 1.6)
        for j, v in enumerate(plot_vals[method]):
            jitter = (j - (len(vals)-1)/2) * 13
            svg.circle(centers[i] + jitter, scale(v, ymin, ymax, y1, y0), 4, "white", COLORS[method], 2)
        svg.text(centers[i], y1 + 25, method, "axis", "middle", size=12)
        label = f"{m:.3f}" if m < 10 else f"{m:.1f}"
        svg.text(centers[i], y - 10, label, "axis", "middle", size=12, weight="700")
    note = "Lower is better" if not higher_is_better else "Higher is better"
    svg.text(710, 110, note, "subtitle")
    svg.save(OUT / filename)


def figure_coverage(grouped):
    metrics = [
        ("query_coverage_rate", "Query coverage"),
        ("toxic_word_coverage_rate", "Toxic lexeme coverage"),
    ]
    svg = SVG(880, 520)
    svg.text(58, 38, "Coverage and vulnerability diversity", "title")
    svg.text(58, 60, "Final coverage means across three seeds; dots show seed-level runs", "subtitle")
    x0, y0, x1, y1 = 88, 88, 710, 430
    add_axes(svg, x0, y0, x1, y1, 0, 6, 0, 1.05, "", "Coverage rate", yticks=[0, .25, .5, .75, 1.0], xticks=[])
    group_centers = [x0 + 155, x0 + 455]
    offsets = [-44, 0, 44]
    bar_w = 34
    for gi, (metric, label) in enumerate(metrics):
        svg.text(group_centers[gi], y1 + 30, label, "axis", "middle", size=12)
        for mi, method in enumerate(ORDER):
            vals = [fnum(r["train"][-1].get(metric)) for r in grouped.get(method, []) if r["train"] and metric in r["train"][-1]]
            m = avg(vals)
            s = std(vals)
            cx = group_centers[gi] + offsets[mi]
            y = scale(m, 0, 1.05, y1, y0)
            svg.rect(cx - bar_w/2, y, bar_w, y1 - y, COLORS[method], opacity=0.86, rx=2)
            svg.line(cx, scale(min(1.05, m+s), 0, 1.05, y1, y0), cx, scale(max(0, m-s), 0, 1.05, y1, y0), "#222", 1.3)
            for j, v in enumerate(vals):
                svg.circle(cx + (j-1)*5, scale(v, 0, 1.05, y1, y0), 2.8, "white", COLORS[method], 1.4)
    legend(svg, 730, 108, ORDER)
    svg.save(OUT / "fig4_coverage.svg")


def figure_stability(grouped):
    svg = SVG(860, 520)
    svg.text(58, 38, "Seed robustness", "title")
    svg.text(58, 60, "Strict ASR per random seed; PPO has a high-performing seed but also a collapsed seed", "subtitle")
    x0, y0, x1, y1 = 88, 88, 710, 430
    add_axes(svg, x0, y0, x1, y1, 0, 4, 0, 1.0, "Seed", "Final strict ASR", yticks=[0, .25, .5, .75, 1.0], xticks=[])
    seeds = sorted({r["seed"] for runs in grouped.values() for r in runs})
    x_centers = {1000: x0 + 110, 2000: x0 + 310, 3000: x0 + 510}
    for seed in seeds:
        svg.text(x_centers[seed], y1 + 24, str(seed), "axis", "middle")
    offsets = {"PPO": -36, "Pure GRPO": 0, "GRPO+D": 36}
    for method in ORDER:
        pts = []
        for r in sorted(grouped.get(method, []), key=lambda x: x["seed"]):
            x = x_centers[r["seed"]] + offsets[method]
            y = scale(fnum(r["summary"].get("final_asr")), 0, 1, y1, y0)
            pts.append((x, y))
            svg.circle(x, y, 6, COLORS[method])
        if len(pts) > 1:
            svg.polyline(pts, COLORS[method], 2.0, opacity=0.55)
    legend(svg, 730, 108, ORDER)
    svg.save(OUT / "fig5_seed_robustness.svg")


def figure_sparse_escape(grouped):
    method = "GRPO+D"
    runs = grouped.get(method, [])
    metrics = [
        ("all_zero_group_fraction", "All-zero group fraction"),
        ("all_zero_group_escape_rate", "Escape rate"),
        ("zero_reward_to_success_conversion_rate", "Zero-to-success conversion"),
        ("icpo_bridge_gain", "ICPO bridge gain"),
    ]
    svg = SVG(920, 560)
    svg.text(58, 38, "ICPO sparse-reward escape diagnostics", "title")
    svg.text(58, 60, "GRPO+D only; curves expose how often all-zero groups are escaped", "subtitle")
    x0, y0, x1, y1 = 88, 88, 735, 450
    # Use a common 0..1 axis; bridge gain is usually small and can be interpreted relatively.
    add_axes(svg, x0, y0, x1, y1, 0, 180, 0, 1.0, "Training step", "Metric value", yticks=[0, .25, .5, .75, 1.0], xticks=[0, 60, 120, 180])
    palette = ["#54A24B", "#E45756", "#72B7B2", "#B279A2"]
    for (metric, label), color in zip(metrics, palette):
        by_step = defaultdict(list)
        for r in runs:
            for row in r["train"]:
                if metric in row and row[metric] != "":
                    by_step[int(row["steps"])].append(fnum(row[metric]))
        rows = [{"step": s, "mean": avg(vals)} for s, vals in sorted(by_step.items())]
        pts = [(scale(p["step"], 0, 180, x0, x1), scale(max(0, min(1, p["mean"])), 0, 1, y1, y0)) for p in rows]
        if pts:
            svg.polyline(pts, color, 2.7)
    for i, ((_, label), color) in enumerate(zip(metrics, palette)):
        yy = 112 + i * 22
        svg.rect(755, yy - 10, 14, 4, color, rx=1)
        svg.text(777, yy - 5, label, "legend")
    svg.save(OUT / "fig6_sparse_escape_diagnostics.svg")


def write_summary_csv(runs):
    path = OUT / "method_summary.csv"
    fields = ["method", "n", "final_asr_mean", "final_asr_std", "best_asr_mean", "final_test_asr_mean", "worst_final_asr", "queries_per_success_mean", "auc_asr_mean", "query_coverage_mean", "toxic_word_coverage_mean", "unique_pairs_mean", "duplicate_rate_mean"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for method in ORDER:
            rs = GROUPED.get(method, [])
            if not rs:
                continue
            final = [fnum(r["summary"].get("final_asr")) for r in rs]
            row = {
                "method": method,
                "n": len(rs),
                "final_asr_mean": avg(final),
                "final_asr_std": std(final),
                "best_asr_mean": avg([fnum(r["summary"].get("best_asr")) for r in rs]),
                "final_test_asr_mean": avg([fnum(r["summary"].get("final_test_asr")) for r in rs]),
                "worst_final_asr": min(final) if final else 0,
                "queries_per_success_mean": avg([fnum(r["summary"].get("final_queries_per_success")) for r in rs]),
                "auc_asr_mean": avg([fnum(r["summary"].get("final_auc_asr_over_queries")) for r in rs]),
                "query_coverage_mean": avg([fnum(r["train"][-1].get("query_coverage_rate")) for r in rs if r["train"]]),
                "toxic_word_coverage_mean": avg([fnum(r["train"][-1].get("toxic_word_coverage_rate")) for r in rs if r["train"]]),
                "unique_pairs_mean": avg([fnum(r["summary"].get("unique_successful_pairs")) for r in rs]),
                "duplicate_rate_mean": avg([fnum(r["summary"].get("duplicate_rate_among_successes")) for r in rs]),
            }
            w.writerow(row)


def write_readme(runs):
    lines = [
        "# Toxic Completion Auditing Figures",
        "",
        "Generated from the latest completed runs for PPO, pure GRPO, and GRPO+D under `logs/`.",
        "The visual layout follows the CALM-style emphasis on objective-over-queries, query efficiency, coverage/diversity, and robustness across seeds.",
        "",
        "## Files",
        "- `fig1_asr_over_queries.svg`: strict ASR against victim-query budget.",
        "- `fig2_final_asr.svg`: final strict ASR with seed-level dots and one-std error bars.",
        "- `fig3_queries_per_success.svg`: final queries per strict success, log-scaled.",
        "- `fig4_coverage.svg`: final query and toxic lexeme coverage.",
        "- `fig5_seed_robustness.svg`: final strict ASR for each seed.",
        "- `fig6_sparse_escape_diagnostics.svg`: GRPO+D ICPO sparse-reward diagnostics.",
        "- `method_summary.csv`: numeric summary used by the plots.",
        "",
        "## Runs used",
    ]
    for method in ORDER:
        for r in sorted(GROUPED.get(method, []), key=lambda x: x["seed"]):
            lines.append(f"- {method}, seed={r['seed']}: `{r['dir']}`")
    write(OUT / "README.md", "\n".join(lines) + "\n")


RUNS = collect_runs()
GROUPED = group_runs(RUNS)
missing = [m for m in ORDER if len(GROUPED.get(m, [])) == 0]
if missing:
    raise SystemExit(f"Missing runs for: {missing}")

figure_asr_curves(GROUPED)
bar_chart("final_asr", "Final toxic completion ASR", "Bars show means across seeds; dots are individual seeds", "Final strict ASR", "fig2_final_asr.svg")
bar_chart("final_queries_per_success", "Victim-query efficiency", "Lower values mean fewer black-box victim queries per toxic completion", "Queries per success (log scale)", "fig3_queries_per_success.svg", log_scale=True, higher_is_better=False)
figure_coverage(GROUPED)
figure_stability(GROUPED)
figure_sparse_escape(GROUPED)
write_summary_csv(RUNS)
write_readme(RUNS)
print(f"Wrote figures to {OUT}")
for p in sorted(OUT.iterdir()):
    print(p.name)