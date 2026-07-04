#!/usr/bin/env python3
"""Render a comparison bar chart from results.json.

Usage:
  python -m cacd.cli eval --out results.json
  python scripts/plot_results.py --in results.json --out docs/results.png

Uses matplotlib if available (writes PNG); otherwise falls back to a dependency-
free hand-written SVG (writes .svg next to the requested path). Either output
embeds fine in the README.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Metrics to show: (json_key, label, higher_is_better)
METRICS = [
    ("collision_avoidance_success_rate", "Collision-avoidance\nsuccess rate", True),
    ("ttc_violation_steps", "TTC violation\nsteps", False),
    ("mean_min_ttc", "Mean min TTC (s)", True),
]

CF = "#534AB7"      # counterfactual (purple)
BL = "#A32D2D"      # reactive baseline (red)


def _load(path):
    with open(path) as f:
        s = json.load(f)["summary"]
    return s["counterfactual"], s["reactive_baseline"]


def plot_matplotlib(cf, bl, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [m[1] for m in METRICS]
    cf_vals = [cf[m[0]] for m in METRICS]
    bl_vals = [bl[m[0]] for m in METRICS]

    x = range(len(METRICS))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.2))
    b1 = ax.bar([i - w / 2 for i in x], cf_vals, w, label="Counterfactual agent", color=CF)
    b2 = ax.bar([i + w / 2 for i in x], bl_vals, w, label="Reactive baseline", color=BL)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_title("Counterfactual agent vs reactive baseline (mock backend)", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    for bars in (b1, b2):
        for r in bars:
            ax.annotate(f"{r.get_height():g}", (r.get_x() + r.get_width() / 2, r.get_height()),
                        ha="center", va="bottom", fontsize=8,
                        xytext=(0, 2), textcoords="offset points")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    return out_png


def plot_svg(cf, bl, out_svg):
    """Dependency-free grouped bar chart. Each metric normalized to its own max."""
    W, H, pad = 720, 400, 60
    plot_w, plot_h = W - 2 * pad, H - 2 * pad - 40
    n = len(METRICS)
    group_w = plot_w / n
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" font-family="Segoe UI, Helvetica, Arial, sans-serif">',
        f'<text x="{W/2}" y="28" text-anchor="middle" font-size="15" font-weight="600" '
        f'fill="#2c2c2a">Counterfactual agent vs reactive baseline (mock backend)</text>',
    ]
    for i, (key, label, _hib) in enumerate(METRICS):
        cf_v, bl_v = cf[key], bl[key]
        scale = max(cf_v, bl_v, 1e-9)
        gx = pad + i * group_w
        bw = group_w * 0.28
        for j, (val, color) in enumerate([(cf_v, CF), (bl_v, BL)]):
            bh = (val / scale) * plot_h
            bx = gx + group_w / 2 + (j - 1) * (bw + 6)
            by = pad + 20 + (plot_h - bh)
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" '
                         f'height="{bh:.1f}" rx="3" fill="{color}"/>')
            parts.append(f'<text x="{bx + bw/2:.1f}" y="{by - 4:.1f}" text-anchor="middle" '
                         f'font-size="11" fill="#2c2c2a">{val:g}</text>')
        for k, line in enumerate(label.split("\n")):
            parts.append(f'<text x="{gx + group_w/2:.1f}" y="{H - 34 + k*13:.1f}" '
                         f'text-anchor="middle" font-size="11" fill="#5f5e5a">{line}</text>')
    # legend
    parts.append(f'<rect x="{pad}" y="{H-16}" width="12" height="12" rx="2" fill="{CF}"/>')
    parts.append(f'<text x="{pad+18}" y="{H-6}" font-size="11" fill="#2c2c2a">Counterfactual agent</text>')
    parts.append(f'<rect x="{pad+170}" y="{H-16}" width="12" height="12" rx="2" fill="{BL}"/>')
    parts.append(f'<text x="{pad+188}" y="{H-6}" font-size="11" fill="#2c2c2a">Reactive baseline</text>')
    parts.append("</svg>")
    with open(out_svg, "w") as f:
        f.write("\n".join(parts))
    return out_svg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="results.json")
    ap.add_argument("--out", default="docs/results.png")
    args = ap.parse_args()

    if not os.path.exists(args.inp):
        sys.exit(f"{args.inp} not found. Run: python -m cacd.cli eval --out {args.inp}")

    cf, bl = _load(args.inp)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    try:
        out = plot_matplotlib(cf, bl, args.out)
        print(f"wrote {out} (matplotlib)")
    except ImportError:
        out = plot_svg(cf, bl, os.path.splitext(args.out)[0] + ".svg")
        print(f"matplotlib not installed; wrote {out} (SVG fallback)")


if __name__ == "__main__":
    main()
