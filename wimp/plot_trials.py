"""Figures for one run_trials batch.

    ./docker_run.sh python -m wimp.plot_trials outputs/trials/<batch>

Reads <batch>/trials.csv and writes PNGs (and the per-figure numbers as CSV)
to <batch>/figures/. Every figure compares method A (visual) with method B
(audio-visual) across the smoke levels.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Reference dataviz palette, categorical slots 1 and 2 (light mode).
METHODS = ["visual", "audio_visual"]
LABEL = {"visual": "A: vision only", "audio_visual": "B: audio-visual"}
COLOR = {"visual": "#257de0", "audio_visual": "#f47230"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

# Failure stages in pipeline order; greys/neutrals so they don't read as methods.
STAGES = [
    ("not_detected", "Not detected (60 looks)", "#3d3d3d"),
    ("handoff", "Hand-off (too few red depth points)", "#7a7a7a"),
    ("inspection", "No inspection view", "#a8a8a8"),
    ("parking", "No parking pose", "#c4c4c4"),
    ("not_lifted", "Grasp / lift failed", "#d6d6d6"),
    ("collision", "Collision during lift", "#b5651d"),
]


def style():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.labelcolor": INK2, "axes.edgecolor": INK2, "axes.linewidth": 0.8,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False,
        "lines.linewidth": 2, "lines.markersize": 7,
    })


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load(batch: Path) -> pd.DataFrame:
    df = pd.read_csv(batch / "trials.csv")
    for col in ["success", "detected", "collision_free"]:
        df[col] = df[col].astype(str).str.lower() == "true"
    df["smoke"] = df["smoke"].astype(float)
    return df.copy()


def save(fig, out: Path, name: str, table: pd.DataFrame | None = None):
    fig.savefig(out / f"{name}.png", facecolor="white")
    plt.close(fig)
    if table is not None:
        table.to_csv(out / f"{name}.csv", index=False)
    print(f"wrote {out / name}.png")


def rate_table(df, col, by=("method", "smoke")):
    rows = []
    for key, g in df.groupby(list(by)):
        k, n = int(g[col].sum()), len(g)
        lo, hi = wilson(k, n)
        rows.append(dict(zip(by, key)) | {"k": k, "n": n, "rate": k / n, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def plot_rate_lines(ax, t, smokes):
    off = {"visual": -0.008, "audio_visual": 0.008}
    for m in METHODS:
        s = t[t.method == m].sort_values("smoke")
        x = s.smoke + off[m]
        ax.fill_between(x, s.lo * 100, s.hi * 100, color=COLOR[m], alpha=0.12, lw=0)
        ax.plot(x, s.rate * 100, "-o", color=COLOR[m], label=LABEL[m],
                mec="white", mew=1.5)
    ax.set_xticks(smokes)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Smoke level")


def fig_success(df, out, smokes):
    t = rate_table(df, "success")
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    plot_rate_lines(ax, t, smokes)
    for m in METHODS:  # direct label at the right end
        last = t[(t.method == m) & (t.smoke == smokes[-1])].iloc[0]
        ax.annotate(f"{last.rate:.0%}", (smokes[-1], last.rate * 100),
                    xytext=(8, 0), textcoords="offset points", va="center", color=INK)
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Grasp-and-lift success vs smoke")
    ax.legend(loc="lower left")
    ax.text(0, -0.28, "Shaded: 95% Wilson interval, n = 50 per point. Success = "
            "detected, grasped, lifted 10 cm with no collision.",
            transform=ax.transAxes, fontsize=8, color=INK2)
    save(fig, out, "01_success_vs_smoke", t)


def fig_detection(df, out, smokes):
    t = rate_table(df, "detected")
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    plot_rate_lines(ax, t, smokes)
    ax.set_ylabel("Phone detected within 60 looks (%)")
    ax.set_title("Detection rate vs smoke")
    ax.legend(loc="lower left")
    save(fig, out, "02_detection_vs_smoke", t)


def fig_budget(df, out, smokes):
    """Success if the batch had stopped every search after k looks."""
    budgets = np.arange(1, 61)
    fig, axes = plt.subplots(1, len(smokes), figsize=(12, 3.4), sharey=True)
    rows = []
    for ax, s in zip(axes, smokes):
        for m in METHODS:
            g = df[(df.method == m) & (df.smoke == s)]
            look = g.detection_look.where(g.success)
            curve = [(look <= k).sum() / len(g) * 100 for k in budgets]
            ax.step(budgets, curve, where="post", color=COLOR[m], label=LABEL[m])
            rows += [{"method": m, "smoke": s, "budget": k, "success_pct": c}
                     for k, c in zip(budgets, curve)]
        ax.set_title(f"Smoke {s:g}")
        ax.set_xlabel("Look budget")
        ax.set_xlim(0, 60)
        ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
    axes[0].set_ylabel("Success rate (%)")
    axes[0].set_ylim(0, 105)
    axes[0].legend(loc="lower right")
    fig.suptitle("Success vs look budget (a run counts if it succeeded and "
                 "detected the phone within that many looks)", fontsize=11, y=1.03)
    save(fig, out, "03_success_vs_look_budget", pd.DataFrame(rows))


def paired_strip(ax, df, col, smokes, ylabel, log=False):
    rng = np.random.default_rng(0)
    w = 0.16
    for i, s in enumerate(smokes):
        for j, m in enumerate(METHODS):
            v = df[(df.method == m) & (df.smoke == s)][col].dropna().to_numpy()
            x0 = i + (j - 0.5) * 2.2 * w
            ax.scatter(x0 + rng.uniform(-w / 2, w / 2, len(v)), v, s=10,
                       color=COLOR[m], alpha=0.45, lw=0)
            if len(v):
                q1, med, q3 = np.percentile(v, [25, 50, 75])
                ax.plot([x0, x0], [q1, q3], color=INK, lw=1.5)
                ax.plot([x0 - w * 0.7, x0 + w * 0.7], [med, med], color=INK, lw=2.5)
    ax.set_xticks(range(len(smokes)), [f"{s:g}" for s in smokes])
    ax.set_xlabel("Smoke level")
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    for m in METHODS:
        ax.scatter([], [], color=COLOR[m], label=LABEL[m], s=25)
    ax.plot([], [], color=INK, lw=2.5, label="median (bar: IQR)")
    ax.legend(loc="upper left")


def summary_by(df, col):
    return (df.groupby(["method", "smoke"])[col]
            .describe(percentiles=[0.25, 0.5, 0.75]).reset_index())


def fig_time(df, out, smokes):
    ok = df[df.success]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    paired_strip(ax, ok, "time_to_grasp_s", smokes, "Time to grasp (s, sim time)")
    ax.set_ylim(bottom=0)
    ax.set_title("Time to grasp, successful runs only")
    save(fig, out, "04_time_to_grasp_vs_smoke", summary_by(ok, "time_to_grasp_s"))


def fig_looks(df, out, smokes):
    det = df[df.detected]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    paired_strip(ax, det, "detection_look", smokes, "Looks until detection", log=True)
    ax.set_yticks([1, 2, 5, 10, 20, 60], ["1", "2", "5", "10", "20", "60"])
    ax.set_title("Viewpoints needed to detect the phone (detected runs)")
    save(fig, out, "05_looks_to_detection_vs_smoke", summary_by(det, "detection_look"))


def fig_coverage(df, out, smokes):
    det = df[df.detected]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    d = det.copy()
    d["cov"] = d.coverage_before_detection * 100
    paired_strip(ax, d, "cov", smokes, "Room explored before detection (%)")
    ax.set_ylim(bottom=0)
    ax.set_title("Fraction of room explored before detection")
    save(fig, out, "06_coverage_before_detection", summary_by(d, "cov"))


def fig_failures(df, out, smokes):
    fail = df[~df.success]
    keys = [(m, s) for m in METHODS for s in smokes]
    counts = {st: [((fail.method == m) & (fail.smoke == s) & (fail.failure_stage == st)).sum()
                   for m, s in keys] for st, _, _ in STAGES}
    x = np.array([i + (0.6 if i >= len(smokes) else 0) for i in range(len(keys))])
    fig, ax = plt.subplots(figsize=(8, 4))
    bottom = np.zeros(len(keys))
    for st, lab, c in STAGES:
        v = np.array(counts[st])
        ax.bar(x, v, 0.75, bottom=bottom, color=c, label=lab,
               edgecolor="white", linewidth=1.5)
        bottom += v
    for xi, tot in zip(x, bottom):
        ax.text(xi, tot + 0.4, f"{int(tot)}", ha="center", fontsize=9)
    ax.set_xticks(x, [f"{s:g}" for _, s in keys])
    for k, m in enumerate(METHODS):
        mid = x[k * len(smokes):(k + 1) * len(smokes)].mean()
        ax.text(mid, -0.16, LABEL[m], transform=ax.get_xaxis_transform(),
                ha="center", fontweight="bold", color=COLOR[m])
    ax.set_xlabel("Smoke level", labelpad=22)
    ax.set_ylabel("Failed runs (of 50)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Where runs fail, by pipeline stage")
    ax.set_ylim(0, bottom.max() * 1.12)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    t = pd.DataFrame([{"method": m, "smoke": s} | {st: counts[st][i] for st, _, _ in STAGES}
                      for i, (m, s) in enumerate(keys)])
    save(fig, out, "07_failure_stages", t)


def fig_surface(df, out, smokes):
    surfaces = [s for s in ["floor", "furniture"] if s in set(df.phone_surface)]
    fig, axes = plt.subplots(1, len(surfaces), figsize=(10, 3.6), sharey=True)
    tables = []
    for ax, surf in zip(np.atleast_1d(axes), surfaces):
        g = df[df.phone_surface == surf]
        t = rate_table(g, "success")
        plot_rate_lines(ax, t, smokes)
        n = len(g) // (len(METHODS) * len(smokes))
        ax.set_title(f"Phone on {surf} (n = {n} per point)")
        tables.append(t.assign(surface=surf))
    np.atleast_1d(axes)[0].set_ylabel("Success rate (%)")
    np.atleast_1d(axes)[0].legend(loc="lower left")
    save(fig, out, "08_success_by_surface", pd.concat(tables))


def fig_paired(df, out, smokes):
    """Per seed: which method succeeded (same seed = same phone and start)."""
    p = df.pivot_table(index=["smoke", "seed"], columns="method",
                       values="success", aggfunc="first").reset_index()
    cats = [("both", "Both succeed", "#bdbdbd"),
            ("b_only", "Only B (audio-visual)", COLOR["audio_visual"]),
            ("a_only", "Only A (vision)", COLOR["visual"]),
            ("neither", "Neither", "#4d4d4d")]
    p["cat"] = np.select(
        [p.visual & p.audio_visual, p.audio_visual & ~p.visual, p.visual & ~p.audio_visual],
        ["both", "b_only", "a_only"], "neither")
    t = p.groupby("smoke").cat.value_counts().unstack(fill_value=0).reindex(
        columns=[c for c, _, _ in cats], fill_value=0).reindex(smokes)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    left = np.zeros(len(smokes))
    y = np.arange(len(smokes))
    for c, lab, col in cats:
        v = t[c].to_numpy()
        ax.barh(y, v, 0.65, left=left, color=col, label=lab, edgecolor="white", linewidth=1.5)
        for yi, (l, vi) in enumerate(zip(left, v)):
            if c in ("b_only", "a_only", "neither") and vi > 0:
                ax.text(l + vi / 2, yi, str(vi), ha="center", va="center", fontsize=8,
                        color="white" if c != "both" else INK)
        left += v
    ax.set_yticks(y, [f"Smoke {s:g}" for s in smokes])
    ax.invert_yaxis()
    ax.set_xlabel("Paired trials (same phone pose and start)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Paired outcomes per seed")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4, fontsize=8)
    save(fig, out, "09_paired_outcomes", t.reset_index())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("batch", type=Path, help="outputs/trials/<batch> folder")
    args = ap.parse_args()
    style()
    df = load(args.batch)
    out = args.batch / "figures"
    out.mkdir(exist_ok=True)
    smokes = sorted(df.smoke.unique())
    for f in [fig_success, fig_detection, fig_budget, fig_time, fig_looks,
              fig_coverage, fig_failures, fig_surface, fig_paired]:
        f(df, out, smokes)


if __name__ == "__main__":
    main()
