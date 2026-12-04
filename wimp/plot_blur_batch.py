"""Figures for an older blur-proxy batch (E-9) made by the pre-D-031 runner.

    ./docker_run.sh python -m wimp.plot_blur_batch <batch> [--out DIR]

That runner (e.g. outputs/adding_noise/20261203-003512-274616 on main) wrote
only a short trials.csv (method, blur mode/sigma, success, time to grasp,
viewpoints, return code, timeout). This script recovers the rest from each
run's log (detection, looks until detection, failure stage) and draws the
same figures as wimp.plot_trials where the data allows. There's no coverage
figure and no floor-vs-furniture figure: that runner logged no coverage, and
it always put the phone on the coffee table.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wimp.plot_trials import (COLOR, INK, LABEL, METHODS, paired_strip, save,
                              style, wilson)

MODES = ["color", "depth", "both"]
MODE_TITLE = {"color": "Blur on color image", "depth": "Blur on depth image",
              "both": "Blur on color + depth"}
STAGES = [
    ("not_detected", "Not detected (look cap)", "#3d3d3d"),
    ("timeout_search", "Timed out during search (900 s)", "#8c5a2b"),
    ("timeout_after", "Timed out after detection (900 s)", "#c98b4f"),
    ("parking", "No parking pose", "#8f8f8f"),
    ("inspection", "No inspection view", "#b0b0b0"),
    ("not_lifted", "Grasp / lift failed", "#d3d3d3"),
    ("other", "Other error", "#e8e8e8"),
]

LOOK = re.compile(r"^Step\s+\d+\s+\(look\)", re.M)
DETECT = "Red-pixel threshold reached"


def parse_log(text: str, row) -> dict:
    head = text.split(DETECT)[0]
    detected = DETECT in text
    if row.success:
        stage = ""
    elif row.timed_out:
        stage = "timeout_after" if detected else "timeout_search"
    elif "search did not detect" in text:
        stage = "not_detected"
    elif "No reachable parking pose" in text:
        stage = "parking"
    elif "No reachable top-down wrist-camera" in text:
        stage = "inspection"
    elif "FAILURE" in text:
        stage = "not_lifted"
    else:
        stage = "other"
    return {"detected": detected,
            "detection_look": len(LOOK.findall(head)) if detected else np.nan,
            "looks": len(LOOK.findall(text)),
            "failure_stage": stage}


def load(batch: Path) -> pd.DataFrame:
    df = pd.read_csv(batch / "trials.csv")
    for col in ["success", "timed_out"]:
        df[col] = df[col].astype(str).str.lower() == "true"
    root = batch.parents[2]  # log_file paths are relative to the repo root
    parsed = []
    for row in df.itertuples():
        log = root / row.log_file
        if not log.exists():
            log = batch / "logs" / Path(row.log_file).name
        parsed.append(parse_log(log.read_text(errors="replace"), row))
    df = df.drop(columns=["detected"], errors="ignore").join(pd.DataFrame(parsed))
    df["finished"] = ~df.timed_out
    df["cond"] = np.where(df.blur_mode == "none", "none",
                          df.blur_mode + " σ=" + df.sigma.map("{:g}".format))
    return df.copy()


def conditions(df):
    return ["none"] + [f"{m} σ={s:g}" for m in MODES
                       for s in sorted(df[df.blur_mode == m].sigma.unique())]


def rate(g, col):
    k, n = int(g[col].sum()), len(g)
    lo, hi = wilson(k, n)
    return k, n, k / n if n else np.nan, lo, hi


def fig_rate_by_mode(df, out, col, name, title, ylabel, where=None):
    """One panel per blur mode, x = blur sigma (0 = the shared no-blur runs)."""
    sigmas = sorted(df.sigma.unique())
    fig, axes = plt.subplots(1, len(MODES), figsize=(12, 3.6), sharey=True)
    rows = []
    for ax, mode in zip(axes, MODES):
        sub = df[(df.blur_mode == mode) | (df.blur_mode == "none")]
        if where is not None:
            sub = sub[where(sub)]
        for m, dx in zip(METHODS, (-0.02, 0.02)):
            pts = []
            for s in sigmas:
                k, n, r, lo, hi = rate(sub[(sub.method == m) & (sub.sigma == s)], col)
                pts.append((s + dx, r, lo, hi))
                rows.append({"blur_mode": mode, "sigma": s, "method": m, "k": k,
                             "n": n, "rate": r, "lo": lo, "hi": hi})
            x, r, lo, hi = map(np.array, zip(*pts))
            ax.fill_between(x, lo * 100, hi * 100, color=COLOR[m], alpha=0.12, lw=0)
            ax.plot(x, r * 100, "-o", color=COLOR[m], label=LABEL[m], mec="white", mew=1.5)
        ax.set_title(MODE_TITLE[mode])
        ax.set_xticks(sigmas, ["none"] + [f"{s:g}" for s in sigmas[1:]])
        ax.set_xlabel("Blur σ (px)")
        ax.set_ylim(0, 105)
    axes[0].set_ylabel(ylabel)
    axes[0].legend(loc="center left")
    fig.suptitle(title, fontsize=11, y=1.03)
    save(fig, out, name, pd.DataFrame(rows).drop_duplicates())


def fig_budget(df, out):
    short = {"color": "Color blur", "depth": "Depth blur", "both": "Color + depth blur"}
    groups = [("No blur", df.blur_mode == "none")] + [
        (short[m] + " (all σ)", df.blur_mode == m) for m in MODES]
    cap = int(df.looks.max())
    budgets = np.arange(1, cap + 1)
    fig, axes = plt.subplots(1, len(groups), figsize=(12, 3.4), sharey=True)
    rows = []
    for ax, (title, mask) in zip(axes, groups):
        for m in METHODS:
            g = df[mask & (df.method == m)]
            look = g.detection_look.where(g.success)
            curve = [(look <= k).sum() / len(g) * 100 for k in budgets]
            ax.step(budgets, curve, where="post", color=COLOR[m], label=LABEL[m])
            rows += [{"group": title, "method": m, "budget": k, "success_pct": c}
                     for k, c in zip(budgets, curve)]
        ax.set_title(f"{title}\nn = {len(g)} per method", fontsize=10)
        ax.set_xlabel("Look budget")
        ax.set_xlim(0, cap)
    axes[0].set_ylabel("Success rate (%)")
    axes[0].set_ylim(0, 105)
    axes[0].legend(loc="upper left")
    fig.suptitle("Success vs look budget (timed-out runs count as failures)",
                 fontsize=11, y=1.09)
    save(fig, out, "03_success_vs_look_budget", pd.DataFrame(rows))


def strip_by_condition(df, out, col, name, title, ylabel, conds, log=False):
    idx = {c: i for i, c in enumerate(conds)}
    d = df.assign(smoke=df.cond.map(idx))
    fig, ax = plt.subplots(figsize=(12, 3.8))
    paired_strip(ax, d, col, list(range(len(conds))), ylabel, log=log)
    ax.set_xticks(range(len(conds)), conds, fontsize=8)
    ax.set_xlabel("Blur condition")
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    if not log:
        ax.set_ylim(bottom=0)
    t = (d.groupby(["method", "cond"])[col]
         .describe(percentiles=[0.25, 0.5, 0.75]).reset_index())
    return fig, ax, t


def fig_failures(df, out, conds):
    fail = df[~df.success]
    keys = [(m, c) for m in METHODS for c in conds]
    counts = {st: [((fail.method == m) & (fail.cond == c) & (fail.failure_stage == st)).sum()
                   for m, c in keys] for st, _, _ in STAGES}
    gap = 0.8
    x = np.array([i + (gap if i >= len(conds) else 0) for i in range(len(keys))])
    fig, ax = plt.subplots(figsize=(13, 4.4))
    bottom = np.zeros(len(keys))
    for st, lab, c in STAGES:
        v = np.array(counts[st])
        if v.sum():
            ax.bar(x, v, 0.75, bottom=bottom, color=c, label=lab,
                   edgecolor="white", linewidth=1.2)
        bottom += v
    for xi, tot in zip(x, bottom):
        ax.text(xi, tot + 0.5, f"{int(tot)}", ha="center", fontsize=8)
    ax.set_xticks(x, [c for _, c in keys], rotation=60, ha="right", fontsize=8)
    for k, m in enumerate(METHODS):
        mid = x[k * len(conds):(k + 1) * len(conds)].mean()
        ax.text(mid, 1.02, LABEL[m], transform=ax.get_xaxis_transform(),
                ha="center", fontweight="bold", color=COLOR[m])
    ax.set_ylim(0, 55)
    ax.axhline(50, color=INK, lw=0.6, ls=":")
    ax.set_ylabel("Failed runs (of 50)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Where runs fail, by pipeline stage", pad=22)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    t = pd.DataFrame([{"method": m, "cond": c} | {st: counts[st][i] for st, _, _ in STAGES}
                      for i, (m, c) in enumerate(keys)])
    save(fig, out, "07_failure_stages", t)


def fig_paired(df, out, conds):
    p = df.pivot_table(index=["cond", "seed"], columns="method",
                       values="success", aggfunc="first").reset_index()
    cats = [("both", "Both succeed", "#bdbdbd"),
            ("b_only", "Only B (audio-visual)", COLOR["audio_visual"]),
            ("a_only", "Only A (vision)", COLOR["visual"]),
            ("neither", "Neither", "#4d4d4d")]
    p["cat"] = np.select(
        [p.visual & p.audio_visual, p.audio_visual & ~p.visual, p.visual & ~p.audio_visual],
        ["both", "b_only", "a_only"], "neither")
    t = p.groupby("cond").cat.value_counts().unstack(fill_value=0).reindex(
        columns=[c for c, _, _ in cats], fill_value=0).reindex(conds)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    left = np.zeros(len(conds))
    y = np.arange(len(conds))
    for c, lab, col in cats:
        v = t[c].to_numpy()
        ax.barh(y, v, 0.65, left=left, color=col, label=lab, edgecolor="white", linewidth=1.2)
        for yi, (l, vi) in enumerate(zip(left, v)):
            if vi >= 2:
                ax.text(l + vi / 2, yi, str(vi), ha="center", va="center", fontsize=8,
                        color=INK if c == "both" else "white")
        left += v
    ax.set_yticks(y, conds, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Paired trials (same seed = same phone pose)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Paired outcomes per seed (timeouts count as failures)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, fontsize=8)
    save(fig, out, "09_paired_outcomes", t.reset_index())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("batch", type=Path)
    ap.add_argument("--out", type=Path, help="default: <batch>/figures")
    args = ap.parse_args()
    style()
    df = load(args.batch)
    out = args.out or args.batch / "figures"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "trials_parsed.csv", index=False)
    conds = conditions(df)

    fig_rate_by_mode(df, out, "success", "01_success_vs_blur",
                     "Grasp-and-lift success vs blur (all runs; timeouts = failures)",
                     "Success rate (%)")
    fig_rate_by_mode(df, out, "success", "01b_success_vs_blur_finished_only",
                     "Success vs blur, runs that finished within 900 s only",
                     "Success rate (%)", where=lambda d: d.finished)
    fig_rate_by_mode(df, out, "timed_out", "01c_timeouts_vs_blur",
                     "Runs that hit the 900 s timeout", "Timed out (%)")
    fig_rate_by_mode(df, out, "detected", "02_detection_vs_blur",
                     "Detection rate vs blur (search timeouts count as not detected)",
                     "Phone detected (%)")
    fig_budget(df, out)
    ok = df[df.success]
    fig, ax, t = strip_by_condition(ok, out, "time_to_grasp_s", "04",
                                    "Time to grasp, successful runs only",
                                    "Time to grasp (s, sim time)", conds)
    save(fig, out, "04_time_to_grasp_vs_blur", t)
    det = df[df.detected]
    fig, ax, t = strip_by_condition(det, out, "detection_look", "05",
                                    "Looks needed to detect the phone (detected runs)",
                                    "Looks until detection", conds, log=True)
    ax.set_yticks([1, 2, 5, 10, 20, 30], ["1", "2", "5", "10", "20", "30"])
    save(fig, out, "05_looks_to_detection_vs_blur", t)
    fig_failures(df, out, conds)
    fig_paired(df, out, conds)


if __name__ == "__main__":
    main()
