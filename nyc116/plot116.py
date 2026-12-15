"""Figures and a summary table for the E 116th St case study.

  python nyc116/plot116.py

Reads (whatever exists):
  nyc116/results/case_study.csv   from evaluate116.py
  nyc116/calibration.csv, nyc116/calibrated.json   from calibrate.py
  nyc116/runs/*/train.monitor.csv from train116.py
Writes to nyc116/figs/:
  m116_speeds.png        observed vs simulated M116 speeds, before and after the bus lane
  delay_by_user.png      who pays: delay for bus riders, car occupants, pedestrians
  calibration.png        how the before model was fitted to MTA's speeds
  learning_curves.png    training reward per episode, mean and range over seeds
  case_study_summary.csv / .tex   mean +/- std table for the paper
"""
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "figs")

# Fixed color per scenario (categorical slots in fixed order); text stays in text inks.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OBSERVED = "#8a8a8a"           # neutral gray: real-world reference, not a model
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
NAMES = {                      # controller label -> name in figures, in display order
    "before:fixed": "Before, fixed-time",
    "after:fixed": "Bus lane, fixed-time",
    "after:queue_jump": "Bus lane + queue jump",
    "after_full": "Bus lane + RL",
    "after_norider": "Bus lane + RL (no riders/lateness)",
}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def scenarios(df):
    """Controllers present, in display order, each with a fixed color and a readable name."""
    known = [c for c in NAMES if c in set(df.controller)]
    extra = [c for c in dict.fromkeys(df.controller) if c not in NAMES]
    order = known + extra
    return order, {c: color_of(c) for c in order}, {c: NAMES.get(c, c) for c in order}


def color_of(c):
    """Each scenario keeps the same color in every figure, whichever others are present."""
    keys = list(NAMES)
    return SLOTS[keys.index(c)] if c in keys else SLOTS[(len(keys) + abs(hash(c))) % len(SLOTS)]


def bar_group(ax, x0, values, errs, colors, width, labels=True, fmt="{:.2f}"):
    n = len(values)
    for i, (v, e, c) in enumerate(zip(values, errs, colors)):
        x = x0 + (i - (n - 1) / 2) * width
        ax.bar(x, v, width, color=c, edgecolor="white", linewidth=1.5)
        if e is not None and np.isfinite(e):
            ax.errorbar(x, v, yerr=e, color=INK2, capsize=2, linewidth=0.8)
        if labels and np.isfinite(v):
            top = v + (e if e is not None and np.isfinite(e) else 0)
            ax.text(x, top, fmt.format(v), ha="center", va="bottom", fontsize=6.5, color=INK)


def fig_speeds(df, cal):
    order, colors, names = scenarios(df)
    g = df.groupby("controller")
    obs = cal["validation"] if cal else None
    fig, ax = plt.subplots(figsize=(7, 3.2))
    width = 0.8 / (len(order) + (1 if obs else 0))
    for j, d in enumerate(("EB", "WB")):
        vals, errs, cols = [], [], []
        if obs:
            vals.append(obs[f"observed_{d.lower()}_mph"]); errs.append(None); cols.append(OBSERVED)
        for c in order:
            s = g.get_group(c)[f"m116_{d}_mph"]
            vals.append(s.mean()); errs.append(s.std()); cols.append(colors[c])
        bar_group(ax, j, vals, errs, cols, width)
    handles = ([plt.Rectangle((0, 0), 1, 1, color=OBSERVED)] if obs else []) + \
              [plt.Rectangle((0, 0), 1, 1, color=colors[c]) for c in order]
    labels = (["Observed before (MTA, 2025)"] if obs else []) + [names[c] for c in order]
    ax.legend(handles, labels, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_xticks([0, 1], ["Eastbound\n(Madison to 1st Ave)", "Westbound\n(1st Ave to Madison)"])
    ax.set_ylabel("M116 speed, 4-5 pm (mph)")
    ax.set_ylim(0, None)
    ax.set_title("Simulated M116 speeds vs. MTA's observed before-speed", fontsize=10, loc="left", color=INK)
    fig.savefig(os.path.join(FIGS, "m116_speeds.png"))
    plt.close(fig)


def fig_delay(df):
    order, colors, names = scenarios(df)
    g = df.groupby("controller")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), gridspec_kw={"width_ratios": [3, 2]})
    width = 0.8 / len(order)
    groups = [("corridor_bus_rider_delay_h", "Bus riders"), ("corridor_car_delay_h", "Car occupants"),
              ("lex_ped_delay_h", "Pedestrians\nat Lexington")]
    for j, (k, _) in enumerate(groups):
        bar_group(axes[0], j, [g.get_group(c)[k].mean() for c in order],
                  [g.get_group(c)[k].std() for c in order], [colors[c] for c in order], width, fmt="{:.0f}")
    axes[0].set_xticks(range(len(groups)), [n for _, n in groups])
    axes[0].set_ylabel("Total delay, 4-5 pm (person-hours)")
    axes[0].set_title("Corridor-wide delay by user group", fontsize=10, loc="left")
    peds = [("ped_cross116_delay", "Crossing 116th St"), ("ped_crossLex_delay", "Crossing Lexington Ave")]
    for j, (k, _) in enumerate(peds):
        bar_group(axes[1], j, [g.get_group(c)[k].mean() for c in order],
                  [g.get_group(c)[k].std() for c in order], [colors[c] for c in order], width, fmt="{:.1f}")
    axes[1].set_xticks(range(len(peds)), [n for _, n in peds])
    axes[1].set_ylabel("Mean wait per pedestrian (s)")
    axes[1].set_title("Pedestrian wait at Lexington", fontsize=10, loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[c]) for c in order]
    fig.legend(handles, [names[c] for c in order], loc="lower center", ncol=min(len(order), 3),
               fontsize=7, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "delay_by_user.png"))
    plt.close(fig)


def fig_calibration(grid, cal):
    scales = sorted(grid.street_scale.unique())
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
    for ax, d in zip(axes, ("EB", "WB")):
        for i, s in enumerate(scales):
            r = grid[grid.street_scale == s].sort_values("blockers")
            ax.plot(r.blockers, r[f"{d.lower()}_mph"], color=SLOTS[i], linewidth=2, marker="o", markersize=4,
                    label=f"116th St volume x{s:g}")
        target = cal["validation"][f"observed_{d.lower()}_mph"]
        ax.axhline(target, color=INK2, linestyle="--", linewidth=1)
        ax.text(ax.get_xlim()[1], target, " observed", va="center", ha="left", fontsize=7, color=INK2)
        b = cal["blockers_per_hour"][d]
        ax.plot([b], [cal["validation"][f"sim_{d.lower()}_mph"]], marker="D", markersize=7, color=INK,
                linestyle="none", label="calibrated (fresh seeds)")
        ax.set_title({"EB": "Eastbound", "WB": "Westbound"}[d], fontsize=10, loc="left")
        ax.set_xlabel("Double-parking stops per hour per block")
    axes[0].set_ylabel("Simulated M116 speed (mph)")
    axes[1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.12, 1.0))
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "calibration.png"))
    plt.close(fig)


def fig_learning():
    runs = {}
    for path in glob.glob(os.path.join(HERE, "runs", "*", "train.monitor.csv")):
        name = os.path.basename(os.path.dirname(path))
        log = pd.read_csv(path, skiprows=1, dtype=str, on_bad_lines="skip")
        r = pd.to_numeric(log["r"], errors="coerce")
        if r.isna().any():   # garbled lines (e.g., two processes wrote the same log): skip them
            print(f"  note: skipped {int(r.isna().sum())} unreadable line(s) in runs/{name}/train.monitor.csv")
        r = r.dropna().values
        if len(r) and (r > 0).any():
            # reward = -(delay)/100 is never positive: this log is scrambled (e.g., two runs wrote to it)
            print(f"  WARNING: runs/{name}/train.monitor.csv has impossible (positive) rewards; "
                  f"left out of the training-curve figure. Retrain this seed if you need its curve.")
            continue
        if len(r):
            runs.setdefault(re.sub(r"_s\d+$", "", name), []).append(r)
    if not runs:
        return False
    fig, ax = plt.subplots(figsize=(5, 3))
    known = [k for k in NAMES if k in runs] + [k for k in runs if k not in NAMES]
    for k in known:
        n = min(len(r) for r in runs[k])
        m = np.array([pd.Series(r[:n]).rolling(10, min_periods=1).mean() for r in runs[k]])
        x = np.arange(n)
        color = color_of(k)
        n_s = len(runs[k])
        ax.plot(x, m.mean(0), color=color, linewidth=2,
                label=f"{NAMES.get(k, k)} ({n_s} seed{'s' if n_s > 1 else ''})")
        if len(runs[k]) > 1:
            ax.fill_between(x, m.min(0), m.max(0), color=color, alpha=0.15, linewidth=0)
    ax.set_xlabel("Training episode (1 h of traffic each)")
    ax.set_ylabel("Episode reward (10-episode mean)")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("Training curves, Lexington Ave agent", fontsize=10, loc="left")
    fig.savefig(os.path.join(FIGS, "learning_curves.png"))
    plt.close(fig)
    return True


def summary_table(df):
    order, _, names = scenarios(df)
    cols = [("m116_EB_mph", "M116 EB (mph)", 2), ("m116_WB_mph", "M116 WB (mph)", 2),
            ("corridor_bus_rider_delay_h", "Bus rider delay (h)", 1), ("corridor_car_delay_h", "Car delay (h)", 1),
            ("lex_ped_delay_h", "Ped. delay at Lex (h)", 1), ("ped_cross116_delay", "Wait crossing 116th (s)", 1),
            ("ped_crossLex_delay", "Wait crossing Lex (s)", 1), ("corridor_person_delay_h", "Total person delay (h)", 1)]
    rows = []
    for c in order:
        r = df[df.controller == c]
        row = {"Scenario": names[c], "Episodes": len(r)}
        for k, label, nd in cols:
            row[label] = f"{r[k].mean():.{nd}f} ± {r[k].std():.{nd}f}"
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(FIGS, "case_study_summary.csv"), index=False)
    with open(os.path.join(FIGS, "case_study_summary.tex"), "w") as f:
        f.write(t.to_latex(index=False).replace("±", r"$\pm$"))
    print(t.to_string(index=False))


def main():
    os.makedirs(FIGS, exist_ok=True)
    cal_path = os.path.join(HERE, "calibrated.json")
    cal = json.load(open(cal_path)) if os.path.exists(cal_path) else None
    res = os.path.join(HERE, "results", "case_study.csv")
    if os.path.exists(res):
        df = pd.read_csv(res)
        fig_speeds(df, cal); print("wrote figs/m116_speeds.png")
        fig_delay(df); print("wrote figs/delay_by_user.png")
        summary_table(df); print("wrote figs/case_study_summary.csv and .tex")
    else:
        print("no results/case_study.csv yet: run evaluate116.py first")
    grid_path = os.path.join(HERE, "calibration.csv")
    if cal and os.path.exists(grid_path):
        fig_calibration(pd.read_csv(grid_path), cal); print("wrote figs/calibration.png")
    if fig_learning():
        print("wrote figs/learning_curves.png")


if __name__ == "__main__":
    main()