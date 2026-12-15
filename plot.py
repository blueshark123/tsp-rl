"""Figures for the report from evaluate.py output.

  python plot.py bars     results/e1_e2.csv  figs/e1_delay_by_mode.png      # E1: delay by mode
  python plot.py demand   results/e1_e2.csv  figs/e2_demand.png             # E2: person delay vs demand
  python plot.py freq     results/e3.csv     figs/e3_bus_freq.png           # E3: who pays vs bus frequency
  python plot.py heatmap  results/decisions.csv figs/priority_heatmap.png   # signature figure
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODES = [("car_delay", "Car"), ("bus_passenger_delay", "Bus rider"),
         ("ped_main_crossing_delay", "Pedestrian (main crossing)"), ("avg_person_delay", "All people")]


def bars(df, out):
    d = df[df.demand == "medium"] if "medium" in set(df.demand) else df
    g = d.groupby("controller")
    ctrls = list(g.groups)
    x = np.arange(len(MODES))
    w = 0.8 / len(ctrls)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for i, c in enumerate(ctrls):
        m = [g.get_group(c)[k].mean() for k, _ in MODES]
        s = [g.get_group(c)[k].std() for k, _ in MODES]
        ax.bar(x + i * w - 0.4 + w / 2, m, w, yerr=s, capsize=2, label=c)
    ax.set_xticks(x, [n for _, n in MODES])
    ax.set_ylabel("Mean delay per person (s)")
    ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)


def demand(df, out):
    order = ["low", "medium", "high"]
    fig, ax = plt.subplots(figsize=(4, 3))
    for c, d in df.groupby("controller"):
        m = d.groupby("demand").avg_person_delay.agg(["mean", "std"]).reindex(order)
        ax.errorbar(order, m["mean"], yerr=m["std"], marker="o", capsize=3, label=c)
    ax.set_ylabel("Avg person delay (s)")
    ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)


def freq(df, out):
    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    for c, d in df.groupby("controller"):
        m = d.groupby("bus_freq").mean(numeric_only=True)
        axes[0].plot(m.index, m.bus_passenger_delay, marker="o", label=c)
        axes[1].plot(m.index, m.ped_main_crossing_delay, marker="o", label=c)
    axes[0].set_title("Bus rider delay (s)", fontsize=9)
    axes[1].set_title("Pedestrian delay crossing main street (s)", fontsize=9)
    for ax in axes:
        ax.set_xlabel("Buses per hour per direction")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)


def heatmap(df, out, min_green=10):
    # Only real choices: the cross street has green, its min green is met, a bus is approaching.
    # favors_bus = 1 means the agent cut the cross-street green short for the bus (early green).
    df = df[(df.phase == 1) & (df.time_in_phase >= min_green)]
    print(len(df), "decision points")
    r_bins = [0, 15, 30, 45, 61]
    l_bins = [-120, 0, 60, 120, 400]
    df = df.assign(rb=pd.cut(df.riders, r_bins), lb=pd.cut(df.lateness, l_bins))
    t = df.pivot_table(index="lb", columns="rb", values="favors_bus", aggfunc="mean", observed=False)
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    im = ax.imshow(t.values, origin="lower", cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(t.columns)), ["5-15", "16-30", "31-45", "46-60"])
    ax.set_yticks(range(len(t.index)), ["early", "0-60 s", "60-120 s", ">120 s"])
    ax.set_xlabel("Bus riders")
    ax.set_ylabel("Bus lateness")
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.6 else "black")
    fig.colorbar(im, ax=ax, label="Share giving early green to bus")
    fig.tight_layout()
    fig.savefig(out, dpi=200)


if __name__ == "__main__":
    kind, src, dst = sys.argv[1:4]
    {"bars": bars, "demand": demand, "freq": freq, "heatmap": heatmap}[kind](pd.read_csv(src), dst)
    print("wrote", dst)
