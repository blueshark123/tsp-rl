"""Calibrate the BEFORE model to MTA's observed M116 speeds (4-5 pm, 2025).

Unknowns: 116th St car volume (street_scale) and the double-parking rate on each side of the street
(blockers EB / WB). For each street_scale, the script runs a grid of blocking rates, then picks the
eastbound and westbound rates separately by linear interpolation to hit each direction's observed
speed (the two directions barely interact). Finally it re-runs the chosen values with fresh seeds
and reports simulated vs observed speed: that check goes in the paper.

  python nyc116/calibrate.py                          # all CPU cores
  python nyc116/calibrate.py --seeds 4 --workers 2    # quicker

Writes nyc116/calibration.csv and nyc116/calibrated.json (used by every later run).
"""
import argparse
import csv
import itertools
import json
import os
import sys
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def run_point(args):
    scale, b_eb, b_wb, seed = args
    from corridor_env import CorridorEnv
    env = CorridorEnv(design="before", lex_mode="fixed", street_scale=scale,
                      blockers_per_hour={"EB": b_eb, "WB": b_wb})
    env.reset(seed=seed)
    done = False
    while not done:
        _, _, _, done, info = env.step(0)
    env.close()
    return scale, b_eb, b_wb, seed, info["m116_EB_mph"], info["m116_WB_mph"]


def interp_rate(rates, speeds, target):
    """Blocking rate where speed (decreasing in rate) crosses target; clipped to the grid."""
    r, s = np.array(rates, float), np.array(speeds, float)
    if target >= s[0]:
        return float(r[0])
    if target <= s[-1]:
        return float(r[-1])
    i = int(np.argmax(s < target))
    return float(r[i - 1] + (s[i - 1] - target) / (s[i - 1] - s[i]) * (r[i] - r[i - 1]))


def main():
    import config as C
    p = argparse.ArgumentParser()
    p.add_argument("--scales", nargs="+", type=float, default=[0.8, 1.0, 1.3, 1.6])
    p.add_argument("--blockers", nargs="+", type=float, default=[0, 4, 8, 12, 16, 24])
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    a = p.parse_args()
    ctx = get_context("spawn")

    jobs = [(s, b, b, 50_000 + k) for s, b, k in itertools.product(a.scales, a.blockers, range(a.seeds))]
    with ctx.Pool(a.workers) as pool:
        res = pool.map(run_point, jobs)
    grid, cands = [], []
    for s in a.scales:
        eb = [float(np.nanmean([x[4] for x in res if x[0] == s and x[1] == b])) for b in a.blockers]
        wb = [float(np.nanmean([x[5] for x in res if x[0] == s and x[1] == b])) for b in a.blockers]
        for b, e, w in zip(a.blockers, eb, wb):
            grid.append({"street_scale": s, "blockers": b, "eb_mph": round(e, 3), "wb_mph": round(w, 3)})
        cands.append((s, interp_rate(a.blockers, eb, C.TARGET_MPH["EB"]),
                      interp_rate(a.blockers, wb, C.TARGET_MPH["WB"])))

    # validate each candidate with fresh seeds; keep the closest
    jobs = [(s, be, bw, 60_000 + k) for s, be, bw in cands for k in range(a.seeds)]
    with ctx.Pool(a.workers) as pool:
        res = pool.map(run_point, jobs)
    best = None
    for s, be, bw in cands:
        r = [x for x in res if x[0] == s]
        eb, wb = np.nanmean([x[4] for x in r]), np.nanmean([x[5] for x in r])
        err = (eb - C.TARGET_MPH["EB"]) ** 2 + (wb - C.TARGET_MPH["WB"]) ** 2
        row = {"street_scale": s, "blockers_EB": round(be, 2), "blockers_WB": round(bw, 2),
               "sim_eb_mph": round(float(eb), 3), "sim_eb_sd": round(float(np.nanstd([x[4] for x in r])), 3),
               "sim_wb_mph": round(float(wb), 3), "sim_wb_sd": round(float(np.nanstd([x[5] for x in r])), 3),
               "sq_err": round(float(err), 4)}
        print(row)
        if best is None or err < best["sq_err"]:
            best = row

    with open(os.path.join(HERE, "calibration.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(grid[0]))
        w.writeheader(); w.writerows(grid)
    out = {"street_scale": best["street_scale"],
           "blockers_per_hour": {"EB": best["blockers_EB"], "WB": best["blockers_WB"]},
           "validation": {"sim_eb_mph": best["sim_eb_mph"], "sim_eb_sd": best["sim_eb_sd"],
                          "sim_wb_mph": best["sim_wb_mph"], "sim_wb_sd": best["sim_wb_sd"],
                          "observed_eb_mph": C.TARGET_MPH["EB"], "observed_wb_mph": C.TARGET_MPH["WB"],
                          "seeds": a.seeds}}
    with open(os.path.join(HERE, "calibrated.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("chosen:", json.dumps(out))


if __name__ == "__main__":
    main()
