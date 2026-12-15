"""Evaluate controllers on the 116th St corridor; one CSV row per episode.

Controllers: before:fixed, after:fixed, after:queue_jump, or a trained run name (nyc116/runs/<name>).

  python nyc116/evaluate116.py --controllers before:fixed after:fixed after:queue_jump after_full \
      --seeds 10 --out nyc116/results/case_study.csv

Prints a summary: M116 speeds vs MTA's observed before-speeds, and person delay at Lexington.
"""
import argparse
import csv
import json
import os
import re
import sys
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
EVAL_SEED = 70_000


def run(job):
    ctrl, seed = job
    from corridor_env import CorridorEnv
    if ":" in ctrl:
        design, mode = ctrl.split(":")
        env, policy = CorridorEnv(design=design, lex_mode=mode), None
    else:
        from stable_baselines3 import DQN, PPO
        cfg = json.load(open(os.path.join(HERE, "runs", ctrl, "config.json")))
        model = (DQN if cfg["algo"] == "dqn" else PPO).load(os.path.join(HERE, "runs", ctrl, "model"), device="cpu")
        env = CorridorEnv(design=cfg["design"], lex_mode="rl", obs_mode=cfg["obs"], reward_mode=cfg["reward"],
                          ped_weight=cfg["ped_weight"])
        policy = lambda o: int(model.predict(o, deterministic=True)[0])  # noqa: E731
    obs, _ = env.reset(seed=EVAL_SEED + seed)
    done = False
    while not done:
        obs, _, _, done, info = env.step(0 if policy is None else policy(obs))
    env.close()
    label = re.sub(r"_s\d+$", "", ctrl)   # after_full_s3 -> after_full: training seeds pool together
    return {"controller": label, "run": ctrl, "seed": seed, **info}


def main():
    import config as C
    p = argparse.ArgumentParser()
    p.add_argument("--controllers", nargs="+", default=["before:fixed", "after:fixed", "after:queue_jump"])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", default=os.path.join(HERE, "results", "case_study.csv"))
    a = p.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    jobs = [(c, s) for c in a.controllers for s in range(a.seeds)]
    with get_context("spawn").Pool(a.workers) as pool:
        rows = pool.map(run, jobs)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    print(f"\nM116 speed, Madison-1st Ave, 4-5 pm (observed before: EB {C.TARGET_MPH['EB']}, WB {C.TARGET_MPH['WB']} mph)")
    keys = ["m116_EB_mph", "m116_WB_mph", "corridor_person_delay_h", "corridor_bus_rider_delay_h", "corridor_car_delay_h",
            "lex_ped_delay_h", "ped_cross116_delay", "ped_crossLex_delay"]
    print("controller".ljust(20) + "".join(k.replace("corridor_", "cor_").replace("lex_", "").replace("_delay", "")[:14].rjust(15) for k in keys))
    labels = list(dict.fromkeys(x["controller"] for x in rows))
    for c in labels:
        r = [x for x in rows if x["controller"] == c]
        print(c.ljust(20) + "".join(f"{np.nanmean([x[k] for x in r]):15.2f}" for k in keys))
    print("wrote", a.out)


if __name__ == "__main__":
    main()