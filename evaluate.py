"""Evaluate controllers over a grid of scenarios and seeds; write one CSV row per episode.

Controllers: fixed, tsp_always, tsp_conditional, actuated, or runs/<name> (a trained model).

Examples
  # E1/E2: all controllers, 3 demand levels, 5 seeds
  python evaluate.py --controllers fixed actuated tsp_always tsp_conditional runs/full_dqn \
      --demands low medium high --bus-freqs 12 --seeds 5 --out results/e1_e2.csv
  # E3: bus-frequency sweep
  python evaluate.py --controllers tsp_always runs/full_dqn --bus-freqs 2 6 12 20 --out results/e3.csv
  # signature heatmap data: every decision with a bus in range
  python evaluate.py --controllers runs/full_dqn --decisions results/decisions.csv --out results/tmp.csv
"""
import argparse
import csv
import json
import os
import re

from stable_baselines3 import DQN, PPO

from baselines import make_policy
from env import TSPEnv

EVAL_SEED_BASE = 10_000   # never used in training


def load_controller(name):
    """Return (policy(env, obs) -> action, env kwargs)."""
    if name == "actuated":
        return (lambda env, obs: 0), {"tls": "actuated"}
    if name in ("fixed", "tsp_always", "tsp_conditional"):
        return make_policy(name), {}
    with open(os.path.join(name, "config.json")) as f:
        cfg = json.load(f)
    model = (DQN if cfg["algo"] == "dqn" else PPO).load(os.path.join(name, "model"), device="cpu")
    pol = lambda env, obs: int(model.predict(obs, deterministic=True)[0])
    return pol, {"obs_mode": cfg["obs"], "reward_mode": cfg["reward"], "ped_weight": cfg["ped_weight"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--controllers", nargs="+", required=True)
    p.add_argument("--demands", nargs="+", default=["medium"])
    p.add_argument("--bus-freqs", nargs="+", type=int, default=[12])
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--out", default="results/eval.csv")
    p.add_argument("--decisions", default=None, help="also log decisions with a bus in range")
    a = p.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    rows, decisions = [], []
    for ctrl in a.controllers:
        policy, kw = load_controller(ctrl)
        base = os.path.basename(ctrl.rstrip("/"))
        label = re.sub(r"_s\d+$", "", base)      # full_dqn_s3 -> full_dqn: seeds pool together
        train_seed = int(base.rsplit("_s", 1)[1]) if re.search(r"_s\d+$", base) else 0
        for demand in a.demands:
            for freq in a.bus_freqs:
                for s in range(a.seeds):
                    env = TSPEnv(demand=demand, bus_freq=freq, **kw)
                    obs, _ = env.reset(seed=EVAL_SEED_BASE + s)
                    done = False
                    while not done:
                        act = policy(env, obs)
                        if a.decisions and env.controlled:
                            for edge, dist, riders, late in env.bus_requests(150.0):
                                decisions.append({"controller": label, "demand": demand, "bus_freq": freq,
                                                  "seed": s, "phase": env.phase,
                                                  "time_in_phase": env.time_in_phase, "action": act,
                                                  "favors_bus": int(act == 0), "riders": riders,
                                                  "lateness": round(late, 1), "dist": round(dist, 1)})
                        obs, _, _, done, info = env.step(act)
                    env.close()
                    rows.append({"controller": label, "train_seed": train_seed, "seed": s, **info})
                    print(label, demand, freq, s, "avg person delay %.2f" % info["avg_person_delay"])

    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", a.out)
    if a.decisions and decisions:
        with open(a.decisions, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(decisions[0].keys()))
            w.writeheader()
            w.writerows(decisions)
        print("wrote", a.decisions)


if __name__ == "__main__":
    main()
