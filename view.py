"""Watch a controller in the SUMO GUI (slower; uses TraCI instead of libsumo).

  python view.py tsp_always
  python view.py runs/full_dqn --demand high
"""
import argparse
import os

os.environ["LIBSUMO"] = "0"   # the GUI needs TraCI; must be set before importing env

from env import TSPEnv            # noqa: E402
from evaluate import load_controller  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("controller")
p.add_argument("--demand", default="medium")
p.add_argument("--bus-freq", type=int, default=12)
a = p.parse_args()

policy, kw = load_controller(a.controller)
env = TSPEnv(demand=a.demand, bus_freq=a.bus_freq, gui=True, **kw)
obs, _ = env.reset(seed=10_000)
done = False
while not done:
    obs, _, _, done, info = env.step(policy(env, obs))
env.close()
print(info)
