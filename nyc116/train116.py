"""Train an RL controller for the Lexington Ave signal on the real 116th St corridor.

  python nyc116/train116.py --name after_full                  # after design (bus lane), full state
  python nyc116/train116.py --name after_norider --obs no_riders
  python nyc116/train116.py --name before_full --design before
  python nyc116/train116.py --name after_full --seed 1         # more seeds: run several at once, one per core

Demand is randomized +/-20% around the calibrated level each episode.
"""
import argparse
import json
import os
import sys

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.monitor import Monitor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from corridor_env import CorridorEnv  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--design", choices=["before", "after"], default="after")
    p.add_argument("--algo", choices=["dqn", "ppo"], default="dqn")
    p.add_argument("--obs", choices=["full", "no_riders", "no_bus", "no_ped"], default="full")
    p.add_argument("--reward", choices=["person", "vehicle"], default="person")
    p.add_argument("--ped-weight", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=150_000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    name = a.name if a.seed == 0 else f"{a.name}_s{a.seed}"
    out = os.path.join(HERE, "runs", name)
    os.makedirs(out, exist_ok=True)
    cfg = vars(a) | {"name": name}
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)

    env = Monitor(CorridorEnv(design=a.design, lex_mode="rl", obs_mode=a.obs, reward_mode=a.reward,
                              ped_weight=a.ped_weight, seed=a.seed, randomize=True),
                  filename=os.path.join(out, "train"))
    kw = dict(policy_kwargs={"net_arch": [64, 64]}, seed=a.seed, verbose=0, device="cpu")
    if a.algo == "dqn":
        model = DQN("MlpPolicy", env, learning_rate=1e-3, buffer_size=50_000, learning_starts=2_000,
                    batch_size=64, gamma=0.95, train_freq=4, target_update_interval=1_000,
                    exploration_fraction=0.2, exploration_final_eps=0.02, **kw)
    else:
        model = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=1440, batch_size=240, gamma=0.95,
                    ent_coef=0.01, **kw)
    model.learn(total_timesteps=a.steps)
    model.save(os.path.join(out, "model"))
    env.close()
    print("saved", out)


if __name__ == "__main__":
    main()
