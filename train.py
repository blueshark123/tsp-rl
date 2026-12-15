"""Train an RL signal controller with Stable-Baselines3.

Examples
  python train.py --name full_dqn                                   # proposed model
  python train.py --name norider_dqn --obs no_riders                # key ablation (E4)
  python train.py --name vehicle_dqn --obs no_bus --reward vehicle  # vehicle-centric RL
  python train.py --name full_ppo --algo ppo
  python train.py --name ped2_dqn --ped-weight 2.0                  # E5 sweep point

By default each training episode draws a random demand level and bus frequency, so one
model can be evaluated across all the sweeps. Use --demand/--bus-freq with --no-randomize
to train on a single scenario.
"""
import argparse
import json
import os

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.monitor import Monitor

from env import TSPEnv


def make_env(cfg, seed):
    return TSPEnv(demand=cfg["demand"], bus_freq=cfg["bus_freq"], obs_mode=cfg["obs"],
                  reward_mode=cfg["reward"], ped_weight=cfg["ped_weight"],
                  lateness_weight=cfg["lateness_weight"], randomize=cfg["randomize"], seed=seed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--algo", choices=["dqn", "ppo"], default="dqn")
    p.add_argument("--obs", choices=["full", "no_riders", "no_bus", "no_ped"], default="full")
    p.add_argument("--reward", choices=["person", "vehicle"], default="person")
    p.add_argument("--ped-weight", type=float, default=1.0)
    p.add_argument("--lateness-weight", type=float, default=0.0)
    p.add_argument("--demand", default="medium")
    p.add_argument("--bus-freq", type=int, default=12)
    p.add_argument("--no-randomize", action="store_true")
    p.add_argument("--steps", type=int, default=150_000, help="agent decisions (5 s each)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    cfg = {"algo": a.algo, "obs": a.obs, "reward": a.reward, "ped_weight": a.ped_weight,
           "lateness_weight": a.lateness_weight, "demand": a.demand, "bus_freq": a.bus_freq,
           "randomize": not a.no_randomize, "steps": a.steps, "seed": a.seed}
    out = os.path.join("runs", a.name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    env = Monitor(make_env(cfg, a.seed), filename=os.path.join(out, "train"))
    if a.algo == "dqn":
        model = DQN("MlpPolicy", env, learning_rate=1e-3, buffer_size=50_000, learning_starts=2_000,
                    batch_size=64, gamma=0.95, train_freq=4, target_update_interval=1_000,
                    exploration_fraction=0.2, exploration_final_eps=0.02,
                    policy_kwargs={"net_arch": [64, 64]}, seed=a.seed, verbose=0,
                    device="cpu")
    else:
        model = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=1440, batch_size=240,
                    gamma=0.95, ent_coef=0.01, policy_kwargs={"net_arch": [64, 64]},
                    seed=a.seed, verbose=0)
    model.learn(total_timesteps=a.steps, progress_bar=False)
    model.save(os.path.join(out, "model"))
    env.close()
    print("saved", out)


if __name__ == "__main__":
    main()
