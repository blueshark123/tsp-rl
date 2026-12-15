"""Train every model for the main experiments, all seeds, several at a time. Then evaluate.

  python run_all.py                 # 7 models x 5 seeds = 35 runs, in parallel
  python run_all.py --workers 6     # choose how many run at once
  python run_all.py --eval-only     # skip training, just evaluate what's in runs/

Each run is saved as runs/<model>_s<seed>/. Finished runs are skipped, so you can stop
(Ctrl+C) and restart. Works the same on Windows, macOS and Linux.
"""
import argparse
import os
import subprocess
import sys
import time

MODELS = {   # name: extra train.py arguments
    "full_dqn":    [],
    "norider_dqn": ["--obs", "no_riders"],
    "vehicle_dqn": ["--obs", "no_bus", "--reward", "vehicle"],
    "full_ppo":    ["--algo", "ppo"],
    "ped0.5_dqn":  ["--ped-weight", "0.5"],
    "ped2_dqn":    ["--ped-weight", "2"],
    "ped4_dqn":    ["--ped-weight", "4"],
}


def train_all(seeds, workers):
    jobs = [(f"{m}_s{s}", args + ["--seed", str(s)]) for s in range(seeds) for m, args in MODELS.items()]
    jobs = [j for j in jobs if not os.path.exists(os.path.join("runs", j[0], "model.zip"))]
    print(f"{len(jobs)} runs to do, {workers} at a time")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")   # one core per run
    os.makedirs("logs", exist_ok=True)
    running = []
    t0 = time.time()
    while jobs or running:
        while jobs and len(running) < workers:
            name, args = jobs.pop(0)
            log = open(os.path.join("logs", name + ".log"), "w")
            p = subprocess.Popen([sys.executable, "train.py", "--name", name] + args,
                                 stdout=log, stderr=subprocess.STDOUT, env=env)
            running.append((name, p))
            print(f"[{(time.time() - t0) / 60:5.1f} min] started {name}")
        time.sleep(5)
        for name, p in running[:]:
            if p.poll() is not None:
                running.remove((name, p))
                status = "done" if p.returncode == 0 else f"FAILED (see logs/{name}.log)"
                print(f"[{(time.time() - t0) / 60:5.1f} min] {status}: {name}")


def evaluate(seeds):
    def runs(model):
        return [os.path.join("runs", f"{model}_s{s}") for s in range(seeds)]
    py = [sys.executable, "evaluate.py"]
    # E1 + E2 + E4: baselines and RL models, three demand levels
    subprocess.run(py + ["--controllers", "fixed", "actuated", "tsp_always", "tsp_conditional",
                         *runs("vehicle_dqn"), *runs("norider_dqn"), *runs("full_dqn"), *runs("full_ppo"),
                         "--demands", "low", "medium", "high", "--seeds", "5", "--out", "results/e1_e2.csv"],
                   check=True)
    # E3: bus frequency sweep
    subprocess.run(py + ["--controllers", "fixed", "tsp_always", "tsp_conditional", *runs("full_dqn"),
                         "--bus-freqs", "2", "6", "12", "20", "--seeds", "5", "--out", "results/e3.csv"], check=True)
    # E5: pedestrian weight sweep (full_dqn = weight 1)
    subprocess.run(py + ["--controllers", *runs("ped0.5_dqn"), *runs("full_dqn"), *runs("ped2_dqn"),
                         *runs("ped4_dqn"), "--seeds", "5", "--out", "results/e5.csv"], check=True)
    # heatmap data
    subprocess.run(py + ["--controllers", *runs("full_dqn"), "--demands", "medium", "high",
                         "--bus-freqs", "12", "20", "--seeds", "5",
                         "--decisions", "results/decisions.csv", "--out", "results/heat_tmp.csv"], check=True)
    os.makedirs("figs", exist_ok=True)
    for kind, src, dst in [("bars", "e1_e2", "e1_delay_by_mode"), ("demand", "e1_e2", "e2_demand"),
                           ("freq", "e3", "e3_bus_freq"), ("heatmap", "decisions", "priority_heatmap")]:
        subprocess.run([sys.executable, "plot.py", kind, f"results/{src}.csv", f"figs/{dst}.png"], check=True)
    print("results in results/, figures in figs/")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--eval-only", action="store_true")
    a = p.parse_args()
    if not a.eval_only:
        train_all(a.seeds, a.workers)
    evaluate(a.seeds)
