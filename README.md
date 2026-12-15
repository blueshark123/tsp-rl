# Who Pays for Bus Priority? RL transit signal priority with pedestrians

A single SUMO intersection where an RL agent controls the signal. It sees each approaching bus's
**riders** and **lateness**, and pedestrians waiting at the crosswalks. The reward is
**person delay**: cars count 1.3 people, buses count their riders, pedestrians count 1.

## 1. Setup (about 10 minutes)

You need Python 3.10–3.13. Everything else installs with pip, including SUMO itself.

```bash
# 1. get the code and make a virtual environment
cd tsp-rl
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. install SUMO + RL libraries
pip install -r requirements.txt

# 3. check the install
python -c "import libsumo, sumolib, stable_baselines3; print('ok')"
sumo --version                     # should print Eclipse SUMO 1.2x

# 4. build the two network files
python build_net.py
```

**If `import libsumo` fails** (some macOS setups), run everything with `LIBSUMO=0` in front,
e.g. `LIBSUMO=0 python train.py ...`. That uses TraCI instead, which works the same but is a few
times slower.

**SUMO_HOME:** you don't need to set it with the pip install. If a script says it can't find
`sumo`, run `python -c "import sumo; print(sumo.SUMO_HOME)"` and set `SUMO_HOME` to that path.

## 2. Check that it runs (1 minute)

```bash
python evaluate.py --controllers fixed tsp_always tsp_conditional actuated --seeds 1 --out results/smoke.csv
```
Each one-hour episode takes about a second. You should see rule-based priority (`tsp_always`)
cut bus rider delay compared with `fixed`, while pedestrians crossing the main street wait longer.

To watch it: `python view.py tsp_always` (opens sumo-gui; press the green play button).

## 3. What's in the repo

| File | What it does |
| --- | --- |
| `net/nodes.nod.xml`, `net/edges.edg.xml` | The intersection: 2-lane main street (E-W, bus route), 1-lane cross street, sidewalks and crosswalks |
| `net/bus_stops.add.xml` | Far-side bus stops just past the intersection |
| `build_net.py` | Runs netconvert; makes a static-signal net (RL + rules) and an actuated one (baseline) |
| `scenario.py` | Writes demand: car flows, timetabled buses with random riders (5–60) and lateness, pedestrian flows |
| `env.py` | Gymnasium environment: state, action, person-delay reward, per-mode metrics |
| `baselines.py` | Fixed-time, rule-based priority (always), rule-based priority (only buses more than 60 s late) |
| `train.py` | Trains DQN or PPO (Stable-Baselines3) |
| `evaluate.py` | Runs controllers over demand levels, bus frequencies and seeds; writes CSV |
| `plot.py` | Report figures from the CSVs |
| `view.py` | Watch any controller in the SUMO GUI |

### The MDP

- **Decision every 5 s.** Action 0 = main-street green, 1 = cross-street green.
  Min green 10 s (earlier switch requests are ignored), max green 60 s (forced switch).
  A switch runs 3 s yellow + 2 s all-red.
- **State (27 values):** current phase and time in it; halting count and occupancy for the 6 incoming
  vehicle lanes; for the nearest bus on each main approach: present, distance, riders, lateness;
  for each pedestrian group: number waiting and longest wait.
- **Reward:** −(person-delay seconds during the step) / 100. A vehicle or pedestrian is "delayed"
  each second its speed is below 0.1 m/s; buses dwelling at a stop are not counted.
- **Lateness** = (time now − scheduled entry time) − (distance driven / free-flow speed).

### Knobs for the experiments

| Flag | Values | Used for |
| --- | --- | --- |
| `--obs` | `full`, `no_riders`, `no_bus`, `no_ped` | E4 ablation (`no_riders` = prior-work setup) |
| `--reward` | `person`, `vehicle` | vehicle-centric RL baseline |
| `--ped-weight` | e.g. 0.5, 1, 2, 4 | E5 "who pays" trade-off curve |
| `--lateness-weight` | 0 (default) or e.g. 1 | optional schedule-adherence term |
| `--demands` (eval) | `low`, `medium`, `high` | E2 |
| `--bus-freqs` (eval) | e.g. 2 6 12 20 buses/h per direction | E3 |

Training randomizes demand and bus frequency each episode, so one trained model covers all the sweeps.

## 4. Run the experiments

Each training run of 150k decisions takes roughly 10 minutes on a laptop CPU.
Train with 3 seeds if time is short, 5 if you can.

```bash
# models (repeat with --seed 1, 2, ... and names like full_dqn_s1)
python train.py --name full_dqn
python train.py --name norider_dqn --obs no_riders
python train.py --name vehicle_dqn --obs no_bus --reward vehicle
python train.py --name full_ppo --algo ppo
for w in 0.5 2 4; do python train.py --name ped${w}_dqn --ped-weight $w; done

# E1 + E2: everything, 3 demand levels, 5 evaluation seeds
python evaluate.py --controllers fixed actuated tsp_always tsp_conditional \
    runs/vehicle_dqn runs/norider_dqn runs/full_dqn runs/full_ppo \
    --demands low medium high --seeds 5 --out results/e1_e2.csv

# E3: bus frequency sweep
python evaluate.py --controllers fixed tsp_always tsp_conditional runs/full_dqn \
    --bus-freqs 2 6 12 20 --seeds 5 --out results/e3.csv

# E5: pedestrian-weight sweep
python evaluate.py --controllers runs/ped0.5_dqn runs/full_dqn runs/ped2_dqn runs/ped4_dqn \
    --seeds 5 --out results/e5.csv

# signature heatmap data (needs many seeds: only a few decisions per episode qualify)
python evaluate.py --controllers runs/full_dqn --demands medium high --bus-freqs 12 20 --seeds 10 \
    --decisions results/decisions.csv --out results/heat_tmp.csv

# figures
mkdir -p figs
python plot.py bars    results/e1_e2.csv     figs/e1_delay_by_mode.png
python plot.py demand  results/e1_e2.csv     figs/e2_demand.png
python plot.py freq    results/e3.csv        figs/e3_bus_freq.png
python plot.py heatmap results/decisions.csv figs/priority_heatmap.png
```

The signature heatmap looks only at real choices: the cross street has green, its minimum green
is met, and a bus is within 150 m. It shows how often the agent cuts the cross-street green short
for the bus, binned by riders and lateness.

**Important:** with the default reward (`--lateness-weight 0`), lateness never enters the reward,
so the agent has no reason to treat late buses differently. Only rider count matters. To test
lateness-aware priority, train a model with `--lateness-weight 1` (or similar) and compare it
in the heatmap and in E4.

## 5. Notes for the report

- Evaluation seeds (10000+) never overlap training seeds.
- Fixed-time uses a 40 s / 25 s split; it's a simple plan, not tuned. Say so, or tune it.
- Rider counts and lateness are synthetic (uniform 5–60 riders; lateness ~ Normal(60 s, 90 s),
  clipped to [−60, 300]). A good limitation to state, and an easy extension with MTA data.
