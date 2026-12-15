# Case study: E 116th St & Lexington Ave (real layout, real data)

NYC DOT finished bus lanes on E 116th St on December 2, 2026. The new design has an offset bus lane,
one general lane, left-turn bays and a queue-jump signal at Lexington Ave. This folder models the
M116 timepoint segment from Madison Ave to 1st Ave (six signals). It does three things:

1. Calibrate the **before** street to MTA's observed M116 speeds (4-5 pm, 2025)
2. Predict the **after** speeds with the bus lane, before the real data is published
3. Compare signal control at Lexington: fixed-time, DOT's queue jump, and your RL agent

## Run it (from the repo root, after the main setup)

```bash
python nyc116/build.py                 # before/after networks           (~5 s)
python nyc116/calibrate.py             # fit before model to MTA speeds  (~2 min on 8+ cores)
python nyc116/train116.py --name after_full                       # RL, ~15 min
python nyc116/train116.py --name after_norider --obs no_riders    # ablation
python nyc116/evaluate116.py --controllers before:fixed after:fixed after:queue_jump \
    after_full after_norider --seeds 20
```

Training runs are independent, so start one per CPU core in separate terminals
(e.g., `--seed 1`, `--seed 2`, ...). The GPU won't help: SUMO is CPU-only and the network is tiny.

`calibrated.json` is included with the values from my run. Re-running `calibrate.py` with more
seeds will refine them.

## Files

| File | What it does |
| --- | --- |
| `config.py` | **Every input, tagged [DATA], [DOT], [ASSUME] or [CALIB], with its source.** Edit assumptions here. |
| `build.py` | Generates the before/after networks (plain XML, then netconvert) and bus stops |
| `scenario116.py` | Demand: cars, double parking (before only), M116 + Lexington buses, pedestrians at Lex |
| `corridor_env.py` | Gymnasium env: RL at Lexington, fixed-time at the other five signals; metrics |
| `calibrate.py` | Fits 116th St volume + double-parking rate per direction to MTA speeds; validates on fresh seeds |
| `train116.py`, `evaluate116.py` | Training and evaluation for the corridor |
| `fetch_data.py` | Re-downloads the real data; `--after` pulls post-opening speeds for validation |

## Data used

| Input | Value | Source |
| --- | --- | --- |
| M116 speed, Madison to 1st Ave, 4-5 pm | EB 3.87 mph (0.565 mi), WB 4.47 mph (0.697 mi, from Pleasant Ave) | MTA Bus Route Segment Speeds 2025 |
| M116 buses per hour | ~7-8 per direction | same dataset, trip counts |
| M116 boardings | ~25 per trip | MTA Bus Hourly Ridership, Oct 2025 |
| Lexington Ave buses at 116th | ~14 per hour (M101, M102, M103) | segment speeds trip counts |
| Pedestrians at Lexington | proxy: 921 entries/h at 116 St (6) | MTA Subway Hourly Ridership |
| After design | offset bus lane, one general lane, left-turn bays, queue jump at Lex; no left from 116th onto Park | NYC DOT CB11 presentation, June 2026 |

**Main assumptions** (in `config.py`): block lengths and avenue lane counts, signal timing
(90 s cycle; DOT doesn't publish timing plans), car volumes (calibrated by scaling),
bus stop locations, dwell times. **Best quick improvement:** time the Lexington signal in person
and measure the blocks on a map, then update `config.py`.

## First results (8 evaluation seeds, one training seed; rerun with more)

| Scenario | M116 EB mph | M116 WB mph | Bus rider delay (h) | Car delay (h) | Ped. crossing 116th, wait (s) | Total person delay (h) |
| --- | --- | --- | --- | --- | --- | --- |
| Observed before (MTA, 2025) | 3.87 | 4.47 | - | - | - | - |
| Model, before, calibrated | 3.72 | 4.47 | 30.8 | 119.1 | 8.9 | 153.8 |
| Model, after, fixed-time | 4.61 (+24%) | 5.27 (+18%) | 20.0 | 143.3 | 8.2 | 167.2 |
| Model, after, DOT queue jump | 4.61 | 5.27 | 20.0 | 142.5 | 8.2 | 167.0 |
| Model, after, RL at Lexington | 5.65 | 6.25 | 15.3 | 152.4 | 12.6 | 172.3 |

Delays are corridor-wide totals for the 4-5 pm hour; the pedestrian wait is per person at Lexington.

- **Calibration check:** the before model reproduces MTA's observed speeds (3.72 vs 3.87 EB, 4.47 vs 4.47 WB).
- **Bus lane prediction:** +18% to +24% bus speed, in line with what DOT reported for comparable offset
  bus-lane projects (e.g., Lexington Ave, +19% to +26%). Cars pay for it: one general lane instead of two,
  with demand held fixed (no diversion to other streets, which is a limitation).
- **Queue jump:** no bus benefit in this model, and pedestrians crossing Lexington wait longer
  (17.7 to 21.9 s). The modeled bus lane continues straight through, so buses never queue behind cars.
  A queue jump's real benefit depends on where buses re-enter traffic (e.g., leaving a curbside stop into
  the offset lane). State that as a limitation.
- **RL agent:** buses gain another ~20% on top of the bus lane, but pedestrians crossing 116th St wait about
  50% longer and total person delay is about 3% higher than fixed-time. That's the "who pays" result
  again, on a real street. More training steps, more seeds and the `--ped-weight` sweep are the next runs.

## Checking against reality later

`python nyc116/fetch_data.py --after` pulls monthly 4-5 pm M116 speeds. Once MTA publishes
December 2026 (likely mid-January), compare them with the predicted after speeds. November 2026
partly overlaps construction, so don't treat it as "after".
