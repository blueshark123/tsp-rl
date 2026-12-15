"""Traffic demand generator: cars, timetabled buses (with riders + lateness) and pedestrians.

Each call writes one SUMO route file. Scenarios are controlled by
  demand    : "low" | "medium" | "high"   (scales cars and pedestrians)
  bus_freq  : buses per hour, per direction, on the main (E-W) street
  seed      : RNG seed for bus riders / lateness
"""
import numpy as np

DEMAND_SCALE = {"low": 0.6, "medium": 1.0, "high": 1.4}

# Car flows at "medium" demand, vehicles per second (probability of a departure each second).
CAR_FLOWS = {
    # main street (2 lanes per direction)
    ("W2C", "C2E"): 0.11, ("W2C", "C2N"): 0.02, ("W2C", "C2S"): 0.02,
    ("E2C", "C2W"): 0.11, ("E2C", "C2S"): 0.02, ("E2C", "C2N"): 0.02,
    # cross street (1 lane per direction)
    ("N2C", "C2S"): 0.045, ("N2C", "C2E"): 0.012, ("N2C", "C2W"): 0.012,
    ("S2C", "C2N"): 0.045, ("S2C", "C2W"): 0.012, ("S2C", "C2E"): 0.012,
}

# Pedestrian flows at "medium" demand, persons per second.
#  ped_ns: walk N<->S, so they cross the MAIN street -> they wait while the main street has green
#  ped_ew: walk E<->W, so they cross the side street
PED_FLOWS = {
    "ped_ns_a": ("N2C", "C2S", 0.02), "ped_ns_b": ("S2C", "C2N", 0.02),
    "ped_ew_a": ("W2C", "C2E", 0.02), "ped_ew_b": ("E2C", "C2W", 0.02),
}

BUS_ROUTES = {"busE": ("W2C C2E", "bs_E"), "busW": ("E2C C2W", "bs_W")}
CAR_OCCUPANCY = 1.3
RIDERS_RANGE = (5, 60)          # riders per bus, uniform integer
LATENESS_MEAN, LATENESS_SD = 60.0, 90.0   # seconds late when entering the network
LATENESS_CLIP = (-60.0, 300.0)
BUS_DWELL = 20                  # seconds at the far-side stop


def write_routes(path, demand="medium", bus_freq=12, seed=0, episode_len=3600):
    rng = np.random.default_rng(seed)
    scale = DEMAND_SCALE[demand]
    lines = [
        "<routes>",
        '  <vType id="car" vClass="passenger" sigma="0.5"/>',
        '  <vType id="bus" vClass="bus" length="12" accel="1.2" decel="4.0" sigma="0.3" guiShape="bus"/>',
    ]
    for (src, dst), p in CAR_FLOWS.items():
        lines.append(
            f'  <flow id="car_{src}_{dst}" type="car" begin="0" end="{episode_len}" '
            f'probability="{p * scale:.4f}" from="{src}" to="{dst}" departLane="best" departSpeed="max"/>'
        )
    for pid, (src, dst, p) in PED_FLOWS.items():
        lines.append(
            f'  <personFlow id="{pid}" begin="0" end="{episode_len}" probability="{p * scale:.4f}">'
            f'<walk from="{src}" to="{dst}"/></personFlow>'
        )

    # Timetabled buses: scheduled every `headway` seconds, actual entry = schedule + lateness.
    buses = []
    if bus_freq > 0:
        headway = 3600.0 / bus_freq
        for name, (edges, stop) in BUS_ROUTES.items():
            offset = rng.uniform(0, headway)
            k = 0
            while offset + k * headway < episode_len:
                sched = offset + k * headway
                late = float(np.clip(rng.normal(LATENESS_MEAN, LATENESS_SD), *LATENESS_CLIP))
                depart = max(0.0, sched + late)
                riders = int(rng.integers(RIDERS_RANGE[0], RIDERS_RANGE[1] + 1))
                if depart < episode_len:
                    buses.append((depart, f"{name}_{k}", edges, stop, sched, riders))
                k += 1
    buses.sort()
    for depart, vid, edges, stop, sched, riders in buses:
        lines.append(
            f'  <vehicle id="{vid}" type="bus" depart="{depart:.1f}" departLane="1" departSpeed="max">'
            f'<route edges="{edges}"/><stop busStop="{stop}" duration="{BUS_DWELL}"/>'
            f'<param key="riders" value="{riders}"/><param key="sched" value="{sched:.1f}"/></vehicle>'
        )
    lines.append("</routes>")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    return path
