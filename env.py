"""Gymnasium environment: RL transit signal priority at one intersection, with pedestrians.

State (27 numbers)
  [0:2]   current green phase, one-hot (0 = main street E-W, 1 = cross street N-S)
  [2]     seconds in current green / max_green
  [3:15]  per incoming vehicle lane: halting vehicles / 20, occupancy (0-1)        (6 lanes x 2)
  [15:23] per main-street approach (W2C, E2C), nearest approaching bus:
          present, distance to stop line / edge length, riders / 60, lateness / 300 (2 x 4)
  [23:27] pedestrians: waiting count / 20 and longest current wait / 120, for
          ped_ns (cross the MAIN street) and ped_ew (cross the side street)        (2 x 2)

Action: Discrete(2) = which green phase to run next (0 main, 1 cross).
  Requests that break min-green are ignored; max-green forces a switch.
  A switch inserts yellow then all-red before the new green.

Reward: -(person-delay seconds accrued during the step) / 100, where each stopped unit
  costs its people per second: car = 1.3, bus = its riders, pedestrian = ped_weight.
  reward_mode="vehicle" instead counts every stopped vehicle as 1 and ignores pedestrians.

Ablations (obs_mode):
  "full"      everything above
  "no_riders" bus position only, riders and lateness zeroed   (the prior-work setup)
  "no_bus"    all bus features zeroed
  "no_ped"    pedestrian features zeroed
"""
import os
import tempfile

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from sumolib import checkBinary

if os.environ.get("LIBSUMO", "1") == "1":
    try:
        import libsumo as traci   # much faster, no GUI
    except ImportError:          # pragma: no cover
        import traci
else:
    import traci

from scenario import CAR_OCCUPANCY, write_routes

HERE = os.path.dirname(os.path.abspath(__file__))
NETS = {
    "static": os.path.join(HERE, "net", "intersection.net.xml"),
    "actuated": os.path.join(HERE, "net", "intersection_actuated.net.xml"),
}
ADDITIONAL = os.path.join(HERE, "net", "bus_stops.add.xml")
TLS_ID = "C"

# Signal states (link index order from netconvert; 14-17 are the crosswalks).
GREEN_STATES = [
    "rrrgGGgrrrgGGgGrGr",   # 0: main street E-W green + crosswalks over the side street
    "gGgrrrrgGgrrrrrGrG",   # 1: cross street N-S green + crosswalks over the main street
]
N_CROSSINGS = 4
VEH_LANES = ["W2C_1", "W2C_2", "E2C_1", "E2C_2", "N2C_1", "S2C_1"]
BUS_EDGES = ["W2C", "E2C"]
FREE_SPEED = 13.89
OBS_DIM = 27


def _yellow(from_state, to_state):
    out = []
    for i, (a, b) in enumerate(zip(from_state, to_state)):
        if a in "Gg" and b == "r":
            out.append("r" if i >= len(from_state) - N_CROSSINGS else "y")
        else:
            out.append(a)
    return "".join(out)


class TSPEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, demand="medium", bus_freq=12, episode_len=3600, delta=5,
                 min_green=10, max_green=60, yellow=3, all_red=2,
                 obs_mode="full", reward_mode="person", ped_weight=1.0, lateness_weight=0.0,
                 randomize=False, tls="static", gui=False, seed=0):
        super().__init__()
        self.demand, self.bus_freq = demand, bus_freq
        self.episode_len, self.delta = episode_len, delta
        self.min_green, self.max_green = min_green, max_green
        self.yellow_time, self.all_red_time = yellow, all_red
        self.obs_mode, self.reward_mode = obs_mode, reward_mode
        self.ped_weight, self.lateness_weight = ped_weight, lateness_weight
        self.randomize, self.tls, self.gui = randomize, tls, gui
        self.base_seed, self.episode = seed, 0
        self.controlled = tls == "static"
        self.observation_space = spaces.Box(-1.0, 2.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(2)
        self._tmp = tempfile.mkdtemp(prefix="tsp_")
        self._running = False

    # ------------------------------------------------------------------ sumo
    def _start(self, seed):
        if self.randomize:
            rng = np.random.default_rng(seed)
            self.cur_demand = str(rng.choice(["low", "medium", "high"]))
            self.cur_bus_freq = int(rng.choice([2, 6, 12, 20]))
        else:
            self.cur_demand, self.cur_bus_freq = self.demand, self.bus_freq
        rou = write_routes(os.path.join(self._tmp, "routes.rou.xml"), self.cur_demand,
                           self.cur_bus_freq, seed, self.episode_len)
        cmd = [checkBinary("sumo-gui" if self.gui else "sumo"),
               "-n", NETS[self.tls], "-r", rou, "-a", ADDITIONAL,
               "--seed", str(seed), "--no-step-log", "--no-warnings",
               "--time-to-teleport", "300", "--waiting-time-memory", "3600"]
        if self._running:
            traci.close()
        traci.start(cmd)
        self._running = True

    # -------------------------------------------------------------- gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        ep_seed = seed if seed is not None else self.base_seed * 100003 + self.episode
        self.episode += 1
        self._start(ep_seed)
        self.t = 0
        self.phase, self.time_in_phase = 0, 0
        # metric trackers
        self.veh = {}      # id -> [kind, occupancy, stopped seconds]
        self.ped = {}      # id -> [group, stopped seconds, current wait]
        self.bus_info = {} # id -> [sched, lateness at entry, lateness at exit or None]
        self.switches = 0
        if self.controlled:
            traci.trafficlight.setRedYellowGreenState(TLS_ID, GREEN_STATES[self.phase])
        self._sim_step()
        return self._obs(), {}

    def step(self, action):
        cost = 0.0
        if self.controlled:
            want = int(action)
            if self.time_in_phase < self.min_green:
                want = self.phase
            elif self.time_in_phase >= self.max_green:
                want = 1 - self.phase
            if want != self.phase:
                cost += self._transition(want)
        for _ in range(self.delta):
            cost += self._sim_step()
            self.time_in_phase += 1
        reward = -cost / 100.0
        truncated = self.t >= self.episode_len
        info = self.metrics() if truncated else {}
        return self._obs(), reward, False, truncated, info

    def close(self):
        if self._running:
            traci.close()
            self._running = False

    # ------------------------------------------------------------- internals
    def _transition(self, new_phase):
        cost = 0.0
        old = GREEN_STATES[self.phase]
        traci.trafficlight.setRedYellowGreenState(TLS_ID, _yellow(old, GREEN_STATES[new_phase]))
        for _ in range(self.yellow_time):
            cost += self._sim_step()
        traci.trafficlight.setRedYellowGreenState(TLS_ID, "r" * len(old))
        for _ in range(self.all_red_time):
            cost += self._sim_step()
        traci.trafficlight.setRedYellowGreenState(TLS_ID, GREEN_STATES[new_phase])
        self.phase, self.time_in_phase = new_phase, 0
        self.switches += 1
        return cost

    def _lateness(self, vid):
        sched = self.bus_info[vid][0]
        return (self.t - sched) - traci.vehicle.getDistance(vid) / FREE_SPEED

    def _sim_step(self):
        """Advance 1 s, update metrics, return this second's cost under the reward mode."""
        traci.simulationStep()
        self.t += 1
        person_cost, veh_cost, late_cost = 0.0, 0.0, 0.0
        for vid in traci.vehicle.getIDList():
            rec = self.veh.get(vid)
            if rec is None:
                if traci.vehicle.getTypeID(vid) == "bus":
                    riders = float(traci.vehicle.getParameter(vid, "riders"))
                    rec = ["bus", riders, 0.0]
                    sched = float(traci.vehicle.getParameter(vid, "sched"))
                    self.bus_info[vid] = [sched, None, None]
                    self.bus_info[vid][1] = self._lateness(vid)
                else:
                    rec = ["car", CAR_OCCUPANCY, 0.0]
                self.veh[vid] = rec
            if rec[0] == "bus":
                info = self.bus_info[vid]
                road = traci.vehicle.getRoadID(vid)
                if info[2] is None and road.startswith("C2"):
                    info[2] = self._lateness(vid)   # lateness as it clears the intersection
                if info[2] is None and self.lateness_weight > 0:
                    late_cost += max(0.0, self._lateness(vid)) / 60.0
                if traci.vehicle.isAtBusStop(vid):
                    continue                        # dwelling is not signal delay
            if traci.vehicle.getSpeed(vid) < 0.1:
                rec[2] += 1.0
                person_cost += rec[1]
                veh_cost += 1.0
        ped_stopped = 0
        for pid in traci.person.getIDList():
            rec = self.ped.get(pid)
            if rec is None:
                rec = ["ns" if pid.startswith("ped_ns") else "ew", 0.0, 0.0]
                self.ped[pid] = rec
            if traci.person.getSpeed(pid) < 0.1:
                rec[1] += 1.0
                rec[2] += 1.0
                ped_stopped += 1
            else:
                rec[2] = 0.0
        if self.reward_mode == "vehicle":
            return veh_cost
        return person_cost + self.ped_weight * ped_stopped + self.lateness_weight * late_cost

    def bus_requests(self, detect=150.0):
        """Approaching buses within `detect` m of the stop line: list of (edge, dist, riders, lateness)."""
        out = []
        for edge in BUS_EDGES:
            length = traci.lane.getLength(edge + "_1")
            for vid in traci.edge.getLastStepVehicleIDs(edge):
                if vid in self.bus_info:
                    dist = length - traci.vehicle.getLanePosition(vid)
                    if dist <= detect:
                        out.append((edge, dist, self.veh[vid][1], self._lateness(vid)))
        return out

    def _obs(self):
        o = np.zeros(OBS_DIM, dtype=np.float32)
        if self.controlled:
            o[self.phase] = 1.0
            o[2] = min(self.time_in_phase / self.max_green, 1.0)
        for i, lane in enumerate(VEH_LANES):
            o[3 + 2 * i] = min(traci.lane.getLastStepHaltingNumber(lane) / 20.0, 2.0)
            o[4 + 2 * i] = traci.lane.getLastStepOccupancy(lane) / 100.0
        if self.obs_mode != "no_bus":
            for j, edge in enumerate(BUS_EDGES):
                length = traci.lane.getLength(edge + "_1")
                best = None
                for vid in traci.edge.getLastStepVehicleIDs(edge):
                    if vid in self.bus_info:
                        pos = traci.vehicle.getLanePosition(vid)
                        if best is None or pos > best[0]:
                            best = (pos, vid)
                if best is not None:
                    pos, vid = best
                    k = 15 + 4 * j
                    o[k] = 1.0
                    o[k + 1] = (length - pos) / length
                    if self.obs_mode != "no_riders":
                        o[k + 2] = self.veh[vid][1] / 60.0
                        o[k + 3] = np.clip(self._lateness(vid) / 300.0, -1.0, 2.0)
        if self.obs_mode != "no_ped":
            for g, k in (("ns", 23), ("ew", 25)):
                waits = [r[2] for pid, r in self.ped.items() if r[0] == g and r[2] > 0]
                o[k] = min(len(waits) / 20.0, 2.0)
                o[k + 1] = min(max(waits, default=0.0) / 120.0, 2.0)
        # the ped dict keeps finished persons; drop their current-wait so they don't linger
        alive = set(traci.person.getIDList())
        for pid, r in self.ped.items():
            if pid not in alive:
                r[2] = 0.0
        return o

    # --------------------------------------------------------------- metrics
    def metrics(self):
        cars = [r for r in self.veh.values() if r[0] == "car"]
        buses = [r for r in self.veh.values() if r[0] == "bus"]
        peds = list(self.ped.values())
        car_pd = sum(r[1] * r[2] for r in cars)
        bus_pd = sum(r[1] * r[2] for r in buses)
        ped_pd = sum(r[1] for r in peds)
        persons = sum(r[1] for r in cars) + sum(r[1] for r in buses) + len(peds)
        exit_late = [b[2] for b in self.bus_info.values() if b[2] is not None]
        added_late = [b[2] - b[1] for b in self.bus_info.values() if b[2] is not None]
        ped_ns = [r[1] for r in peds if r[0] == "ns"]
        return {
            "demand": self.cur_demand, "bus_freq": self.cur_bus_freq,
            "avg_person_delay": (car_pd + bus_pd + ped_pd) / max(persons, 1),
            "car_delay": float(np.mean([r[2] for r in cars])) if cars else 0.0,
            "bus_delay": float(np.mean([r[2] for r in buses])) if buses else 0.0,
            "bus_passenger_delay": bus_pd / max(sum(r[1] for r in buses), 1),
            "ped_delay": float(np.mean([r[1] for r in peds])) if peds else 0.0,
            "ped_main_crossing_delay": float(np.mean(ped_ns)) if ped_ns else 0.0,
            "ped_wait_p95": float(np.percentile([r[1] for r in peds], 95)) if peds else 0.0,
            "bus_lateness_exit_mean": float(np.mean(exit_late)) if exit_late else 0.0,
            "bus_lateness_exit_std": float(np.std(exit_late)) if exit_late else 0.0,
            "bus_added_lateness": float(np.mean(added_late)) if added_late else 0.0,
            "n_cars": len(cars), "n_buses": len(buses), "n_peds": len(peds),
            "switches": self.switches,
        }
