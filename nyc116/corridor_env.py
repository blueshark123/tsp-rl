"""E 116th St corridor environment. The agent controls the Lexington Ave signal; the other five
signals run the fixed-time plan in config.py.

lex_mode:
  "rl"          agent picks the phase every 5 s:
                0 = Lexington Ave green, 1 = 116th St green, 2 = 116th St green with a bus-only lead
                (a learned queue jump; same as 1 in the before design, which has no bus lane)
  "fixed"       fixed-time plan
  "queue_jump"  fixed-time plan whose 116th St green starts with QUEUE_JUMP s of bus-only green
                (the signal NYC DOT installed; after design only)

State (28): phase one-hot (3), time in phase; halting/20 and occupancy for the three approaches
  (116th EB, 116th WB, Lexington SB); nearest bus on each approach: present, distance/250,
  riders/60, lateness/300; pedestrians waiting + longest wait for the two crossing groups;
  halting/20 on the next block upstream on 116th St (EB and WB), so the agent sees spillback;
  sin/cos of the position in the 90 s cycle the neighboring fixed signals run (Park is only 100 m
  away, so Lexington must stay in step with it or queues spill back).
During warm-up the Lexington signal runs the fixed plan; the agent takes over after it.
Reward: -(person-delay seconds over the WHOLE corridor) / 100. Counting only the Lexington
  approaches let the agent push queues upstream where they went uncounted, and the corridor gridlocked.
"""
import os
import sys
import tempfile
import xml.etree.ElementTree as ET

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from sumolib import checkBinary

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
if os.environ.get("LIBSUMO", "1") == "1":
    try:
        import libsumo as traci
    except ImportError:
        import traci
else:
    import traci

import config as C  # noqa: E402
from build import ORDER, approach_edges, street_edges  # noqa: E402
from scenario116 import write_routes  # noqa: E402

AVE, STREET, BUSQ = 0, 1, 2
OBS_DIM = 30
SEG_MI = {"EB": (C.AVENUES[-1][1] - C.AVENUES[0][1]) / 1609.34, "WB": (C.AVENUES[-1][1] - C.AVENUES[0][1]) / 1609.34}


def classify_links(net_file):
    """{tls_id: {link_index: (class, dir)}}; class in ave/street/bus/x116/xlex."""
    root = ET.parse(net_file).getroot()
    lane_allow, crossing_edges = {}, {}
    for e in root.findall("edge"):
        if e.get("function") == "crossing":
            crossing_edges[e.get("id")] = e.get("crossingEdges", "").split()
        for ln in e.findall("lane"):
            lane_allow[ln.get("id")] = ln.get("allow", "")
    out = {}
    for c in root.findall("connection"):
        tl = c.get("tl")
        if tl is None:
            continue
        idx = int(c.get("linkIndex"))
        frm, to = c.get("from"), c.get("to")
        if to in crossing_edges:
            crossed = crossing_edges[to]
            cls = "x116" if any(x.startswith(("EB_", "WB_")) for x in crossed) else "xlex"
        elif frm.startswith(("EB_", "WB_")):
            cls = "bus" if lane_allow.get(f"{frm}_{c.get('fromLane')}") == "bus" else "street"
        else:
            cls = "ave"
        out.setdefault(tl, {})[idx] = (cls, c.get("dir", "s"))
    return out


def phase_state(links, phase):
    n = max(links) + 1
    s = ["r"] * n
    for i, (cls, d) in links.items():
        green = (phase == AVE and cls in ("ave", "x116")) or \
                (phase == STREET and cls in ("street", "bus", "xlex")) or \
                (phase == BUSQ and cls == "bus")
        if green:
            s[i] = "G" if (d == "s" or cls.startswith("x")) else "g"
    return "".join(s)


def transition(links, old, new):
    s = list(old)
    for i, (cls, _) in links.items():
        if old[i] in "Gg" and new[i] == "r":
            s[i] = "r" if cls.startswith("x") else "y"
    return "".join(s)


def fixed_cycle(links, offset, queue_jump=0):
    """Per-second list of states for one 90 s cycle."""
    c = C.CYCLE
    a, st = phase_state(links, AVE), phase_state(links, STREET)
    allred = "r" * len(a)
    seq = [a] * c["ave_green"] + [transition(links, a, st)] * c["yellow"] + [allred] * c["all_red"]
    if queue_jump:
        seq += [phase_state(links, BUSQ)] * queue_jump + [st] * (c["street_green"] - queue_jump)
    else:
        seq += [st] * c["street_green"]
    seq += [transition(links, st, a)] * c["yellow"] + [allred] * c["all_red"]
    return seq[-offset % len(seq):] + seq[:-offset % len(seq)] if offset else seq


class CorridorEnv(gym.Env):
    def __init__(self, design="after", lex_mode="rl", obs_mode="full", reward_mode="person",
                 ped_weight=1.0, seed=0, randomize=False, warmup=600, horizon=3600, delta=5,
                 min_green=10, max_green=90, street_scale=None, blockers_per_hour=None,
                 m116_per_hour=None, gui=False):
        super().__init__()
        self.design, self.lex_mode = design, lex_mode
        self.obs_mode, self.reward_mode, self.ped_weight = obs_mode, reward_mode, ped_weight
        self.base_seed, self.episode, self.randomize = seed, 0, randomize
        self.warmup, self.horizon, self.delta = warmup, horizon, delta
        self.min_green, self.max_green = min_green, max_green
        self.overrides = dict(street_scale=street_scale, blockers_per_hour=blockers_per_hour,
                              m116_per_hour=m116_per_hour)
        self.gui = gui
        self.net_file = os.path.join(HERE, "net", f"{design}.net.xml")
        self.add_file = os.path.join(HERE, "net", f"{design}.stops.add.xml")
        self.links = classify_links(self.net_file)
        self.controlled = lex_mode == "rl"
        self.has_bus_lane = any(c == "bus" for c, _ in self.links["Lex"].values())
        qj = C.QUEUE_JUMP if (lex_mode == "queue_jump" and self.has_bus_lane) else 0
        self.plans = {t: fixed_cycle(self.links[t], C.OFFSETS[t], qj if t == "Lex" else 0) for t in ORDER}
        self.cycle_len = len(self.plans["Lex"])
        self.lex_in = {"EB": approach_edges(design, "EB", "Lex"), "WB": approach_edges(design, "WB", "Lex"),
                       "SB": ["SB_Lex_N"]}
        self.lex_in_set = {e for v in self.lex_in.values() for e in v}
        self.upstream = {"EB": approach_edges(design, "EB", "Park"), "WB": approach_edges(design, "WB", "3rd")}
        self.seg_edges = {d: (street_edges(design, d)[1][0], [e for e in street_edges(design, d)
                                                               if e[1] == ORDER[-1 if d == "EB" else 0]][0][0])
                          for d in ("EB", "WB")}
        self.observation_space = spaces.Box(-1.0, 3.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(3)
        self._tmp = tempfile.mkdtemp(prefix="nyc116_")
        self._running = False

    # ------------------------------------------------------------------ run
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        ep_seed = seed if seed is not None else self.base_seed * 100003 + self.episode
        self.episode += 1
        scale = 1.0
        if self.randomize:
            scale = float(np.random.default_rng(ep_seed).uniform(0.8, 1.2))
        self.demand_scale = scale
        rou = write_routes(os.path.join(self._tmp, "r.rou.xml"), self.design, ep_seed,
                           self.warmup + self.horizon, demand_scale=scale, **self.overrides)
        cmd = [checkBinary("sumo-gui" if self.gui else "sumo"), "-n", self.net_file, "-r", rou,
               "-a", self.add_file, "--seed", str(ep_seed), "--no-step-log", "--no-warnings",
               "--time-to-teleport", "300", "--collision.action", "none"]
        if self._running:
            traci.close()
        traci.start(cmd)
        self._running = True
        self.t = 0
        self.veh, self.ped, self.bus = {}, {}, {}
        self.seg = {}            # bus id -> [dir, t_start, t_end]
        self.phase, self.time_in_phase, self.qj_left = AVE, 0, 0
        for tl in ORDER:
            traci.trafficlight.setRedYellowGreenState(tl, phase_state(self.links[tl], AVE))
        while self.t < self.warmup:
            self._sim_step()
        if self.controlled:
            self._handover()
        self._reset_metrics()
        return self._obs(), {}

    def _handover(self):
        """Give the agent a Lexington signal that matches where the fixed plan currently is."""
        L, plan = self.links["Lex"], self.plans["Lex"]
        state = plan[(self.t - 1) % len(plan)]
        k = 0
        while state == plan[(self.t - 1 - k) % len(plan)] and k < len(plan):
            k += 1
        if state == phase_state(L, AVE):
            self.phase, self.time_in_phase = AVE, k
        elif state == phase_state(L, STREET):
            self.phase, self.time_in_phase = STREET, k
        else:   # mid-transition: jump to the phase that comes next
            nxt = plan[(self.t + C.CYCLE["yellow"] + C.CYCLE["all_red"]) % len(plan)]
            self.phase = AVE if nxt == phase_state(L, AVE) else STREET
            self.time_in_phase = 0
        traci.trafficlight.setRedYellowGreenState("Lex", phase_state(L, self.phase))

    def _reset_metrics(self):
        for r in self.veh.values():
            r[2] = 0.0
            r[3] = 0.0
        for r in self.ped.values():
            r[1] = 0.0
        self.seg = {k: v for k, v in self.seg.items() if v[1] is not None and v[2] is None}
        self.t0 = self.t

    def step(self, action):
        cost = 0.0
        if self.controlled:
            want = int(action)
            if want == BUSQ and not self.has_bus_lane:
                want = STREET
            cur = STREET if self.phase == BUSQ else self.phase
            target = STREET if want == BUSQ else want
            if self.time_in_phase < self.min_green:
                target, want = cur, cur
            elif self.time_in_phase >= self.max_green:
                target = 1 - cur
                want = target
            if target != cur:
                cost += self._switch(cur, want)
        for _ in range(self.delta):
            if self.phase == BUSQ:
                self.qj_left -= 1
                if self.qj_left <= 0:
                    traci.trafficlight.setRedYellowGreenState("Lex", phase_state(self.links["Lex"], STREET))
                    self.phase = STREET
                    self.time_in_phase = 0      # min green for 116th St traffic starts now
            cost += self._sim_step()
            self.time_in_phase += 1
        truncated = self.t >= self.warmup + self.horizon
        return self._obs(), -cost / 100.0, False, truncated, (self.metrics() if truncated else {})

    def close(self):
        if self._running:
            traci.close()
            self._running = False

    def _switch(self, cur, want):
        L = self.links["Lex"]
        old = phase_state(L, cur)
        new_main = STREET if want == BUSQ else want
        cost = 0.0
        traci.trafficlight.setRedYellowGreenState("Lex", transition(L, old, phase_state(L, new_main)))
        for _ in range(C.CYCLE["yellow"]):
            cost += self._sim_step()
        traci.trafficlight.setRedYellowGreenState("Lex", "r" * len(old))
        for _ in range(C.CYCLE["all_red"]):
            cost += self._sim_step()
        if want == BUSQ:
            traci.trafficlight.setRedYellowGreenState("Lex", phase_state(L, BUSQ))
            self.qj_left = C.QUEUE_JUMP
        else:
            traci.trafficlight.setRedYellowGreenState("Lex", phase_state(L, want))
        self.phase, self.time_in_phase = want, 0
        return cost

    def _sim_step(self):
        for tl, plan in self.plans.items():
            if tl == "Lex" and self.controlled and self.t >= self.warmup:
                continue
            traci.trafficlight.setRedYellowGreenState(tl, plan[self.t % len(plan)])
        traci.simulationStep()
        self.t += 1
        cost = 0.0
        for vid in traci.vehicle.getIDList():
            rec = self.veh.get(vid)
            if rec is None:
                if traci.vehicle.getTypeID(vid) == "bus":
                    rec = ["bus", float(traci.vehicle.getParameter(vid, "riders")), 0.0, 0.0]
                    self.bus[vid] = float(traci.vehicle.getParameter(vid, "sched"))
                else:
                    rec = ["car", C.CAR_OCCUPANCY, 0.0, 0.0]
                self.veh[vid] = rec
            road = traci.vehicle.getRoadID(vid)
            if vid.startswith("M116"):
                d = vid[5:7]
                s = self.seg.setdefault(vid, [d, None, None])
                if s[1] is None and road == self.seg_edges[d][0]:
                    s[1] = self.t
                if s[1] is not None and s[2] is None and road == self.seg_edges[d][1]:
                    s[2] = self.t
            if rec[0] == "bus" and traci.vehicle.isAtBusStop(vid):
                continue
            if traci.vehicle.getSpeed(vid) < 0.1:
                rec[3] += 1.0                               # corridor-wide delay
                cost += rec[1] if self.reward_mode == "person" else 1.0
                if road in self.lex_in_set:
                    rec[2] += 1.0                           # delay on the Lexington approaches
        stopped_peds = 0
        for pid in traci.person.getIDList():
            rec = self.ped.get(pid)
            if rec is None:
                rec = ["116" if pid.startswith("ped116") else "lex", 0.0, 0.0]
                self.ped[pid] = rec
            if traci.person.getSpeed(pid) < 0.1:
                rec[1] += 1.0; rec[2] += 1.0; stopped_peds += 1
            else:
                rec[2] = 0.0
        if self.reward_mode == "person":
            cost += self.ped_weight * stopped_peds
        return cost

    def _lateness(self, vid):
        return (self.t - self.bus[vid]) - traci.vehicle.getDistance(vid) / C.STREET_SPEED

    def _obs(self):
        o = np.zeros(OBS_DIM, dtype=np.float32)
        if self.controlled:
            o[self.phase] = 1.0
            o[3] = min(self.time_in_phase / self.max_green, 1.0)
        for i, (k, edges) in enumerate(self.lex_in.items()):
            halt = sum(traci.edge.getLastStepHaltingNumber(e) for e in edges)
            occ = np.mean([traci.edge.getLastStepOccupancy(e) for e in edges])
            o[4 + 2 * i] = min(halt / 20.0, 3.0)
            o[5 + 2 * i] = occ / 100.0
        if self.obs_mode != "no_bus":
            for j, (k, edges) in enumerate(self.lex_in.items()):
                lens = [traci.lane.getLength(e + "_1") for e in edges]
                best = None
                for n, e in enumerate(edges):
                    for vid in traci.edge.getLastStepVehicleIDs(e):
                        if vid in self.bus:
                            dist = lens[n] - traci.vehicle.getLanePosition(vid) + sum(lens[n + 1:])
                            if best is None or dist < best[0]:
                                best = (dist, vid)
                if best:
                    b = 14 + 4 * j
                    o[b], o[b + 1] = 1.0, min(best[0] / 250.0, 1.0)
                    if self.obs_mode != "no_riders":
                        o[b + 2] = self.veh[best[1]][1] / 60.0
                        o[b + 3] = np.clip(self._lateness(best[1]) / 300.0, -1, 2)
        ang = 2 * np.pi * (self.t % self.cycle_len) / self.cycle_len
        o[28], o[29] = np.sin(ang), np.cos(ang)
        for k, d in ((26, "EB"), (27, "WB")):
            o[k] = min(sum(traci.edge.getLastStepHaltingNumber(e) for e in self.upstream[d]) / 20.0, 3.0)
        if self.obs_mode != "no_ped":
            alive = set(traci.person.getIDList())
            for g, k in (("116", 22), ("lex", 24)):
                waits = [r[2] for p, r in self.ped.items() if r[0] == g and p in alive and r[2] > 0]
                o[k] = min(len(waits) / 20.0, 3.0)
                o[k + 1] = min(max(waits, default=0.0) / 120.0, 3.0)
        return o

    def metrics(self):
        out = {"design": self.design, "lex_mode": self.lex_mode, "demand_scale": self.demand_scale}
        for d in ("EB", "WB"):
            tts = [v[2] - v[1] for v in self.seg.values() if v[0] == d and v[1] is not None
                   and v[2] is not None and v[1] >= self.t0]
            out[f"m116_{d}_mph"] = SEG_MI[d] / (np.mean(tts) / 3600) if tts else float("nan")
            out[f"m116_{d}_n"] = len(tts)
        cars = [r for r in self.veh.values() if r[0] == "car"]
        buses = [r for r in self.veh.values() if r[0] == "bus"]
        peds = list(self.ped.values())
        car_pd = sum(r[1] * r[2] for r in cars)
        bus_pd = sum(r[1] * r[2] for r in buses)
        ped_pd = sum(r[1] for r in peds)
        persons = sum(r[1] for r in cars if r[2] > 0) + sum(r[1] for r in buses) + len(peds)
        out.update({
            "corridor_person_delay_h": (sum(r[1] * r[3] for r in self.veh.values()) + ped_pd) / 3600,
            "corridor_bus_rider_delay_h": sum(r[1] * r[3] for r in buses) / 3600,
            "corridor_car_delay_h": sum(r[1] * r[3] for r in cars) / 3600,
            "lex_person_delay_total_h": (car_pd + bus_pd + ped_pd) / 3600,
            "lex_car_delay_h": car_pd / 3600, "lex_bus_rider_delay_h": bus_pd / 3600,
            "lex_ped_delay_h": ped_pd / 3600,
            "ped_cross116_delay": float(np.mean([r[1] for r in peds if r[0] == "116"] or [0])),
            "ped_crossLex_delay": float(np.mean([r[1] for r in peds if r[0] == "lex"] or [0])),
        })
        del persons
        return out
