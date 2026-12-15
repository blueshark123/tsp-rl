"""Demand for the 116th St corridor (4-5 pm): cars, double parking (before only), M116 and
Lexington Ave buses, and pedestrians at Lexington. All inputs come from config.py."""
import numpy as np

import config as C
from build import AV, ORDER, approach_edges, ave_edges, exit_edge, street_edges


def _flow(lines, fid, src, dst, vph, end, vtype="car"):
    if vph <= 0:
        return
    lines.append(f'  <flow id="{fid}" type="{vtype}" begin="0" end="{end}" probability="{min(vph / 3600, 1):.5f}" '
                 f'from="{src}" to="{dst}" departLane="best" departSpeed="max"/>')


def write_routes(path, design, seed=0, horizon=4200, street_scale=None, blockers_per_hour=None,
                 m116_per_hour=None, demand_scale=1.0):
    rng = np.random.default_rng(seed)
    s_scale = (C.STREET_SCALE if street_scale is None else street_scale) * demand_scale
    b_rate = C.BLOCKERS_PER_HOUR if blockers_per_hour is None else blockers_per_hour
    m116 = C.M116_PER_HOUR if m116_per_hour is None else m116_per_hour
    L = ['<routes>',
         '  <vType id="car" vClass="passenger" sigma="0.5"/>',
         '  <vType id="dpark" vClass="passenger" sigma="0.5" color="1,0.5,0"/>',
         '  <vType id="bus" vClass="bus" length="12" accel="1.2" decel="4.0" sigma="0.3" guiShape="bus"/>']

    # ---- cars on 116th St
    for d in ("EB", "WB"):
        first = street_edges(design, d)[0][0]
        last = street_edges(design, d)[-1][0]
        vph = C.STREET_VPH[d] * s_scale
        n_turns = 0
        for av in ORDER:
            outs = ave_edges(av)["out"]
            right = ("SB" if d == "EB" else "NB") + f"_{av}_" + ("S" if d == "EB" else "N")
            left = ("NB" if d == "EB" else "SB") + f"_{av}_" + ("N" if d == "EB" else "S")
            if right in outs:
                _flow(L, f"car_{d}_R_{av}", first, right, vph * C.TURN_SHARE, horizon); n_turns += 1
            if left in outs and av in C.LEFT_ALLOWED[d]:
                _flow(L, f"car_{d}_L_{av}", first, left, vph * C.TURN_SHARE, horizon); n_turns += 1
        _flow(L, f"car_{d}_thru", first, last, vph * (1 - C.TURN_SHARE * n_turns), horizon)

    # ---- cars on avenues (through + turning onto 116th St)
    for av, _, kind, _ in C.AVENUES:
        for e_in in ave_edges(av)["in"]:
            dirn = e_in[:2]
            key = av if kind != "2W" else f"{av}_{dirn}"
            vph = C.AVE_VPH[key] * demand_scale
            e_out = f"{dirn}_{av}_" + ("N" if dirn == "NB" else "S")
            to_eb = exit_edge(design, "EB", av)
            to_wb = exit_edge(design, "WB", av)
            _flow(L, f"car_{av}_{dirn}_E", e_in, street_edges(design, "EB")[-1][0], vph * C.AVE_TURN_SHARE, horizon)
            _flow(L, f"car_{av}_{dirn}_W", e_in, street_edges(design, "WB")[-1][0], vph * C.AVE_TURN_SHARE, horizon)
            _flow(L, f"car_{av}_{dirn}_thru", e_in, e_out, vph * (1 - 2 * C.AVE_TURN_SHARE), horizon)
            del to_eb, to_wb

    # ---- buses, double parkers: individual vehicles, sorted by departure
    vehicles = []
    for d in ("EB", "WB"):
        es = street_edges(design, d)
        route = " ".join(e[0] for e in es)
        headway = 3600.0 / m116
        t, k = rng.uniform(0, headway), 0
        while t < horizon:
            late = float(np.clip(rng.normal(C.LATENESS_MEAN, C.LATENESS_SD), -60, 300))
            riders = int(rng.integers(C.M116_RIDERS[0], C.M116_RIDERS[1] + 1))
            stops = "".join(f'<stop busStop="M116_{d}_{av}" duration="{rng.uniform(*C.DWELL):.0f}"/>'
                            for av in C.M116_STOPS[d])
            depart = max(0.0, t + late)
            vehicles.append((depart, f'<vehicle id="M116_{d}_{k}" type="bus" depart="{depart:.1f}" departLane="1">'
                             f'<route edges="{route}"/>{stops}<param key="riders" value="{riders}"/>'
                             f'<param key="sched" value="{t:.1f}"/></vehicle>'))
            t += headway
            k += 1
        # double parking in the curb travel lane (before design only)
        rate_d = b_rate[d] if isinstance(b_rate, dict) else b_rate
        if design == "before" and rate_d > 0:
            blocks = [e for e in es if e[1] in AV and e[2] in AV]
            for eid, a, b, _ in blocks:
                n = rng.poisson(rate_d * horizon / 3600)
                idx = [i for i, e in enumerate(es) if e[0] == eid][0]
                rest = " ".join(e[0] for e in es[idx:])
                for j in range(n):
                    dep = rng.uniform(0, horizon)
                    dur = rng.uniform(*C.BLOCKER_DURATION)
                    pos = rng.uniform(15, 60)
                    vehicles.append((dep, f'<vehicle id="dp_{eid}_{j}" type="dpark" depart="{dep:.1f}" departLane="1" '
                                     f'departPos="{pos - 10:.1f}"><route edges="{rest}"/>'
                                     f'<stop lane="{eid}_1" startPos="{pos:.1f}" endPos="{pos + 8:.1f}" '
                                     f'duration="{dur:.0f}"/></vehicle>'))
    # Lexington Ave buses (M101/M102/M103), southbound through 116th St
    headway = 3600.0 / C.LEX_BUS_PER_HOUR
    t, k = rng.uniform(0, headway), 0
    while t < horizon:
        riders = int(rng.integers(C.LEX_BUS_RIDERS[0], C.LEX_BUS_RIDERS[1] + 1))
        vehicles.append((t, f'<vehicle id="LEX_{k}" type="bus" depart="{t:.1f}" departLane="1">'
                         f'<route edges="SB_Lex_N SB_Lex_S"/><stop busStop="LEX_SB_116" '
                         f'duration="{rng.uniform(15, 40):.0f}"/><param key="riders" value="{riders}"/>'
                         f'<param key="sched" value="{t:.1f}"/></vehicle>'))
        t += rng.exponential(headway)   # irregular headways
        k += 1
    vehicles.sort(key=lambda v: v[0])
    L += [v[1] for v in vehicles]

    # ---- pedestrians crossing at Lexington (proxy from 116 St (6) station entries)
    per_xwalk = C.PED_CROSSINGS_PER_HOUR * demand_scale / 4 / 3600
    eb_in = approach_edges(design, "EB", "Lex")[0]
    eb_out = exit_edge(design, "EB", "Lex")
    for pid, src, dst in [("ped116_a", "SB_Lex_N", "SB_Lex_S"), ("ped116_b", "SB_Lex_S", "SB_Lex_N"),
                          ("pedLex_a", eb_in, eb_out), ("pedLex_b", eb_out, eb_in)]:
        L.append(f'  <personFlow id="{pid}" begin="0" end="{horizon}" probability="{per_xwalk:.5f}">'
                 f'<walk from="{src}" to="{dst}"/></personFlow>')
    L.append('</routes>')
    # SUMO wants flows/vehicles/persons sorted by depart; flows and personFlows start at 0
    flows = [x for x in L if x.strip().startswith(("<flow", "<personFlow"))]
    others = [x for x in L if x not in flows]
    out = others[:4] + flows + others[4:]
    with open(path, "w") as f:
        f.write("\n".join(out))
    return path
