"""Build the before/after SUMO networks of E 116th St (Madison Ave to 1st Ave).

  python nyc116/build.py

Writes nyc116/net/{before,after}.net.xml and matching bus-stop files.
before: two mixed travel lanes per direction (curb lane also used for double parking)
after : offset bus lane + one general lane per direction, left-turn bays where left turns are allowed
"""
import os
import subprocess
import sys

import sumolib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import config as C  # noqa: E402

NET_DIR = os.path.join(HERE, "net")
AV = {a[0]: a for a in C.AVENUES}
ORDER = [a[0] for a in C.AVENUES]
X = {a[0]: a[1] for a in C.AVENUES}
X["W0"] = X[ORDER[0]] - C.WEST_STUB
X["E0"] = X[ORDER[-1]] + C.EAST_STUB


def has_bay(design, direction, av):
    return design == "after" and av in C.LEFT_ALLOWED[direction]


def street_chain(direction):
    pts = ["W0"] + ORDER + ["E0"]
    return pts if direction == "EB" else pts[::-1]


def street_edges(design, direction):
    """List of (edge_id, from_node, to_node, is_bay) along 116th St in travel order."""
    pts = street_chain(direction)
    out = []
    for a, b in zip(pts, pts[1:]):
        if b in AV and has_bay(design, direction, b):
            q = f"{b}_{direction}q"
            out.append((f"{direction}_{a}_{q}", a, q, False))
            out.append((f"{direction}_{q}_{b}", q, b, True))
        else:
            out.append((f"{direction}_{a}_{b}", a, b, False))
    return out


def approach_edges(design, direction, av):
    """Edges (in order) of the 116th St block approaching avenue `av` in `direction`."""
    es = street_edges(design, direction)
    idx = [i for i, e in enumerate(es) if e[2] == av][0]
    if es[idx][3]:
        return [es[idx - 1][0], es[idx][0]]
    return [es[idx][0]]


def exit_edge(design, direction, av):
    """First 116th St edge leaving avenue `av` in `direction`."""
    return [e for e in street_edges(design, direction) if e[1] == av][0][0]


def ave_edges(av):
    """{'in': [...], 'out': [...]} avenue edge ids with direction tag."""
    d = AV[av][2]
    ins, outs = [], []
    if d in ("NB", "2W"):
        ins.append(f"NB_{av}_S"); outs.append(f"NB_{av}_N")
    if d in ("SB", "2W"):
        ins.append(f"SB_{av}_N"); outs.append(f"SB_{av}_S")
    return {"in": ins, "out": outs}


def lanes_xml(kind, n_vehicle, speed):
    """Lane children: lane 0 = sidewalk; then vehicle lanes."""
    rows = ['<lane index="0" allow="pedestrian" width="3.0"/>']
    for i in range(1, n_vehicle + 1):
        if kind == "after" and i == 1:
            rows.append(f'<lane index="{i}" allow="bus" speed="{speed}"/>')   # offset bus lane
        else:
            rows.append(f'<lane index="{i}" disallow="pedestrian" speed="{speed}"/>')
    return "".join(rows)


def write_plain(design):
    nodes = ['<nodes>']
    for av in ORDER:
        nodes.append(f'<node id="{av}" x="{X[av]}" y="0" type="traffic_light"/>')
        nodes.append(f'<node id="{av}_N" x="{X[av]}" y="{C.AVE_STUB}" type="priority"/>')
        nodes.append(f'<node id="{av}_S" x="{X[av]}" y="{-C.AVE_STUB}" type="priority"/>')
    nodes.append(f'<node id="W0" x="{X["W0"]}" y="0" type="priority"/>')
    nodes.append(f'<node id="E0" x="{X["E0"]}" y="0" type="priority"/>')
    for direction in ("EB", "WB"):
        for av in ORDER:
            if has_bay(design, direction, av):
                dx = -C.TURN_BAY if direction == "EB" else C.TURN_BAY
                nodes.append(f'<node id="{av}_{direction}q" x="{X[av] + dx}" y="0" type="priority"/>')
    nodes.append('</nodes>')

    edges = ['<edges>']
    for direction in ("EB", "WB"):
        for eid, a, b, bay in street_edges(design, direction):
            if design == "before":
                n = C.BEFORE_LANES
            else:
                n = 3 if bay else 2      # bus + general (+ left-turn bay)
            edges.append(f'<edge id="{eid}" from="{a}" to="{b}" numLanes="{n + 1}" speed="{C.STREET_SPEED}">'
                         f'{lanes_xml(design, n, C.STREET_SPEED)}</edge>')
    for av, _, d, n in C.AVENUES:
        specs = []
        if d in ("NB", "2W"):
            specs += [(f"NB_{av}_S", f"{av}_S", av), (f"NB_{av}_N", av, f"{av}_N")]
        if d in ("SB", "2W"):
            specs += [(f"SB_{av}_N", f"{av}_N", av), (f"SB_{av}_S", av, f"{av}_S")]
        for eid, a, b in specs:
            edges.append(f'<edge id="{eid}" from="{a}" to="{b}" numLanes="{n + 1}" speed="{C.AVE_SPEED}">'
                         f'{lanes_xml("before", n, C.AVE_SPEED)}</edge>')
    edges.append('</edges>')

    os.makedirs(NET_DIR, exist_ok=True)
    nod = os.path.join(NET_DIR, f"{design}.nod.xml")
    edg = os.path.join(NET_DIR, f"{design}.edg.xml")
    open(nod, "w").write("\n".join(nodes))
    open(edg, "w").write("\n".join(edges))
    return nod, edg


def forbidden_turns(design):
    """Connection deletions for turns that are not allowed (e.g., left from 116th onto Park)."""
    rows = ['<connections>']
    for direction in ("EB", "WB"):
        for av in ORDER:
            if av in C.LEFT_ALLOWED[direction]:
                continue
            left_out = ("NB" if direction == "EB" else "SB") + f"_{av}_" + ("N" if direction == "EB" else "S")
            if left_out in ave_edges(av)["out"]:
                for e in approach_edges(design, direction, av)[-1:]:
                    rows.append(f'<delete from="{e}" to="{left_out}"/>')
    rows.append('</connections>')
    path = os.path.join(NET_DIR, f"{design}.con.xml")
    open(path, "w").write("\n".join(rows))
    return path


def write_bus_stops(design, net_file):
    net = sumolib.net.readNet(net_file)
    rows = ['<additional>']
    for direction in ("EB", "WB"):
        for av in C.M116_STOPS[direction]:
            appr = approach_edges(design, direction, av)
            e = net.getEdge(appr[0])
            L = e.getLength()
            # same physical spot in both designs: just upstream of the (potential) turn bay
            end = L - 5 if len(appr) == 2 else L - C.TURN_BAY - 5
            rows.append(f'<busStop id="M116_{direction}_{av}" lane="{appr[0]}_1" '
                        f'startPos="{max(end - 20, 1):.1f}" endPos="{end:.1f}"/>')
    lex_in = net.getEdge("SB_Lex_N")
    L = lex_in.getLength()
    rows.append(f'<busStop id="LEX_SB_116" lane="SB_Lex_N_1" startPos="{L - 30:.1f}" endPos="{L - 8:.1f}"/>')
    rows.append('</additional>')
    path = os.path.join(NET_DIR, f"{design}.stops.add.xml")
    open(path, "w").write("\n".join(rows))


def build(design):
    nod, edg = write_plain(design)
    con = forbidden_turns(design)
    out = os.path.join(NET_DIR, f"{design}.net.xml")
    subprocess.run([sumolib.checkBinary("netconvert"), "-n", nod, "-e", edg, "-x", con, "-o", out,
                    "--crossings.guess", "--walkingareas", "--no-turnarounds",
                    "--tls.default-type", "static", "--default.lanewidth", "3.2",
                    "--no-warnings"], check=True)
    write_bus_stops(design, out)
    print("wrote", out)


if __name__ == "__main__":
    for d in ("before", "after"):
        build(d)
