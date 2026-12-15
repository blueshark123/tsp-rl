"""Build the SUMO intersection networks from the plain XML in net/.

Run once:  python build_net.py

Creates
  net/intersection.net.xml           static signal, controlled by the RL agent / rule baselines
  net/intersection_actuated.net.xml  SUMO's built-in actuated signal (baseline)
"""
import os
import subprocess

from sumolib import checkBinary

HERE = os.path.dirname(os.path.abspath(__file__))
NET_DIR = os.path.join(HERE, "net")


def build(tls_type, out_name):
    cmd = [
        checkBinary("netconvert"),
        "-n", os.path.join(NET_DIR, "nodes.nod.xml"),
        "-e", os.path.join(NET_DIR, "edges.edg.xml"),
        "-o", os.path.join(NET_DIR, out_name),
        "--sidewalks.guess", "--crossings.guess", "--walkingareas",
        "--tls.default-type", tls_type,
        "--no-turnarounds",
    ]
    subprocess.run(cmd, check=True)
    print("wrote", out_name)


if __name__ == "__main__":
    build("static", "intersection.net.xml")
    build("actuated", "intersection_actuated.net.xml")
