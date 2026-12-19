"""Measured run time against network size, and calibration of the filter."""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from world import Net, Outbreak
from policy import IndexPolicy

ROUNDS, BETA, Q, PD, PF, DWELL = 250, 0.02, 0.3, 0.5, 0.02, 10

print("run time of one full deployment, seconds (mean of 3 networks)")
for nseg in (30, 60, 120, 240):
    ts = []
    for i in range(3):
        net = Net(nseg, 20, degree=3, step=2, seed=9000 + i)
        out = Outbreak(net, 5, BETA, Q, 9_000_000 + i)
        cap = max(2, nseg // 5)
        pol = IndexPolicy(net, out, ROUNDS, 10 ** 9, BETA, q=Q, pd=PD, pf=PF,
                          u_max=nseg, fixed_capacity=cap, dwell=DWELL,
                          ordering="mean", explore=0.0, seed=7)
        t0 = time.perf_counter()
        pol.run()
        ts.append(time.perf_counter() - t0)
    print(f"  {nseg:3d} segments ({nseg*20:5d} hosts), capacity {max(2,nseg//5):3d}:"
          f" {np.mean(ts):.2f}")

print("\ncalibration: believed total compromise divided by the true total")
ratios = {50: [], 100: [], 150: [], 200: [], 250: []}
for i in range(10):
    net = Net(60, 20, degree=3, step=2, seed=9100 + i)
    out = Outbreak(net, 5, BETA, Q, 9_100_000 + i)
    pol = IndexPolicy(net, out, ROUNDS, 3500, BETA, q=Q, pd=PD, pf=PF,
                      u_max=60, fixed_capacity=12, dwell=DWELL,
                      ordering="mean", explore=0.0, seed=7)
    for t in range(ROUNDS):
        pol.step(t)
        r = t + 1
        if r in ratios:
            believed = sum(b.mean() for b in pol.bel)
            true = len(out.bad)
            if true > 0:
                ratios[r].append(believed / true)
for r in sorted(ratios):
    v = ratios[r]
    print(f"  round {r:3d}: {np.mean(v):.2f}  (n={len(v)})")
