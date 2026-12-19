"""Scalability and sensitivity campaigns.

Four studies, all on held-out networks and all comparing the three deployable
rules at identical headcount, dwell and budget.  Scale varies the number of
segments and the hosts within them, holding compromise density and traffic per
host constant so the comparison keeps its meaning.  The remaining three vary the
quantities an operator cannot choose: how reliable one analysis is, how often it
cries wolf, and how readily the compromise crosses a segment boundary.
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from world import Net, Outbreak, undefended
from policy import IndexPolicy

ROUNDS, BETA, Q = 250, 0.02, 0.3
PD, PF = 0.5, 0.02
ARMS = ["mean", "ucb", "coverage"]
EXPLORE = 0.0
UCB_C = 0.1   # value selected on the training networks for this configuration


def one(net, rs, beta, q, pd, pf, cap, budget, rounds):
    base, _, _ = undefended(net, 5, beta, q, rounds, rs)
    out = {"undefended": base, "arms": {}}
    for arm in ARMS:
        o = Outbreak(net, 5, beta, q, rs)
        kw = dict(q=q, pd=pd, pf=pf, u_max=net.n_seg, fixed_capacity=cap,
                  ordering=arm, seed=7)
        if arm == "mean":
            kw["explore"] = EXPLORE
        if arm == "ucb":
            kw["ucb_c"] = UCB_C
        t0 = time.time()
        r = IndexPolicy(net, o, rounds, budget, beta, **kw).run()
        out["arms"][arm] = {"averted": 1.0 - r["final"] / max(1, base),
                            "traffic": r["traffic"], "catches": r["catches"],
                            "secs": round(time.time() - t0, 3)}
    return out


def study_scale(n_net):
    rows = []
    for n_seg in (30, 60, 120, 240):
        hosts = n_seg * 20
        cap = max(2, n_seg // 5)
        budget = int(14.0 * ROUNDS * cap / 12.0)     # traffic per held segment
        for i in range(n_net):
            net = Net(n_seg, 20, degree=3, step=2, seed=5000 + i)
            rs = 660000 + 233 * i
            rec = one(net, rs, BETA, Q, PD, PF, cap, budget, ROUNDS)
            rec.update({"study": "segments", "level": n_seg, "net": 5000 + i,
                        "hosts": hosts, "capacity": cap, "budget": budget})
            rows.append(rec)
        print(f"segments {n_seg} done", flush=True)
    for h in (10, 20, 40):
        for i in range(n_net):
            net = Net(60, h, degree=3, step=2, seed=5000 + i)
            rs = 660000 + 233 * i
            rec = one(net, rs, BETA, Q, PD, PF, 12, 3500, ROUNDS)
            rec.update({"study": "hosts", "level": h, "net": 5000 + i,
                        "hosts": 60 * h, "capacity": 12, "budget": 3500})
            rows.append(rec)
        print(f"hosts {h} done", flush=True)
    return rows


def study_param(n_net, name, values):
    rows = []
    for v in values:
        pd, pf, q = PD, PF, Q
        if name == "pd":
            pd = v
        elif name == "pf":
            pf = v
        else:
            q = v
        for i in range(n_net):
            net = Net(60, 20, degree=3, step=2, seed=5000 + i)
            rs = 660000 + 233 * i
            rec = one(net, rs, BETA, q, pd, pf, 12, 3500, ROUNDS)
            rec.update({"study": name, "level": v, "net": 5000 + i,
                        "capacity": 12, "budget": 3500})
            rows.append(rec)
        print(f"{name} {v} done", flush=True)
    return rows


def main(n_net, out_path):
    rows = []
    rows += study_scale(n_net)
    rows += study_param(n_net, "pd", [0.2, 0.35, 0.5, 0.75, 0.95])
    rows += study_param(n_net, "pf", [0.0, 0.02, 0.05, 0.10])
    rows += study_param(n_net, "q", [0.1, 0.3, 0.6])
    json.dump({"rows": rows, "arms": ARMS, "beta": BETA, "rounds": ROUNDS},
              open(out_path, "w"))
    print(f"{len(rows)} cells written")


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
