import os
"""Reachability density, motivated by field reports of highly connected networks.

Vendor telemetry reports that a compromised host reaches a large share of
internal systems within one or two hops, which is far denser than the sparse
policy graph used in the main study.  Density is swept here from that sparse
case up to a graph where half the network is one hop away.
"""
import json, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from world import Net, Outbreak, undefended
from policy import IndexPolicy

NSEG, HPS, Q, ROUNDS, BETA = 60, 20, 0.3, 250, 0.02
PD, PF, CAP, BUDGET = 0.5, 0.02, 12, 3500
DEGREES = [3, 6, 12, 30]

def main(n_net, out_path):
    rows = []
    for deg in DEGREES:
        for i in range(n_net):
            net = Net(NSEG, HPS, degree=deg, step=2, seed=8500 + i)
            rs = 1_700_000 + 557 * i
            base, _, _ = undefended(net, 5, BETA, Q, ROUNDS, rs)
            rec = {"degree": deg, "net": 8500 + i, "undefended": base,
                   "diameter": max(max(d) for d in net.sdist), "arms": {}}
            for name, kw in (("targeting", dict(ordering="mean", explore=0.0)),
                             ("modelfree", dict(ordering="ucb", ucb_c=0.1)),
                             ("coverage", dict(ordering="coverage"))):
                o = Outbreak(net, 5, BETA, Q, rs)
                r = IndexPolicy(net, o, ROUNDS, BUDGET, BETA, q=Q, pd=PD, pf=PF,
                                u_max=NSEG, fixed_capacity=CAP, dwell=10,
                                seed=7, **kw).run()
                rec["arms"][name] = {"averted": 1.0 - r["final"] / max(1, base),
                                     "traffic": r["traffic"],
                                     "catches": r["catches"]}
            rows.append(rec)
        print(f"degree {deg} done", flush=True)
    json.dump({"rows": rows, "degrees": DEGREES}, open(out_path, "w"))
    print(f"{len(rows)} cells written")

if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
