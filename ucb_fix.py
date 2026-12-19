import os
"""Give the model-free baseline the same hyperparameter budget as the method.

Its exploration constant was fixed while the method's exploration weight was
chosen on training networks, which is not a fair comparison.  Here the constant
is swept over the same networks and regimes so it can be selected the same way.
"""
import json, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from world import Net, Outbreak, undefended
from policy import IndexPolicy

NSEG, HPS, Q, CAP = 60, 20, 0.3, 12
REGIMES = [(0.01, 250), (0.02, 250), (0.04, 250), (0.08, 125)]
FRACS = [8.0, 14.0, 20.0]
CS = [0.1, 0.3, 0.6, 1.2, 2.5]

def main(n_net, out_path):
    rows = []
    for i in range(n_net):
        net = Net(NSEG, HPS, degree=3, step=2, seed=2000 + i)
        rs = 990000 + 311 * i
        for beta, rounds in REGIMES:
            base, _, _ = undefended(net, 5, beta, Q, rounds, rs)
            for frac in FRACS:
                bud = int(frac * rounds)
                rec = {"net": 2000 + i, "beta": beta, "rounds": rounds,
                       "frac": frac, "undefended": base, "arms": {}}
                for c in CS:
                    o = Outbreak(net, 5, beta, Q, rs)
                    r = IndexPolicy(net, o, rounds, bud, beta, q=Q, u_max=NSEG,
                                    fixed_capacity=CAP, ordering="ucb",
                                    ucb_c=c, seed=7).run()
                    rec["arms"][f"c{c}"] = 1.0 - r["final"] / max(1, base)
                rows.append(rec)
        print(f"net {2000+i} done", flush=True)
    json.dump({"rows": rows, "cs": CS, "regimes": REGIMES, "fracs": FRACS},
              open(out_path, "w"))
    print(f"{len(rows)} cells written")

if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
