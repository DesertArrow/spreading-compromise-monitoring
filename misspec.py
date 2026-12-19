import os
"""How wrong can the assumed spread rate be before the advantage is lost?

The defender holds one assumed rate and uses it to filter and to rank.  Here the
world's rate is fixed and the assumed rate is swept away from it in both
directions, against an evidence-blind floor that needs no rate at all.
"""
import json, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from world import Net, Outbreak, undefended
from policy import IndexPolicy

NSEG, HPS, Q, ROUNDS, CAP = 60, 20, 0.3, 250, 12
RATIOS = [0.25, 0.5, 1.0, 2.0, 4.0]
TRUE = [0.02, 0.04]
FRACS = [8.0, 14.0]

def main(n_net, out_path):
    rows = []
    for i in range(n_net):
        net = Net(NSEG, HPS, degree=3, step=2, seed=3000 + i)
        rs = 770000 + 419 * i
        for tb in TRUE:
            base, _, _ = undefended(net, 5, tb, Q, ROUNDS, rs)
            for frac in FRACS:
                bud = int(frac * ROUNDS)
                rec = {"net": 3000 + i, "true_beta": tb, "frac": frac,
                       "undefended": base, "arms": {}}
                for r_ in RATIOS:
                    o = Outbreak(net, 5, tb, Q, rs)
                    res = IndexPolicy(net, o, ROUNDS, bud, tb, q=Q, u_max=NSEG,
                                      fixed_capacity=CAP, ordering="mean",
                                      explore=0.0, assumed_beta=tb * r_,
                                      seed=7).run()
                    rec["arms"][f"r{r_}"] = 1.0 - res["final"] / max(1, base)
                o = Outbreak(net, 5, tb, Q, rs)
                res = IndexPolicy(net, o, ROUNDS, bud, tb, q=Q, u_max=NSEG,
                                  fixed_capacity=CAP, ordering="coverage",
                                  seed=7).run()
                rec["arms"]["coverage"] = 1.0 - res["final"] / max(1, base)
                rows.append(rec)
        print(f"net {3000+i} done", flush=True)
    json.dump({"rows": rows, "ratios": RATIOS, "true": TRUE, "fracs": FRACS},
              open(out_path, "w"))
    print(f"{len(rows)} cells written")

if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
