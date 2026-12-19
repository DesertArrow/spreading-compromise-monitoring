"""Main campaign, second design.

Every arm carries the same headcount, the same dwell, the same budget and, where
applicable, the same belief filter.  They differ only in how segments are
ranked.  The exploration weight interacts with the ranking rule, so it is swept
and chosen on training networks and scored on held-out ones; no arm is tuned on
what it is scored on.

The four regimes pair a spread rate with a horizon.  The last of them, a fast
rate over a short horizon, reaches the same outbreak size as the third but sits
above the rate at which the index stops being monotone in prevalence.  That is
the only place where ranking by the index and ranking by believed prevalence
give different orders, so it is where the index must earn its keep.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from world import Net, Outbreak, undefended
from policy import IndexPolicy

NSEG, HPS, Q = 60, 20, 0.3
CAPACITY = 12
REGIMES = [(0.01, 250), (0.02, 250), (0.04, 250), (0.08, 125)]
BUDGET_FRACTIONS = [8.0, 14.0, 20.0]      # traffic per round of horizon
EXPLORES = [0.0, 0.075, 0.15, 0.3]
NET0 = 2000


def arms_for(beta, rounds, budget):
    out = []
    for ordering in ("index", "mean"):
        for ex in EXPLORES:
            out.append((f"{ordering}_e{ex}", dict(ordering=ordering, explore=ex)))
    out.append(("ucb", dict(ordering="ucb")))
    out.append(("coverage", dict(ordering="coverage")))
    out.append(("oracle", dict(ordering="index", oracle=True, explore=0.0)))
    return out


def main(n_net, out_path):
    rows = []
    for i in range(n_net):
        net_seed = NET0 + i
        run_seed = 990000 + 311 * i
        net = Net(NSEG, HPS, degree=3, step=2, seed=net_seed)
        for beta, rounds in REGIMES:
            base, _, _ = undefended(net, 5, beta, Q, rounds, run_seed)
            for frac in BUDGET_FRACTIONS:
                budget = int(frac * rounds)
                rec = {"net": net_seed, "beta": beta, "rounds": rounds,
                       "frac": frac, "budget": budget, "undefended": base,
                       "arms": {}}
                for name, kw in arms_for(beta, rounds, budget):
                    out = Outbreak(net, 5, beta, Q, run_seed)
                    r = IndexPolicy(net, out, rounds, budget, beta, q=Q,
                                    u_max=NSEG, fixed_capacity=CAPACITY,
                                    seed=7, **kw).run()
                    rec["arms"][name] = {
                        "averted": 1.0 - r["final"] / max(1, base),
                        "final": r["final"], "traffic": r["traffic"],
                        "probes": r["probes"], "catches": r["catches"]}
                rows.append(rec)
        print(f"network {net_seed} done", flush=True)
    with open(out_path, "w") as f:
        json.dump({"rows": rows, "regimes": REGIMES, "fracs": BUDGET_FRACTIONS,
                   "explores": EXPLORES, "capacity": CAPACITY, "net0": NET0}, f)
    print(f"{len(rows)} cells written")


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
