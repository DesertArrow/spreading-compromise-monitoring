"""Three mechanisms that vary the amount of monitoring effort over time rather
than where it goes, each compared with a constant headcount that performs the
same total number of host analyses over the deployment.

priced    the headcount follows a price on the traffic budget: every segment
          whose priority clears the price is held, and the price rises or falls
          as spending runs ahead of or behind pace.  Run at two budgets.
taper     a schedule that starts at twice the constant headcount and falls
          linearly towards one by the deadline, front-loading the effort.
grow      the headcount starts at four and grows by one on every genuine
          detection, up to twenty-four.

Every arm ranks segments by posterior mean with the same filter and dwell.  The
comparator of each mechanism holds the constant headcount equal to that
mechanism's own average, under a budget large enough never to bind, so the two
perform the same number of analyses and differ only in when they perform them.
Networks are the twenty held-out networks of the exploratory campaign.
"""

import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from world import Net, Outbreak, undefended          # noqa: E402
from policy import IndexPolicy                        # noqa: E402

NSEG, HPS, Q, PD, PF, DWELL, K = 60, 20, 0.3, 0.5, 0.02, 10, 12
REGIMES = [(0.02, 250), (0.04, 250), (0.08, 125)]
FRACS = [8.0, 14.0]                 # traffic per round for the priced controller
NETS = range(2020, 2040)            # held-out half of the exploratory networks
UNBOUNDED = 10 ** 9


def make(net, beta, rounds, budget, rs, cap):
    o = Outbreak(net, 5, beta, Q, rs)
    return IndexPolicy(net, o, rounds, budget, beta, q=Q, pd=PD, pf=PF,
                       u_max=NSEG, fixed_capacity=cap, dwell=DWELL,
                       ordering="mean", explore=0.0, seed=7)


def run(pol, cap_at=None):
    """Run a deployment; cap_at(t, pol) sets the headcount each round, or the
    price sets it when cap_at is None."""
    held = []
    for t in range(pol.rounds):
        if pol.traffic >= pol.budget:
            pol.active = set()
            pol.out.step()
            for s in range(pol.net.n_seg):
                pol.bel[s].predict(pol.assumed_beta, pol.q, pol._external(s))
            held.append(0)
            continue
        if cap_at is not None:
            pol.fixed_capacity = max(1, int(cap_at(t, pol)))
        pol.step(t)
        held.append(len(pol.active))
    rep = pol.report()
    rep["analyses"] = int(sum(held))
    rep["mean_held"] = float(np.mean(held))
    return rep


def cell(args):
    net_seed, beta, rounds = args
    i = net_seed - 2000
    rs = 990000 + 311 * i
    net = Net(NSEG, HPS, degree=3, step=2, seed=net_seed)
    base, _, _ = undefended(net, 5, beta, Q, rounds, rs)

    def rec(r):
        return {"averted": 1.0 - r["final"] / max(1, base), "traffic": r["traffic"],
                "analyses": r["analyses"], "mean_held": r["mean_held"],
                "catches": r["catches"]}

    def constant_like(r):
        k = max(1, int(round(r["mean_held"])))
        return run(make(net, beta, rounds, UNBOUNDED, rs, k), lambda t, p: k)

    arms = {}
    for frac in FRACS:
        pr = run(make(net, beta, rounds, int(frac * rounds), rs, None))
        arms[f"priced{frac:g}"] = rec(pr)
        arms[f"priced{frac:g}_const"] = rec(constant_like(pr))
    tp = run(make(net, beta, rounds, UNBOUNDED, rs, 2 * K),
             lambda t, p: max(1, round(2 * K * (1 - t / rounds))))
    arms["taper"] = rec(tp)
    arms["taper_const"] = rec(constant_like(tp))
    gr = run(make(net, beta, rounds, UNBOUNDED, rs, 4),
             lambda t, p: min(24, 4 + p.catches))
    arms["grow"] = rec(gr)
    arms["grow_const"] = rec(constant_like(gr))
    return {"net": net_seed, "beta": beta, "rounds": rounds,
            "undefended": base, "arms": arms}


def main(out_path):
    jobs = [(n, b, t) for b, t in REGIMES for n in NETS]
    with Pool(2) as pool:
        rows = pool.map(cell, jobs, chunksize=2)
    json.dump({"rows": rows, "regimes": REGIMES, "fracs": FRACS, "capacity": K},
              open(out_path, "w"))
    print(f"{len(rows)} cells written to {out_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "mechanisms.json"))
