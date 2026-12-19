"""Confirmatory campaign.

Hypotheses are fixed before this campaign runs, every hyperparameter is frozen
at the value chosen during the earlier exploratory work, and the network and
outbreak seeds are disjoint from every seed used so far.

H1  Model-based targeting averts more of the outbreak than evidence-blind
    coverage when the adversary does not react to being watched.
H2  That advantage narrows as the adversary steers away from segments under
    analysis, but remains positive.
H3  Selecting the segments to hold from a random subset of the network, rather
    than from a global ranking, costs nothing, so the rule does not need a
    console with a global view.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from world import Net, Outbreak, undefended
from policy import IndexPolicy

NSEG, HPS, Q = 60, 20, 0.3
ROUNDS, BETA, PD, PF = 250, 0.02, 0.5, 0.02
CAP, BUDGET, DWELL = 12, 3500, 10
EXPLORE, UCB_C = 0.0, 0.1   # values selected on the training networks for this configuration
EVASIONS = [0.0, 0.5, 1.0]
SAMPLES = [12, 20, 30, 60]
NET0, RUN0 = 8000, 1_300_000


def deploy(net, rs, ev, ordering, sample_m=None, oracle=False):
    out = Outbreak(net, 5, BETA, Q, rs, evasion=ev)
    kw = dict(q=Q, pd=PD, pf=PF, u_max=NSEG, fixed_capacity=CAP, dwell=DWELL,
              ordering=ordering, sample_m=sample_m, oracle=oracle, seed=7)
    if ordering == "mean":
        kw["explore"] = EXPLORE
    if ordering == "ucb":
        kw["ucb_c"] = UCB_C
    r = IndexPolicy(net, out, ROUNDS, BUDGET, BETA, **kw).run()
    return r


def main(n_net, out_path):
    rows = []
    for i in range(n_net):
        net = Net(NSEG, HPS, degree=3, step=2, seed=NET0 + i)
        rs = RUN0 + 613 * i
        for ev in EVASIONS:
            base, _, _ = undefended(net, 5, BETA, Q, ROUNDS, rs, evasion=ev)
            rec = {"net": NET0 + i, "evasion": ev, "undefended": base, "arms": {}}
            for name, kw in (("targeting", dict(ordering="mean")),
                             ("modelfree", dict(ordering="ucb")),
                             ("coverage", dict(ordering="coverage")),
                             ("oracle", dict(ordering="mean", oracle=True))):
                r = deploy(net, rs, ev, **kw)
                rec["arms"][name] = {
                    "averted": 1.0 - r["final"] / max(1, base),
                    "final": r["final"], "traffic": r["traffic"],
                    "probes": r["probes"], "catches": r["catches"]}
            if ev == 0.0:
                for m in SAMPLES:
                    r = deploy(net, rs, ev, "mean", sample_m=m)
                    rec["arms"][f"sample{m}"] = {
                        "averted": 1.0 - r["final"] / max(1, base),
                        "final": r["final"], "traffic": r["traffic"],
                        "probes": r["probes"], "catches": r["catches"]}
            rows.append(rec)
        print(f"net {NET0 + i} done", flush=True)
    json.dump({"rows": rows, "evasions": EVASIONS, "samples": SAMPLES,
               "config": {"n_seg": NSEG, "hosts": HPS, "rounds": ROUNDS,
                          "beta": BETA, "q": Q, "pd": PD, "pf": PF,
                          "capacity": CAP, "budget": BUDGET, "dwell": DWELL,
                          "explore": EXPLORE, "ucb_c": UCB_C,
                          "net0": NET0, "run0": RUN0}},
              open(out_path, "w"))
    print(f"{len(rows)} cells written")


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
