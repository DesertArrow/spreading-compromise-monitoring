"""Verification of the simulator and the policy, independent of any result.

1. The filter, run on data drawn from its own per-segment model, must be
   calibrated in expectation: the average posterior mean equals the average
   true count, by the law of total expectation.
2. The rule's prediction model, run without observations, must track the
   simulated undefended spread; the plain exponential is reported beside it.
3. Traffic must equal analyses plus the relocation charge for every segment
   newly held, and spending must stop within one round of the budget.
4. The single-segment priority index must be indexable across spread rates.
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from world import Net, Outbreak, undefended          # noqa: E402
from policy import Belief, IndexPolicy                # noqa: E402
from whittle import model, indexability               # noqa: E402


def check_filter(n=20000, h=20, rounds=120, beta=0.02, q=0.3, ext=0.004,
                 pd=0.5, pf=0.02, seed=11):
    rng = np.random.default_rng(seed)
    from math import comb
    p0 = 5 / 1200
    prior = np.array([comb(h, k) * p0 ** k * (1 - p0) ** (h - k) for k in range(h + 1)])
    checkpoints = (30, 60, 90, 120)
    post = {t: [] for t in checkpoints}
    true = {t: [] for t in checkpoints}
    for _ in range(n):
        i = int(rng.binomial(h, p0))
        b = Belief(h, pd, pf, prior=prior)
        for t in range(1, rounds + 1):
            # one analysis of a uniformly chosen host, as the filter assumes
            comp = rng.random() < i / h
            if comp:
                alarm = rng.random() < pd
                if alarm:
                    i -= 1
            else:
                alarm = rng.random() < pf
            b.observe(alarm)
            # at most one arrival per round, with the filter's own probability
            rate = beta * (1 - q) * i + ext
            if rng.random() < min(1.0, rate * (h - i) / h):
                i += 1
            b.predict(beta, q, ext)
            if t in post:
                post[t].append(b.mean())
                true[t].append(i)
    print("1. Filter calibration on its own model "
          f"({n} segments, h={h}, beta={beta}, one analysis per round)")
    ok = True
    for t in checkpoints:
        pm, tm = np.mean(post[t]), np.mean(true[t])
        se = np.std(np.array(post[t]) - np.array(true[t])) / np.sqrt(n)
        z = (pm - tm) / se
        ok &= abs(z) < 3
        print(f"   round {t:3d}: mean posterior {pm:.4f}   mean truth {tm:.4f}"
              f"   difference {pm - tm:+.4f} ({z:+.2f} s.e.)")
    print("   PASS" if ok else "   FAIL")
    return ok


def check_spread(n=300, beta=0.02, q=0.3, rounds=250, seed=21):
    """The rule's prediction step is a per-segment chain coupled in mean field.
    Run it with no observations and compare with the simulated undefended
    spread; report the plain exponential F exp(beta t) beside it."""
    from math import comb
    S, h = 60, 20
    net = Net(S, h, degree=3, step=2, seed=seed)
    p0 = 5 / (S * h)
    prior = np.array([comb(h, k) * p0 ** k * (1 - p0) ** (h - k) for k in range(h + 1)])
    bel = [Belief(h, 0.5, 0.02, prior=prior) for _ in range(S)]
    model = []
    for _ in range(rounds):
        means = [b.mean() for b in bel]
        for s in range(S):
            nb = net.sadj[s]
            ext = beta * q * sum(means[u] / max(1, len(net.sadj[u])) for u in nb) if nb else 0.0
            bel[s].predict(beta, q, ext)
        model.append(sum(b.mean() for b in bel))
    traces = np.array([undefended(net, 5, beta, q, rounds, 50_000 + k)[2] for k in range(n)])
    sim = traces.mean(0)
    print(f"\n2. Undefended spread against the rule's prediction model ({n} outbreaks,"
          f" beta={beta}, F=5)")
    ok = True
    for t in (20, 50, 100, 150, 200, 250):
        r_model = model[t - 1] / sim[t - 1]
        r_exp = 5 * np.exp(beta * t) / sim[t - 1]
        if t <= 100:
            ok &= abs(r_model - 1) < 0.05
        print(f"   round {t:3d}: simulated {sim[t - 1]:7.2f}   model {model[t - 1]:7.2f}"
              f" (ratio {r_model:.2f})   F exp(beta t) ratio {r_exp:.2f}")
    print("   PASS (model within 5% through round 100)" if ok else "   FAIL")
    return ok


def check_traffic(n=10):
    print(f"\n3. Traffic accounting ({n} deployments at the confirmatory setting)")
    ok = True
    for k in range(n):
        net = Net(60, 20, degree=3, step=2, seed=9200 + k)
        o = Outbreak(net, 5, 0.02, 0.3, 9_200_000 + k)
        pol = IndexPolicy(net, o, 250, 3500, 0.02, q=0.3, u_max=60,
                          fixed_capacity=12, dwell=10, ordering="mean",
                          explore=0.0, seed=7, record=True)
        pol.run()
        prev, recount = set(), 0
        for fr in pol.frames:
            act = set(fr["active"])
            recount += len(act) + pol.relocation * len(act - prev)
            prev = act
        one_round = 12 * (1 + pol.relocation)
        over = pol.traffic - 3500
        good = recount == pol.traffic and over <= one_round
        ok &= good
        spent = next(i + 1 for i, fr in enumerate(pol.frames) if fr["traffic"] >= 3500)
        print(f"   net {k}: recorded {pol.traffic}  recomputed {recount}"
              f"  overshoot {over:+d} (bound {one_round})  budget spent at round {spent}"
              f"  ({3500 / spent:.1f} units a round)  {'ok' if good else 'MISMATCH'}")
    print("   PASS" if ok else "   FAIL")
    return ok


def check_index():
    print("\n4. Indexability of the single-segment problem (401 charges in [0, 40])")
    ok = True
    cost = np.arange(21).astype(float)
    for beta in np.round(np.linspace(0.0, 0.12, 13), 3):
        P0, P1, _ = model(h=20, beta=float(beta))
        _, _, viol = indexability(P0, P1, cost, 0.99)
        ok &= not viol
        print(f"   beta {beta:.2f}: {'no violation' if not viol else f'{len(viol)} violations'}")
    print("   PASS" if ok else "   FAIL")
    return ok


if __name__ == "__main__":
    results = [check_filter(), check_spread(), check_traffic(), check_index()]
    print("\nALL CHECKS PASS" if all(results) else "\nSOME CHECKS FAILED")
