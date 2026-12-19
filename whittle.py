"""Single-segment analysis for the capacity-control formulation.

A segment holds h hosts of which i are compromised.  Left alone, the compromise
grows inside the segment and is also seeded from neighbours.  Probed, one host
is analysed and a compromised one is found with probability p_d, which removes
it.  The defender pays a charge lambda for each round it probes the segment, and
carries a running cost equal to the number of compromised hosts.

The relaxation that makes the networked problem tractable prices the traffic
budget with a single multiplier and then treats the segments separately.  Doing
so is only legitimate if each segment is indexable: as the charge rises, the set
of states in which the defender declines to probe must grow monotonically, never
shrink.  That is what this file checks, together with the shape of the resulting
index.
"""

import numpy as np


def model(h=20, beta=0.04, eps=0.002, pd=0.5):
    """Transition kernels for the passive and active actions."""
    i = np.arange(h + 1)
    # chance that one more host falls in a round, logistic inside the segment
    # plus a constant seeding pressure from adjacent segments
    p_inf = np.clip(beta * i * (h - i) / h + eps * (h - i), 0.0, 1.0)

    P0 = np.zeros((h + 1, h + 1))
    for s in i:
        P0[s, min(s + 1, h)] += p_inf[s]
        P0[s, s] += 1.0 - p_inf[s]

    # probing: analyse one host, remove a compromised one with probability
    # (i/h) * pd, then the infection step applies
    P1 = np.zeros((h + 1, h + 1))
    for s in i:
        p_catch = (s / h) * pd if s > 0 else 0.0
        for after, w in ((max(s - 1, 0), p_catch), (s, 1.0 - p_catch)):
            if w <= 0:
                continue
            P1[s] += w * P0[after]
    return P0, P1, i


def solve(P0, P1, cost, lam, gamma=0.99, iters=20000, tol=1e-11):
    """Value iteration for the single-segment problem at charge lam."""
    n = len(cost)
    V = np.zeros(n)
    for _ in range(iters):
        Q0 = cost + gamma * P0 @ V
        Q1 = cost + lam + gamma * P1 @ V
        new = np.minimum(Q0, Q1)
        if np.max(np.abs(new - V)) < tol:
            V = new
            break
        V = new
    Q0 = cost + gamma * P0 @ V
    Q1 = cost + lam + gamma * P1 @ V
    passive = Q0 <= Q1 + 1e-12          # states the defender declines to probe
    return V, passive, Q0, Q1


def passive_set(P0, P1, cost, lam, gamma):
    return solve(P0, P1, cost, lam, gamma)[1]


def indexability(P0, P1, cost, gamma=0.99, lams=None):
    """Does the passive set grow monotonically with the charge?"""
    lams = np.linspace(0.0, 40.0, 401) if lams is None else lams
    sets = [passive_set(P0, P1, cost, l, gamma) for l in lams]
    violations = []
    for a, b, la, lb in zip(sets, sets[1:], lams, lams[1:]):
        shrunk = np.where(a & ~b)[0]          # left the passive set as lam rose
        if shrunk.size:
            violations.append((la, lb, shrunk.tolist()))
    return lams, sets, violations


def index(P0, P1, cost, gamma=0.99, lo=0.0, hi=200.0, steps=60):
    """Whittle index per state: the charge at which probing stops being worth it."""
    n = len(cost)
    out = np.zeros(n)
    for s in range(n):
        a, b = lo, hi
        for _ in range(steps):
            mid = 0.5 * (a + b)
            if passive_set(P0, P1, cost, mid, gamma)[s]:
                b = mid                       # already declining at this charge
            else:
                a = mid
        out[s] = 0.5 * (a + b)
    return out


if __name__ == "__main__":
    H, GAMMA = 20, 0.99
    cost = np.arange(H + 1).astype(float)

    print("Indexability of the single-segment problem\n")
    for beta in (0.0, 0.01, 0.02, 0.04, 0.08):
        P0, P1, _ = model(h=H, beta=beta)
        lams, sets, viol = indexability(P0, P1, cost, GAMMA)
        print(f"  beta {beta:5.3f}:  "
              f"{'indexable, no violations' if not viol else f'NOT indexable, {len(viol)} violations'}"
              f"   passive set at charge 0: {int(sets[0].sum())}/{H + 1} states"
              f"   at charge 40: {int(sets[-1].sum())}/{H + 1}")
        if viol:
            print(f"      first violation between {viol[0][0]:.2f} and {viol[0][1]:.2f}"
                  f" at states {viol[0][2]}")

    print("\nIndex by prevalence, and how it moves with the spread rate")
    print("  prevalence      " + "".join(f"{s:7d}" for s in (0, 1, 2, 4, 8, 12, 16, 20)))
    for beta in (0.0, 0.01, 0.02, 0.04, 0.08):
        P0, P1, _ = model(h=H, beta=beta)
        w = index(P0, P1, cost, GAMMA)
        print(f"  beta {beta:5.3f}   " + "".join(f"{w[s]:7.2f}" for s in (0, 1, 2, 4, 8, 12, 16, 20)))

    print("\nIs the index monotone in prevalence?")
    for beta in (0.0, 0.02, 0.04, 0.08):
        P0, P1, _ = model(h=H, beta=beta)
        w = index(P0, P1, cost, GAMMA)
        d = np.diff(w)
        print(f"  beta {beta:5.3f}: {'monotone increasing' if np.all(d >= -1e-6) else 'NOT monotone'}"
              f"   min step {d.min():+.4f}")
