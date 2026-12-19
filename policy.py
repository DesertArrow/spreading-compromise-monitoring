"""The index policy: capacity as the set of segments whose priority clears a price.

Each segment carries a belief over how many of its hosts are compromised, kept
exactly as a distribution on h+1 points and advanced by the spread model between
rounds.  A priority index is read off that belief.  Segments whose priority
clears the current price are analysed; the rest are left alone.  The price is
driven by dual ascent against the traffic budget, so the number of segments
analysed in a round is never chosen, only implied.
"""

from math import comb

import numpy as np

from whittle import model, index as whittle_index

_INDEX_CACHE = {}


def cached_index(h, beta_eff, pd, eps=5e-4, gamma=0.99):
    """The index depends on a handful of numbers, so compute each one once."""
    key = (h, round(beta_eff, 6), round(pd, 4), eps, gamma)
    if key not in _INDEX_CACHE:
        P0, P1, _ = model(h=h, beta=beta_eff, eps=eps, pd=pd)
        _INDEX_CACHE[key] = whittle_index(P0, P1,
                                          np.arange(h + 1).astype(float), gamma)
    return _INDEX_CACHE[key]


class Belief:
    """Exact filter over the number of compromised hosts in one segment."""

    def __init__(self, h, pd, pf, prior=None):
        self.h, self.pd, self.pf = h, pd, pf
        self.b = np.zeros(h + 1)
        if prior is None:
            self.b[0] = 1.0
        else:
            self.b[:] = prior
            self.b /= self.b.sum()

    def predict(self, beta, q, ext_rate):
        """Advance one round using the arrival rates of the spread process.

        Compromised hosts inside the segment infect a local target at rate
        beta(1-q) each, and neighbouring segments deliver arrivals at ext_rate.
        A belief that starts at a point mass on zero could never leave it, since
        the internal term is multiplicative in what is already there, so the
        prior carries the chance that the segment was seeded at the outset."""
        h = self.h
        i = np.arange(h + 1)
        rate = beta * (1.0 - q) * i + ext_rate
        p = np.clip(rate * (h - i) / h, 0.0, 1.0)
        nb = np.zeros(h + 1)
        nb[:] = self.b * (1.0 - p)
        nb[1:] += (self.b * p)[:-1]
        nb[h] += (self.b * p)[h]
        self.b = nb / nb.sum()

    def observe(self, alarm):
        """Fold in one analysis of a uniformly chosen host, and its remediation."""
        h, pd, pf = self.h, self.pd, self.pf
        i = np.arange(h + 1)
        frac = i / h
        p_alarm = frac * pd + (1.0 - frac) * pf
        if not alarm:
            post = self.b * (1.0 - p_alarm)
            self.b = post / max(post.sum(), 1e-300)
            return
        post = self.b * p_alarm
        post = post / max(post.sum(), 1e-300)
        # an alarm is genuine with this probability, and a genuine one removes a host
        p_true = np.divide(frac * pd, p_alarm, out=np.zeros(h + 1), where=p_alarm > 0)
        nb = post * (1.0 - p_true)
        nb[:-1] += (post * p_true)[1:]
        nb[0] += (post * p_true)[0]
        self.b = nb / max(nb.sum(), 1e-300)

    def mean(self):
        return float(np.dot(np.arange(self.h + 1), self.b))


class IndexPolicy:
    SEEDS = 5          # footholds the outbreak starts from, known to the defender

    def __init__(self, net, outbreak, rounds, budget, beta, q=0.3, pd=0.5, pf=0.02,
                 u_max=24, relocation=4, hysteresis=0.35, eta=0.05,
                 lam0=3.0, dwell=10, explore=0.15, lam_lo=1e-3, lam_hi=60.0,
                 fixed_capacity=None, ordering="index", assumed_beta=None,
                 ucb_c=0.6, oracle=False, sample_m=None, seed=0, record=False):
        self.net, self.out, self.rounds = net, outbreak, rounds
        self.budget, self.beta, self.q = budget, beta, q
        self.pd, self.pf, self.u_max = pd, pf, u_max
        self.relocation, self.hyst, self.eta = relocation, hysteresis, eta
        self.dwell, self.explore = dwell, explore
        self.lam_lo, self.lam_hi = lam_lo, lam_hi
        self.lam = lam0
        self.since = np.zeros(net.n_seg)      # rounds since each segment was analysed
        self.held = np.zeros(net.n_seg)       # rounds an active segment must be kept
        self.fixed_capacity = fixed_capacity
        self.ordering = ordering
        self.ucb_c = ucb_c
        self.oracle = oracle
        # segments visible to the selector each round; None means all of them
        self.sample_m = sample_m
        self.pulls = np.zeros(net.n_seg)
        self.alarms = np.zeros(net.n_seg)
        self.rng = np.random.default_rng(seed)
        self.record = record

        h = net.h
        # the index may be built from an assumed rate that is not the true one
        self.assumed_beta = beta if assumed_beta is None else assumed_beta
        self.W = cached_index(h, self.assumed_beta * (1.0 - q), pd)
        p0 = self.SEEDS / net.n
        prior = np.array([comb(h, k) * p0 ** k * (1 - p0) ** (h - k)
                          for k in range(h + 1)])
        self.bel = [Belief(h, pd, pf, prior=prior) for _ in range(net.n_seg)]
        self.active = set()

        self.traffic = 0
        self.catches = 0
        self.false_alarms = 0
        self.probes = 0
        self.frames = []

    def priority(self):
        """Belief-weighted index, plus the value of looking somewhere unexamined.

        A segment nobody has analysed has a belief that only drifts with the
        model, so without this term every untouched segment scores alike and the
        active set thrashes among equals.  The bonus makes the policy fall back
        to orderly coverage exactly when it has no information to act on."""
        if self.oracle:
            truth = np.zeros(self.net.n_seg)
            for v in self.out.bad:
                truth[self.net.seg[v]] += 1
            return truth
        if self.ordering == "coverage":
            # orderly coverage: go wherever has been left longest, ignoring belief
            return self.since + 1e-9 * np.arange(self.net.n_seg)
        if self.ordering == "ucb":
            # model free: the observed rate of alarms, with an exploration bonus
            tot = max(1.0, self.pulls.sum())
            rate = np.divide(self.alarms, self.pulls,
                             out=np.zeros(self.net.n_seg), where=self.pulls > 0)
            bonus = np.where(self.pulls > 0,
                             self.ucb_c * np.sqrt(np.log(tot)
                                                  / np.maximum(self.pulls, 1.0)),
                             1e3)
            return (rate + bonus) * self.W.max()
        if self.ordering == "mean":
            # treat the most infected first: belief without the index
            base = np.array([b.mean() for b in self.bel]) * self.W.max() / self.net.h
            return base + self.explore * self._bonus()
        base = np.array([float(np.dot(b.b, self.W)) for b in self.bel])
        return base + self.explore * self._bonus()

    def _bonus(self):
        bonus = np.sqrt(self.since / max(1.0, self.rounds)) * self.W.max() / 8.0
        for s in self.active:
            bonus[s] = 0.0        # the bonus is for looking somewhere new
        return bonus

    def _external(self, s):
        """Expected arrivals into s per round from its neighbours' beliefs."""
        nb = self.net.sadj[s]
        if not nb:
            return 0.0
        return self.assumed_beta * self.q * sum(
            self.bel[t].mean() / max(1, len(self.net.sadj[t])) for t in nb)

    def step(self, t):
        w = self.priority()
        # Both variants keep commitments and order by priority.  They differ in
        # one thing only: how many segments they are allowed to hold at once.
        # Endogenous reads that off the price; pinned is told a constant.
        if self.fixed_capacity is None:
            keep = {s for s in self.active
                    if self.held[s] > 0 or w[s] >= self.lam * (1.0 - self.hyst)}
            add = {s for s in range(self.net.n_seg)
                   if s not in keep and w[s] >= self.lam}
            target = min(len(keep | add), self.u_max)
            pool = keep | add
        else:
            target = min(self.fixed_capacity, self.u_max)
            keep = {s for s in self.active if self.held[s] > 0}
            if self.sample_m is None or self.sample_m >= self.net.n_seg:
                pool = set(range(self.net.n_seg))
            else:
                m = max(target, int(self.sample_m))
                pool = set(self.rng.choice(self.net.n_seg, size=m,
                                           replace=False).tolist()) | self.active

        committed = sorted((s for s in keep if self.held[s] > 0),
                           key=lambda s: -w[s])[:target]
        chosen = set(committed)
        rest = sorted((s for s in keep if s not in chosen), key=lambda s: -w[s])
        for s in rest:
            if len(chosen) >= target:
                break
            chosen.add(s)
        others = sorted((s for s in pool if s not in chosen), key=lambda s: -w[s])
        for s in others:
            if len(chosen) >= target:
                break
            chosen.add(s)

        newly = chosen - self.active
        self.traffic += self.relocation * len(newly)
        self.active = chosen
        self.held = np.maximum(self.held - 1.0, 0.0)
        for s in newly:
            self.held[s] = self.dwell
        self.since += 1.0
        for s in chosen:
            self.since[s] = 0.0

        events = []
        self.out.monitored = set(chosen)
        for s in sorted(chosen):
            v = int(self.rng.choice(self.net.members[s]))
            self.traffic += 1
            self.probes += 1
            self.pulls[s] += 1.0
            if v in self.out.bad:
                if self.rng.random() < self.pd:
                    self.out.clean(v)
                    self.catches += 1
                    self.alarms[s] += 1.0
                    self.bel[s].observe(True)
                    events.append(("catch", v))
                    continue
            elif self.rng.random() < self.pf:
                self.false_alarms += 1
                self.alarms[s] += 1.0
                self.bel[s].observe(True)
                events.append(("false", v))
                continue
            self.bel[s].observe(False)

        self.out.step()
        for s in range(self.net.n_seg):
            self.bel[s].predict(self.assumed_beta, self.q, self._external(s))

        if self.fixed_capacity is None:
            # price the budget against cumulative pace, multiplicatively so the
            # update cannot drive the price to zero and flip every segment on
            target = self.budget * (t + 1) / self.rounds
            ratio = (self.traffic + 1.0) / (target + 1.0)
            self.lam = float(np.clip(self.lam * np.exp(self.eta * (ratio - 1.0)),
                                     self.lam_lo, self.lam_hi))

        if self.record:
            self.frames.append({
                "t": t, "lam": self.lam, "w": w.copy(),
                "active": sorted(chosen), "bad": frozenset(self.out.bad),
                "traffic": self.traffic, "catches": self.catches,
                "events": events,
                "belief_mean": np.array([b.mean() for b in self.bel]),
            })

    def run(self):
        for t in range(self.rounds):
            if self.traffic >= self.budget:
                # out of budget: stand everything down but let the outbreak run
                self.active = set()
                self.out.step()
                for s in range(self.net.n_seg):
                    self.bel[s].predict(self.assumed_beta, self.q, self._external(s))
                if self.record:
                    self.frames.append({
                        "t": t, "lam": self.lam,
                        "w": self.priority(), "active": [],
                        "bad": frozenset(self.out.bad), "traffic": self.traffic,
                        "catches": self.catches, "events": [],
                        "belief_mean": np.array([b.mean() for b in self.bel])})
                continue
            self.step(t)
        return self.report()

    def report(self):
        return {"final": len(self.out.bad), "catches": self.catches,
                "traffic": self.traffic, "probes": self.probes,
                "false_alarms": self.false_alarms,
                "mean_capacity": (sum(len(f["active"]) for f in self.frames)
                                  / max(1, len(self.frames))) if self.frames else None}
