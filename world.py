"""Segmented network and the spreading compromise that runs on it.

Hosts inside a segment are mutually one migration apart, which is what a flat
segment looks like to a mobile analyser.  Segments form a sparse reachability
graph, the shape a firewall policy imposes, and crossing a boundary costs `step`
for every segment-graph hop.  The compromise spreads by lateral movement, mostly
inside a segment and occasionally across a boundary.
"""

import random
from collections import deque


class Net:
    def __init__(self, n_seg, hosts_per_seg, degree=3, step=2, seed=0):
        rng = random.Random(seed)
        self.n_seg = n_seg
        self.h = hosts_per_seg
        self.step = step
        self.n = n_seg * hosts_per_seg
        self.seg = [i // hosts_per_seg for i in range(self.n)]
        self.members = [list(range(s * hosts_per_seg, (s + 1) * hosts_per_seg))
                        for s in range(n_seg)]

        adj = [set() for _ in range(n_seg)]
        order = list(range(n_seg))
        rng.shuffle(order)
        for i in range(1, n_seg):
            a, b = order[i], order[rng.randrange(i)]
            adj[a].add(b)
            adj[b].add(a)
        target = max(0, (degree * n_seg) // 2 - (n_seg - 1))
        tries = 0
        while target > 0 and tries < 40 * n_seg:
            a, b = rng.randrange(n_seg), rng.randrange(n_seg)
            tries += 1
            if a != b and b not in adj[a]:
                adj[a].add(b)
                adj[b].add(a)
                target -= 1
        self.sadj = [sorted(x) for x in adj]
        self.sdist = [self._bfs(s) for s in range(n_seg)]

    def _bfs(self, src):
        d = [-1] * self.n_seg
        d[src] = 0
        q = deque([src])
        while q:
            v = q.popleft()
            for u in self.sadj[v]:
                if d[u] < 0:
                    d[u] = d[v] + 1
                    q.append(u)
        return d

    def cost(self, u, v):
        su, sv = self.seg[u], self.seg[v]
        return 1 if su == sv else self.step * self.sdist[su][sv]

    def dispatch_cost(self):
        return self.step * 2


class Outbreak:
    def __init__(self, net, seeds, beta, q, seed, evasion=0.0):
        self.net = net
        self.beta = beta
        self.q = q
        # share of infection attempts that steer away from segments the
        # adversary can see are under analysis
        self.evasion = evasion
        self.monitored = set()
        self.rng = random.Random(seed)
        self.bad = set()
        while len(self.bad) < seeds:
            self.bad.add(self.rng.randrange(net.n))
        self.ever = set(self.bad)

    def step(self):
        net = self.net
        for v in list(self.bad):
            if self.rng.random() >= self.beta:
                continue
            s = net.seg[v]
            if self.rng.random() < self.q and net.sadj[s]:
                t = self.rng.choice(net.sadj[s])
            else:
                t = s
            if (self.evasion > 0.0 and t in self.monitored
                    and self.rng.random() < self.evasion):
                free = [x for x in net.sadj[s] if x not in self.monitored]
                if s not in self.monitored:
                    free.append(s)
                if free:
                    t = self.rng.choice(free)
            u = self.rng.choice(net.members[t])
            if u not in self.bad:
                self.bad.add(u)
                self.ever.add(u)

    def clean(self, v):
        self.bad.discard(v)


def undefended(net, seeds, beta, q, rounds, seed, evasion=0.0):
    o = Outbreak(net, seeds, beta, q, seed, evasion=evasion)
    trace = []
    for _ in range(rounds):
        o.step()
        trace.append(len(o.bad))
    return len(o.bad), len(o.ever), trace
