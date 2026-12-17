#!/usr/bin/env python3
"""Check, arXiv 2608.04962 (SPARK) Thm B.8: with an exact one-token verifier (standard speculative sampling)
and proposals that depend on everything in F_t (earlier commits, proposals, accept bits of BOTH responses of a group),
the joint law of two responses of length 2 equals the product of target laws. Exact Fractions, seeded random instances."""
import itertools, random
from fractions import Fraction as F
V, T, R = 3, 2, 2
def rdist(rng, zeros=True):
    w = [rng.randint(0 if zeros else 1, 6) for _ in range(V)]
    if sum(w) == 0: w[0] = 1
    return [F(x, sum(w)) for x in w]
def step(p, q):
    """exact law of (proposal x, accept bit a, committed y) for one standard SD step"""
    res = [max(p[v] - q[v], 0) for v in range(V)]; Z = sum(res); out = {}
    for x in range(V):
        if q[x] == 0: continue
        acc = min(F(1), p[x] / q[x])
        out[(x, 1, x)] = out.get((x, 1, x), 0) + q[x] * acc
        if acc < 1:
            for y in range(V):
                if res[y]: out[(x, 0, y)] = out.get((x, 0, y), 0) + q[x] * (1 - acc) * res[y] / Z
    return out
def run(seed):
    rng = random.Random(seed)
    ptab, qtab = {}, {}
    p = lambda r, pre: ptab.setdefault((r, pre), rdist(rng, zeros=False))   # target: depends on own prefix only
    q = lambda r, hist: qtab.setdefault((r, hist), rdist(rng))               # draft: depends on full history F_t
    law = {((), ()): F(1)}; hist0 = {((), ()): ()}
    states = {(((), ()), ()): F(1)}   # (prefixes, history) -> prob
    for t in range(T):
        new = {}
        for (pre, hist), pr in states.items():
            # both responses propose from q(.|F_t); verified independently
            s0 = step(p(0, pre[0]), q(0, hist)); s1 = step(p(1, pre[1]), q(1, hist))
            for (e0, w0), (e1, w1) in itertools.product(s0.items(), s1.items()):
                k = ((pre[0] + (e0[2],), pre[1] + (e1[2],)), hist + (e0, e1))
                new[k] = new.get(k, 0) + pr * w0 * w1
        states = new
    out = {}
    for (pre, _), pr in states.items(): out[pre] = out.get(pre, 0) + pr
    for a in itertools.product(range(V), repeat=T):
        for b in itertools.product(range(V), repeat=T):
            want = F(1)
            for t in range(T): want *= p(0, a[:t])[a[t]] * p(1, b[:t])[b[t]]
            assert out.get((a, b), 0) == want, (seed, a, b)
N = 300
for s in range(N): run(s)
print(f"HOLDS on {N} seeded instances (V={V}, T={T}, R={R}); joint law == product of target laws exactly")
