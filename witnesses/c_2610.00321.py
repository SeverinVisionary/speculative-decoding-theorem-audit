#!/usr/bin/env python3
"""Check, arXiv 2610.00321 (CAST) Thm 2 (marginal stopping rule), with Thm 1 used for g.
Universe: full binary tree of depth 3 (14 nonroot nodes); prefix masses rho nonincreasing ancestor->descendant.
g(N) = max over prefix-closed S, |S|=N, of sum rho (brute force over all subsets) ; l(N) = l0 + c1 N, c1 >= 0.
Claims: g(N)-g(N-1) = N-th largest mass; (g+1)/l unimodal; f(N+1)>=f(N) iff rho_(N+1) >= f(N) c1; stopping at the
first failure gives a maximizer. Exact Fractions, seeded."""
import itertools, random
from fractions import Fraction as F
nodes = [t for d in (1, 2, 3) for t in itertools.product((0, 1), repeat=d)]; idx = {v: i for i, v in enumerate(nodes)}
closed = [m for m in range(1 << len(nodes)) if all((m >> idx[v[:-1]]) & 1 for v in nodes if len(v) > 1 and (m >> idx[v]) & 1)]
rng = random.Random(3); done = 0
for _ in range(60):
    rho = {}
    for v in nodes:
        up = rho[v[:-1]] if len(v) > 1 else F(1)
        rho[v] = up * F(rng.randint(0, 10), 10)
    g = [None] * (len(nodes) + 1)
    for m in closed:
        s = sum(rho[v] for v in nodes if (m >> idx[v]) & 1); n = bin(m).count("1")
        if g[n] is None or s > g[n]: g[n] = s
    srt = sorted(rho.values(), reverse=True)
    assert all(g[N] - g[N - 1] == srt[N - 1] for N in range(1, len(nodes) + 1))
    for l0, c1 in [(F(5), F(0)), (F(5), F(1, 3)), (F(1, 2), F(2)), (F(20), F(1, 10))]:
        f = [(g[N] + 1) / (l0 + c1 * N) for N in range(len(nodes) + 1)]
        for N in range(len(nodes)):
            assert (f[N + 1] >= f[N]) == (srt[N] >= f[N] * c1)
        ups = [f[N + 1] >= f[N] for N in range(len(nodes))]
        stop = ups.index(False) if False in ups else len(nodes)
        assert f[stop] == max(f), (f, stop)                      # greedy stop is a maximizer
        # unimodal: once strictly decreasing, never strictly increases again
        dec = False
        for N in range(len(nodes)):
            if f[N + 1] < f[N]: dec = True
            assert not (dec and f[N + 1] > f[N])
        done += 1
print("HOLDS on", done, "instances (increments, iff, unimodality, greedy stop = argmax)")
