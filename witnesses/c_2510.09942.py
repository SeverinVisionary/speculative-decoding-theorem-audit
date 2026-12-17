#!/usr/bin/env python3
"""Check, arXiv 2510.09942v1 (conformal sparsification for edge-cloud SD) Theorem 1:
  E[N_rej] <= sum_n E_{prefix~p}[TV(q_n, p_n)] + sum_n (alpha_n + K_n/(4 l_n)).
With drafts drawn from the sparsified-quantised q^ and the lossless accept/resample rule on q^, prefixes follow p and a
tested position is rejected with probability TV(q^_n, p_n); bonus positions are never rejected.  So the theorem follows
from, per prefix, TV(q^, p) <= TV(q, p) + dropped mass + K/(4 l).  This script checks that per-prefix inequality exactly
with the paper's Algorithm 2 (top-K, renormalise, round to the lattice with the largest-remainder correction), and the
cited lattice bound TV(q-bar, q^) <= K/(4 l) on its own; then the full statement on two-token instances (L = T = 2)."""
from fractions import Fraction as F
import random, math, itertools
rng = random.Random(9942)
def rd(n):
    w = [rng.randint(1, 30) for _ in range(n)]; return [F(x, sum(w)) for x in w]
tv = lambda a, b: sum(abs(x - y) for x, y in zip(a, b)) / 2
def sqs(q, K, l):
    idx = sorted(range(len(q)), key=lambda i: -q[i])[:K]; S = sum(q[i] for i in idx)
    qb = [q[i] / S for i in idx]; b = [math.floor(l * x + F(1, 2)) for x in qb]; d = sum(b) - l
    zeta = [b[i] - l * qb[i] for i in range(K)]; order = sorted(range(K), key=lambda i: zeta[i])
    if d > 0:
        for i in order[::-1][:d]: b[i] -= 1
    elif d < 0:
        for i in order[:-d]: b[i] += 1
    assert sum(b) == l and min(b) >= 0
    qh = [F(0)] * len(q); qbar = [F(0)] * len(q)
    for j, i in enumerate(idx): qh[i] = F(b[j], l); qbar[i] = qb[j]
    return qh, qbar, 1 - S
n = lat_viol = viol = 0; worst_lat = F(0)
for _ in range(20000):
    V = rng.randint(2, 7); K = rng.randint(1, V); l = rng.randint(1, 40); q, p = rd(V), rd(V)
    qh, qbar, drop = sqs(q, K, l); n += 1
    lat = tv(qbar, qh); worst_lat = max(worst_lat, lat / (F(K, 4 * l)))
    lat_viol += lat > F(K, 4 * l)
    viol += tv(qh, p) > tv(q, p) + drop + F(K, 4 * l)
print(f"per-prefix: {n} instances; lattice bound TV(qbar,qhat) <= K/(4l) violated {lat_viol} times (max ratio {float(worst_lat):.3f}); full per-prefix inequality violated {viol} times")
# full statement, T = L = 2, V = 3
full = 0
for _ in range(1500):
    V, K, l = 3, rng.randint(1, 3), rng.randint(1, 12)
    q0, p0 = rd(V), rd(V); q1 = {a: rd(V) for a in range(V)}; p1 = {a: rd(V) for a in range(V)}
    h0, _, d0 = sqs(q0, K, l); lhs = tv(h0, p0); rhs = tv(q0, p0) + d0 + F(K, 4 * l)
    for a in range(V):                                    # position 2 is tested whether position 1 was accepted or resampled (new batch); prefix law is p0
        h1, _, d1 = sqs(q1[a], K, l); lhs += p0[a] * tv(h1, p1[a]); rhs += p0[a] * (tv(q1[a], p1[a]) + d1) 
    rhs += F(K, 4 * l); full += lhs > rhs
print("two-token instances with E[N_rej] > bound:", full, "of 1500")
