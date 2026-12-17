#!/usr/bin/env python3
"""Check, arXiv 2512.21323v2 (Parallel Token Prediction) Theorem 1: the future token t_k is a deterministic
function f_P of the context and uniforms u_i..u_k (inverse-CDF ancestral sampling).  The function exists by recursion;
the script checks the part with content: pushing i.i.d. uniforms through f_P gives exactly the autoregressive joint law.
Exact: the set of (u_1..u_n) mapped to a token string is a box whose volume equals prod_j P(t_j | t_<j)."""
from fractions import Fraction as F
import itertools, random
rng = random.Random(21323)
for _ in range(400):
    V, n = rng.randint(2, 4), rng.randint(1, 4); P = {}
    def cond(pre):
        if pre not in P:
            w = [rng.randint(0, 5) for _ in range(V)]
            if sum(w) == 0: w[0] = 1
            P[pre] = [F(x, sum(w)) for x in w]
        return P[pre]
    def pick(u, d):                                   # min{ j : F_j > u }
        c = F(0)
        for j, x in enumerate(d):
            c += x
            if c > u: return j
    tot = F(0)
    for s in itertools.product(range(V), repeat=n):
        vol = F(1); pre = ()
        for t in s:
            d = cond(pre); lo = sum(d[:t]); hi = lo + d[t]; vol *= hi - lo
            if hi > lo:                               # a point strictly inside the interval maps to t, endpoints behave as Pick says
                assert pick((lo + hi) / 2, d) == t and pick(lo, d) == t and (hi == 1 or pick(hi, d) != t)
            pre += (t,)
        joint = F(1); pre = ()
        for t in s: joint *= cond(pre)[t]; pre += (t,)
        assert vol == joint; tot += vol
    assert tot == 1
print("400 random conditional tables: the uniform-to-token map reproduces the autoregressive joint law exactly")
