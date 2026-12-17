#!/usr/bin/env python3
"""Check, arXiv 2608.24411v1 (ResiSpec) Theorem "Universal Exactness of ResiSpec" (thm:exactness, App. A.1):
for a candidate x ~ q and a proxy distribution k with Local Alignment k(x) = q(x) at the sampled candidate, accepting
with min(1, p(x)/k(x)) and otherwise sampling from p_res = (p - min(p,k))/(1 - beta), beta = sum min(p,k), gives an
output with marginal exactly p.

Exact rationals.  The proxy is built after the candidate is seen (Algorithm 1: K <- GetProxy(R, Q, x_i)), so it is a
family k_x, one per sampled candidate, each with k_x(x) = q(x).
 S: statement level - any family of proxy distributions with local alignment (explicit instance).
 G: the paper's own construction, Algorithm 1 with GetProxy (Z = q(x0) - p(x0); r_i = min(Z q_i, p_i), i != x0;
    the clipped mass Delta is redistributed into the remaining capacity p - r; residual = r / Z), for N = 1, 2, 3
    candidates, under two redistribution rules (proportional to capacity; fill in index order).  The slack s does not
    enter the output law (it sits where r = 0)."""
from fractions import Fraction as F
import random

def out_single(p, q, kfam):
    n = len(p); out = [min(p[y], q[y]) for y in range(n)]            # accept: q(x) min(1, p(x)/k_x(x)), k_x(x) = q(x)
    for x in range(n):
        rej = q[x] - min(p[x], q[x])
        if rej == 0: continue
        k = kfam[x]; assert sum(k) == 1 and all(v >= 0 for v in k) and k[x] == q[x]      # hypotheses of the theorem
        res = [p[y] - min(p[y], k[y]) for y in range(n)]; beta = sum(min(p[y], k[y]) for y in range(n))
        assert sum(res) == 1 - beta and beta < 1
        for y in range(n): out[y] += rej * res[y] / (1 - beta)
    assert sum(out) == 1
    return out
tv = lambda a, b: sum(abs(x - y) for x, y in zip(a, b)) / 2

# S: explicit instance
p = [F(1, 5), F(2, 5), F(2, 5)]; q = [F(3, 5), F(1, 5), F(1, 5)]
kfam = {0: [F(3, 5), F(2, 5), F(0)], 1: q, 2: q}                    # only candidate 0 can be rejected
o = out_single(p, q, kfam)
print("S instance: p", p, " q", q, " k_0", kfam[0]); print("   output", o, " TV to p =", tv(o, p)); assert o == [F(1, 5), F(1, 5), F(3, 5)]
# the proof's Step 2 writes P(reject) = 1 - sum_x min(p(x), k(x)); the true value is 1 - sum_x min(p(x), q(x))
# the proof's Eq. acc_path writes the acceptance mass at every token x' as min(p(x'), k(x')) for ONE k; the true mass is
# min(p(x'), q(x')), because each candidate is tested against its own proxy:
print("   acceptance mass at token 1: true", min(p[1], q[1]), " proof's min(p, k_0) =", min(p[1], kfam[0][1]))
# with k_x = q for every x (standard speculative sampling) the output is exact
assert out_single(p, q, {x: q for x in range(3)}) == p

# G: Algorithm 1 with GetProxy
def get_r(R, Q, x0, rule):
    n = len(R); Z = Q[x0] - R[x0]; assert Z > 0
    r = [min(Z * Q[i], R[i]) if i != x0 else F(0) for i in range(n)]; D = Z - sum(r); assert D >= 0
    cap = [R[i] - r[i] if i != x0 else F(0) for i in range(n)]; assert sum(cap) >= D
    if D > 0:
        if rule == "prop":
            r = [r[i] + D * cap[i] / sum(cap) for i in range(n)]
        else:
            for i in range(n):
                a = min(cap[i], D); r[i] += a; D -= a
    assert sum(r) == Z and all(0 <= r[i] <= R[i] for i in range(n))
    return [x / Z for x in r]                                         # norm(max(R - K, 0)) = r / Z
def out_alg(R, Q, N, rule):
    n = len(R)
    if N == 0: return list(R)
    out = [F(0)] * n
    for x in range(n):
        acc = min(F(1), R[x] / Q[x]); out[x] += Q[x] * acc
        if acc < 1:
            sub = out_alg(get_r(R, Q, x, rule), Q, N - 1, rule)
            for y in range(n): out[y] += Q[x] * (1 - acc) * sub[y]
    return out
p = [F(1, 5), F(7, 10), F(1, 10)]; q = [F(3, 5), F(1, 5), F(1, 5)]
for rule in ("prop", "fill"):
    for N in (1, 2, 3):
        o = out_alg(p, q, N, rule); print(f"G instance, rule={rule}, N={N}: output {[str(v) for v in o]}  TV = {tv(o, p)}"); assert o != p
rng = random.Random(24411); cnt = {}
def rd(n):
    w = [rng.randint(1, 9) for _ in range(n)]; return [F(x, sum(w)) for x in w]
for _ in range(1000):
    n = rng.randint(2, 5); p, q = rd(n), rd(n)
    for rule in ("prop", "fill"):
        for N in (1, 2):
            key = (rule, N); c = cnt.setdefault(key, [0, 0, F(0)]); t = tv(out_alg(p, q, N, rule), p); c[0] += 1; c[1] += t > 0; c[2] = max(c[2], t)
for k, v in sorted(cnt.items()): print(f"G random full-support: rule={k[0]} N={k[1]}: lossy on {v[1]}/{v[0]}, worst TV {float(v[2]):.4f}")
