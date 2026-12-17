#!/usr/bin/env python3
"""Check, arXiv 2510.20064v2 Thm 3 (thm:unbiased_len_estimate), standard token-by-token speculative decoding
(paper Sec. 2.2), depth K. gamma_k as the paper defines and instantiates it: 1 - TV(p(.|prefix), q(.|prefix)) at the
realized target prefix (Sec. 3.2).  Estimator  sum_{k=1}^{K+1} k (1-gamma_k) prod_{j<k} gamma_j,  gamma_{K+1} = 0,
averaged over x_{t+1:t+K} ~ p, against the exact law of the speculative-decoding run.  Exact Fractions."""
import itertools, random
from fractions import Fraction as F
def run(p, q, V, K):
    """p, q: dict prefix-tuple -> list of V Fractions. Returns (E[estimator], E[#accepted], E[corrected estimator])."""
    gam = lambda pre: sum(min(p[pre][v], q[pre][v]) for v in range(V))          # 1 - TV = P(accept | prefix)
    a = lambda pre, x: min(F(1), q[pre][x] / p[pre][x])                           # P(accept | prefix, output token = x)
    est = cor = F(0)
    for xs in itertools.product(range(V), repeat=K):
        w = F(1)
        for k in range(K): w *= p[xs[:k]][xs[k]]
        if w == 0: continue
        g = [gam(xs[:k]) for k in range(K)] + [F(0)]
        b = [a(xs[:k], xs[k]) for k in range(K)] + [F(0)]
        e = c = F(0); pg = pb = F(1)
        for k in range(1, K + 2):
            e += k * (1 - g[k - 1]) * pg; pg *= g[k - 1]
            c += k * (1 - b[k - 1]) * pb; pb *= b[k - 1]
        est += w * e; cor += w * c
    # exact run: accepted draft prefix d_1..d_m has probability prod min(p,q)(d_j | d_<j)
    acc = F(0)
    def rec(pre, pr):
        nonlocal acc
        if len(pre) == K or pr == 0: return
        for v in range(V):
            m = pr * min(p[pre][v], q[pre][v])
            acc += m                      # P(first len(pre)+1 tokens accepted, ending in v)
            rec(pre + (v,), m)
    rec((), F(1))
    return est, acc, cor
def show(name, p, q, V, K):
    est, acc, cor = run(p, q, V, K)
    print(f"{name}: E[estimator]={est}  E[#accepted]={acc}  E[#accepted]+1={acc+1}  corrected estimator={cor}")
    return est, acc, cor
h = F(1, 2)
# Instance A (K=2, V=2): p uniform at every prefix; q = (1,0) at the root; q = p after token 0; q = (1,0) after token 1.
pA = {(): [h, h], (0,): [h, h], (1,): [h, h]}
qA = {(): [F(1), F(0)], (0,): [h, h], (1,): [F(1), F(0)]}
eA = show("A", pA, qA, 2, 2); assert eA[0] not in (eA[1], eA[1] + 1) and eA[2] == eA[1] + 1
# Instance B (full support everywhere)
pB = {(): [h, h], (0,): [F(1,5), F(4,5)], (1,): [F(1,5), F(4,5)]}
qB = {(): [F(9,10), F(1,10)], (0,): [F(1,5), F(4,5)], (1,): [F(4,5), F(1,5)]}
eB = show("B", pB, qB, 2, 2); assert eB[0] not in (eB[1], eB[1] + 1) and eB[2] == eB[1] + 1
# Seeded random search: how often does the stated identity hold (either counting convention)? corrected always?
rng = random.Random(20261119); bad = tot = 0
for _ in range(2000):
    V, K = rng.choice([2, 3]), rng.choice([2, 3])
    def rd():
        w = [rng.randint(1, 9) for _ in range(V)]; return [F(x, sum(w)) for x in w]
    pre = [t for k in range(K) for t in itertools.product(range(V), repeat=k)]
    p = {t: rd() for t in pre}; q = {t: rd() for t in pre}
    est, acc, cor = run(p, q, V, K); tot += 1
    assert cor == acc + 1
    bad += est not in (acc, acc + 1)
print(f"random full-support instances: stated identity violated on {bad}/{tot}; corrected estimator exact on {tot}/{tot}")
# control: K=1 (no prefix dependence) the stated identity holds with the +1 convention
est, acc, cor = run({(): [h, h]}, {(): [F(9,10), F(1,10)]}, 2, 1); assert est == acc + 1; print("control K=1 holds:", est, acc + 1)
