#!/usr/bin/env python3
"""Check, arXiv 2411.05289v1 (SpecHub) Theorem 1 (Equivalence of LP to OTM): the optimum of the simplified LP over
variables pi(x_1:k, x_i) equals the optimal membership-cost transport C(pi*) between Q (joint draft law on V^k) and p.
Float LP (scipy HiGHS), so this supports HOLDS only; instances: the paper's example and random p, with Q = q^k and with
arbitrary joint Q, |V| in 2..4, k in 2..3."""
import itertools, random
import numpy as np
from scipy.optimize import linprog
rng = random.Random(5289)
def rd(n, zeros=False):
    w = [rng.randint(0 if zeros else 1, 9) for _ in range(n)]
    if sum(w) == 0: w[0] = 1
    return np.array(w, float) / sum(w)
def solve(p, Q, n, k):
    drafts = list(itertools.product(range(n), repeat=k))
    # simplified LP: variables (d, i)
    var = [(d, i) for d in drafts for i in range(k)]
    A, b = [], []
    for d in drafts:
        A.append([1.0 if v[0] == d else 0.0 for v in var]); b.append(Q[d])
    for y in range(n):
        A.append([1.0 if v[0][v[1]] == y else 0.0 for v in var]); b.append(p[y])
    r = linprog(-np.ones(len(var)), A_ub=np.array(A), b_ub=np.array(b), bounds=(0, None), method="highs")
    lp = 1 + r.fun
    # OTM: variables (d, y), equality marginals, cost 1[y not in d]
    var2 = [(d, y) for d in drafts for y in range(n)]
    c = np.array([0.0 if y in d else 1.0 for d, y in var2])
    Ae, be = [], []
    for d in drafts:
        Ae.append([1.0 if v[0] == d else 0.0 for v in var2]); be.append(Q[d])
    for y in range(n):
        Ae.append([1.0 if v[1] == y else 0.0 for v in var2]); be.append(p[y])
    r2 = linprog(c, A_eq=np.array(Ae), b_eq=np.array(be), bounds=(0, None), method="highs")
    return lp, r2.fun
worst = 0.0; N = 0
q = np.array([0.5, 0.3, 0.2]); p = np.array([0.1, 0.6, 0.3]); Q = {d: q[d[0]] * q[d[1]] for d in itertools.product(range(3), repeat=2)}
lp, ot = solve(p, Q, 3, 2); print("paper example: LP", round(lp, 6), " OTM", round(ot, 6)); worst = max(worst, abs(lp - ot))
for _ in range(400):
    n, k = rng.choice([(2, 2), (3, 2), (4, 2), (2, 3), (3, 3)]); p = rd(n, zeros=True)
    drafts = list(itertools.product(range(n), repeat=k))
    if rng.random() < 0.5:
        q = rd(n, zeros=True); Q = {d: float(np.prod([q[x] for x in d])) for d in drafts}
    else:
        w = rd(len(drafts), zeros=True); Q = {d: w[i] for i, d in enumerate(drafts)}
    lp, ot = solve(p, Q, n, k); worst = max(worst, abs(lp - ot)); N += 1
print("random instances:", N, " max |LP - OTM| =", worst); assert worst < 1e-7
