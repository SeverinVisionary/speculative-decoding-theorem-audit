#!/usr/bin/env python3
"""Check, arXiv 2601.09212v1 (annealed relaxation of SD, AAAI 2026) Theorem 2 (thm:t_tvbd):
(i) E[tau+1] = 1 + sum_i sum_{x_1:i} Q(x_1:i) prod_j f_j;  (ii) TV(P^hat, P) <= the displayed bound, for general acceptance
functions f_i in [0,1] and resampling kernels G_i;  (iii) G* = Norm([P - Q f]_+) minimises the bound given f.
Exact enumeration of one relaxed-SD round with the virtual extension to length L+1.  f_i are arbitrary values in [0,1]
(not required to dominate min(1,P/Q), since the theorem states no such restriction)."""
from fractions import Fraction as F
import itertools, random
rng = random.Random(9212)
def rdist(n, zeros=False):
    w = [rng.randint(0 if zeros else 1, 6) for _ in range(n)]
    if sum(w) == 0: w[0] = 1
    return [F(x, sum(w)) for x in w]
def instance(n, L):
    X = range(n); P, Q, f, G = {}, {}, {}, {}
    for i in range(L + 1):
        for pre in itertools.product(X, repeat=i):
            P[pre] = rdist(n); Q[pre] = rdist(n); G[pre] = rdist(n, zeros=True)
            for x in X: f[pre + (x,)] = F(rng.randint(0, 6), 6)
    return P, Q, f, G
def analyse(n, L, P, Q, f, G):
    X = range(n)
    def reach(pre):                                   # Q(pre) * prod f along pre
        r = F(1)
        for i in range(len(pre)): r *= Q[pre[:i]][pre[i]] * f[pre[:i + 1]]
        return r
    def Ptail(seq, start):                            # P(seq[start:] | seq[:start])
        r = F(1)
        for i in range(start, len(seq)): r *= P[seq[:i]][seq[i]]
        return r
    Phat = {}
    for seq in itertools.product(X, repeat=L + 1):
        tot = reach(seq[:L]) * P[seq[:L]][seq[L]]
        for j in range(L):                            # rejection at position j+1
            pre = seq[:j]; m = sum(Q[pre][x] * (1 - f[pre + (x,)]) for x in X)
            tot += reach(pre) * m * G[pre][seq[j]] * Ptail(seq, j + 1)
        Phat[seq] = tot
    assert sum(Phat.values()) == 1
    tv = sum(abs(Phat[s] - Ptail(s, 0)) for s in Phat) / 2
    def bound(Gk):
        b = F(0)
        for i in range(L):
            for pre in itertools.product(X, repeat=i):
                m = sum(Q[pre][x] * (1 - f[pre + (x,)]) for x in X)
                b += reach(pre) * sum(abs(Q[pre][x] * f[pre + (x,)] - P[pre][x] + Gk[pre][x] * m) for x in X)
        return b / 2
    Etau = sum(reach(pre) for i in range(1, L + 1) for pre in itertools.product(X, repeat=i))
    # direct E[tau]: P(tau >= i) summed, computed from the algorithm's event probabilities
    direct = F(0)
    for j in range(L + 1):                            # tau = j
        for pre in itertools.product(X, repeat=j):
            pj = reach(pre) * (sum(Q[pre][x] * (1 - f[pre + (x,)]) for x in X) if j < L else 1)
            direct += j * pj
    Gs = {}
    for pre in G:
        a = [max(F(0), P[pre][x] - Q[pre][x] * f[pre + (x,)]) for x in X] if len(pre) < L else None
        Gs[pre] = ([x / sum(a) for x in a] if a and sum(a) > 0 else G[pre])
    return tv, bound(G), bound(Gs), Etau, direct, bound, Gs
n_inst = viol = 0
for _ in range(1500):
    n, L = rng.choice([(2, 1), (2, 2), (3, 1), (3, 2), (2, 3)])
    P, Q, f, G = instance(n, L)
    tv, b, bstar, Etau, direct, bound, Gs = analyse(n, L, P, Q, f, G); n_inst += 1
    assert Etau == direct                                      # (i)
    assert tv <= b                                             # (ii) for the arbitrary G
    tvs = analyse(n, L, P, Q, f, Gs)[0]; assert tvs <= bstar    # (ii) at G*
    assert bstar <= b                                          # (iii) vs the random G
    for _ in range(4):                                         # (iii) vs vertex / random kernels
        G2 = {pre: rdist(n, zeros=True) for pre in G}; assert bstar <= bound(G2)
print("instances:", n_inst, "- (i) identity exact, (ii) bound holds, (iii) G* never beaten by 5 alternative kernels each")
