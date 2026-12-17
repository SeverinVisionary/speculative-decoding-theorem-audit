#!/usr/bin/env python3
"""Check, arXiv 2608.01651v2 (Twig) Theorem 1: sequential tree execution of the gated delta rule equals
O = D_P Q S_pre + C (I+G)^{-1} D_beta (V - D_P K S_pre), with G = D_beta D_P [(K K^T) o M^-] D_P^{-1},
C = D_P [(Q K^T) o M^+] D_P^{-1}.  Exact rationals on random trees (nodes indexed parent before child, gamma_i > 0,
beta_i arbitrary incl. 0 and negative).  Also Lemma 3: G^{d+1} = 0."""
from fractions import Fraction as F
import random
rng = random.Random(1651)
R = lambda: F(rng.randint(-5, 5), rng.randint(1, 4))
def mm(A, B): return [[sum(a * b for a, b in zip(r, c)) for c in zip(*B)] for r in A]
def T_(A): return [list(c) for c in zip(*A)]
for trial in range(600):
    T = rng.randint(1, 7); dk, dv = rng.randint(1, 3), rng.randint(1, 3)
    par = [0] + [rng.randint(0, i) for i in range(1, T)]            # par[i] in 0..i (0 = committed prefix), node ids 1..T
    par = [0] + par                                                  # 1-based
    Spre = [[R() for _ in range(dv)] for _ in range(dk)]
    Q = [None] + [[R() for _ in range(dk)] for _ in range(T)]; K = [None] + [[R() for _ in range(dk)] for _ in range(T)]
    V = [None] + [[R() for _ in range(dv)] for _ in range(T)]
    beta = [None] + [R() for _ in range(T)]; gam = [None] + [F(rng.randint(1, 5), rng.randint(1, 4)) for _ in range(T)]
    # sequential rule
    S = {0: Spre}; O = []
    for i in range(1, T + 1):
        St = [[gam[i] * x for x in row] for row in S[par[i]]]
        Stk = [sum(St[a][b] * K[i][a] for a in range(dk)) for b in range(dv)]
        u = [beta[i] * (V[i][b] - Stk[b]) for b in range(dv)]
        Si = [[St[a][b] + K[i][a] * u[b] for b in range(dv)] for a in range(dk)]
        S[i] = Si; O.append([sum(Si[a][b] * Q[i][a] for a in range(dk)) for b in range(dv)])
    # closed form
    anc = {0: []}
    for i in range(1, T + 1): anc[i] = anc[par[i]] + ([par[i]] if par[i] else [])
    P = [None] + [None] * T
    for i in range(1, T + 1):
        p = gam[i]
        for r in anc[i]: p *= gam[r]
        P[i] = p
    dot = lambda x, y: sum(a * b for a, b in zip(x, y))
    G = [[(beta[i] * P[i] * dot(K[i], K[j]) / P[j]) if j in anc[i] else F(0) for j in range(1, T + 1)] for i in range(1, T + 1)]
    C = [[(P[i] * dot(Q[i], K[j]) / P[j]) if (j in anc[i] or j == i) else F(0) for j in range(1, T + 1)] for i in range(1, T + 1)]
    KS = mm([K[i] for i in range(1, T + 1)], Spre); QS = mm([Q[i] for i in range(1, T + 1)], Spre)
    Rm = [[beta[i] * (V[i][b] - P[i] * KS[i - 1][b]) for b in range(dv)] for i in range(1, T + 1)]
    U = []                                                           # (I+G) U = R, forward substitution
    for i in range(T):
        U.append([Rm[i][b] - sum(G[i][j] * U[j][b] for j in range(i)) for b in range(dv)])
    CU = mm(C, U)
    Ocf = [[P[i + 1] * QS[i][b] + CU[i][b] for b in range(dv)] for i in range(T)]
    assert Ocf == O, trial
    d = max(len(anc[i]) for i in range(1, T + 1)); Gp = [[F(int(a == b)) for b in range(T)] for a in range(T)]
    for _ in range(d + 1): Gp = mm(Gp, G)
    assert all(x == 0 for row in Gp for x in row)
print("600 random trees: closed form == sequential execution exactly; G^(d+1) = 0")
