#!/usr/bin/env python3
"""Check, arXiv 2506.03700 appendix Lemma: "For any E^(i) in R^{|V| x d} there exists T^(i) in R^{d x d} with
E^(i) = E* T^(i)".  Paper's setting: d << |V|, E* of rank d (its table: rank = hidden size).  Exact Fractions.
(1) minimal instance |V|=2, d=1; (2) |V|=3, d=2; (3) the proof's projector P = E*(E*^T E*)^-1 E*^T applied to E^(i);
(4) random integer instances: solvable iff every column of E^(i) lies in col(E*)."""
from fractions import Fraction as F
import random
random.seed(3700)
def mm(A, B): return [[sum(a * b for a, b in zip(r, c)) for c in zip(*B)] for r in A]
def tr(A): return [list(c) for c in zip(*A)]
def rank(A):
    A = [[F(x) for x in r] for r in A]; rk = 0
    for c in range(len(A[0])):
        p = next((i for i in range(rk, len(A)) if A[i][c] != 0), None)
        if p is None: continue
        A[rk], A[p] = A[p], A[rk]
        for i in range(len(A)):
            if i != rk and A[i][c] != 0:
                f = A[i][c] / A[rk][c]; A[i] = [x - f * y for x, y in zip(A[i], A[rk])]
        rk += 1
    return rk
def inv(A):
    n = len(A); M = [[F(x) for x in r] + [F(int(i == j)) for j in range(n)] for i, r in enumerate(A)]
    for c in range(n):
        p = next(i for i in range(c, n) if M[i][c] != 0); M[c], M[p] = M[p], M[c]
        M[c] = [x / M[c][c] for x in M[c]]
        for i in range(n):
            if i != c: M[i] = [x - M[i][c] * y for x, y in zip(M[i], M[c])]
    return [r[n:] for r in M]
def solvable(Es, E):  # exists T with E = Es T  <=>  rank[Es | E] == rank Es
    return rank([a + b for a, b in zip(Es, E)]) == rank(Es)
def proj(Es): return mm(mm(Es, inv(mm(tr(Es), Es))), tr(Es))
Es, E = [[1], [0]], [[0], [1]]
print("(1) |V|=2,d=1: rank E* =", rank(Es), " exists T:", solvable(Es, E), " P E =", mm(proj(Es), E), " (E =", E, ")")
Es, E = [[1, 0], [0, 1], [0, 0]], [[1, 0], [0, 1], [1, 1]]
print("(2) |V|=3,d=2: rank E* =", rank(Es), " rank E =", rank(E), " exists T:", solvable(Es, E),
      " P E == E:", mm(proj(Es), E) == [[F(x) for x in r] for r in E])
n = ok = 0
for _ in range(3000):
    V = random.randint(2, 6); d = random.randint(1, V - 1)
    Es = [[random.randint(-3, 3) for _ in range(d)] for _ in range(V)]
    if rank(Es) < d: continue
    E = [[random.randint(-3, 3) for _ in range(d)] for _ in range(V)]
    n += 1; s = solvable(Es, E); ok += s
    assert s == (mm(proj(Es), E) == [[F(x) for x in r] for r in E])
print(f"(3) random full-column-rank E* with d<|V|: {n} instances, factorisation exists in {ok}; P E = E iff it exists")
n = 0
for _ in range(500):  # the true statement: d = |V| (square, invertible) or col(E) inside col(E*)
    V = random.randint(2, 5); d = random.randint(1, V)
    Es = [[random.randint(-3, 3) for _ in range(d)] for _ in range(V)]
    if rank(Es) < d: continue
    T = [[random.randint(-3, 3) for _ in range(d)] for _ in range(d)]
    assert solvable(Es, mm(Es, T)); n += 1
print(f"(4) E = E* T by construction: {n} instances, all solvable (image of T -> E* T has dimension d*d < |V|*d)")
