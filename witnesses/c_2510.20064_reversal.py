"""2510.20064 Thm 3: the estimator can rank two drafters in the wrong order (exact).

Target paths 00, 01, 10, 11 with probabilities (5, 3, 1, 7)/16. Standard single-draft SD, K = 2, V = {0, 1}.
Drafters are deterministic: both propose 0 first; A proposes 0 second, B proposes 1 second (whatever the prefix).
gamma_k = 1 - TV(p(.|prefix), q(.|prefix)) = p(proposed token | prefix) for a deterministic drafter.
Estimator (paper, with gamma_{K+1} = 0): sum_k k (1 - gamma_k) prod_{j<k} gamma_j, gammas evaluated on x ~ p.
Truth (same convention: 1 + number of accepted tokens): exact enumeration of the SD procedure.
"""
from fractions import Fraction as F

P = {(0, 0): F(5, 16), (0, 1): F(3, 16), (1, 0): F(1, 16), (1, 1): F(7, 16)}
assert sum(P.values()) == 1
p1 = {a: P[(a, 0)] + P[(a, 1)] for a in (0, 1)}
p2 = {a: {b: P[(a, b)] / p1[a] for b in (0, 1)} for a in (0, 1)}


def estimator(second):
    """E over x ~ p of 1(1-g1) + 2 g1 (1-g2) + 3 g1 g2, g2 evaluated at the realized first token."""
    g1 = p1[0]  # both drafters propose 0 first
    tot = F(0)
    for a in (0, 1):
        g2 = p2[a][second]
        tot += p1[a] * (1 * (1 - g1) + 2 * g1 * (1 - g2) + 3 * g1 * g2)
    return tot


def truth(second):
    """1 + E[# accepted]: first draft 0 accepted w.p. p(0); then the second draft w.p. p(second | 0)."""
    acc1 = p1[0]
    acc2 = acc1 * p2[0][second]
    return 1 + acc1 + acc2


eA, eB, tA, tB = estimator(0), estimator(1), truth(0), truth(1)
print("estimator A, B:", eA, eB)
print("truth     A, B:", tA, tB)
assert (eA, eB) == (F(27, 16), F(29, 16))
assert (tA, tB) == (F(29, 16), F(27, 16))
assert tA > tB and eA < eB  # the estimator prefers the worse drafter
print("OK: ranking reversed")
