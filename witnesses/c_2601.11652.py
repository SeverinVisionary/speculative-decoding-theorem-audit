#!/usr/bin/env python3
"""Check, arXiv 2601.11652 Thm 1 (Monotonicity of WDT): FP_theta'(r) <= FP_theta(r) for all r in 1..K_max
=> E[W_theta'] <= E[W_theta].  Appendix formalisation: A_i acceptance indicators, R = first i with A_i = 0
(K_max+1 if none), L = R-1, Zhat_i in {0,1}, K_theta = length of the initial run of ones of Zhat, W = (K-L)^+,
FP_theta(r) = Pr(Zhat_r = 1 | R = r); same data-generating process for both predictors.  Exact Fractions.
Predictors are given as conditional laws of (Zhat_1..Zhat_Kmax) given R."""
from fractions import Fraction as F
import itertools
KMAX = 3
def stats(PR, law):
    """PR[r]: Pr(R=r), r=1..KMAX+1; law(r) -> dict {zhat tuple: prob}.  Returns E[W], FP(r), the proof's bound."""
    EW = F(0); FP = {}; bound = F(0)
    for r, pr in PR.items():
        d = law(r); assert sum(d.values()) == 1
        for z, p in d.items():
            K = next((i for i, v in enumerate(z) if v == 0), KMAX)
            EW += pr * p * max(K - (r - 1), 0)
        if r <= KMAX:
            FP[r] = sum(p for z, p in d.items() if z[r - 1] == 1)
            bound += (KMAX - r + 1) * pr * FP[r]
    return EW, FP, bound
def show(name, PR, lawA, lawB):
    EA, FA, BA = stats(PR, lawA); EB, FB, BB = stats(PR, lawB)
    assert all(FB[r] <= FA[r] for r in FA)
    print(f"{name}\n  theta : FP = {[str(FA[r]) for r in sorted(FA)]}  E[W] = {EA}  proof's upper bound = {BA}")
    print(f"  theta': FP = {[str(FB[r]) for r in sorted(FB)]}  E[W] = {EB}  proof's upper bound = {BB}")
    print(f"  FP' <= FP at every r: True;  E[W'] <= E[W]: {EB <= EA};  bound' <= bound: {BB <= BA};"
          f"  E[W] <= bound: {EA <= BA and EB <= BB}")
    return EB > EA
PR = {r: F(1, 4) for r in range(1, KMAX + 2)}
# (a) theta: right before R, a false alarm at R w.p. 1/2, then stops.  theta': all-ones w.p. 2/5, else stops at once.
def thA(r):
    z0 = tuple(1 if i < r else 0 for i in range(1, KMAX + 1))
    if r > KMAX: return {z0: F(1)}
    z1 = tuple(1 if i <= r else 0 for i in range(1, KMAX + 1))
    return {z0: F(1, 2), z1: F(1, 2)}
thB = lambda r: {(1, 1, 1): F(2, 5), (0, 0, 0): F(3, 5)}
v1 = show("(a) R uniform on {1,2,3,4}", PR, thA, thB)
# (b) both predictors independent of A: theta i.i.d. Bernoulli(1/2) per position; theta' all-ones w.p. 2/5.
def iid(r): return {z: F(1, 8) for z in itertools.product((0, 1), repeat=KMAX)}
v2 = show("(b) predictors independent of the acceptances", PR, iid, thB)
# (d) a sufficient condition that does hold: pointwise coupling Zhat'_i <= Zhat_i  =>  W' <= W surely.
import random; random.seed(11652); n = 0
for _ in range(20000):
    z = [random.randint(0, 1) for _ in range(KMAX)]; zp = [v & random.randint(0, 1) for v in z]; r = random.randint(1, 4)
    K = lambda x: next((i for i, v in enumerate(x) if v == 0), KMAX)
    assert max(K(zp) - r + 1, 0) <= max(K(z) - r + 1, 0); n += 1
print(f"(d) coupled predictors Zhat' <= Zhat pointwise: {n} draws, W' <= W in all")
print("counterexamples to the theorem as formalised:", v1, v2)
