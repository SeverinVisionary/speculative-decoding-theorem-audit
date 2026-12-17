#!/usr/bin/env python3
"""Check, arXiv 2605.18817v2 (Multi-Token Residual Prediction) Proposition 1 (One-step contraction):
"If the backbone f is kappa-Lipschitz with respect to its input embeddings, then for any masked position i not in R_t:
   D_TV(pi_{t-1}^i, pi_t^i) <= kappa * (|R_t|/L) * max_{j in R_t} ||e_{v_j} - e_[MASK]||_2."
(Proof: Lipschitz in Frobenius norm on the embedding matrix.)

Counterexample family (any L >= 5).  Embedding dimension 1, vocabulary {0,1} plus [MASK]; e_[MASK] = 0, e_0 = e_1 = D.
Backbone f: R^{L x 1} -> R^{L x 2}:  row i of the logits is (c * E_j, 0) for one fixed pair i != j, every other row is 0.
f is linear and ||f(E) - f(E')||_F = c |E_j - E'_j| <= c ||E - E'||_F, so f is kappa-Lipschitz with kappa = c in the
Frobenius norm (and in every other norm pairing that does not divide by L).  Step t reveals R_t = {j}; i stays masked.
Before: logits_i = (0, 0)  -> pi = (1/2, 1/2).  After: logits_i = (c D, 0).  Choose c D = ln 3 -> pi = (3/4, 1/4).
So D_TV = 1/4 exactly, while the claimed bound is kappa * (1/L) * D = ln(3)/L < (11/10)/L.
ln 3 < 11/10 is certified with rationals: exp(11/10) > sum_{k<=6} (11/10)^k/k! > 3."""
from fractions import Fraction as F
import math, random
# certified ln 3 < 11/10
x = F(11, 10); partial = sum(x**k / math.factorial(k) for k in range(7)); assert partial > 3
tv = abs(F(3, 4) - F(1, 2))                      # exact: softmax((ln 3, 0)) = (3/4, 1/4)
assert F(3, 4) / F(1, 4) == 3                    # odds 3 <=> logit gap ln 3
for L in (5, 8, 16, 32, 512, 4096):
    bound_upper = F(11, 10) / L                  # strict upper estimate of kappa * |R|/L * max||e_v - e_mask||
    assert tv > bound_upper
    print(f"L={L:5d}: D_TV = {tv}  >  claimed bound < {bound_upper} = {float(bound_upper):.5f}   (ratio > {float(tv/bound_upper):.1f})")
# Lipschitz constant of f, checked on random rational perturbations (squared norms, exact), c = 1
rng = random.Random(18817); L, i, j = 16, 3, 7
for _ in range(2000):
    E = [F(rng.randint(-9, 9), rng.randint(1, 9)) for _ in range(L)]; E2 = [F(rng.randint(-9, 9), rng.randint(1, 9)) for _ in range(L)]
    out = (E[j] - E2[j]) ** 2; inp = sum((a - b) ** 2 for a, b in zip(E, E2)); assert out <= inp
print("f is 1-Lipschitz (Frobenius -> Frobenius) on 2000 random pairs; equality when only E_j differs")
# corrected statement (support only, floats): D_TV <= (kappa/2) * sqrt(|R|) * max||e_v - e_mask||, i.e. without 1/L.
# It rests on TV(softmax(a), softmax(b)) <= ||a-b||_2 / 2; float search for a violation:
worst = 0.0
for _ in range(20000):
    V = rng.randint(2, 6); a = [rng.uniform(-4, 4) for _ in range(V)]; b = [rng.uniform(-4, 4) for _ in range(V)]
    sm = lambda z: [math.exp(v - max(z)) / sum(math.exp(u - max(z)) for u in z) for v in z]
    t = sum(abs(p - q) for p, q in zip(sm(a), sm(b))) / 2; n2 = math.sqrt(sum((p - q) ** 2 for p, q in zip(a, b)))
    worst = max(worst, t / (n2 / 2))
print(f"corrected bound: max TV / (||dlogits||_2 / 2) over 20000 float pairs = {worst:.4f} (<= 1 expected); on the instance: 1/4 <= ln(3)/2")
assert worst <= 1 + 1e-9
