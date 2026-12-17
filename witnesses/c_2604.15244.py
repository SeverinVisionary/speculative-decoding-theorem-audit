#!/usr/bin/env python3
"""Check, arXiv 2604.15244 Thm 1 (thm:tradeoff):
"Suppose correct steps satisfy Lemma 1 [Pr(accept | correct) >= 1 - eps_l - eps_g] and the incorrect steps are
 rejected with probability at least 1 - delta. Then, for any sequence of length T,
 Pr[all accepted steps are correct] >= (1 - eps_l - eps_g)^T (1 - delta)^{C_T}",  C_T = number of target calls
(= rejected steps; Lemma 2 defines E[C_T] = sum_i (1 - pi_i), pi_i = Pr(accept at step i)).
No independence across steps is assumed anywhere.  Exact Fractions.
Instance A (the second rater's, re-derived): dependent steps, C_T = 1 on every path.
Instance B (root): independent identical steps, so the failure does not rest on dependence; checked against both
readings of C_T (random, bound taken in expectation; and C_T replaced by its expectation)."""
from fractions import Fraction as F
from itertools import product
# step types: c = correct, accepted; a = incorrect, accepted; b = incorrect, rejected
corr = {"c": True, "a": False, "b": False}; acc = {"c": True, "a": True, "b": False}
def stats(paths):                      # paths: dict string -> probability
    T = len(next(iter(paths))); assert sum(paths.values()) == 1
    for i in range(T):                 # hypotheses, per step
        pc = sum(p for s, p in paths.items() if corr[s[i]]); pi = 1 - pc
        if pc: assert sum(p for s, p in paths.items() if corr[s[i]] and acc[s[i]]) / pc == 1      # eps_l = eps_g = 0
        rej_inc = sum(p for s, p in paths.items() if not corr[s[i]] and not acc[s[i]]) / pi
        assert rej_inc >= F(2, 3)                                                                   # delta = 1/3
    good = sum(p for s, p in paths.items() if all(corr[x] for x in s if acc[x]))
    CT = {s: sum(not acc[x] for x in s) for s in paths}
    ECT = sum(p * CT[s] for s, p in paths.items())
    bound_exp = sum(p * F(2, 3) ** CT[s] for s, p in paths.items())      # E[(1-delta)^{C_T}], eps = 0
    return T, good, ECT, bound_exp
A = {"cb": F(1, 4), "ab": F(1, 4), "bc": F(1, 4), "ba": F(1, 4)}
T, good, ECT, be = stats(A); print("A: Pr[all accepted correct] =", good, " C_T = 1 on every path, claimed bound =", be)
assert good == F(1, 2) and be == F(2, 3) and good < be
step = {"c": F(1, 4), "a": F(1, 4), "b": F(1, 2)}                        # P(reject | incorrect) = 2/3
B = {x + y: step[x] * step[y] for x, y in product(step, repeat=2)}
T, good, ECT, be = stats(B)
print("B (independent steps): Pr =", good, " E[(1-delta)^C_T] =", be, " (1-delta)^E[C_T] =", f"(2/3)^{ECT}")
assert good == F(9, 16) and be == F(25, 36) and ECT == 1 and good < be and good < F(2, 3)
# corrected statement: with N_inc incorrect steps on a path and conditionally independent verifier decisions,
# Pr[all accepted correct | path of correctness] = prod over incorrect steps of Pr(reject) >= (1-delta)^{N_inc}
N = {s: sum(not corr[x] for x in s) for s in B}
print("corrected (exponent = number of incorrect steps): E[(1-delta)^N_inc] =", sum(p * F(2, 3) ** 0 for p in [1]) and
      sum(step[x] * step[y] * F(2, 3) ** ((x != "c") + (y != "c")) for x, y in product(step, repeat=2)), "<= Pr =", good)
assert sum(step[x] * step[y] * F(2, 3) ** ((x != "c") + (y != "c")) for x, y in product(step, repeat=2)) <= good
