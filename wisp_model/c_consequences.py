#!/usr/bin/env python3
"""Consequence checks (2026-11-21). Exact Fractions, CPU-light.
(1) 2601.11652: waste under independent per-position predictions. Model (ours, not the paper's): given R = r,
    positions i < r are predicted 1 w.p. s (recall on accepted tokens), positions i >= r w.p. f (false-alarm rate),
    independently. K = initial run of ones, W = (K - (r-1))^+, R uniform on 1..KMAX+1.
    Then FP(r) = f at every r, so the theorem's hypothesis is f' <= f.
(2) 2508.15044: one-token family, ref = (1/2,1/2), SFT draft d = (3/4,1/4), exp(r/beta) = (1, t), normalised reading.
    TV between the sampler's output and the RLHF optimum as the reward sharpens.
"""
from fractions import Fraction as F

def waste(s, f, KMAX):
    tot = F(0)
    for r in range(1, KMAX + 2):
        if r > KMAX: continue                      # no rejection: W = 0
        pre = s ** (r - 1)                         # all accepted positions predicted 1
        # run continues through positions r..KMAX, each w.p. f; W = number of ones from r on
        ew = sum(f ** j for j in range(1, KMAX - r + 2))   # E[run length from r] = sum_j P(run >= j)
        tot += F(1, KMAX + 1) * pre * ew
    return tot

print("(1) waste, independent positions, KMAX = 8, R uniform")
for name, s, f in [("paper MLP   (recall 0.80, FPR 0.425)", F(8011, 10000), F(425, 1000)),
                   ("paper trees (recall 0.93, FPR 0.85) ", F(93, 100), F(85, 100)),
                   ("A: recall 1/2, FPR 1/2             ", F(1, 2), F(1, 2)),
                   ("B: recall 1,   FPR 2/5             ", F(1), F(2, 5))]:
    print(f"    {name}  E[W] = {float(waste(s, f, 8)):.4f}")
a, b = waste(F(1, 2), F(1, 2), 8), waste(F(1), F(2, 5), 8)
assert b > a          # B has the lower false-alarm rate at every position and wastes more
assert waste(F(8011, 10000), F(425, 1000), 8) < waste(F(93, 100), F(85, 100), 8)   # the paper's own choice is not reversed

def sss(ref, d, w):
    zd = sum(x * y for x, y in zip(d, w)); dr = [x * y / zd for x, y in zip(d, w)]
    acc = [dr[i] * min(F(1), ref[i] / d[i]) for i in range(len(ref))]
    bon = [max(F(0), dr[i] * (ref[i] / d[i] - 1)) for i in range(len(ref))]; B = sum(bon)
    return [acc[i] + (1 - sum(acc)) * bon[i] / B for i in range(len(ref))]
def star(ref, w):
    z = sum(x * y for x, y in zip(ref, w)); return [x * y / z for x, y in zip(ref, w)]
print("(2) reward-shifted sampler, TV(output, optimum) and optimum's mass on the rewarded token")
ref, d = [F(1, 2), F(1, 2)], [F(3, 4), F(1, 4)]
for t in [1, 2, 4, 8, 16, 64]:
    P, S = sss(ref, d, [F(1), F(t)]), star(ref, [F(1), F(t)])
    tv = sum(abs(x - y) for x, y in zip(P, S)) / 2
    print(f"    exp(r/beta) ratio {t:>3}: output {P[1]} vs optimum {S[1]}  TV = {tv} = {float(tv):.4f}")
    assert (tv == 0) == (t == 1)
