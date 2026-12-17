"""2509.11628 Thm 1 (m = 1): a witness with a fixed feature, independent of N
(re-derived here exactly).  F(t + u) = 2 + cos(pi u), so on integer times
F = 3 (u even) or 1 (u odd), exactly.  |F'| <= pi <= pi F and |F''| <= pi^2 <= pi^2 F since F >= 1, so the proof's
derivative bounds hold with L = pi per time step.  Predictor (TeX l.340-346), m = 1, k = 1:
F_pred(t - 1) = F(t) - (1/N)(F(t + N) - F(t)).
Note: the proof's reverse-Lipschitz line (l.665, F(t-k) >= (1 - Lk/N) F(t)) is asserted there, not assumed in the
statement; this witness violates it for N >= 5 (1 < 3(1 - pi/N)), the N-dependent family in c_strict_adj.py B does not.
"""
from fractions import Fraction as Fr
F = lambda u: 3 if u % 2 == 0 else 1
for N in range(2, 2002, 2):
    pred = F(0) - Fr(1, N) * (F(N) - F(0))
    assert pred == 3 and F(-1) == 1 and abs(pred - F(-1)) == 2
# claimed leading term L^2 k^2 / (2 N^2) |F(t)| with L = pi < 22/7: below 3 (22/7)^2 / (2 N^2) -> 0
N = 1000
assert 3 * Fr(22, 7) ** 2 / (2 * N * N) < Fr(1, 10 ** 4)
print("2509.11628 fixed witness: error 2 at every even N against a leading term < 1e-4 at N = 1000; OK")
