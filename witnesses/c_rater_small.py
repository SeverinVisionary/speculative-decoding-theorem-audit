"""Exact re-derivation of the blind rater's trivial-gap instances that are self-contained (2026-11-21).
The others (2403.00858, 2502.17421, 2512.21323, 2601.18902) are endpoint cases read off the printed formula."""
from fractions import Fraction as F

# 2506.19830 theorem:sync -- "strictly outperforms" at a tie
a1, c1, a2, c2, M = F(4, 7), F(2, 7), F(2, 3), F(1, 10), 4
f = lambda g: (1 - a1 ** g) / ((1 - a1) * (1 - c1 + c1 * g))
g_ = lambda g: (1 - a2 ** g) / ((1 - a2) * (1 - c2 + c2 * g))
h = lambda x, y: f(x) * g_(y)
assert min((1 + a1) / (1 + c1), (1 + a2) / (1 + c2)) > F(1157, 1000)
step = (1 + a1) / (1 + c1) >= (1 + a2 ** (M // 2)) * (1 - c2 + c2 * M / 2) / (1 - c2 + c2 * M)
tok = (1 + a2) / (1 + c2) >= (1 + a1 ** (M // 2)) * (1 - c1 + c1 * M / 2) / (1 - c1 + c1 * M)
assert step and tok
vals = {(x, y): h(x, y) for x in range(1, M + 1) for y in range(1, M + 1) if x * y <= M}
best = max(vals.values())
assert vals[(2, 2)] == vals[(1, 4)] == best == F(50, 27)
print("2506.19830: both conditions hold, hybrid (2,2) ties token-only (1,4) at", best, "-> 'strictly' fails at equality")

# 2312.11462 Thm 4.1 -- PGF of tokens per round under i.i.d. acceptance; printed quotient is 0/0 at alpha*x = 1
for k in range(0, 5):
    for a in (F(0), F(1, 3), F(1, 2), F(1)):
        for x in (F(1, 2), F(1), F(2), F(3)):
            pgf = sum(a ** j * (1 - a) * x ** (j + 1) for j in range(k)) + a ** k * x ** (k + 1)
            poly = 1 + (x - 1) * sum((a * x) ** j for j in range(k + 1))
            assert pgf == poly
            if a * x != 1:
                assert poly == 1 + (x - 1) * (1 - (a * x) ** (k + 1)) / (1 - a * x)
print("2312.11462: polynomial identity holds everywhere; printed quotient undefined only at alpha*x = 1")

# 2604.15672 Thm 3.1 -- p = (1,0), q = (1/2,1/2), N = 1
p, q = (F(1), F(0)), (F(1, 2), F(1, 2))
W = [p[i] / q[i] for i in range(2)]
assert sum(q[i] * W[i] ** 4 for i in range(2)) == 8 and sum(q[i] * W[i] ** 2 for i in range(2)) - 1 == 1
assert q[1] == F(1, 2) and W[1] == 0
print("2604.15672: moments finite (E W^4 = 8, chi^2 = 1) and total weight is zero with probability 1/2")
print("OK")
