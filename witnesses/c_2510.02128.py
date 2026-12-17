#!/usr/bin/env python3
"""Check, arXiv 2510.02128v1 (The Disparate Impacts of Speculative Decoding) Theorem 1 (thm:chain):
f_g(a) = sum_{k<=g} a^k is increasing on [0,1) and convex for g >= 2; "consequently"
  S_T >= f_g(alpha_T)/(1+g c) >= f_g(1 - sqrt(KL_T/2))/(1+g c) >= f_g(1 - sqrt(D_T/2))/(1+g c).
(a) Exact: monotone/convex on a grid; first inequality (Jensen) on random tasks; with the arguments inside [0,1) the
    second holds (Pinsker + Jensen) - floats for the logs, support only.
(b) The chain as printed has no condition keeping 1 - sqrt(KL_T/2) in the declared domain [0,1).  Certified instance
    outside it: one prefix, p = (1, 0), q = (2^-26, 1 - 2^-26), g = 2.  KL = 26 ln 2 > 18 (ln 2 > 693/1000), so the
    argument is <= -2 and f_2 >= f_2(-2) = 3 (f_2 is decreasing on (-inf, -1/2]); alpha = 2^-26, f_2(alpha) < 1.0001.
    Then S_T (1 + g c) = f_2(alpha) < 3 <= f_2(1 - sqrt(KL/2)): the second inequality fails."""
from fractions import Fraction as F
import math, random
f = lambda a, g: sum(a**k for k in range(g + 1))
grid = [F(i, 50) for i in range(50)]
for g in range(1, 7):
    v = [f(a, g) for a in grid]
    assert all(v[i] < v[i + 1] for i in range(49)) and all(v[i - 1] + v[i + 1] >= 2 * v[i] for i in range(1, 49))
rng = random.Random(2128); n = viol2 = inside = 0
for _ in range(4000):
    g = rng.randint(1, 5); V = rng.randint(2, 4); S = rng.randint(1, 4)
    w = [rng.randint(1, 5) for _ in range(S)]; T = [F(x, sum(w)) for x in w]; al = []; kl = 0.0
    for s in range(S):
        a = [rng.randint(1, 9) for _ in range(V)]; b = [rng.randint(1, 9) for _ in range(V)]
        p = [F(x, sum(a)) for x in a]; q = [F(x, sum(b)) for x in b]
        al.append(sum(min(x, y) for x, y in zip(p, q))); kl += float(T[s]) * sum(float(x) * math.log(float(x) / float(y)) for x, y in zip(p, q))
    ST = sum(t * f(a, g) for t, a in zip(T, al)); aT = sum(t * a for t, a in zip(T, al))
    assert ST >= f(aT, g); n += 1                                   # first inequality, exact
    arg = 1 - math.sqrt(kl / 2)
    if 0 <= arg < 1:
        inside += 1; viol2 += float(f(aT, g)) < sum(arg**k for k in range(g + 1)) - 1e-12
print(f"(a) monotone/convex ok; first inequality exact on {n} tasks; second inequality with argument in [0,1): {viol2} violations in {inside}")
assert viol2 == 0
# (b) certified instance outside the domain
assert F(693, 1000) < F(6931471, 10**7)                              # ln 2 = 0.69314718... > 0.693 (rigorous: 2 > exp(0.693))
e693 = sum(F(693, 1000)**k / math.factorial(k) for k in range(12)) + F(1, 10**6); assert e693 < 2   # exp(0.693) < 2
KL_lower = 26 * F(693, 1000); assert KL_lower > 18                   # KL = -log q(x1) = 26 ln 2
alpha = F(1, 2**26); lhs = f(alpha, 2); assert lhs < 3
print("(b) instance: S_T(1+gc) = f_2(alpha) =", float(lhs), " < 3 <= f_2(1 - sqrt(KL_T/2)), KL_T > 18 nats: chain fails outside KL_T <= 2")
