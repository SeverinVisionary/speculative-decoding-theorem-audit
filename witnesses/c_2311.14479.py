#!/usr/bin/env python3
"""Check, arXiv 2311.14479v3 (model arithmetic) Lemma 1: x ~ P_1, then speculative sampling for (P_1,P_2), ...,
(P_{n-1},P_n) applied iteratively to the running sample yields x' ~ P_n.  Exact law, random distributions with zeros,
including P_i = P_{i+1} (rejection branch unreachable)."""
from fractions import Fraction as F
import random
rng = random.Random(14479)
def rd(n):
    w = [rng.randint(0, 6) for _ in range(n)]
    if sum(w) == 0: w[0] = 1
    return [F(x, sum(w)) for x in w]
def step(law, A, B):                                    # input sample has law `law` (claimed = A); SD with (A, B)
    n = len(A); acc = [law[x] * (min(F(1), B[x] / A[x]) if A[x] > 0 else F(0)) for x in range(n)]
    rej = sum(law) - sum(acc); res = [max(B[x] - A[x], F(0)) for x in range(n)]; s = sum(res)
    assert rej == 0 or s > 0
    return [acc[x] + (rej * res[x] / s if rej > 0 else 0) for x in range(n)]
for _ in range(3000):
    T, n = rng.randint(2, 5), rng.randint(2, 5); Ps = [rd(T) for _ in range(n)]
    if rng.random() < 0.2: Ps[1] = Ps[0]
    law = Ps[0]
    for i in range(n - 1): law = step(law, Ps[i], Ps[i + 1])
    assert law == Ps[-1]
print("3000 chains: final law equals P_n exactly")
