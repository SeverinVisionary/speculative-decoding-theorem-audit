#!/usr/bin/env python3
"""Check, arXiv 2604.09603v2 (ECHO) Theorem 1 (coverage gain via width): for top-k sets ranked by the target
distribution, coverage(S_k') - coverage(S_k) = sum of the added probabilities, positive when that sum is positive.
True by definition of coverage; exact on random distributions (ties and zeros included)."""
from fractions import Fraction as F
import random
rng = random.Random(9603)
for _ in range(3000):
    n = rng.randint(2, 8); w = [rng.randint(0, 5) for _ in range(n)]
    if sum(w) == 0: w[0] = 1
    p = sorted((F(x, sum(w)) for x in w), reverse=True); k = rng.randint(0, n - 1); k2 = rng.randint(k + 1, n)
    gain = sum(p[:k2]) - sum(p[:k]); added = sum(p[k:k2]); assert gain == added and (gain > 0) == (added > 0)
print("3000 instances: identity holds (definitional)")
