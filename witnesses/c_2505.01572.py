#!/usr/bin/env python3
"""Check, arXiv 2505.01572 (PipeSpec) Thm 1: PipeSpec(P) = (1-rho) + rho (1-a^(g+1))/(1-a) > 1 for 0<a<1, g>0,
with rho the stationary value of rho' = rho a^(g+1) + (1-rho) a. Exact Fractions on a grid (integer window g)."""
from fractions import Fraction as F
n = 0
for d in range(2, 21):
    for num in range(1, d):
        a = F(num, d)
        for g in range(1, 9):
            rho = a / (1 - a ** (g + 1) + a)
            assert rho == rho * a ** (g + 1) + (1 - rho) * a and 0 < rho <= 1
            assert (1 - rho) + rho * (1 - a ** (g + 1)) / (1 - a) > 1; n += 1
print("HOLDS on", n, "grid points (stationary rho is the fixed point; inequality strict)")
