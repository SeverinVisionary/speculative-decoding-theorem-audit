#!/usr/bin/env python3
"""Check, arXiv 2603.19610 Thm 1 (speedup ratio of ParallelVLM).  The paper's post-verify cost model:
per-token time T = max(gamma * T_q(alpha), T_p) / (tau_hat * gamma); speedup = T_p / T.  Claim: at
gamma = c* = T_p / T_q(alpha) the speedup is tau_hat * c*.  Exact Fractions; also that gamma = c* maximises the
model's speedup over real gamma > 0 (grid) when tau_hat is taken as constant in gamma, which the model assumes."""
from fractions import Fraction as F
import random
random.seed(19610); bad = n = 0
for _ in range(5000):
    Tq = F(random.randint(1, 50), random.randint(1, 50)); Tp = Tq * F(random.randint(11, 200), 10)
    tau = F(random.randint(1, 100), 100); cs = Tp / Tq
    sp = lambda g: Tp / (max(g * Tq, Tp) / (tau * g))
    n += 1; bad += sp(cs) != tau * cs or any(sp(cs * F(k, 10)) > sp(cs) for k in range(1, 40))
print("instances:", n, " mismatches with tau_hat * c* or gamma beating c*:", bad)
