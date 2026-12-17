#!/usr/bin/env python3
"""Check, arXiv 2502.17421v4 (LongSpec) Proposition, App. A: merged attention output equals
o_cache*exp(LSE_cache-LSE_merge) + o_specs*exp(LSE_specs-LSE_merge).  Exact: positive rationals e_j stand for exp(Z_j)
(any positive real is exp of some logit), values V_j rational vectors."""
from fractions import Fraction as F
import random
rng = random.Random(17421)
for _ in range(3000):
    N, M, d = rng.randint(1, 5), rng.randint(1, 5), rng.randint(1, 3)
    ec = [F(rng.randint(1, 50), rng.randint(1, 50)) for _ in range(N)]; es = [F(rng.randint(1, 50), rng.randint(1, 50)) for _ in range(M)]
    Vc = [[F(rng.randint(-9, 9)) for _ in range(d)] for _ in range(N)]; Vs = [[F(rng.randint(-9, 9)) for _ in range(d)] for _ in range(M)]
    Sc, Ss = sum(ec), sum(es); Sm = Sc + Ss                       # exp(LSE_cache), exp(LSE_specs), exp(LSE_merge)
    for t in range(d):
        full = (sum(e * v[t] for e, v in zip(ec, Vc)) + sum(e * v[t] for e, v in zip(es, Vs))) / Sm
        oc = sum(e * v[t] for e, v in zip(ec, Vc)) / Sc; os_ = sum(e * v[t] for e, v in zip(es, Vs)) / Ss
        assert full == oc * (Sc / Sm) + os_ * (Ss / Sm)
print("3000 exact instances: identity holds")
