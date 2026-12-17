#!/usr/bin/env python3
"""Check, arXiv 2604.02047 (Goose) Prop. 2: maximize sum_{i<m} p_s^i (1-(1-p_t)^{w_i}) over real w >= 0 with
sum w_i = B_t. Claimed interior optimum w_i = w_0 - (|ln p_s|/|ln(1-p_t)|) i. Float check: when the linear schedule is
nonnegative (interior case, as the statement restricts), no feasible perturbation improves the objective."""
import math, random
rng = random.Random(4); n = 0
for _ in range(20000):
    m = rng.randint(2, 6); ps = rng.uniform(0.3, 0.95); pt = rng.uniform(0.05, min(ps, 0.9) - 0.01) if ps > 0.07 else 0.05
    slope = abs(math.log(ps)) / abs(math.log(1 - pt)); Bt = rng.uniform(1, 40)
    w0 = (Bt + slope * m * (m - 1) / 2) / m; w = [w0 - slope * i for i in range(m)]
    if min(w) < 0: continue                                   # not interior
    obj = lambda w: sum(ps ** i * (1 - (1 - pt) ** w[i]) for i in range(m))
    base = obj(w)
    for _ in range(30):
        d = [rng.gauss(0, 1) for _ in range(m)]; mu = sum(d) / m; d = [x - mu for x in d]
        t = rng.uniform(0, 1) * min(w[i] / abs(d[i]) for i in range(m) if d[i])    # stay feasible
        assert obj([w[i] + t * d[i] for i in range(m)]) <= base + 1e-12
    n += 1
print("HOLDS on", n, "interior instances (30 feasible perturbations each)")
