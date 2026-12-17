#!/usr/bin/env python3
"""Check, arXiv 2512.11718v1 (Speed-of-Light bound) Theorem 1, precise form:
  E[X] <= a ln((P - b)/a) + a + b,  a = (mu + mu2)/mu^2,  b = 1 - 1/mu,  for P >= 1 + mu2/mu^2,
with mu = E[-log beta_U] (entropy) and mu2 = E[log^2 beta_U] of the i.i.d. next-token law, natural logs.
Float search, support only, on the sub-family where the next-token law is the same vector beta at every prefix (the
i.i.d. assumption holds trivially, the tree is deterministic): E[X] for the best P-node tree = sum of the P largest
path probabilities, root included with probability 1 (the paper's convention; the variant without the root is smaller).
Vocabulary 2-4, P up to 3000."""
import math, heapq, random
rng = random.Random(11718); worst = -1e9; n = 0
def topP(beta, Pmax):
    heap = [(-1.0,)]; vals = []
    while len(vals) < Pmax:
        v = -heapq.heappop(heap)[0]; vals.append(v)
        for b in beta: heapq.heappush(heap, (-v * b,))
    return vals
cases = [[0.5, 0.5], [0.9, 0.1], [0.99, 0.01], [0.6, 0.3, 0.1], [0.25] * 4, [0.97, 0.01, 0.01, 0.01]]
for _ in range(60):
    m = rng.randint(2, 4); w = [rng.random() ** 3 + 1e-3 for _ in range(m)]; cases.append([x / sum(w) for x in w])
for beta in cases:
    mu = -sum(b * math.log(b) for b in beta); mu2 = sum(b * math.log(b) ** 2 for b in beta)
    a = (mu + mu2) / mu ** 2; bb = 1 - 1 / mu; Pmin = math.ceil(1 + mu2 / mu ** 2)
    vals = topP(beta, 3000); cum = 0.0
    for P, v in enumerate(vals, 1):
        cum += v
        if P >= Pmin:
            gap = cum - (a * math.log((P - bb) / a) + a + bb); worst = max(worst, gap); n += 1
print(f"(beta, P) points: {n}; max of E[X] - bound = {worst:.4f} (<= 0 means no violation)")
assert worst <= 1e-9
