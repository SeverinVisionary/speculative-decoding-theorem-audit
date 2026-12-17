"""R10 (2407.09722): per-block inequality behind the repaired statement, checked in exact rationals.
Block at history h: d = argmax_y q(y|h) over V^gamma (first in lexicographic order on ties); accept the longest
j in {0..gamma} with p(d_{1:j}|h) > tau q(d_{1:j}|h) (j = 0 always passes); then sample one token from p.
Claim: p(d_{1:j}|h) >= tau * max_y q(y|h), i.e. -log p(accepted prefix) <= -log tau - log max_y q(y|h).
Random autoregressive p, q on V in {2,3}, gamma in {1,2,3}, tau in (0,1), rational."""
from fractions import Fraction as F
from itertools import product
import random
random.seed(7)
def law(V):
    w = [random.randint(1, 9) for _ in range(V)]; s = sum(w); return [F(x, s) for x in w]
n = 0
for trial in range(1500):
    V = random.choice([2, 3]); g = random.choice([1, 2, 3]); tau = F(random.randint(1, 99), 100)
    P, Q = {}, {}
    for L in range(g):
        for pre in product(range(V), repeat=L):
            P[pre], Q[pre] = law(V), law(V)
    seq = lambda M, y: __import__("math").prod([M[y[:k]][y[k]] for k in range(len(y))], start=F(1))
    best = max(product(range(V), repeat=g), key=lambda y: (seq(Q, y), [-c for c in y]))
    mq = seq(Q, best)
    j = max(k for k in range(g + 1) if k == 0 or seq(P, best[:k]) > tau * seq(Q, best[:k]))
    pa = seq(P, best[:j])
    assert pa >= tau * mq, (trial, j)
    assert seq(Q, best[:j]) >= mq          # prefix of the maximiser has q at least the block's
    n += 1
print(f"{n} instances: p(accepted prefix) >= tau * max q (exact). OK")
