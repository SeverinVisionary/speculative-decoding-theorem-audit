"""2510.20064: the bias of the paper's estimator, K = 2, as a covariance (exact rationals).
At a prefix h, with x ~ p(.|h) the next target token:
  a(x) = min(1, q(x|h)/p(x|h)),  gamma1 = E_p a = 1 - TV(p, q) at h,  g(x) = 1 - TV(p(.|h,x), q(.|h,x)).
Paper: E[Est_paper] = 1 + gamma1 + gamma1 * E_p g.   Truth (R1): 1 + E[N] = 1 + gamma1 + E_p[a g].
So  bias = E[Est_paper] - (1 + E[N]) = -Cov_{x~p}(a(x), g(x)).
The estimator overstates exactly when the tokens the drafter agrees on lead to prefixes where it agrees less.
Checked against brute-force speculative decoding on random two-level trees."""
from fractions import Fraction as F
import random
random.seed(20064)
def law(V):
    w = [random.randint(1, 9) for _ in range(V)]; s = sum(w); return [F(x, s) for x in w]
n = pos = neg = 0
for _ in range(3000):
    V = random.choice([2, 3, 4]); p1, q1 = law(V), law(V)
    p2 = [law(V) for _ in range(V)]; q2 = [law(V) for _ in range(V)]
    a = [min(F(1), q1[x] / p1[x]) for x in range(V)]
    g = [sum(min(p2[x][y], q2[x][y]) for y in range(V)) for x in range(V)]
    g1 = sum(p1[x] * a[x] for x in range(V))
    paper = 1 + g1 + g1 * sum(p1[x] * g[x] for x in range(V))
    # brute-force SD, K = 2: draft y1 ~ q1, accept w.p. min(1, p1/q1); if accepted, draft y2 ~ q2[y1], accept likewise
    EN = F(0)
    for y1 in range(V):
        acc1 = q1[y1] * min(F(1), p1[y1] / q1[y1])
        EN += acc1 * (1 + sum(q2[y1][y2] * min(F(1), p2[y1][y2] / q2[y1][y2]) for y2 in range(V)))
    cov = sum(p1[x] * a[x] * g[x] for x in range(V)) - g1 * sum(p1[x] * g[x] for x in range(V))
    assert paper - (1 + EN) == -cov
    n += 1; pos += cov < 0; neg += cov > 0
print(f"{n} random trees: bias == -Cov_p(a, g) exactly. Overstates on {pos}, understates on {neg}.")
print("OK")
