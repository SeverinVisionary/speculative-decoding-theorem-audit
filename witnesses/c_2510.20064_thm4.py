"""2510.20064 Theorem 4 part 2 (regret in expected accepted length), with the loss built from the paper's gamma
(single-draft SD: gamma = 1 - TV(p, q_i) at the verified prefix, l.1174; loss l.1215), K = 2, N = 2 drafters.
Instance: i.i.d. target p = (7/13, 6/13) on {0,1}. Drafters condition on the previous token s:
  A: q(.|0) = (0,1), q(.|1) = (4/7,3/7);   B: q(.|0) = (1,0), q(.|1) = (1/2,1/2).
Because the target is i.i.d. and SD outputs tokens with law p whatever drafter is used, given the past (which fixes
s = x_{t-1} and the learner's weights) the window x_t.. is i.i.d. p. So E[fed length_i | past] = g_i(s), with
  g_i(s) = 1 + a_i(s) + a_i(s) E_p[a_i]           (paper's estimator; a_i(s) = sum_y min(p(y), q_i(y|s)))
  true_i(s) = 1 + a_i(s) + sum_y min(p(y), q_i(y|s)) a_i(y)   (speculative decoding, K = 2).
Facts checked exactly: g_B(s) - g_A(s) >= c > 0 for both s; E_p true_A - E_p true_B = 184/8281 > 0.
Consequence (argument in REPAIRS.md R1b): any learner with o(T) regret on the fed loss puts O(R_T / c) total weight
on A, so its average true length tends to E_p true_B, while max_i is E_p true_A: a constant deficit 184/8281, against
the theorem's O(sqrt((K+1)^3 log N / T)) -> 0.
With the repaired estimator a_k = min(1, q_i(x_k)/p(x_k)) (R1) the expectations equal true_i(s) exactly."""
from fractions import Fraction as F
import math, random
p = [F(7, 13), F(6, 13)]
A = [[F(0), F(1)], [F(4, 7), F(3, 7)]]
B = [[F(1), F(0)], [F(1, 2), F(1, 2)]]
V = range(2)
a = lambda q, s: sum(min(p[y], q[s][y]) for y in V)
g = lambda q, s: 1 + a(q, s) + a(q, s) * sum(p[y] * a(q, y) for y in V)
tr = lambda q, s: 1 + a(q, s) + sum(min(p[y], q[s][y]) * a(q, y) for y in V)
def rep(q, s):  # E over x1, x2 ~ p of 1 + a1 + a1 a2, a_k = min(1, q(x_k|prev)/p(x_k))
    r = F(0)
    for x1 in V:
        a1 = min(F(1), q[s][x1] / p[x1])
        for x2 in V:
            a2 = min(F(1), q[x1][x2] / p[x2])
            r += p[x1] * p[x2] * (1 + a1 + a1 * a2)
    return r
c = min(g(B, s) - g(A, s) for s in V)
gap = sum(p[s] * (tr(A, s) - tr(B, s)) for s in V)
assert c == F(465, 16562) and gap == F(184, 8281)
assert all(rep(q, s) == tr(q, s) for q in (A, B) for s in V)
for s in V:
    print(f"s={s}: fed A {g(A,s)}  fed B {g(B,s)}   true A {tr(A,s)}  true B {tr(B,s)}")
print("E_p true: A", sum(p[s]*tr(A,s) for s in V), " B", sum(p[s]*tr(B,s) for s in V), " gap", gap, "=", float(gap))
print("min_s fed gap (B over A):", c, "=", float(c))
# Illustration only (float): Hedge on the fed loss, losses 1 - len/(K+1), delay ignored, i.i.d. target.
random.seed(0); K = 2; T = 200000; eta = math.sqrt(8 * math.log(2) / T)
fed = {id(A): [float(g(A, s)) for s in V], id(B): [float(g(B, s)) for s in V]}
L = [0.0, 0.0]; wA_sum = 0.0; s = 0; true_sum = 0.0
for t in range(T):
    m = min(L); w = [math.exp(-eta * (x - m)) for x in L]; wa = w[0] / sum(w); wA_sum += wa
    true_sum += wa * float(tr(A, s)) + (1 - wa) * float(tr(B, s))
    # one realised window: sample the paper's gamma path for each drafter (gamma_1 = a(s), gamma_2 = a(x_t))
    xt = 0 if random.random() < 7 / 13 else 1
    for k, q in enumerate((A, B)):
        g1, g2 = float(a(q, s)), float(a(q, xt))
        L[k] += 1 - (1 + g1 + g1 * g2) / (K + 1)
    s = xt
print(f"Hedge, T={T}: mean weight on A {wA_sum/T:.4f}; learner true length {true_sum/T:.4f}; "
      f"E_p true_A {float(sum(p[s]*tr(A,s) for s in V)):.4f}")
print("OK")
