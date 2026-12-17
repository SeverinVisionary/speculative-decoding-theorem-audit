#!/usr/bin/env python3
"""Check, arXiv 2501.19324v3 (Reward-Guided Speculative Decoding) Proposition 2.3 (prop:optimal):
under the budget nu = 1 - E_{P_m}[w] <= gamma, the reward-maximising weighting w is the 0/1 threshold rule
w = 1{r >= delta_gamma}, delta_gamma "the largest possible threshold that makes the function satisfy the constraint".
Objective (the proof's): L(w) = E_{P_m}[w r] + nu * R,  R = E_{P_M}[r].  Since L = R + sum_y P_m(y) w(y) (r(y) - R), the
exact optimum is a threshold rule at min(delta_gamma, R) (fractional weight only at an atom on the boundary).
Exact rationals; finite outcome sets; brute force over 0/1 rules plus the LP optimum by sorting."""
from fractions import Fraction as F
import itertools, random
def L(w, Pm, r, R): return sum(Pm[y] * w[y] * r[y] for y in range(len(r))) + (1 - sum(Pm[y] * w[y] for y in range(len(r)))) * R
def claimed(Pm, r, gamma):
    best = None
    for d in sorted(set(r), reverse=True):                 # largest threshold whose rule satisfies nu <= gamma
        w = [1 if x >= d else 0 for x in r]
        if 1 - sum(Pm[y] * w[y] for y in range(len(r))) <= gamma: return w, d
    return None, None
# explicit instance: draft outcomes y1,y2,y3 equally likely, rewards 1, 4/5, 1/10; target mean reward R = 7/10 >= E_{P_m} r = 19/30
Pm = [F(1, 3)] * 3; r = [F(1), F(4, 5), F(1, 10)]; R = F(7, 10); gamma = F(9, 10)
assert R >= sum(a * b for a, b in zip(Pm, r))             # the paper's standing hypothesis E_{P_M} r >= E_{P_m} r
w, d = claimed(Pm, r, gamma); alt = [1, 1, 0]
assert 1 - sum(Pm[y] * alt[y] for y in range(3)) <= gamma
print("instance: claimed rule", w, "threshold", d, "L =", L(w, Pm, r, R), "| rule accepting r >= R:", alt, "L =", L(alt, Pm, r, R))
assert w == [1, 0, 0] and L(alt, Pm, r, R) > L(w, Pm, r, R)
def lp_opt(Pm, r, R, gamma):                          # exact optimum over w in [0,1]^Y: greedy by reward
    order = sorted(range(len(r)), key=lambda y: -r[y]); w = [F(0)] * len(r); mass = F(0)
    for y in order:
        if r[y] > R: w[y] = F(1); mass += Pm[y]
    for y in order:                                    # budget forces more acceptance: take the best remaining, fractionally at the end
        if mass >= 1 - gamma: break
        if w[y] == 0:
            add = min(Pm[y], 1 - gamma - mass); w[y] = add / Pm[y]; mass += add
    return L(w, Pm, r, R)
rng = random.Random(19324); n = 0; cat = {"slack": [0, 0], "binding, mass exact": [0, 0], "binding, atom overshoot": [0, 0]}
for _ in range(6000):
    m = rng.randint(2, 5); a = [rng.randint(1, 6) for _ in range(m)]; Pm = [F(x, sum(a)) for x in a]
    r = [F(rng.randint(0, 20), 20) for _ in range(m)]; Em = sum(p * x for p, x in zip(Pm, r))
    R = max(Em, F(rng.randint(0, 20), 20))                # keep E_{P_M} r >= E_{P_m} r
    gamma = F(rng.randint(1, 19), 20); w, d = claimed(Pm, r, gamma)
    if w is None: continue
    opt = lp_opt(Pm, r, R, gamma); n += 1
    brute = max(L(list(c), Pm, r, R) for c in itertools.product((0, 1), repeat=m) if 1 - sum(Pm[y] * c[y] for y in range(m)) <= gamma)
    assert opt >= brute
    mass = sum(Pm[y] * w[y] for y in range(m))
    key = "slack" if d > R else ("binding, mass exact" if mass == 1 - gamma else "binding, atom overshoot")
    cat[key][0] += 1; cat[key][1] += L(w, Pm, r, R) < opt
print("random instances:", n)
for k, v in cat.items(): print(f"  {k:26s}: {v[0]:5d} instances, claimed rule suboptimal on {v[1]}")
assert cat["binding, mass exact"][1] == 0
print("=> the claimed threshold is optimal when the budget binds (up to a fractional weight at an atom) and is not when delta_gamma > R: the optimum is the threshold min(delta_gamma, R)")
