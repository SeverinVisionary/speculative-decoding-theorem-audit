#!/usr/bin/env python3
"""Check, arXiv 2606.12370 Prop. 1 (prop:to_entropy), clause "alpha^TO = max_y p(y), which is a monotonically
decreasing function of H(p)" (draft top-1 correct, as the proposition assumes).  Entropy comparisons are made exact by
comparing exp(N*H) as rationals: exp(H(p)) = prod_v p_v^(-p_v).
Also checks the lower bound max p >= exp(-H(p)), which holds."""
from fractions import Fraction as F
def expNH(p, N):
    """exp(N * H(p)) as an exact Fraction; N * p_v must be an integer for every v."""
    out = F(1)
    for x in p:
        if x == 0: continue
        e = N * x; assert e.denominator == 1
        out *= (1 / x) ** int(e)
    return out
def compare(p, r, N):
    a, b = expNH(p, N), expNH(r, N)
    return (a > b) - (a < b)
# A: p = (1/2,1/2,0,0), r = (5/8,1/8,1/8,1/8):  H(r) > H(p) and max r > max p
p, r = [F(1,2), F(1,2), F(0), F(0)], [F(5,8), F(1,8), F(1,8), F(1,8)]
assert compare(r, p, 8) == 1 and max(r) > max(p)
print("A: H(r) > H(p) exactly, max r = 5/8 > max p = 1/2  -> higher entropy, higher acceptance")
# B: full support: p = (49,49,1,1)/100 vs r
p = [F(49,100), F(49,100), F(1,100), F(1,100)]
assert compare(r, p, 200) == 1 and max(r) > max(p)
print("B (full support): H(r) > H(p) exactly, max r = 5/8 > max p = 49/100")
# C: not a function of H: two laws with equal entropy and different max:  (1/2,1/4,1/4)  vs (1/2,1/2)-type? use
#    u = (1/2,1/4,1/8,1/8) [H = 7/4 ln 2]  and  w = (1/4,1/4,1/4,1/8,1/8) [H = 9/4 ln2] -> pick equal: (1/4,)*4 vs (1/2,1/8*4)
u, w = [F(1,4)] * 4, [F(1,2)] + [F(1,8)] * 4
assert expNH(u, 8) == expNH(w, 8) and max(u) != max(w)
print("C: uniform on 4 and (1/2,1/8,1/8,1/8,1/8) have equal entropy 2 ln 2, max 1/4 vs 1/2 -> not a function of H")
# lower bound max p >= exp(-H): exact on a grid:  max^N * exp(N H) >= 1
import itertools
n = 0
for c in itertools.product(range(0, 13), repeat=3):
    if sum(c) > 12: continue
    q = [F(x, 12) for x in c] + [F(12 - sum(c), 12)]
    assert max(q) ** 12 * expNH(q, 12) >= 1; n += 1
print("lower bound max p >= exp(-H(p)) holds on", n, "grid laws")
