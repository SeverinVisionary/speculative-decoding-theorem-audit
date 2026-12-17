#!/usr/bin/env python3
"""Check, arXiv 2605.07698v1 Proposition (LMS Characterization): local vocabulary masking + speculative decoding
has per-step kernel mu^proj_t(y) = p_t(y) 1[y in A_t] / Z and sequence law mu^proj (chain rule).
Exact: (i) single step, Leviathan accept/resample on the masked renormalised target and draft; (ii) a block round of
gamma = 2 draft tokens with prefix-dependent valid sets, exact law of the first two committed positions (virtual
continuation from the target kernel), compared with the product of masked kernels."""
from fractions import Fraction as F
import itertools, random
rng = random.Random(7698)
def rd(n):
    w = [rng.randint(1, 9) for _ in range(n)]; return [F(x, sum(w)) for x in w]
def mask(d, A):
    z = sum(d[y] for y in A); return [d[y] / z if y in A else F(0) for y in range(len(d))]
def sd1(pt, qt):
    n = len(pt); out = [min(pt[y], qt[y]) for y in range(n)]; rej = 1 - sum(out)
    if rej > 0:
        res = [max(F(0), pt[y] - qt[y]) for y in range(n)]; s = sum(res)
        out = [out[y] + rej * res[y] / s for y in range(n)]
    return out
N = 0
for _ in range(1500):
    V = rng.randint(2, 4)
    def valid(): 
        A = [y for y in range(V) if rng.random() < 0.6]; return A or [rng.randrange(V)]
    A0 = valid(); p0, q0 = mask(rd(V), A0), mask(rd(V), A0)
    assert sd1(p0, q0) == p0                                              # (i)
    A1 = {y: valid() for y in range(V)}; p1 = {y: mask(rd(V), A1[y]) for y in range(V)}; q1 = {y: mask(rd(V), A1[y]) for y in range(V)}
    law = {}
    for y0, y1 in itertools.product(range(V), repeat=2):
        acc0 = min(p0[y0], q0[y0])                                        # token 0 accepted
        acc1 = min(p1[y0][y1], q1[y0][y1]); r1 = 1 - sum(min(a, b) for a, b in zip(p1[y0], q1[y0]))
        res1 = max(F(0), p1[y0][y1] - q1[y0][y1]); s1 = sum(max(F(0), a - b) for a, b in zip(p1[y0], q1[y0]))
        second = acc1 + (r1 * res1 / s1 if r1 > 0 else 0)
        r0 = 1 - sum(min(a, b) for a, b in zip(p0, q0)); res0 = max(F(0), p0[y0] - q0[y0]); s0 = sum(max(F(0), a - b) for a, b in zip(p0, q0))
        rejpath = (r0 * res0 / s0 if r0 > 0 else 0) * p1[y0][y1]           # token 0 rejected: resample, next round's kernel is the masked target
        law[(y0, y1)] = acc0 * second + rejpath
    assert all(law[(a, b)] == p0[a] * p1[a][b] for a, b in law); N += 1   # (ii)
print("instances:", N, "- per-step kernel and two-token law equal the masked (projected) target")
