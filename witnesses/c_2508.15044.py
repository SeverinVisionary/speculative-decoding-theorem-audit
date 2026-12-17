#!/usr/bin/env python3
"""Check, arXiv 2508.15044v3 (Reward-Shifted Speculative Sampling, EMNLP 2025) Theorem 1:
"SSS (Algorithm 2) recovers the RLHF optimal solution ... assume a well-aligned draft model
 pi_draft^r(y|x) = pi_draft^SFT(y|x) exp(r(x,y)/beta); the probability that SSS generates y is P(Y=y|x) == pi*(y|x)",
 pi*(y|x) propto pi_ref(y|x) exp(r(x,y)/beta)  (Eq. rlhf_optimal).

Setting used: one-token responses (max_length = 1, lookahead K = 1), so sequence level = token level and the
proof's own one-token computation applies verbatim.  Exact rationals; w(y) > 0 rational stands for exp(r(y)/beta)
(every positive real is exp of a real reward).
SSS: draw y^ ~ d^r; accept w.p. min(1, ref(y^)/d(y^)) [Eq. accept_prob_new, d = pi_draft^SFT];
     on rejection output a draw from bonus^r propto max(0, d^r (ref/d - 1)) [Eq. r_bonus].
Two readings of the hypothesis, both checked:
  R1 (literal equality): d^r = d * w is itself a distribution, i.e. sum_y d(y) w(y) = 1  -- asserted on every instance.
  R2 (as in Eq. rlhf_optimal, 'propto'): d^r = d * w / Z_d.
"""
from fractions import Fraction as F
import random

def sss_law(ref, d, dr):
    n = len(ref)
    acc = [dr[y] * min(F(1), ref[y] / d[y]) for y in range(n)]
    rej = 1 - sum(acc)
    b = [max(F(0), dr[y] * (ref[y] / d[y] - 1)) for y in range(n)]
    B = sum(b)
    if rej > 0: assert B > 0
    out = [acc[y] + (rej * b[y] / B if B > 0 else 0) for y in range(n)]
    assert sum(out) == 1
    return out

def star(ref, w):
    z = sum(r * x for r, x in zip(ref, w)); return [r * x / z for r, x in zip(ref, w)]

# --- explicit instance, reading R1 (hypothesis holds with equality) ---
ref, d, w = [F(1, 2), F(1, 2)], [F(3, 4), F(1, 4)], [F(2, 3), F(2)]
dr = [a * b for a, b in zip(d, w)]; assert sum(dr) == 1 and all(x > 0 for x in ref + d + w)
P, S = sss_law(ref, d, dr), star(ref, w)
print("R1 instance  ref", ref, " d", d, " exp(r/beta)", w)
print("   SSS output", P, "  RLHF optimum", S, "  TV =", sum(abs(a - b) for a, b in zip(P, S)) / 2)
assert P == [F(1, 3), F(2, 3)] and S == [F(1, 4), F(3, 4)]
# the proof's failing line: P(rejected) = sum_x max(0, pi*(x) - d^r(x)) with pi* := ref * w (unnormalised)
rej = 1 - sum(dr[y] * min(F(1), ref[y] / d[y]) for y in range(2))
claimed = sum(max(F(0), ref[y] * w[y] - dr[y]) for y in range(2))
print("   P(rejected) =", rej, " proof's expression =", claimed, " (equal iff sum_y ref(y) w(y) = 1; here it is", sum(a * b for a, b in zip(ref, w)), ")")
assert rej != claimed

# --- explicit instance, reading R2 ---
ref, d, w = [F(1, 2), F(1, 2)], [F(3, 4), F(1, 4)], [F(2), F(1)]
zd = sum(a * b for a, b in zip(d, w)); dr = [a * b / zd for a, b in zip(d, w)]
P, S = sss_law(ref, d, dr), star(ref, w)
print("R2 instance  SSS output", P, "  RLHF optimum", S); assert P == [F(4, 7), F(3, 7)] and S == [F(2, 3), F(1, 3)]

# --- random search, both readings; and the corrected statement: P == pi*  iff  Z_d = Z_ref (or d == ref) ---
rng = random.Random(15044)
def rd(n):
    x = [rng.randint(1, 9) for _ in range(n)]; s = sum(x); return [F(a, s) for a in x]
res = {"R1": [0, 0], "R2": [0, 0]}; iff_ok = 0; N = 2000
for _ in range(N):
    n = rng.randint(2, 5); ref, d = rd(n), rd(n); w = [F(rng.randint(1, 9), rng.randint(1, 9)) for _ in range(n)]
    zd = sum(a * b for a, b in zip(d, w)); zr = sum(a * b for a, b in zip(ref, w))
    # R2
    P = sss_law(ref, d, [a * b / zd for a, b in zip(d, w)]); ok = P == star(ref, w)
    res["R2"][0] += 1; res["R2"][1] += (not ok); iff_ok += (ok == (zd == zr or ref == d))
    # R1: rescale w so that sum d w = 1 exactly (same reward up to an additive constant; pi* unchanged)
    w1 = [x / zd for x in w]; dr = [a * b for a, b in zip(d, w1)]; assert sum(dr) == 1
    P1 = sss_law(ref, d, dr); res["R1"][0] += 1; res["R1"][1] += (P1 != star(ref, w1))
print("random full-support instances, claim false on:", {k: f"{v[1]}/{v[0]}" for k, v in res.items()}, "; 'P == pi* iff Z_d == Z_ref or d == ref' confirmed on", iff_ok, "/", N)
assert iff_ok == N
# instances constructed with Z_d == Z_ref: the theorem holds there (the corrected statement)
okc = 0
for _ in range(500):
    n = rng.randint(2, 4); ref, d = rd(n), rd(n)
    if n == 2 and ref != d:               # Z_d = Z_ref forces w constant for n = 2
        w = [F(3, 2)] * 2
    else:
        w = [F(rng.randint(1, 9), rng.randint(1, 9)) for _ in range(n)]
        # adjust one coordinate to equalise the partition functions when possible
        k = max(range(n), key=lambda i: abs(d[i] - ref[i]))
        if d[k] != ref[k]:
            rest = sum((d[i] - ref[i]) * w[i] for i in range(n) if i != k); wk = -rest / (d[k] - ref[k])
            if wk <= 0: continue
            w[k] = wk
    zd = sum(a * b for a, b in zip(d, w)); assert zd == sum(a * b for a, b in zip(ref, w))
    assert sss_law(ref, d, [a * b / zd for a, b in zip(d, w)]) == star(ref, w); okc += 1
print("instances with equal partition functions:", okc, "- SSS output equals pi* on all")
