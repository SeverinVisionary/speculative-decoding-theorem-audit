#!/usr/bin/env python3
"""Check, arXiv 2610.34436 Prop. 1 (sequential self-consistency under RIPE).  Toy causal looped model with
exact Fractions: per-position init s0(t); loop r of token t emits plane r, k_t^r = s_t^{r-1} + e_t, and updates
s_t^r = (s_t^{r-1} * e_t + sum_{j<t} k_j^{pi(r,t,j)} / (1 + (t-j)^2) + k_t^r) / 3 with the RIPE policy
pi = r if t-j <= W else R.  Sequential: token by token, all R loops, reading cached planes.  Block: loop by loop over
the gamma+1 block tokens; an in-block plane R that does not exist yet (needed only when t-j > W inside the block) is
replaced by the current loop's plane, as the paper describes for W = 0.  Prefix planes are retained per the hypothesis
(a prefix position j keeps plane r iff t0 - j <= W at block entry; a read of a dropped plane raises).
Claim: W >= gamma => identical states (logits) and planes.  Also shows the premise is needed (W < gamma)."""
from fractions import Fraction as F
import random
random.seed(34436)
def seq(tokens, init, R, W, upto=None):
    planes = {}; S = {}
    for t in range(len(tokens) if upto is None else upto):
        s = init[t]
        for r in range(1, R + 1):
            k = s + tokens[t]; planes[(t, r)] = k
            ctx = sum(planes[(j, r if t - j <= W else R)] / (1 + (t - j) ** 2) for j in range(t))
            s = (s * tokens[t] + ctx + k) / 3
        S[t] = s
    return S, planes
def block(tokens, init, R, W, t0):
    S, planes = seq(tokens, init, R, W, upto=t0)
    for j in range(t0):                      # retention at block entry
        for r in range(1, R):
            if t0 - j > W: del planes[(j, r)]
    s = {t: init[t] for t in range(t0, len(tokens))}
    for r in range(1, R + 1):
        for t in range(t0, len(tokens)):
            k = s[t] + tokens[t]; planes[(t, r)] = k
            ctx = F(0)
            for j in range(t):
                want = r if t - j <= W else R
                if j >= t0 and want == R and r < R: want = r       # plane R of a block token not yet computed
                ctx += planes[(j, want)] / (1 + (t - j) ** 2)       # KeyError if a dropped prefix plane were needed
            s[t] = (s[t] * tokens[t] + ctx + k) / 3
    S.update(s); return S, planes
res = {"W>=gamma": [0, 0], "W<gamma": [0, 0]}
for _ in range(3000):
    R = random.randint(2, 4); g = random.randint(1, 4); t0 = random.randint(0, 6); W = random.randint(0, 6)
    n = t0 + g + 1
    tok = [F(random.randint(-3, 3), random.randint(1, 3)) for _ in range(n)]
    init = [F(random.randint(-3, 3), random.randint(1, 3)) for _ in range(n)]
    S1, P1 = seq(tok, init, R, W); S2, P2 = block(tok, init, R, W, t0)
    same = all(S1[t] == S2[t] and all(P1[(t, r)] == P2[(t, r)] for r in range(1, R + 1)) for t in range(t0, n))
    key = "W>=gamma" if W >= g else "W<gamma"; res[key][0] += 1; res[key][1] += not same
for k, (n, d) in res.items(): print(f"{k}: {n} instances, block != sequential in {d}")
