#!/usr/bin/env python3
"""Check, arXiv 2407.09722 (MTAD) Corollary 3.3 (th:exact_greedy):
"when N -> infinity, greedy MTJD (top-1 multi-token joint decoding) has lower perplexity than greedy decoding".
No hypothesis on the model is stated.  Instance (the second rater's, re-derived by root): binary vocabulary, a model
that depends on the last two tokens, prompt 00, block length gamma = 2.  Exact Fractions.  Both decoders become
periodic, so the limiting perplexity is the per-token value on the cycle; all argmaxes are unique (asserted)."""
from fractions import Fraction as F
from itertools import product
p0 = {"00": F(3, 5), "01": F(1, 20), "10": F(3, 5), "11": F(9, 20)}       # p(next = 0 | last two tokens)
pr = lambda ctx, x: p0[ctx] if x == "0" else 1 - p0[ctx]
def token_greedy(ctx):
    c = {x: pr(ctx, x) for x in "01"}; b = max(c, key=c.get); assert c["0"] != c["1"]; return b, c[b]
def block_greedy(ctx, g=2):
    sc = {}
    for blk in product("01", repeat=g):
        c, w = ctx, F(1)
        for x in blk: w *= pr(c, x); c = c[1] + x
        sc["".join(blk)] = w
    b = max(sc, key=sc.get); assert sorted(sc.values())[-1] != sorted(sc.values())[-2]; return b, sc[b]
ctx, lp_tok = "00", []
for _ in range(40):
    x, w = token_greedy(ctx); lp_tok.append(w); ctx = ctx[1] + x
assert set(lp_tok) == {F(3, 5)}                                           # all zeros, each with probability 3/5
ctx, lp_blk, out = "00", [], ""
for _ in range(20):
    b, w = block_greedy(ctx); lp_blk.append(w); out += b; ctx = (ctx + b)[-2:]
assert out == "1" * 40 and set(lp_blk[1:]) == {F(11, 20) ** 2}            # all ones; per token 11/20 on the cycle
print("token-greedy: all zeros, limiting PPL = 5/3;  joint-greedy (gamma=2): all ones, limiting PPL = 20/11")
print("claimed: PPL(joint greedy) <= PPL(token greedy);  here 20/11 > 5/3:", F(20, 11) > F(5, 3))
assert F(20, 11) > F(5, 3)
# what the proof does show: for a FIXED common prefix, the best block has joint likelihood >= the greedy block's
for c in p0:
    _, wb = block_greedy(c); c2, w = c, F(1)
    for _ in range(2):
        x, wx = token_greedy(c2); w *= wx; c2 = c2[1] + x
    assert wb >= w
print("fixed-prefix block inequality (the proof's step) holds at all 4 contexts; the corollary compares two")
print("different trajectories, whose visited prefixes differ.")
