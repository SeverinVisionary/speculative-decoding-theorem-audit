#!/usr/bin/env python3
"""Check, arXiv 2502.01662v2 (CoS) Cor. 3.7: there exist gamma_q, gamma_p (the proof takes 1, 1) such that the
alternate proposal framework is never slower than vanilla collaboration (cost (1+c)T per token) and faster unless
c = 0 or alpha = 0.
(i) the paper's factor at gamma_q = gamma_p = 1, (1+c)/(1+c-alpha c) >= 1, exact on a grid, equality iff c=0 or alpha=0;
(ii) pathwise, from Algorithm 1 itself with gamma = 1: every cycle emits one token; with an empty cache it costs one
     proposer call and one verifier call (c + 1), with a cached bonus token only the verifying model is called (c or 1).
     So on EVERY acceptance pattern the cost of n tokens is <= n(1+c), with no assumption of a constant alpha."""
from fractions import Fraction as F
import itertools
for c in [F(0), F(1, 100), F(1, 10), F(1, 2), F(1), F(3)]:
    for a in [F(0), F(1, 100), F(1, 2), F(99, 100)]:
        f = (1 + c) / (1 + c - a * c); assert f >= 1 and ((f == 1) == (c == 0 or a == 0))
n_pat = 0
for c in [F(1, 10), F(1, 2), F(1), F(2)]:
    for n in range(1, 13):
        for pat in itertools.product((0, 1), repeat=n):          # 1 = proposal of this cycle accepted
            cost, cached, verifier_is_p = F(0), False, True
            for acc in pat:
                if not cached: cost += c + 1; verifier_is_p = True      # M_q proposes, M_p verifies
                else: verifier_is_p = not verifier_is_p; cost += (1 if verifier_is_p else c)   # roles swapped, cached token verified
                cached = bool(acc)
            assert cost <= n * (1 + c) and (cost < n * (1 + c) or not any(pat[:-1])); n_pat += 1
print("factor grid ok; acceptance patterns checked pathwise:", n_pat)
