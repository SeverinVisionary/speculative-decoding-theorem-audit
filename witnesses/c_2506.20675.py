#!/usr/bin/env python3
"""Check, arXiv 2506.20675v1 (utility-driven SD for MoE) Theorem thm:utility and the prose drawn from it.
Statement: with run-level averages, t_spec = t_base / U_spec where U_spec = ETR_spec / (t_iter,spec / t_iter,base).
 (i) exact identity on random runs (tokens and times per iteration arbitrary positive rationals).
 (ii) prose after the proof: "by maximizing iteration-level utility, we can minimize end-to-end TPOT".
     Exact instance where the theorem holds and that sentence is false.  Baseline iteration = (1 token, time 1), always
     available (K = 0).  Iterations alternate between two contexts:
        A: K=0 -> (1, 1) u=1;   K=a -> (3 tokens, time 6/5) u=5/2;   K=b -> (20 tokens, time 10) u=2
        B: K=0 -> (1, 1) u=1;   K>0 -> (11/10 tokens, time 2) u=11/20   (speculation hurts in B)
     Per-iteration utility maximisation picks A:K=a, B:K=0 -> 4 tokens / 11/5 time, TPOT 11/20.
     The policy A:K=b, B:K=0 has lower utility in every A iteration (2 < 5/2) and TPOT 11/21 < 11/20."""
from fractions import Fraction as F
import random, itertools
rng = random.Random(20675)
for _ in range(2000):
    I = rng.randint(1, 30); tok = [F(rng.randint(1, 9)) for _ in range(I)]; tim = [F(rng.randint(1, 40), 10) for _ in range(I)]
    t_base = F(rng.randint(1, 20), 10)                      # baseline: 1 token per iteration, time t_base
    ETR = sum(tok) / I; t_iter = sum(tim) / I; U = ETR / (t_iter / t_base); t_spec = sum(tim) / sum(tok)
    assert t_spec == t_base / U
A = {"0": (F(1), F(1)), "a": (F(3), F(6, 5)), "b": (F(20), F(10))}; B = {"0": (F(1), F(1)), "s": (F(11, 10), F(2))}
util = lambda o: o[0] / o[1]
res = {}
for ka, kb in itertools.product(A, B):
    tk = A[ka][0] + B[kb][0]; tm = A[ka][1] + B[kb][1]; res[(ka, kb)] = tm / tk
    assert tm / tk == 1 / ((tk / 2) / (tm / 2))             # the theorem's identity holds for every policy (t_base = 1)
greedy = (max(A, key=lambda k: util(A[k])), max(B, key=lambda k: util(B[k]))); best = min(res, key=res.get)
print("per-iteration utility-maximising policy:", greedy, "TPOT", res[greedy], " | TPOT-minimising policy:", best, "TPOT", res[best])
assert greedy == ("a", "0") and best == ("b", "0") and res[best] < res[greedy]
print("identity exact on 2000 random runs; iteration-level utility maximisation is not TPOT-optimal on the instance")
