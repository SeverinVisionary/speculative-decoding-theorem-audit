#!/usr/bin/env python3
"""Check, arXiv 2505.20316v1 (RSD) Thm 1 (Monotonicity): if i*_T < K then i*_t < i*_{t+1} for all t < T.
i*_t = longest prefix of sigma_{t-1} consistent with greedy decoding; sigma_t keeps that prefix, puts the greedy item at
position i*_t + 1 and fills the tail arbitrarily (Eq. def_sigma).  Exhaustive over every tail realisation (the claim is
per trajectory), every initial ranking, random deterministic greedy tables g(prefix).  Two conventions for the argmax
(not stated in the paper): over items not yet in the prefix, or over all items.  1-based positions, i* in 0..K."""
import itertools, random
rng = random.Random(20316)
def istar(sig, g):
    i = 0
    while i < len(sig) and sig[i] == g[tuple(sig[:i])]: i += 1
    return i
def run(K, T, restrict):
    items = tuple(range(K)); g = {}
    for L in range(K):
        for pre in itertools.product(items, repeat=L):
            pool = [d for d in items if d not in pre] if restrict else list(items)
            g[pre] = rng.choice(pool) if pool else None
    viol = traj = 0
    def rec(sig_prev, t, seq):                       # seq = [i*_1, ..., i*_t]
        nonlocal viol, traj
        it = istar(sig_prev, g); seq = seq + [it]
        if t == T:
            traj += 1
            if seq[-1] < K and any(seq[k] >= seq[k + 1] for k in range(len(seq) - 1)): viol += 1
            return
        if it == K: rec(sig_prev, t + 1, seq); return
        head = list(sig_prev[:it]) + [g[tuple(sig_prev[:it])]]
        rest = [d for d in items if d not in head]
        tails = set(itertools.permutations(rest, K - len(head))) if len(rest) >= K - len(head) else set(itertools.product(items, repeat=K - len(head)))
        for tail in tails: rec(tuple(head) + tuple(tail), t + 1, seq)
    for s0 in itertools.permutations(items): rec(s0, 1, [])
    return viol, traj
tot = 0
for restrict in (True, False):
    for K in (2, 3, 4):
        for T in range(2, K + 3):
            for rep in range(6 if K < 4 else 2):
                v, n = run(K, T, restrict); tot += n
                assert v == 0, (K, T, restrict)
print("trajectories checked exhaustively:", tot, "violations: 0")
