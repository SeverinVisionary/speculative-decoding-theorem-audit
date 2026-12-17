#!/usr/bin/env python3
"""Check, arXiv 2412.18910v1 (AdaEAGLE) Lemma 1 (App. A): under Assumption 1 (a longer verified history never
lowers the acceptance of the draft token at a position), drafting exactly up to the first rejection minimises the number
of target forward passes, also when the draft depends on the history length (EAGLE).
Finite model, greedy decoding: acc[j][m] in {0,1} = whether the draft token at position m, drafted from formal history
length j < m, matches the formal token.  Assumption 1: acc[j][m] >= acc[j'][m] for j' < j < m.  One iteration from j with
draft length k accepts a = min(k, run(j)) tokens (run = leading ones of acc[j][j+1:]) and the target adds one token:
j -> j + a + 1, one target pass.  Exhaustive over ALL tables satisfying Assumption 1 for n <= 6 positions; the
minimum number of passes over all draft-length policies (DP) is compared with the lemma's policy k = run(j)."""
import itertools, functools
def tables(n):
    cells = [(j, m) for m in range(1, n + 1) for j in range(m)]
    for bits in itertools.product((0, 1), repeat=len(cells)):
        acc = dict(zip(cells, bits))
        if all(acc[(j, m)] >= acc[(j - 1, m)] for (j, m) in cells if j >= 1): yield acc
tot = bad = 0
for n in range(1, 7):
    for acc in tables(n):
        def run(j):
            r = 0
            while j + r + 1 <= n and acc[(j, j + r + 1)]: r += 1
            return r
        @functools.lru_cache(None)
        def best(j):
            if j >= n: return 0
            return 1 + min(best(min(n, j + a + 1)) for a in range(run(j) + 1))
        j = passes = 0
        while j < n: j = min(n, j + run(j) + 1); passes += 1
        tot += 1; bad += passes != best(0)
print("tables satisfying Assumption 1:", tot, " lemma policy not optimal on:", bad); assert bad == 0
# without Assumption 1 the lemma's policy can lose (the paper's own remark): count for n = 5
n, lose, cnt = 5, 0, 0
cells = [(j, m) for m in range(1, n + 1) for j in range(m)]
for bits in itertools.product((0, 1), repeat=len(cells)):
    acc = dict(zip(cells, bits)); cnt += 1
    def run(j):
        r = 0
        while j + r + 1 <= n and acc[(j, j + r + 1)]: r += 1
        return r
    @functools.lru_cache(None)
    def best(j):
        if j >= n: return 0
        return 1 + min(best(min(n, j + a + 1)) for a in range(run(j) + 1))
    j = passes = 0
    while j < n: j = min(n, j + run(j) + 1); passes += 1
    lose += passes != best(0)
print(f"without Assumption 1 (n=5): policy suboptimal on {lose}/{cnt} tables")
