#!/usr/bin/env python3
"""Check, arXiv 2609.00355v3 (GLANCE) Theorem 1 (lossless greedy equivalence): with exact verifier rows and unique
argmax, for ANY candidate tree the round loop of Algorithm 1 commits exactly the target's greedy sequence.
Finite model: target greedy token g(prefix) from a random table (unique by construction), arbitrary prefix-closed
candidate trees per round (random, including empty and adversarial ones).  Compared token for token."""
import random, itertools
rng = random.Random(355)
def run(V, T, L, N):
    memo = {}
    def g(pre):
        if pre not in memo: memo[pre] = rng.randrange(V)
        return memo[pre]
    greedy = []
    for _ in range(T): greedy.append(g(tuple(greedy)))
    out = [g(())]                                           # first root: the target's own first token
    while len(out) < T:
        base = tuple(out)                                   # committed prefix incl. pending root
        tree = set()
        for _ in range(N):                                  # random prefix-closed tree after the root
            path = tuple(rng.randrange(V) for _ in range(rng.randint(1, L)))
            for d in range(1, len(path) + 1): tree.add(path[:d])
        v = ()
        while True:
            t = g(base + v)                                 # verifier row at the node = exact target conditional
            if v + (t,) in tree and len(v) < L: out.append(t); v = v + (t,)
            else: out.append(t); break                      # correction token becomes the next root
    return out[:T] == greedy[:T]
n = 0
for _ in range(4000):
    assert run(rng.randint(2, 4), rng.randint(1, 12), rng.randint(1, 4), rng.randint(0, 8)); n += 1
print("runs:", n, "- committed sequence equals the target greedy sequence in all (any tree)")
