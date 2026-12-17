#!/usr/bin/env python3
"""Check, arXiv 2610.02670v1 (LEAP) Proposition 1 (prop:commit): a proposal a^_j is committed only if a^_{<j} = a_{<j}.
With A = min{j : a^_j != a_j} - 1 (the paper's commit rule) this holds by construction; the script only confirms that the
rule as printed implies the statement on every proposal/target pair of length k <= 5 over a 3-action alphabet."""
import itertools
n = 0
for k in range(1, 6):
    for prop in itertools.product(range(3), repeat=k):
        for tgt in itertools.product(range(3), repeat=k):
            mism = [j for j in range(k) if prop[j] != tgt[j]]
            A = (mism[0] if mism else k)                      # number of leading matches
            for j in range(A): assert prop[:j] == tgt[:j]     # every committed proposal has a teacher-forced prefix
            n += 1
print("pairs:", n, "- holds (tautological given the commit rule)")
