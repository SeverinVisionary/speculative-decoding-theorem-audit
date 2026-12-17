#!/usr/bin/env python3
"""Check, arXiv 2609.34538 Prop. 1 (Greedy target preservation).
Deterministic target next-token map g(prefix) (random table, fixed tie-break folded into the table), stopping rule =
EOS token or length cap.  Speculative step: arbitrary proposals y_1..y_w; accept while y_i == g(prefix+y_<i); at first
mismatch emit g(.) and discard the suffix; if all m=w tested proposals agree no extra token is emitted (paper's m=w rule).
Claim: emitted sequence == target AR, for any proposal procedure (random, adversarial-wrong, oracle-right, mixed)."""
import random
random.seed(34538)
V, EOS, CAP = 4, 0, 12
def run(trials=4000):
    bad = 0
    for _ in range(trials):
        tab = {}
        g = lambda pre: tab.setdefault(pre, random.randrange(V))
        ar = [1]
        while len(ar) < CAP and ar[-1] != EOS: ar.append(g(tuple(ar)))
        mode = random.choice(["rand", "wrong", "right", "mix"])
        out = [1]
        while len(out) < CAP and out[-1] != EOS:
            w = random.randint(1, 5); pre = list(out)
            for i in range(w):
                t = g(tuple(pre))
                y = {"rand": random.randrange(V), "wrong": (t + 1) % V, "right": t,
                     "mix": t if random.random() < .7 else random.randrange(V)}[mode]
                pre.append(t)                       # accepted proposal equals t; on mismatch the target token is emitted
                if y != t or t == EOS or len(pre) >= CAP: break
            out = pre
        bad += out != ar
    return trials, bad
n, bad = run(); print("instances:", n, " sequences differing from target AR:", bad)
