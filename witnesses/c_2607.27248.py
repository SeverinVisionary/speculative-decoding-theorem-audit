#!/usr/bin/env python3
"""Check, arXiv 2607.27248 Thm (routing superiority). The proof reduces to two pointwise facts about
d = sqrt(JS): (i) d is a metric (triangle inequality); (ii) on any finite state space with weights, if the
assumptions and tau >= 4 eps_B^2, eps_A > sqrt(tau)+eps_B hold and both gate events have positive mass, then
L(tau) < min(L(A), L(B)). Float search (logs), so this supports HOLDS only; no verdict rests on float equality."""
import math, random
def js(p, q):
    m = [(a + b) / 2 for a, b in zip(p, q)]
    kl = lambda a, b: sum(x * math.log(x / y) for x, y in zip(a, b) if x > 0)
    return max(0.0, 0.5 * kl(p, m) + 0.5 * kl(q, m))
rng = random.Random(5)
def rd(V, conc=1.0):
    w = [rng.random() ** conc for _ in range(V)]; s = sum(w); return [x / s for x in w]
viol = 0
for _ in range(200000):
    p, q, r = rd(3), rd(3), rd(3)
    if math.sqrt(js(p, q)) > math.sqrt(js(p, r)) + math.sqrt(js(r, q)) + 1e-12: viol += 1
print("triangle-inequality violations of sqrt(JS):", viol, "/ 200000")
tested = 0
for _ in range(400000):
    S = rng.choice([2, 3, 4]); w = rd(S)
    r = [rd(3) for _ in range(S)]
    pB = [[0.9 * a + 0.1 * b for a, b in zip(r[s], rd(3))] for s in range(S)]         # B close to target everywhere
    pA = [rd(3, rng.choice([1, 6])) if rng.random() < .5 else [0.97 * a + 0.03 * b for a, b in zip(r[s], rd(3))] for s in range(S)]
    dA = [math.sqrt(js(pA[s], r[s])) for s in range(S)]; dB = [math.sqrt(js(pB[s], r[s])) for s in range(S)]
    epsB = max(dB); Hin = [dB[s] - dA[s] > 1e-9 for s in range(S)]
    if not any(Hin) or all(Hin): continue
    delta = min(dB[s] - dA[s] for s in range(S) if Hin[s]); epsA = min(dA[s] for s in range(S) if not Hin[s])
    tau = 4 * epsB ** 2 * (1 + rng.random())
    if not (epsA > math.sqrt(tau) + epsB + 1e-9): continue
    sdiv = [js(pA[s], pB[s]) for s in range(S)]; g = [x > tau for x in sdiv]
    if all(g) or not any(g): continue                                                 # paper's non-triviality remark
    LA = sum(w[s] * dA[s] ** 2 for s in range(S)); LB = sum(w[s] * dB[s] ** 2 for s in range(S))
    Lt = sum(w[s] * (dB[s] ** 2 if g[s] else dA[s] ** 2) for s in range(S))
    assert Lt < min(LA, LB) - 1e-15, (Lt, LA, LB); tested += 1
print("instances satisfying all hypotheses:", tested, "- conclusion held on all")
