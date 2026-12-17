"""PAD (arXiv 2511.00351v1) Lemma 1, a directed check in stratum T, outside the primary count.
Exact instance within the paper's definitions (Def. 1-3, inference rule of Sec. 3.2-3.3): binary utility, two
steps, a perfect pivot oracle. Utility under the target is 27/50; under PAD it is 23/50 (437/1000 if the rejected
token is replaced by a fresh target sample, as the proof reads it). Exact Fractions."""
from fractions import Fraction as F
# Step 1 tokens A, B, C. After A: step 2 tokens g (u=1), b (u=0), target = draft = (3/5, 2/5). After B: u=0. After C: u=1.
p1 = {'A': F(8, 20), 'B': F(6, 20), 'C': F(6, 20)}; q1 = {'A': F(12, 20), 'B': F(7, 20), 'C': F(1, 20)}
p2 = {'g': F(3, 5), 'b': F(2, 5)}; q2 = dict(p2)
U_after = {'A': sum(p2[t] * (1 if t == 'g' else 0) for t in p2), 'B': F(0), 'C': F(1)}
U_root = sum(p1[t] * U_after[t] for t in p1)
eps = F(0)
pivot1 = {t: (U_after[t] <= U_root - eps) for t in p1}             # Def. 3 as printed
pivot2 = {'g': F(1) <= U_after['A'] - eps, 'b': F(0) <= U_after['A'] - eps}
def pad_step(p, q, pivot, resid):
    out = {t: F(0) for t in p}
    for t in q:
        a = min(F(1), p[t] / q[t])
        acc = a if pivot[t] else F(1)          # perfect oracle: a non-pivot overrides the rejection
        out[t] += q[t] * acc
        rej = q[t] * (1 - acc)
        if rej:
            r = {s: max(F(0), p[s] - q[s]) for s in p} if resid == 'sd' else dict(p)
            Z = sum(r.values())
            for s in r: out[s] += rej * r[s] / Z
    return out
U = {}
for resid in ('sd', 'target'):
    o1 = pad_step(p1, q1, pivot1, resid); o2 = pad_step(p2, q2, pivot2, resid)
    U[resid] = o1['A'] * o2['g'] + o1['C']
    print('PAD', resid, 'U_PAD', U[resid], 'U_target', U_root)
assert pad_step(p1, q1, {t: True for t in p1}, 'sd') == p1       # with every token a pivot, plain SD is lossless
assert U_root == F(27, 50) and U['sd'] == F(23, 50) and U['target'] == F(437, 1000)
print('OK: PAD utility 23/50 against target 27/50')
