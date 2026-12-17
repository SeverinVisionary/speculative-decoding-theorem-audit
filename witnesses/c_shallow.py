"""How shallow are the seven failures?  (SHALLOW.md)

For each failed statement: (i) the fraction of small instances that refute it under a stated, seeded sampling law of
ours, at the smallest size where it can fail; (ii) for five of them a parameterised family with a closed form, checked
exactly on a grid.  Part S is the selection-error experiment for 2510.20064: what a learner fed the paper's estimator
picks from a pool of drafters.  Exact Fractions unless a block says "float".  Single thread, under a minute.
The sampling laws are ours (integer weights 1..9, normalised); the fractions describe these laws, not real models.
"""
from fractions import Fraction as F
from itertools import product
import math
import random

rng = random.Random(2026112102)


def rd(n, lo=1, hi=9):
    w = [rng.randint(lo, hi) for _ in range(n)]
    s = sum(w)
    return [F(x, s) for x in w]


# ------------------------------------------------------------------ 2510.20064 Thm 3
def sd_lengths(p, q, V, K):
    """(paper's estimator in expectation, 1 + E[#accepted], repaired estimator in expectation)."""
    gam = lambda pre: sum(min(p[pre][v], q[pre][v]) for v in range(V))
    a = lambda pre, x: min(F(1), q[pre][x] / p[pre][x])
    est = cor = F(0)
    for xs in product(range(V), repeat=K):
        w = F(1)
        for k in range(K):
            w *= p[xs[:k]][xs[k]]
        if w == 0:
            continue
        g = [gam(xs[:k]) for k in range(K)] + [F(0)]
        b = [a(xs[:k], xs[k]) for k in range(K)] + [F(0)]
        e = c = F(0)
        pg = pb = F(1)
        for k in range(1, K + 2):
            e += k * (1 - g[k - 1]) * pg
            pg *= g[k - 1]
            c += k * (1 - b[k - 1]) * pb
            pb *= b[k - 1]
        est += w * e
        cor += w * c
    acc = F(0)
    stack = [((), F(1))]
    while stack:
        pre, pr = stack.pop()
        if len(pre) == K:
            continue
        for v in range(V):
            m = pr * min(p[pre][v], q[pre][v])
            acc += m
            stack.append((pre + (v,), m))
    return est, 1 + acc, cor


def model(V, K):
    return {t: rd(V) for k in range(K) for t in product(range(V), repeat=k)}


def s1():
    bad = 0
    n = 2000
    for _ in range(n):
        p, q = model(2, 2), model(2, 2)
        est, tru, cor = sd_lengths(p, q, 2, 2)
        assert cor == tru
        bad += est != tru
    print(f"2510.20064  V=2, K=2: identity refuted on {bad}/{n}; repaired estimator exact on {n}/{n}")
    # family: p uniform at every prefix; q(root) = (a, 1-a), a in [1/2, 1]; q = p after token 0; q = (1, 0) after 1.
    h = F(1, 2)
    for i in range(0, 51):
        a = h + F(i, 100)
        p = {(): [h, h], (0,): [h, h], (1,): [h, h]}
        q = {(): [a, 1 - a], (0,): [h, h], (1,): [F(1), F(0)]}
        est, tru, _ = sd_lengths(p, q, 2, 2)
        assert est - tru == (1 - 2 * a) / 8
    print("2510.20064  family a in [1/2, 1]: estimator - truth = (1 - 2a)/8 exactly (51 grid points); zero only at a = 1/2")
    # deterministic target (temperature 0, the setting of the paper's released scripts): the law of the next target
    # token is a point mass, so gamma_k = q(x_k) = a_k and the paper's estimator is exact.
    n = 0
    for _ in range(500):
        V, K = rng.choice([2, 3]), rng.choice([2, 3])
        p = {t: [F(int(v == j)) for v in range(V)] for k in range(K) for t in product(range(V), repeat=k)
             for j in [rng.randrange(V)]}
        est, tru, cor = sd_lengths(p, model(V, K), V, K)
        assert est == tru == cor
        n += 1
    print(f"2510.20064  point-mass target (greedy decoding): the paper's estimator is exact on {n}/{n}")


def selection():
    """A full-information learner on a stationary prompt distribution converges to the drafter with the best expected
    loss it is fed.  So its limit choice is argmax of the estimator; compare with argmax of the true length."""
    print("2510.20064  selection from a pool of M random drafters (limit choice of a learner fed the estimator):")
    for V, K, n in ((2, 2, 1000), (3, 3, 300)):
        for M in (2, 4, 8):
            wrong = 0
            loss = F(0)
            worst = F(0)
            bias = F(0)
            for _ in range(n):
                p = model(V, K)
                res = [sd_lengths(p, model(V, K), V, K) for _ in range(M)]
                tru = [r[1] for r in res]
                est = [r[0] for r in res]
                assert all(r[2] == r[1] for r in res)                 # repaired estimator: no selection error
                pick = max(range(M), key=lambda i: est[i])
                best = max(tru)
                rel = (best - tru[pick]) / best
                wrong += tru[pick] < best
                loss += rel
                worst = max(worst, rel)
                bias += sum(abs(e - t) / t for e, t in zip(est, tru)) / M
            print(f"    V={V} K={K} M={M}: wrong pick {wrong}/{n} = {wrong / n:.1%}; mean relative length lost "
                  f"{float(loss / n):.3%}, largest {float(worst):.1%}; mean |bias| {float(bias / n):.2%}")


# ------------------------------------------------------------------ 2508.15044 Thm 1
def sss(ref, d, w):
    n = len(ref)
    Zd = sum(d[y] * w[y] for y in range(n))
    dr = [d[y] * w[y] / Zd for y in range(n)]
    acc = [dr[y] * min(F(1), ref[y] / d[y]) for y in range(n)]
    A = sum(acc)
    bon = [w[y] * max(F(0), ref[y] - d[y]) for y in range(n)]
    B = sum(bon)
    out = [acc[y] + ((1 - A) * bon[y] / B if B else 0) for y in range(n)]
    Zr = sum(ref[y] * w[y] for y in range(n))
    return out, [ref[y] * w[y] / Zr for y in range(n)]


def s2():
    for V in (2, 3):
        bad = 0
        n = 2000
        tvs = []
        for _ in range(n):
            ref, d = rd(V), rd(V)
            w = [F(rng.randint(1, 9)) for _ in range(V)]
            out, star = sss(ref, d, w)
            assert sum(out) == 1
            bad += out != star
            tvs.append(sum(abs(a - b) for a, b in zip(out, star)) / 2)
        tvs.sort()
        print(f"2508.15044  one position, V={V}: output differs from the optimum on {bad}/{n}; "
              f"TV median {float(tvs[n // 2]):.3f}, largest {float(tvs[-1]):.3f}")
    # the released code (code/repos.tsv): accept w.p. min(1, ref/d_r) with the aligned draft d_r in the
    # denominator; on rejection the replacement law is proportional to ref * d_r / d_sft (sampled here; the code
    # takes its argmax).  Under the theorem's hypothesis d_r = d_sft w / Z that replacement law is the optimum itself.
    bad = 0
    for _ in range(2000):
        ref, d = rd(3), rd(3)
        w = [F(rng.randint(1, 9)) for _ in range(3)]
        Z = sum(a * b for a, b in zip(d, w))
        dr = [a * b / Z for a, b in zip(d, w)]
        Zr = sum(a * b for a, b in zip(ref, w))
        star = [a * b / Zr for a, b in zip(ref, w)]
        acc = [min(dr[y], ref[y]) for y in range(3)]
        res = [ref[y] * dr[y] / d[y] for y in range(3)]
        assert [x / sum(res) for x in res] == star
        out = [acc[y] + (1 - sum(acc)) * star[y] for y in range(3)]
        bad += out != star
    print(f"2508.15044  the sampler as coded (replacement sampled): differs from the optimum on {bad}/2000")
    for t in range(1, 40):                      # family of CONSEQUENCES.md, now asserted
        t = F(t)
        out, star = sss([F(1, 2), F(1, 2)], [F(3, 4), F(1, 4)], [F(1), t])
        assert sum(abs(a - b) for a, b in zip(out, star)) / 2 == (t - 1) / ((t + 1) * (t + 3))
    # maximum of (t-1)/((t+1)(t+3)) over t > 1: derivative zero at t = 1 + 2 sqrt 2, value (3 - 2 sqrt 2)/2
    print("2508.15044  family ref (1/2,1/2), draft (3/4,1/4), reward ratio t: TV = (t-1)/((t+1)(t+3)) exactly for "
          f"t = 1..39; largest at t = 1 + 2 sqrt 2, TV = {(3 - 2 * math.sqrt(2)) / 2:.4f}")


# ------------------------------------------------------------------ 2601.11652 Thm 1
def waste(PR, law, K):
    EW = F(0)
    FP = {}
    for r, pr in PR.items():
        d = law[r]
        for z, pz in d.items():
            run = next((i for i, v in enumerate(z) if v == 0), K)
            EW += pr * pz * max(run - (r - 1), 0)
        if r <= K:
            FP[r] = sum(pz for z, pz in d.items() if z[r - 1] == 1)
    return EW, FP


def s3():
    K = 2
    zs = list(product((0, 1), repeat=K))
    hyp = bad = 0
    tries = 0
    while hyp < 2000:
        tries += 1
        PR = dict(zip(range(1, K + 2), rd(K + 1)))
        lawA = {r: dict(zip(zs, rd(len(zs)))) for r in PR}
        lawB = {r: dict(zip(zs, rd(len(zs)))) for r in PR}
        wA, fA = waste(PR, lawA, K)
        wB, fB = waste(PR, lawB, K)
        if all(fB[r] <= fA[r] for r in fA):
            hyp += 1
            bad += wB > wA
    print(f"2601.11652  K_max=2: of {hyp} random predictor pairs meeting the hypothesis ({tries} drawn), "
          f"the conclusion fails on {bad} = {bad / hyp:.1%}")
    # family: theta is right up to R, raises one false alarm w.p. a, then stops; theta' is all-ones w.p. b, else stops
    # at once.  R uniform on 1..K+1.  Hypothesis: b <= a.  Waste: a K/(K+1) against b K/2.  Fails iff 2a/(K+1) < b <= a.
    for K in (1, 2, 3, 4, 5, 8):
        zs = list(product((0, 1), repeat=K))
        PR = {r: F(1, K + 1) for r in range(1, K + 2)}
        for a, b in product([F(i, 10) for i in range(1, 11)], repeat=2):
            if b > a:
                continue
            lawA = {}
            for r in PR:
                z0 = tuple(1 if i < r else 0 for i in range(1, K + 1))
                z1 = tuple(1 if i <= r else 0 for i in range(1, K + 1))
                lawA[r] = {z0: F(1)} if r > K else {z0: 1 - a, z1: a}
            lawB = {r: ({(1,) * K: b, (0,) * K: 1 - b} if b < 1 else {(1,) * K: F(1)}) for r in PR}
            wA, fA = waste(PR, lawA, K)
            wB, fB = waste(PR, lawB, K)
            assert all(fB[r] <= fA[r] for r in fA)
            assert wA == a * K / (K + 1) and wB == b * K / 2
            assert (wB > wA) == (b > 2 * a / (K + 1))
    print("2601.11652  family (a, b), K_max in {1,2,3,4,5,8}: waste a K/(K+1) against b K/2; the theorem fails iff "
          "2a/(K+1) < b <= a; never at K_max = 1; waste ratio up to (K+1)/2 (4.5 at the paper's K_max = 8)")


# ------------------------------------------------------------------ 2604.15244 Thm 1
def s4():
    # independent identical steps; a step is incorrect w.p. pi and then rejected w.p. rho = 1 - delta; correct steps
    # are always accepted (eps = 0).  C_T = number of rejected steps (the paper's exponent).
    n = bad_e = bad_m = 0
    for T in (1, 2, 3):
        for pi, rho in product([F(i, 10) for i in range(1, 11)], [F(i, 10) for i in range(1, 10)]):
            good = (1 - pi * (1 - rho)) ** T
            bound_exp = (1 - pi * rho * (1 - rho)) ** T            # E[(1-delta)^{C_T}], C_T ~ Bin(T, pi rho)
            assert good - bound_exp < 0
            if T == 1:
                assert good - bound_exp == -pi * (1 - rho) ** 2
            n += 1
            bad_e += good < bound_exp
            bad_m += float(good) < float(rho) ** (T * float(pi * rho))   # (1-delta)^{E C_T}, float
    print(f"2604.15244  independent steps, T in {{1,2,3}}, grid of {n} (pi, rho): claimed bound exceeds the "
          f"probability on {bad_e}/{n} with E[(1-d)^C_T] and on {bad_m}/{n} with (1-d)^E[C_T] (float); "
          "at T = 1 the gap is exactly pi (1-rho)^2, so one step suffices")


# ------------------------------------------------------------------ 2605.18817 Prop. 1 (float for the threshold)
def s5():
    # one-row family of the verdict file: logit shift s at the masked row, claimed bound s/L, TV = sigmoid(s) - 1/2.
    g = lambda s: s / (1 / (1 + math.exp(-s)) - 0.5)               # the claim fails iff L > g(s)
    assert all(g(s) > 4 for s in (1e-3, 0.1, 1, 3)) and abs(g(1e-4) - 4) < 1e-6
    assert all(g(a) < g(b) for a, b in zip((0.01, 0.1, 1, 2), (0.1, 1, 2, 4)))
    rows = []
    for L in (5, 16, 64, 512):
        lo, hi = 1e-9, 1e4
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if g(mid) < L else (lo, mid)
        rows.append(f"L={L}: s < {lo:.2f}")
    print("2605.18817  (float) one-row family, shift s: TV = sigmoid(s) - 1/2 against claimed s/L; fails iff "
          "L > s/(sigmoid(s) - 1/2), which is > 4 and increasing; so never for L <= 4, and for " + "; ".join(rows))


# ------------------------------------------------------------------ 2606.12370 Prop. 1 (float)
def s6():
    H = lambda p: -sum(x * math.log(x) for x in p if x > 0)
    for n in (3, 5, 10):
        disc = 0
        N = 20000
        for _ in range(N):
            cut = sorted(rng.random() for _ in range(n - 1))
            p = [b - a for a, b in zip([0] + cut, cut + [1])]
            cut = sorted(rng.random() for _ in range(n - 1))
            q = [b - a for a, b in zip([0] + cut, cut + [1])]
            disc += (H(p) - H(q)) * (max(p) - max(q)) > 0
        print(f"2606.12370  (float) {n} tokens, pairs uniform on the simplex: higher entropy with higher maximum "
              f"on {disc}/{N} = {disc / N:.1%}")
    # width of the band of max p at fixed entropy, three tokens: smallest max is on (m, m, 1-2m) or (m, 1-m, 0)
    # branches, largest on (m, (1-m)/2, (1-m)/2); scan a grid.
    pts = []
    G = 400
    for i in range(G + 1):
        for j in range(G + 1 - i):
            p = (i / G, j / G, (G - i - j) / G)
            pts.append((H(p), max(p)))
    for h in (0.3, math.log(2), 0.9, 1.05):
        ms = [m for hh, m in pts if abs(hh - h) < 0.004]
        print(f"2606.12370  (float) three tokens, entropy {h:.3f}: max p ranges over [{min(ms):.3f}, {max(ms):.3f}]")


# ------------------------------------------------------------------ 2506.03700 Lemma
def s7():
    # |V| = 2, d = 1: E = E* T has a solution iff E is parallel to E*.  Integer entries in -3..3, E* nonzero.
    tot = ok = 0
    for e1, e2, s1_, s2_ in product(range(-3, 4), repeat=4):
        if (s1_, s2_) == (0, 0):
            continue
        tot += 1
        ok += e1 * s2_ - e2 * s1_ == 0
    print(f"2506.03700  |V|=2, d=1, integer entries in -3..3: the lemma's conclusion holds on {ok}/{tot} "
          f"= {ok / tot:.1%} (a measure-zero set over the reals: d^2 of |V| d dimensions)")


if __name__ == "__main__":
    s1(); selection(); s2(); s3(); s4(); s5(); s6(); s7()
    print("OK")
