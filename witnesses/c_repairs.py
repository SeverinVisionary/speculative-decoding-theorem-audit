"""Checks of the repaired statements in REPAIRS.md (R1-R7).

Written independently of the per-paper check scripts. Exact (fractions.Fraction) unless a block says "float".
Each block prints what it tested and asserts. Single thread, a few seconds.
"""
from fractions import Fraction as F
from itertools import product
import math
import random

rng = random.Random(20261121)


def rand_dist(n, lo=1, hi=9):
    w = [rng.randint(lo, hi) for _ in range(n)]
    s = sum(w)
    return [F(x, s) for x in w]


# ---------------------------------------------------------------- R1 (2510.20064)
def r1():
    n_inst = 0
    for _ in range(1500):
        V, K = rng.choice([2, 3]), rng.choice([1, 2, 3])
        p, q = {}, {}
        for k in range(K):
            for h in product(range(V), repeat=k):
                p[h], q[h] = rand_dist(V), rand_dist(V)
        # true E[# accepted] under standard SD: draft y_k ~ q(.|y_<k), accept w.p. min(1, p/q), stop at first reject
        def true_len(h, reach):
            if len(h) == K:
                return F(0)
            tot = F(0)
            for y in range(V):
                acc = q[h][y] * min(F(1), p[h][y] / q[h][y])
                tot += reach * acc * 1 + true_len(h + (y,), reach * acc)
            return tot
        EN = true_len((), F(1))
        # repaired estimator on x ~ p
        est = F(0)
        for x in product(range(V), repeat=K):
            w, a = F(1), []
            for k in range(K):
                h = x[:k]
                w *= p[h][x[k]]
                a.append(min(F(1), q[h][x[k]] / p[h][x[k]]))
            a.append(F(0))
            val, pref = F(0), F(1)
            for k in range(1, K + 2):
                val += k * (1 - a[k - 1]) * pref
                pref *= a[k - 1]
            # pathwise Abel identity: estimator = 1 + sum_k prod_{j<=k} a_j
            s, pr = F(1), F(1)
            for k in range(K):
                pr *= a[k]
                s += pr
            assert val == s
            assert 1 <= val <= K + 1
            est += w * val
        assert est == 1 + EN, (est, EN)
        n_inst += 1
    print(f"R1 repaired estimator unbiased for 1 + E[#accepted]: {n_inst}/{n_inst} random instances; "
          "pathwise identity and range [1, K+1] hold")


# ---------------------------------------------------------------- R2 (2508.15044)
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
    star = [ref[y] * w[y] / Zr for y in range(n)]
    return out, star, Zd, Zr


def r2():
    n_iff = n_eq = 0
    for _ in range(3000):
        n = rng.randint(2, 5)
        ref, d = rand_dist(n), rand_dist(n)
        w = [F(rng.randint(1, 9), rng.randint(1, 9)) for _ in range(n)]
        if rng.random() < 0.3 and ref != d:
            # force equal partition functions: move w along a direction u with sum (d - ref) u = 0
            diff = [d[y] - ref[y] for y in range(n)]
            i = next(y for y in range(n) if diff[y] != 0)
            rest = sum(diff[y] * w[y] for y in range(n) if y != i)
            wi = -rest / diff[i]
            if wi <= 0:
                continue
            w[i] = wi
            n_eq += 1
        out, star, Zd, Zr = sss(ref, d, w)
        assert sum(out) == 1
        assert (out == star) == (Zd == Zr or ref == d)
        n_iff += 1
    print(f"R2 SSS = pi* iff Z_d = Z_ref or d = ref (full support): {n_iff}/{n_iff}; {n_eq} built with Z_d = Z_ref")
    # boundary case outside full support: ref supported on S, d = c*ref on S
    ref = [F(1, 3), F(2, 3), F(0)]
    d = [F(1, 6), F(1, 3), F(1, 2)]
    w = [F(1), F(5), F(7)]
    out, star, Zd, Zr = sss(ref, d, w)
    assert out == star and Zd != Zr
    print(f"R2 boundary: ref not full support, Z_d = {Zd} != Z_ref = {Zr}, output still equals pi* = {star}")
    # exact variant: accept with min(1, pi*/d^r), residual (pi* - d^r)_+
    for _ in range(500):
        n = rng.randint(2, 5)
        ref, d = rand_dist(n), rand_dist(n)
        w = [F(rng.randint(1, 9), rng.randint(1, 9)) for _ in range(n)]
        _, star, Zd, _ = sss(ref, d, w)
        dr = [d[y] * w[y] / Zd for y in range(n)]
        acc = [min(dr[y], star[y]) for y in range(n)]
        res = [max(F(0), star[y] - dr[y]) for y in range(n)]
        R = sum(res)
        out = [acc[y] + ((1 - sum(acc)) * res[y] / R if R else 0) for y in range(n)]
        assert out == star
    print("R2 variant with acceptance min(1, pi*/d^r): exact on 500/500")


# ---------------------------------------------------------------- R3 (2601.11652)
def r3():
    n = 0
    for _ in range(1500):
        Kmax = rng.choice([2, 3, 4])
        pR = rand_dist(Kmax + 1)                       # R in 1..Kmax+1
        # predictor theta: arbitrary joint law of Z given R
        zs = list(product([0, 1], repeat=Kmax))
        law = {r: rand_dist(len(zs)) for r in range(1, Kmax + 2)}
        # theta': Z' = Z AND M with an arbitrary mask law given (R, Z)  -> pointwise Z' <= Z
        mask = {(r, z): rand_dist(len(zs)) for r in range(1, Kmax + 2) for z in zs}

        def run(z):
            k = 0
            for b in z:
                if not b:
                    break
                k += 1
            return k

        EW = EW2 = B = B2 = F(0)
        tail = {}
        for r in range(1, Kmax + 2):
            fp = fp2 = F(0)
            for zi, z in enumerate(zs):
                pz = law[r][zi]
                W = max(0, run(z) - (r - 1))
                EW += pR[r - 1] * pz * W
                for k in range(1, Kmax + 1):
                    if run(z) >= k:
                        tail[(r, k)] = tail.get((r, k), F(0)) + pz
                if r <= Kmax and z[r - 1]:
                    fp += pz
                for mi, m in enumerate(zs):
                    z2 = tuple(a & b for a, b in zip(z, m))
                    pm = mask[(r, z)][mi]
                    W2 = max(0, run(z2) - (r - 1))
                    assert W2 <= W
                    EW2 += pR[r - 1] * pz * pm * W2
                    if r <= Kmax and z2[r - 1]:
                        fp2 += pz * pm
            if r <= Kmax:
                B += (Kmax - r + 1) * pR[r - 1] * fp
                B2 += (Kmax - r + 1) * pR[r - 1] * fp2
        # exact formula E[W] = sum_r P(R=r) sum_{k>=r} P(K>=k | R=r)
        form = sum(pR[r - 1] * tail.get((r, k), F(0)) for r in range(1, Kmax + 1) for k in range(r, Kmax + 1))
        assert form == EW
        assert EW <= B and EW2 <= B2 <= B and EW2 <= EW
        n += 1
    print(f"R3 waste formula, E[W] <= B, B' <= B and coupled W' <= W: {n}/{n} random joint laws")


# ---------------------------------------------------------------- R4 (2604.15244)
def r4():
    n = 0
    for _ in range(1500):
        T = rng.choice([2, 3, 4])
        delta = F(rng.randint(1, 9), 10)
        memo = {}

        def node(hist):
            # hist: tuple of (type, decision); type 1 = incorrect; decision 1 = accepted
            if hist not in memo:
                p_inc = F(rng.randint(0, 10), 10)
                acc_inc = delta * F(rng.randint(0, 10), 10)      # accept prob of an incorrect step <= delta
                acc_cor = F(rng.randint(0, 10), 10)
                memo[hist] = (p_inc, acc_inc, acc_cor)
            return memo[hist]

        def walk(hist, prob):
            if len(hist) == T:
                ninc = sum(t for t, _ in hist)
                good = all(not (t and a) for t, a in hist)
                return (prob * (1 / (1 - delta) ** ninc if good else 0), prob if good else F(0),
                        prob * (1 - delta) ** ninc, ninc if prob else 0)
            p_inc, acc_inc, acc_cor = node(hist)
            out = [F(0), F(0), F(0), 0]
            for t, pt in ((1, p_inc), (0, 1 - p_inc)):
                a = acc_inc if t else acc_cor
                for dec, pd in ((1, a), (0, 1 - a)):
                    r = walk(hist + ((t, dec),), prob * pt * pd)
                    out = [out[0] + r[0], out[1] + r[1], out[2] + r[2], max(out[3], r[3])]
            return out

        M, Pgood, _, nmax = walk((), F(1))
        assert M >= 1                                   # E[1_good (1-delta)^(-N_inc)] >= 1
        assert Pgood >= (1 - delta) ** nmax             # P(good) >= (1-delta)^n when N_inc <= n surely
        n += 1
    print(f"R4 sequential bound E[1_good (1-d)^-N] >= 1 and P(good) >= (1-d)^n: {n}/{n} random adaptive trees")
    # the in-expectation form P(good) >= E[(1-d)^N] is false when decisions change later steps
    d, m = F(1, 2), 3
    Pgood = (1 - d) * (1 - d) ** m                      # step 1 incorrect; if rejected, m more incorrect steps follow
    EN = (1 - d) * (1 - d) ** (1 + m) + d * (1 - d)
    assert Pgood < EN
    print(f"R4 adaptive counterexample to the in-expectation form: P(good) = {Pgood} < E[(1-d)^N] = {EN}")
    # fixed steps (decisions do not change the steps): equality-type bound holds per sequence
    for _ in range(300):
        T = rng.randint(1, 5)
        delta = F(rng.randint(1, 9), 10)
        types = [rng.randint(0, 1) for _ in range(T)]
        rej = [1 - delta * F(rng.randint(0, 10), 10) for _ in range(T)]
        pg = F(1)
        for t, r_ in zip(types, rej):
            if t:
                pg *= r_
        assert pg >= (1 - delta) ** sum(types)
    print("R4 fixed steps, independent decisions: P(good | steps) >= (1-d)^N_inc on 300/300")


# ---------------------------------------------------------------- R5 (2605.18817), float
def r5():
    worst = 0.0
    for _ in range(20000):
        n = rng.randint(2, 8)
        a = [rng.gauss(0, 2) for _ in range(n)]
        dl = [rng.gauss(0, rng.choice([0.01, 0.3, 2, 6])) for _ in range(n)]
        b = [x + y for x, y in zip(a, dl)]

        def sm(v):
            m = max(v)
            e = [math.exp(x - m) for x in v]
            s = sum(e)
            return [x / s for x in e]
        pa, pb = sm(a), sm(b)
        tv = 0.5 * sum(abs(x - y) for x, y in zip(pa, pb))
        rngd = max(dl) - min(dl)
        l2 = math.sqrt(sum(x * x for x in dl))
        assert tv <= rngd / 4 + 1e-12
        assert rngd / 4 <= l2 / (2 * math.sqrt(2)) + 1e-12
        worst = max(worst, tv / (rngd / 4))
    print(f"R5 (float) TV <= range/4 <= ||delta||_2/(2 sqrt 2): 20000/20000, max TV/(range/4) = {worst:.4f}")
    # exact: the audit's instance, TV = 1/4 with logit shift ln 3 at one coordinate: need 1/4 <= ln(3)/4, i.e. e <= 3
    e_upper = sum(F(1, math.factorial(k)) for k in range(11)) + F(1, 10 * math.factorial(10))
    assert e_upper < 3
    # tightness of the constant: two tokens, shift eps -> TV = tanh(eps/4)... ratio -> 1
    eps = 1e-4
    tv = 1 / (1 + math.exp(-eps)) - 0.5
    assert 0.999 < tv / (eps / 4) <= 1
    print("R5 instance (1/2,1/2) -> (3/4,1/4): 1/4 <= ln(3)/4 certified by e < 3; constant 1/4 is sharp as shift -> 0")


# ---------------------------------------------------------------- R6 (2606.12370), float
def r6():
    cnt = 0
    for n in (2, 3, 4, 5):
        for w in product(range(0, 9), repeat=n):
            if sum(w) == 0 or cnt > 6000 and rng.random() < 0.9:
                continue
            s = sum(w)
            p = [x / s for x in w]
            H = -sum(x * math.log(x) for x in p if x > 0)
            m = max(p)
            phi = -m * math.log(m) - ((1 - m) * math.log((1 - m) / (n - 1)) if m < 1 else 0)
            assert m >= math.exp(-H) - 1e-12
            assert H <= phi + 1e-12
            cnt += 1
    print(f"R6 (float) exp(-H) <= max p and H <= phi_n(max p): {cnt} grid laws")
    bad = 0
    for _ in range(2000):
        n = rng.randint(2, 8)
        z = [rng.gauss(0, 2) for _ in range(n)]
        prev = None
        for T in [0.2 + 0.2 * i for i in range(30)]:
            mz = max(z)
            e = [math.exp((x - mz) / T) for x in z]
            s = sum(e)
            p = [x / s for x in e]
            H = -sum(x * math.log(x) for x in p if x > 0)
            if prev and not (H >= prev[0] - 1e-12 and max(p) <= prev[1] + 1e-12):
                bad += 1
            prev = (H, max(p))
    assert bad == 0
    print("R6 (float) along a temperature path H rises and max p falls: 2000 random logit vectors, 30 temperatures")


# ---------------------------------------------------------------- R7 (2506.03700)
def solve(A, Bm):
    """Solve A X = B over Q for square invertible A (lists of Fractions)."""
    n = len(A)
    M = [row[:] + brow[:] for row, brow in zip(A, Bm)]
    for c in range(n):
        piv = next((r for r in range(c, n) if M[r][c] != 0), None)
        if piv is None:
            return None
        M[c], M[piv] = M[piv], M[c]
        M[c] = [x / M[c][c] for x in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                M[r] = [x - M[r][c] * y for x, y in zip(M[r], M[c])]
    return [row[n:] for row in M]


def mm(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]


def tr(A):
    return [list(r) for r in zip(*A)]


def r7():
    n_in = n_out = 0
    for _ in range(1500):
        V, d = rng.randint(2, 5), rng.randint(1, 3)
        if d >= V:
            continue
        Es = [[F(rng.randint(-3, 3)) for _ in range(d)] for _ in range(V)]
        G = mm(tr(Es), Es)
        if solve(G, [[F(0)] * d for _ in range(d)]) is None:
            continue                                     # E* not of full column rank
        if rng.random() < 0.5:
            T0 = [[F(rng.randint(-3, 3)) for _ in range(d)] for _ in range(d)]
            E = mm(Es, T0)
        else:
            E = [[F(rng.randint(-3, 3)) for _ in range(d)] for _ in range(V)]
            T0 = None
        T = solve(G, mm(tr(Es), E))                      # least-squares T = (E*^T E*)^-1 E*^T E
        fit = mm(Es, T) == E
        # col(E) in col(E*)  <=>  rank [E* | E] = d  <=>  projection residual is zero
        if T0 is not None:
            assert fit and T == T0                       # exists and is unique
            n_in += 1
        else:
            # independent rank test by elimination on [E* | E]
            aug = [r1_ + r2_ for r1_, r2_ in zip(Es, E)]
            rank = 0
            rows = [r[:] for r in aug]
            for c in range(2 * d):
                piv = next((r for r in range(rank, V) if rows[r][c] != 0), None)
                if piv is None:
                    continue
                rows[rank], rows[piv] = rows[piv], rows[rank]
                for r in range(V):
                    if r != rank and rows[r][c] != 0:
                        fct = rows[r][c] / rows[rank][c]
                        rows[r] = [x - fct * y for x, y in zip(rows[r], rows[rank])]
                rank += 1
            assert fit == (rank == d)
            n_out += 1
    print(f"R7 E = E*T solvable iff col(E) in col(E*), T unique: {n_in} built inside, {n_out} generic, all agree")


# ---------------------------------------------------------------- smallest sizes at which three statements fail
def minimal():
    # 2601.11652: true at K_max = 1 (waste equals its bound), false at K_max = 2
    # K_max = 1: R in {1, 2}; W = 1{Z_1 = 1} on R = 1, so E[W] = P(R=1) FP(1) for every predictor.
    # K_max = 2, R uniform on {1,2,3}: theta raises one false alarm w.p. 1/2 and stops; theta' is all-ones w.p. 2/5.
    th = (F(1, 2) * 1 + F(1, 2) * 1) / 3            # R=1: waste 1 w.p. 1/2; R=2: waste 1 w.p. 1/2
    th2 = (F(2, 5) * 2 + F(2, 5) * 1) / 3           # R=1: waste 2 w.p. 2/5; R=2: waste 1 w.p. 2/5
    assert F(2, 5) <= F(1, 2) and th2 > th
    print(f"min 2601.11652: K_max = 2, FP 2/5 <= 1/2 at both positions, waste {th2} > {th}; at K_max = 1 waste = bound")
    # 2606.12370: on two tokens max p is a decreasing function of H; on three it is not
    def H(p):
        return -sum(float(x) * math.log(float(x)) for x in p if x)
    grid = [(F(i, 200), 1 - F(i, 200)) for i in range(0, 201)]
    pts = sorted((H(p), max(p)) for p in grid)
    assert all(pts[i][1] >= pts[i + 1][1] - 1e-15 for i in range(len(pts) - 1))
    p3, r3_ = (F(1, 2), F(1, 2), F(0)), (F(3, 5), F(1, 5), F(1, 5))
    # H(r) > H(p) exactly: exp(-H(p)) = 1/2, exp(-H(r)) = (3/5)^(3/5) (1/5)^(2/5); compare 5th powers
    assert (F(3, 5) ** 3) * (F(1, 5) ** 2) < F(1, 2) ** 5 and max(r3_) > max(p3)
    print("min 2606.12370: three tokens, (3/5,1/5,1/5) has higher entropy and higher maximum than (1/2,1/2,0); "
          "on two tokens the claim is true")
    # 2510.20064: K = 1 the paper's estimator is exact (gamma_1 averages a_1); K = 2, V = 2 fails (instance A)
    p = {(): [F(1, 2), F(1, 2)], (0,): [F(1, 2), F(1, 2)], (1,): [F(1, 2), F(1, 2)]}
    q = {(): [F(1), F(0)], (0,): [F(1, 2), F(1, 2)], (1,): [F(1), F(0)]}
    g = {h: 1 - sum(abs(a - b) for a, b in zip(p[h], q[h])) / 2 for h in p}
    est = sum(p[()][x] * (1 * (1 - g[()]) + 2 * g[()] * (1 - g[(x,)]) + 3 * g[()] * g[(x,)]) for x in (0, 1))
    acc1 = sum(min(p[()][x], q[()][x]) for x in (0, 1))
    acc2 = sum(min(p[()][x], q[()][x]) * sum(min(p[(x,)][y], q[(x,)][y]) for y in (0, 1)) for x in (0, 1))
    assert est == F(15, 8) and 1 + acc1 + acc2 == 2
    print(f"min 2510.20064: V = 2, K = 2, paper's estimator {est} against 1 + E[#accepted] = {1 + acc1 + acc2}")


if __name__ == "__main__":
    r1(); r2(); r3(); r4(); r5(); r6(); r7(); minimal()
    print("OK")
