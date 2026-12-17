"""protocol.md A10: root's exact re-derivation of the three FAILS-substantive flags that a charitable-arm
reader raised on papers outside the seven counted failures.  Exact Fractions.  Instances A and B are the gpt-6.2-sol
charitable arm's (re-derived, not copied: every number below is recomputed); the family in B is root's.
"""
from fractions import Fraction as F
from itertools import product
import random

# ------------------------------------------------------------------ A. 2407.09722 Thm 3.5
# V = {a, b}; p = q; p(b | history ending bb) = 15/16; otherwise p(a) = 5/8.  Prompt bb.  Draft length 2 by exact
# joint maximisation under q (a beam of width 2 keeps both first tokens), every draft prefix passes (p/q = 1 > tau),
# then one token is sampled from p.  Exact joint decoding takes the arg max block under p.
def pr(hist, x):
    if hist[-2:] == "bb":
        return F(15, 16) if x == "b" else F(1, 16)
    return F(5, 8) if x == "a" else F(3, 8)


def best_block(hist, g):
    cands = []
    for blk in product("ab", repeat=g):
        w, h = F(1), hist
        for x in blk:
            w *= pr(h, x)
            h += x
        cands.append((w, "".join(blk)))
    cands.sort(reverse=True)
    assert cands[0][0] > cands[1][0]                     # unique maximiser
    return cands[0][1], cands[0][0]


def a():
    for g in (1, 2, 3):                                  # exact decoder: all-b blocks of any length, stays at bb
        assert best_block("bb", g)[0] == "b" * g
    # approximate decoder: block-start states by the last two tokens
    nxt = {}
    for s in ("bb", "ba", "ab", "aa"):
        d, _ = best_block(s, 2)
        nxt[s] = (d, {x: pr(s + d, x) for x in "ab"}, {x: (s + d + x)[-2:] for x in "ab"})
    assert nxt["bb"][0] == "bb" and nxt["bb"][1]["a"] == F(1, 16) and nxt["bb"][2]["a"] == "ba"
    for s in ("ba", "ab", "aa"):                         # once bb is left it is never a block start again
        assert nxt[s][0] == "aa" and set(nxt[s][2].values()) == {"aa", "ab"}
        assert nxt[s][1] == {"a": F(5, 8), "b": F(3, 8)}
        h = s
        for x in "aa":                                   # each drafted a has target probability 5/8
            assert pr(h, x) == F(5, 8)
            h += x
    # bb is left with probability 1 (1/16 per block), so almost surely the long-run token frequencies are those of
    # the class {aa, ab}: per block two a's and one sampled token (a w.p. 5/8, b w.p. 3/8), all at probability
    # 5/8 for a and 3/8 for b.  Perplexity^24 = (8/5)^(2*8+5) (8/3)^3, i.e. PPL^8 = (8/5)^7 (8/3).
    ppl8 = F(8, 5) ** 7 * F(8, 3)
    ratio8 = ppl8 / F(16, 15) ** 8
    assert ratio8 == F(3, 2) ** 8 * F(5, 3)
    # the theorem's bound with U = 0, tau = 99/100, mean block length gbar in {2, 3} (the block is two drafted
    # tokens plus one sampled; the paper counts gamma_i with or without the sampled one):
    #   bound = tau^(-1/gbar) exp(H1/gbar - eps H2),
    # where the proof obtains the first term from the single-token cross entropy H(p,q) = H(p) + KL (so H1 is a
    # single-token entropy, <= ln 2 under every law on histories) and the second from a block entropy (H2 <= 3 ln 2).
    # Exact maximisation satisfies the beam assumption for every eps <= 0; take eps = -1/2000.  The bound decreases
    # in gbar, so bound^2 <= (100/99) 2 2^(6/2000) < (100/99) 2 (101/100) = 202/99 < 9/4.
    assert F(101, 100) ** 167 > 2 and F(3, 1000) < F(1, 167)          # 2^(3/1000) < 101/100
    assert F(100, 99) * 2 * F(101, 100) == F(202, 99) < F(9, 4)
    print("A 2407.09722 Thm 3.5: limiting perplexity ratio = (3/2)(5/3)^(1/8) > 3/2 > bound "
          "(bound^2 < 202/99 < 9/4 with a single-token entropy in the leading term, any law on histories, "
          "mean block length 2 or 3, eps = -1/2000)")


# ------------------------------------------------------------------ B. 2509.11628 Thm 1 (m = 1)
# predictor: F(t) + Delta F(t) (-k)/N with Delta F(t) = F(t+N) - F(t).  Claimed: error <= L^2 k^2/(2 N^2) |F(t)|
# + O(k^3/(6 N^3)).
def b():
    # gpt-6.2-sol instance in normalised time s = (tau - t)/N: g(s) = 1/2 + s^2/16, k = 1, N = 3
    g = lambda s: F(1, 2) + s * s / 16
    h = F(1, 3)
    pred = g(F(0)) - h * (g(F(1)) - g(F(0)))
    assert pred == F(23, 48) and g(-h) == F(73, 144) and g(-h) - pred == (h + h * h) / 16
    # root's family, k = 1: F(tau) = 1 + (tau - t)^2 / (2 N^2).  On [t-1, t+N]: |F'| <= 1/N, F'' = 1/N^2, F >= 1,
    # so with L = 1/N (per time step) the proof's own derivative bounds |F'| <= L F and |F''| <= L^2 F hold.
    for N in (2, 5, 10, 100, 10 ** 4):
        Fn = lambda u: 1 + F(u * u, 2 * N * N)           # u = tau - t
        pred = Fn(0) - F(1, N) * (Fn(N) - Fn(0))
        err = Fn(-1) - pred
        assert err == F(N + 1, 2 * N * N)
        lead_step = F(1, N) ** 2 / (2 * N * N)           # L per time step = 1/N
        lead_intv = F(1) / (2 * N * N)                   # L per sampling interval = 1
        assert err > lead_step and err > lead_intv
        assert (err - lead_intv) * N ** 3 == F(N * N, 2)  # the excess over the leading term, in units of the O-term
        rel = err / Fn(-1)
        assert rel > lead_intv
    print("B 2509.11628 Thm 1: k = 1, F = 1 + (tau-t)^2/(2N^2): error (N+1)/(2N^2) against leading term 1/(2N^4) "
          "(L per step) or 1/(2N^2) (L per interval); excess / N^-3 = N^2/2, unbounded, so no O(k^3/N^3) term "
          "covers it as N grows")


# ------------------------------------------------------------------ C. 2501.19324 Prop. 2.3
def c():
    Lw = lambda w, Pm, r, R: sum(p * x * y for p, x, y in zip(Pm, w, r)) + (1 - sum(p * x for p, x in zip(Pm, w))) * R

    def rules(Pm, r, gamma):                             # feasible 0/1 threshold rules, largest threshold first
        out = []
        for d in sorted(set(r), reverse=True):
            w = [1 if x >= d else 0 for x in r]
            if 1 - sum(p * x for p, x in zip(Pm, w)) <= gamma:
                out.append((d, w))
        return out
    r = [F(1, 8), F(5, 8), F(7, 8)]
    Pm = [F(1, 2), F(1, 4), F(1, 4)]
    PM = [F(1, 4), F(1, 2), F(1, 4)]
    R = sum(p * x for p, x in zip(PM, r))
    assert R == F(9, 16) >= sum(p * x for p, x in zip(Pm, r))      # the paper's standing hypothesis
    rs = rules(Pm, r, F(3, 4))
    assert rs[0][0] == F(7, 8) and 1 - sum(p * x for p, x in zip(Pm, rs[0][1])) == F(3, 4)   # budget met exactly
    assert Lw(rs[0][1], Pm, r, R) == F(41, 64) < Lw(rs[1][1], Pm, r, R) == F(21, 32)
    rng = random.Random(1932402)
    n = bad = 0
    while n < 3000:
        m = rng.randint(2, 5)
        a_ = [rng.randint(1, 6) for _ in range(m)]
        Pm = [F(x, sum(a_)) for x in a_]
        r = [F(rng.randint(0, 20), 20) for _ in range(m)]
        R = max(sum(p * x for p, x in zip(Pm, r)), F(rng.randint(0, 20), 20))
        rs = rules(Pm, r, F(rng.randint(1, 19), 20))
        if not rs:
            continue
        n += 1
        bad += max(Lw(w, Pm, r, R) for _, w in rs) > Lw(rs[0][1], Pm, r, R)
    print(f"C 2501.19324 Prop. 2.3: largest feasible threshold scores 41/64 < 21/32 with the budget met exactly; "
          f"among 0/1 threshold rules it is beaten on {bad}/{n} random instances")


# ------------------------------------------------------------------ repaired statements R9, R10 (REPAIRS.md)
def repairs():
    # R9 (m = 1): |F(t-k) - F(t) + (k/N)(F(t+N) - F(t))| <= M k (k+N)/2, M = max |F''| on [t-k, t+N]; cubics, exact
    rng = random.Random(1162809)
    for _ in range(2000):
        c0, c1, c2, c3 = (F(rng.randint(-9, 9), rng.randint(1, 9)) for _ in range(4))
        N = rng.randint(1, 9)
        k = rng.randint(1, 9)
        Fn = lambda u: c0 + c1 * u + c2 * u * u + c3 * u ** 3
        err = abs(Fn(-k) - Fn(0) + F(k, N) * (Fn(N) - Fn(0)))
        M = max(abs(2 * c2 + 6 * c3 * u) for u in (-k, N))          # F'' is linear, so its maximum is at an end
        assert err <= M * k * (k + N) / 2
    print("R9 2509.11628 (m = 1): error <= max|F''| k (k+N)/2 on 2000 random cubics; equality for quadratics")
    # R10 on instance A (float): log PPL of the approximate decoder <= mean over its blocks of
    # [-log tau + H_q(draft block | history) + H_p(sampled token | history)] / block length
    import math
    h = lambda x: -(x * math.log(x) + (1 - x) * math.log(1 - x))
    lhs = (7 / 8) * math.log(8 / 5) + (1 / 8) * math.log(8 / 3)
    rhs = (-math.log(0.99) + 2 * h(5 / 8) + h(5 / 8)) / 3
    assert lhs <= rhs
    print(f"R10 2407.09722 (float): log-perplexity of the approximate decoder {lhs:.4f} <= {rhs:.4f}")


if __name__ == "__main__":
    a(); b(); c(); repairs()
    print("OK")
