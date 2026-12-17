"""LibraSpec (arXiv 2608.08721) Thm 3.4, a directed check in stratum T, outside the primary count.
Instance: d = 1, per-position acceptance p = (1, 1/4, 0, ...), T_1 = 3/2, c = 1. The extension rule of Thm 3.4
(Eq. 14) moves d to d' = 2, and the objective eta (Eq. 2, up to the constant L_target) falls from 2/3 to 1/2,
which contradicts the paper's own Thm 3.5 test for the step 1 -> 2. Exact Fractions."""
from fractions import Fraction as F
p = [F(1), F(1, 4)] + [F(0)] * 10; T1 = F(3, 2); c = F(1)
def Etau(d):  # expected accepted prefix length over positions 1..d
    s, pr = F(0), F(1)
    for k in range(d): pr *= p[k]; s += pr
    return s
T = lambda d: T1 + c * (d - 1)
eta = lambda d: Etau(d) / T(d)
d = 1
def eps(i):
    tau_i, T_i = Etau(i), T(i); best = None
    for dp in range(1, 11):
        s, pr = F(0), F(1)
        for j in range(i, dp + 1): pr *= p[j - 1]; s += pr     # Eq. 14: sum_{j=i}^{d'} prod_{k=i}^{j} p_k
        if dp < T_i / (tau_i * c) * s + i: best = dp
    return best
dprime = min(eps(i) for i in range(1, d + 1))
print("LibraSpec d' =", dprime, " eta_1 =", eta(1), " eta_d' =", eta(dprime))
thm35 = p[0] * p[1] > c * Etau(1) / T(1)
print("Thm 3.5 test for 1 -> 2:", p[0] * p[1], ">", c * Etau(1) / T(1), "?", thm35)
assert dprime == 2 and eta(1) == F(2, 3) and eta(2) == F(1, 2) and not thm35
print("OK: LibraSpec objective falls from 2/3 to 1/2")
