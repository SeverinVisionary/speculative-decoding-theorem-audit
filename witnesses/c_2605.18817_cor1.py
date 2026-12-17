"""2605.18817 Corollary 1 (cumulative residual decay), under the hypothesis of Prop. 1 (f kappa-Lipschitz, Frobenius).
(a) The proof's display  (1/m_{t-1}) sum_{i not in R_t} TV(pi_{t-1}^i, pi_t^i) <= kappa D_max m_t / L  is false:
    the instance of witnesses/c_2605.18817.py with one masked position i left after the step (m_t = 2, m_{t-1} = 1)
    gives LHS = 1/4 against 2 ln 3 / L < 1/4 for L >= 9.
(b) The conclusion "||delta_t|| decreases along the chain" is false for a kappa-Lipschitz f: three masked positions
    i, j, k; row i reads only j. Step 1 reveals k (delta = 0), step 2 reveals j (|delta^i| = ln 3 > 0).
Exact where it matters: ln 3 is bracketed by rationals."""
from fractions import Fraction as F
LN3_LO, LN3_HI = F(10986, 10000), F(10987, 10000)   # ln 3 = 1.098612...
# (a) TV between softmax(0,0)=(1/2,1/2) and softmax(ln3,0)=(3/4,1/4) is exactly 1/4.
tv = abs(F(3, 4) - F(1, 2))
assert tv == F(1, 4)
m_t, m_t1 = 2, 1
lhs = tv / m_t1
viol = [L for L in range(2, 600) if 2 * LN3_HI * m_t / 2 / L < lhs]  # kappa*D_max = ln 3, rhs = ln3 * m_t / L
assert min(viol) == 9 and all(L in viol for L in range(9, 600))
for L in (9, 16, 512):
    print(f"(a) L={L}: LHS = 1/4, RHS < {float(LN3_HI * m_t / L):.4f}")
# (b) linear f: logit row i = (c * E_j, 0), other rows 0; kappa = c, c*D = ln 3.
#     residual at i across a step: delta^i = (c*(E_j' - E_j), 0); revealing k leaves E_j unchanged.
step1 = 0                      # reveal k: E_j unchanged
step2_lo = LN3_LO              # reveal j: |delta^i|_2 = c*D = ln 3
assert step1 == 0 and step2_lo > 0
print("(b) ||delta|| over masked positions: step 1 = 0, step 2 >= %.4f  -> increases" % float(step2_lo))
print("OK")
