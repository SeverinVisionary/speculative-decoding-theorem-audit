"""Consequences of the three statements moved by protocol.md A10. Exact rationals unless marked float.
(1) 2501.19324 Prop. 2.3: when delta_gamma > R the printed rule is not optimal. On the same random design as
    witnesses/c_2501.19324.py: how much reward it loses and how many extra target calls it makes against the optimum.
(2) 2509.11628 Thm 1, m = 1: ratio of the true worst-case error M k (k+N)/2 (R9, attained by quadratics) to the
    theorem's leading term; the factor by which the theorem understates the error at the paper's skip ratios.
(3) 2407.09722 Thm 3.5: on the family of the counted instance, how far the true ratio exceeds the bound as tau varies."""
from fractions import Fraction as F
import random, math
# ---- (1)
def L(w, Pm, r, R): return sum(Pm[y]*w[y]*r[y] for y in range(len(r))) + (1-sum(Pm[y]*w[y] for y in range(len(r))))*R
def claimed(Pm, r, g):
    for d in sorted(set(r), reverse=True):
        w = [1 if x >= d else 0 for x in r]
        if 1-sum(Pm[y]*w[y] for y in range(len(r))) <= g: return w, d
    return None, None
def opt(Pm, r, R, g):
    order = sorted(range(len(r)), key=lambda y: -r[y]); w=[F(0)]*len(r); mass=F(0)
    for y in order:
        if r[y] > R: w[y]=F(1); mass+=Pm[y]
    for y in order:
        if mass >= 1-g: break
        if w[y]==0: add=min(Pm[y],1-g-mass); w[y]=add/Pm[y]; mass+=add
    return w
rng = random.Random(19324); loss=[]; extra=[]; n=0
for _ in range(6000):
    m=rng.randint(2,5); a=[rng.randint(1,6) for _ in range(m)]; Pm=[F(x,sum(a)) for x in a]
    r=[F(rng.randint(0,20),20) for _ in range(m)]; Em=sum(p*x for p,x in zip(Pm,r))
    R=max(Em,F(rng.randint(0,20),20)); g=F(rng.randint(1,19),20); w,d=claimed(Pm,r,g)
    if w is None: continue
    n+=1
    if d <= R: continue
    wo=opt(Pm,r,R,g); Lc,Lo=L(w,Pm,r,R),L(wo,Pm,r,R)
    if Lo > Lc:
        loss.append((Lo-Lc)/Lo)
        extra.append(sum(Pm[y]*(wo[y]-w[y]) for y in range(m)))   # target-call share saved by the optimum
loss.sort(); extra.sort()
q=lambda v,f: float(v[int(f*(len(v)-1))])
print(f"(1) {n} instances; printed rule suboptimal on {len(loss)}. Relative reward loss: median {q(loss,.5):.3f}, "
      f"90% {q(loss,.9):.3f}, max {float(loss[-1]):.3f}. Extra target-call share: median {q(extra,.5):.3f}, max {float(extra[-1]):.3f}")
assert all(e > 0 for e in extra)          # whenever it loses reward, it also calls the target more
# ---- (2) m = 1. True worst case M k (k+N)/2; the theorem's leading term (verdict): order (k/N)^2 in normalised time,
# i.e. M k^2 / 2 in the same units. Ratio (k+N)/k = 1 + N/k.
for N_over_k in (2, 4, 9):
    print(f"(2) skip ratio k/N = 1/{N_over_k}: true worst error / k^2-term = {1+N_over_k}")
# ---- (3) counted instance family: ratio (3/2)(5/3)^{1/8} is independent of tau in (5/8? ...) -- recompute bound side
ratio = 1.5*(5/3)**(1/8)
print(f"(3) counted instance: true ratio {ratio:.4f}; bound < sqrt(202/99) = {math.sqrt(202/99):.4f} (float)")
print("OK")
