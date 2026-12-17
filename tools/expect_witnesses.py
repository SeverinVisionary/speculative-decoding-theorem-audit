#!/usr/bin/env python3
"""Runs every witness script in the deposit and asserts that it exits 0. For the scripts in EXPECT it also asserts
that the output contains the exact values the paper prints, or, for HOLDS searches, the zero-violation line and the
number of instances searched. Scripts in witnesses/ that are not in EXPECT are checked for exit 0 only; they print
UNVERIFIABLE or OVERSTATED material or carry their own assertions (EXIT_ONLY lists them). The decision is made by
expected_failures(), a pure function, so a tampered output is caught (see tools/negative_control.sh).
Usage: python3 tools/expect_witnesses.py [ROOT]"""
import os, subprocess, sys, glob

# script (relative to the deposit root) -> substrings its output must contain
EXPECT = {
    # the ten counted failures (Table ten)
    "witnesses/c_2510.20064.py": ["A: E[estimator]=15/8  E[#accepted]=1  E[#accepted]+1=2"],
    "witnesses/c_2510.20064_reversal.py": ["estimator A, B: 27/16 29/16", "truth     A, B: 29/16 27/16", "OK: ranking reversed"],
    "witnesses/c_2510.20064_thm4.py": ["gap 184/8281", "OK"],
    "witnesses/c_2508.15044.py": ["SSS output [Fraction(1, 3), Fraction(2, 3)]   RLHF optimum [Fraction(1, 4), Fraction(3, 4)]"],
    "witnesses/c_2601.11652.py": ["theta': FP = ['2/5', '2/5', '2/5']  E[W] = 3/5",
                                  "theta : FP = ['1/2', '1/2', '1/2']  E[W] = 11/32",
                                  "counterexamples to the theorem as formalised: True True"],
    "witnesses/c_2604.15244.py": ["A: Pr[all accepted correct] = 1/2  C_T = 1 on every path, claimed bound = 2/3"],
    "witnesses/c_2605.18817.py": ["L=    5: D_TV = 1/4  >  claimed bound < 11/50"],
    "witnesses/c_2605.18817_cor1.py": ["OK"],
    "witnesses/c_2606.12370.py": ["max r = 5/8 > max p = 1/2", "not a function of H"],
    "witnesses/c_2506.03700.py": ["(1) |V|=2,d=1: rank E* = 1  exists T: False"],
    "witnesses/c_strict_adj.py": ["A 2407.09722 Thm 3.5: limiting perplexity ratio = (3/2)(5/3)^(1/8) > 3/2 > bound",
                                  "B 2509.11628 Thm 1: k = 1", "C 2501.19324 Prop. 2.3: largest feasible threshold scores 41/64 < 21/32",
                                  "OK"],
    "witnesses/c_2509.11628_fixed.py": ["error 2 at every even N", "OK"],
    "witnesses/c_2501.19324.py": ["slack                     :  2037 instances, claimed rule suboptimal on 539"],
    "witnesses/c_R10.py": ["OK"],
    "witnesses/c_repairs.py": ["R1 repaired estimator unbiased", "R2 SSS = pi* iff Z_d = Z_ref or d = ref (full support): 2825/2825",
                               "min 2606.12370: three tokens, (3/5,1/5,1/5) has higher entropy and higher maximum than (1/2,1/2,0)",
                               "OK"],
    "witnesses/c_shallow.py": ["2508.15044  family ref (1/2,1/2), draft (3/4,1/4), reward ratio t: TV = (t-1)/((t+1)(t+3)) exactly",
                               "V=2 K=2 M=2: wrong pick 18/1000 = 1.8%", "V=3 K=3 M=8: wrong pick 28/300 = 9.3%", "OK"],
    # outside the count: ResiSpec and the three failures without a denominator (Table nodenom)
    "witnesses/c_2608.24411.py": ["TV to p = 1/5"],
    "witnesses/c_2407.09722.py": ["limiting PPL = 5/3", "limiting PPL = 20/11", "here 20/11 > 5/3: True"],
    "witnesses/stratum_T/c_2511.00351_pad.py": ["U_PAD 23/50 U_target 27/50", "OK"],
    "witnesses/stratum_T/c_2608.08721_libraspec.py": ["eta_1 = 2/3  eta_d' = 1/2", "OK"],
    # consequences and models
    "wisp_model/c_consequences.py": ["paper MLP   (recall 0.80, FPR 0.425)  E[W] = 0.3272",
                                     "paper trees (recall 0.93, FPR 0.85)   E[W] = 2.0408"],
    # part (1) only: parts (2) and (3) print closed-form values that the script does not compute
    "a10/c_consequences_A10.py": ["(1) 6000 instances; printed rule suboptimal on 539", "OK"],
    # HOLDS searches without an internal assertion on the conclusion: zero violations and the instance count
    "witnesses/c_2609.34538.py": ["instances: 4000  sequences differing from target AR: 0"],
    "witnesses/c_2403.00858.py": ["instances without ties: 2000; identity exact on all coordinates; difference-quotient sanity outliers: 0"],
    "witnesses/c_2506.03206.py": ["(1) grid a in [1/2,1], p1 in [0,1/2]: 25551 points, violations: 0"],
    "witnesses/c_2506.19830.py": ["parameter points: 2800  violations: 0"],
    "witnesses/c_2603.19610.py": ["instances: 5000  mismatches with tau_hat * c* or gamma beating c*: 0"],
    "witnesses/c_2610.34436.py": ["W>=gamma: 1917 instances, block != sequential in 0"],
    "witnesses/c_2302.01318.py": ["instances: 20000  output law != q: 0"],
    "witnesses/c_2510.09942.py": ["per-prefix: 20000 instances; lattice bound TV(qbar,qhat) <= K/(4l) violated 0 times",
                                  "full per-prefix inequality violated 0 times", "two-token instances with E[N_rej] > bound: 0 of 1500"],
    "witnesses/c_2607.27248.py": ["triangle-inequality violations of sqrt(JS): 0 / 200000",
                                  "instances satisfying all hypotheses: 187162 - conclusion held on all"],
    "witnesses/c_2507.09252.py": ["HOLDS on 2963 exact finite instances"],
    "witnesses/c_2604.02047.py": ["HOLDS on 14001 interior instances"],
    "witnesses/c_2609.30474.py": ["HOLDS on 107 exact grid instances"],
    "witnesses/c_2412.18910.py": ["tables satisfying Assumption 1: 5912  lemma policy not optimal on: 0"],
}
# numbers asserted on lines (prefix -> check), for values printed as ranges in the paper
def extra_checks(outputs):
    bad = []
    sh = outputs.get("witnesses/c_shallow.py", "")
    lost = [float(l.split("mean relative length lost ")[1].split("%")[0]) for l in sh.splitlines() if "mean relative length lost" in l]
    picks = [float(l.split(" = ")[1].split("%")[0]) for l in sh.splitlines() if "wrong pick" in l]
    if len(lost) != 6 or max(lost) >= 0.1: bad.append("c_shallow: mean length lost must be below 0.1% in all six pool settings")
    if len(picks) != 6 or min(picks) != 1.7 or max(picks) != 9.3: bad.append("c_shallow: wrong picks must span 1.7% to 9.3%")
    return bad

def expected_failures(outputs, codes):
    """Pure decision: list of problems given {script: stdout} and {script: exit code}."""
    bad = [f"{s}: exit {c}" for s, c in codes.items() if c != 0]
    for s, subs in EXPECT.items():
        if s not in outputs: bad.append(f"{s}: not run"); continue
        bad += [f"{s}: missing {x!r}" for x in subs if x not in outputs[s]]
    return bad + extra_checks(outputs)

def exit_only(root):
    """Witness scripts checked for exit 0 only (listed in the README)."""
    allw = {os.path.relpath(p, root) for p in glob.glob(os.path.join(root, "witnesses", "**", "*.py"), recursive=True)}
    return sorted(allw - set(EXPECT))

def main(root):
    scripts = {os.path.join(root, s) for s in EXPECT}
    scripts |= set(glob.glob(os.path.join(root, "witnesses", "**", "*.py"), recursive=True))
    scripts = sorted(scripts)
    outputs, codes = {}, {}
    for p in scripts:
        rel = os.path.relpath(p, root)
        r = subprocess.run([sys.executable, "-B", os.path.basename(p)], cwd=os.path.dirname(p),
                           capture_output=True, text=True, timeout=900)
        outputs[rel], codes[rel] = r.stdout, r.returncode
        print(f"  {'ok ' if r.returncode == 0 else 'ERR'} {rel}")
    bad = expected_failures(outputs, codes)
    for b in bad: print("FAIL", b)
    print(f"witness scripts run: {len(scripts)}; with value checks: {len(EXPECT)}; exit 0 only: {len(exit_only(root))}; problems: {len(bad)}")
    return 1 if bad else 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
