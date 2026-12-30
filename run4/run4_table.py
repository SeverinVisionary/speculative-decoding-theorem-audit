#!/usr/bin/env python3
"""Run 4: bias of the accepted-length estimator of arXiv 2510.20064 (Thm 3) on real models, read from
result_v4.jsonl, and the R1c check that exposed the sampling defect of runs 1-3 (INVALID_runs_1-3/result_v3.jsonl).
Asserts the numbers the paper prints. Exit 0 only if every assertion holds.
bias_pct in the results is 100 (paper / repaired - 1), where both are expected tokens per round (accepted draft
tokens plus the bonus token). The table also reports the bias relative to accepted draft tokens only,
100 (paper - repaired) / (repaired - 1)."""
import json, os
here = os.path.dirname(os.path.abspath(__file__))
def load(p):
    out = {}
    for line in open(p):
        tag, fam, js = line.split(" ", 2); assert tag == "RESULT_JSON"; out[fam] = json.loads(js)
    return out
R = load(os.path.join(here, "result_v4.jsonl"))
worst = 0.0; worst_acc = (0.0, None)
print("family   K  bias range over the pool (% of expected tokens per round)  estimator ranking = true ranking")
for fam in ("qwen25", "smollm2", "qwen3"):
    d = R[fam]["drafters"]
    for K in (2, 4, 8):
        b = [d[n][f"K{K}"]["bias_pct"] for n in d]
        same = R[fam][f"rank_paper_K{K}"] == R[fam][f"rank_true_K{K}"]
        print(f"{fam:8s} {K}  {min(b):+.1f} .. {max(b):+.1f}                                  {same}")
        assert same, (fam, K)
        worst = max(worst, max(abs(x) for x in b))
        for nm in d:
            x = d[nm][f"K{K}"]
            assert abs(100 * (x["paper"] / x["repaired"] - 1) - x["bias_pct"]) < 1e-9     # definition of bias_pct
            worst_acc = max(worst_acc, (abs(100 * (x["paper"] - x["repaired"]) / (x["repaired"] - 1)), f"{nm} K={K}"))
    for n, v in d.items():   # sampling check: mean(gamma1 - a1) is 0 when the text is sampled from p
        assert abs(v["diag_mean"]) < 0.01, (fam, n, v["diag_mean"])
assert worst <= 1.6 + 1e-9 and round(worst, 1) == 1.6, worst
print(f"largest |bias| {worst:.2f}% of expected tokens per round (<= 1.6%); ranking correct for all three families at K = 2, 4, 8")
assert round(worst_acc[0], 2) == 2.06 and worst_acc[1] == "Qwen2.5-Coder-0.5B-Instruct@T1.0 K=8", worst_acc
print(f"largest |bias| relative to accepted draft tokens only: {worst_acc[0]:.2f}% ({worst_acc[1]})")
# R1c: at K = 2 the direct bias and the covariance estimate agree in expectation when x ~ p.
V3 = load(os.path.join(here, "INVALID_runs_1-3", "result_v3.jsonl"))
q = V3["qwen25"]["m1_cov"]["Qwen2.5-0.5B-Instruct@T0.6"]
print(f"run 3, Qwen2.5 T=0.6: direct {q['bias_direct']:+.3f} vs covariance {q['bias_cov']:+.3f}")
assert round(q["bias_direct"], 3) == 0.143 and round(q["bias_cov"], 3) == 0.043
lo, hi = q["bias_cov_ci"]; assert not (lo <= q["bias_direct"] <= hi), "the two must disagree for Qwen2.5"
for fam in ("smollm2", "qwen3"):
    for n, v in V3[fam]["m1_cov"].items():
        dlo, dhi = v["bias_direct_ci"]; clo, chi = v["bias_cov_ci"]
        assert dlo <= chi and clo <= dhi, (fam, n)    # intervals overlap: no sampling defect visible
print("OK: run 4 bias <= 1.6% of tokens per round (2.06% of accepted draft tokens), no reordering; run 3 R1c identity fails only for Qwen2.5 (repetition penalty 1.1)")
# cost/gpu_runs.tsv: GPU from each log's "GPU" line, minutes from the largest "seconds" field of each result file
import csv, re
root = os.path.dirname(here)
src = {"1": ("INVALID_runs_1-3/result.json", "INVALID_runs_1-3/run.log"), "2": ("../sss/result_v2.jsonl", "../sss/run_v2.log"),
       "3": ("INVALID_runs_1-3/result_v3.jsonl", "INVALID_runs_1-3/run_v3.log"), "4": ("result_v4.jsonl", "run_v4.log")}
for r in csv.DictReader(open(os.path.join(root, "cost", "gpu_runs.tsv")), delimiter="\t"):
    if r["run"] not in src: continue   # runs 5 and 6 are checked by run6/run6_table.py
    res, log = (os.path.join(here, x) for x in src[r["run"]])
    secs = max(float(s) for s in re.findall(r'"seconds": ([0-9.]+)', open(res).read()))
    gpu = re.search(r"GPU Tesla (\w+)", open(log).read()).group(1)
    assert f"{secs / 60:.1f}" == r["minutes_to_last_result"] and gpu == r["gpu"], (r["run"], secs, gpu)
print("OK: cost/gpu_runs.tsv minutes and GPU match the result files and logs")
