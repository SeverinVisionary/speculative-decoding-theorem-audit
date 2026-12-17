#!/usr/bin/env python3
"""Per-token distance of SSS (arXiv 2508.15044, Thm 1) from the RLHF optimum on real models, read from run 2
(result_v2.jsonl, field m2), and the entropy fit for arXiv 2606.12370 Prop. 1 (field m3_target).
Prints the table and asserts the numbers the paper prints. Exit 0 only if every assertion holds."""
import json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
R = {}
for line in open(os.path.join(here, "result_v2.jsonl")):
    tag, fam, js = line.split(" ", 2)
    assert tag == "RESULT_JSON"
    R[fam] = json.loads(js)
print("family   tokens  TV(SSS,pi*) mean  median  p90    TV(ref,pi*) mean  ratio  | 2606.12370 fit R^2")
for fam in ("qwen25", "smollm2", "qwen3"):
    m, e = R[fam]["m2"], R[fam]["m3_target"]
    print(f"{fam:8s} {m['n_tokens']:6d}  {m['tv_mean']:.3f}             {m['tv_median']:.3f}   {m['tv_p90']:.3f}  "
          f"{m['ref_to_opt_mean']:.3f}             {m['ratio_of_means']:.2f}   | {e['lin_r2']:.3f}")
    lo, hi = m["P_mass_minmax"]
    assert abs(lo - 1) < 2e-6 and abs(hi - 1) < 2e-6, "SSS output law must sum to 1"
r = lambda f, k: round(R[f]["m2"][k], 3)
assert (r("qwen25", "tv_mean"), r("smollm2", "tv_mean"), r("qwen3", "tv_mean")) == (0.044, 0.184, 0.082)
ratios = [round(R[f]["m2"]["ratio_of_means"], 2) for f in ("qwen25", "smollm2", "qwen3")]
assert ratios == [0.33, 0.46, 0.36], ratios
assert min(ratios) == 0.33 and max(ratios) == 0.46
r2 = [round(R[f]["m3_target"]["lin_r2"], 2) for f in ("qwen25", "smollm2", "qwen3")]
assert min(r2) == 0.87 and max(r2) == 0.89, r2
print("OK: TV ratio 0.33-0.46 across Qwen2.5, SmolLM2, Qwen3; entropy fit R^2 0.87-0.89")
