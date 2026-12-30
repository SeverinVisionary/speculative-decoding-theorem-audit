#!/usr/bin/env python3
"""Run 6: real-model figures the paper prints for arXiv 2510.20064 (Thm 3 estimator bias), 2508.15044 (SSS distance
to the optimum) and 2606.12370 (entropy vs max probability), read from result_v6.jsonl, the run 6 gate, and the
statements the README makes about run 5's gate and about run 6 under other gates. Exit 0 only if every assertion holds.
Run 6 gate: for each of the 14 drafters, the Bonferroni (1 - 0.05/14) prompt-bootstrap interval (B = 20000, numpy
seed 1086) of the sampling check mean(gamma - a) and of (direct K=2 bias - covariance estimate) both cover 0."""
import json, os
import numpy as np
here = os.path.dirname(os.path.abspath(__file__))
def load(p):
    out = {}
    for line in open(p):
        tag, fam, js = line.split(" ", 2); assert tag == "RESULT_JSON", line[:80]; out[fam] = json.loads(js)
    assert sorted(out) == ["qwen25", "qwen3", "smollm2"]; return out
B = 20000
def interval(rows, num, den, alpha):
    a = np.array([num(r) for r in rows]); b = np.array([den(r) for r in rows], dtype=float)
    idx = np.random.default_rng(1086).integers(0, len(rows), size=(B, len(rows)))
    v = np.sort(a[idx].sum(1) / b[idx].sum(1))
    return float(v[int(alpha / 2 * B)]), float(v[int((1 - alpha / 2) * B) - 1])
def run5_gate_ok(d):
    lo, hi = d["diag_ci"]; clo, chi = d["cov2_ci"]
    return abs(d["diag_mean"]) < 0.002, lo <= 0 <= hi, clo <= d["direct2"] <= chi
R = load(os.path.join(here, "result_v6.jsonl")); ndr = 0; worst = 0.0; worst_acc = (0.0, ""); halfw = []
fail95, fail_r5 = [], 0
for fam, o in R.items():
    m1 = o["m1"]; dr = m1["drafters"]; assert o["n_prompts"] == 480 and len(o["rows"]) == 480
    for n, d in dr.items():
        rs = [r[n] for r in o["rows"] if n in r]; k2 = [r for r in rs if "n2" in r]
        assert len(rs) == 480 == d["prompts_all"] and len(k2) == d["K2"]["prompts"] >= 470
        assert abs(sum(r["diag_sum"] for r in rs) / sum(r["diag_n"] for r in rs) - d["diag_mean"]) < 1e-12
        lo, hi = interval(rs, lambda r: r["diag_sum"], lambda r: r["diag_n"], 0.05 / 14)
        lo2, hi2 = interval(k2, lambda r: r["p2"] - r["r2"] - r["cov2"], lambda r: r["n2"], 0.05 / 14)
        assert lo <= 0 <= hi and lo2 <= 0 <= hi2, (fam, n, lo, hi, lo2, hi2); ndr += 1; halfw.append((hi - lo) / 2)
        u = interval(rs, lambda r: r["diag_sum"], lambda r: r["diag_n"], 0.05) + interval(k2, lambda r: r["p2"] - r["r2"] - r["cov2"], lambda r: r["n2"], 0.05)
        if not (u[0] <= 0 <= u[1] and u[2] <= 0 <= u[3]): fail95.append((n, u))
        fail_r5 += not all(run5_gate_ok(d))
        for K in (2, 4, 8):
            x = d[f"K{K}"]; assert abs(100 * (x["paper"] / x["repaired"] - 1) - x["bias_pct"]) < 1e-9
            worst = max(worst, abs(x["bias_pct"])); worst_acc = max(worst_acc, (abs(100 * (x["paper"] - x["repaired"]) / (x["repaired"] - 1)), f"{n} K={K}"))
    for K in (2, 4, 8):
        rp, rt = m1[f"rank_paper_K{K}"], m1[f"rank_true_K{K}"]
        assert len(rp) == len(dr) and rt == sorted(dr, key=lambda n: -dr[n][f"K{K}"]["repaired"]), (fam, K)
        assert rp == sorted(dr, key=lambda n: -dr[n][f"K{K}"]["paper"]) and rp == rt, (fam, K)
    s = o["m2_sss"]; assert abs(s["ratio_of_means"] - s["tv_mean"] / s["ref_to_opt_mean"]) < 1e-9
    assert all(abs(m - 1) < 1e-5 for m in s["P_mass_minmax"]) and o["cache_vs_full"]["mean_tv"] < 1e-5
    print(f"{fam:8s} SSS TV {s['tv_mean']:.3f} ratio {s['ratio_of_means']:.2f}  entropy-fit R^2 {o['m3_target']['lin_r2']:.3f}")
assert ndr == 14; print("gate: 14 of 14 drafters pass both checks")
assert worst <= 0.8 and round(worst_acc[0], 2) == 1.08 and worst_acc[1] == "SmolLM2-135M-Instruct@T1.0 K=8", (worst, worst_acc)
print(f"2510.20064: largest |bias| {worst:.2f}% of expected tokens per round ({worst_acc[0]:.2f}% of accepted draft tokens, {worst_acc[1]}); ranking correct at K = 2, 4, 8")
assert [round(R[f]["m2_sss"]["tv_mean"], 3) for f in ("qwen25", "smollm2", "qwen3")] == [0.044, 0.181, 0.080]
assert [round(R[f]["m2_sss"]["ratio_of_means"], 2) for f in ("qwen25", "smollm2", "qwen3")] == [0.34, 0.45, 0.36]
assert [round(R[f]["m3_target"]["lin_r2"], 2) for f in ("qwen25", "qwen3", "smollm2")] == [0.87, 0.90, 0.88]
for o in R.values():
    assert o["m3_target"]["discordant_frac"] >= 0.01
    assert max(v["maxp_max"] - v["maxp_min"] for v in o["m3_target"]["maxp_range_at_fixed_H"].values()) >= 0.20
assert (round(min(halfw), 3), round(max(halfw), 3)) == (0.002, 0.004), (min(halfw), max(halfw))
print(f"Bonferroni half-widths of mean(gamma - a): {min(halfw):.4f} to {max(halfw):.4f}")
# run 6 under other gates (README: 5 of 14 fail run 5's gate; one fails at unadjusted 95%)
assert fail_r5 == 5, fail_r5
assert [n for n, _ in fail95] == ["Qwen2.5-Coder-0.5B-Instruct@T1.0"], fail95
u = fail95[0][1]; assert (round(u[2], 4), round(u[3], 4)) == (0.0001, 0.008), u
c = R["qwen25"]["m1"]["drafters"]["Qwen2.5-Coder-0.5B-Instruct@T1.0"]
assert (round(c["direct2"], 4), round(c["cov2"], 4)) == (0.0065, 0.0024) and round(c["direct2"] - c["cov2"], 3) == 0.004
for fam, o in R.items():   # per-family pooled check (added after review): 95% interval covers 0 in every family
    names = list(o["m1"]["drafters"])
    pr = [{"s": sum(r[n]["diag_sum"] for n in names), "n": sum(r[n]["diag_n"] for n in names)} for r in o["rows"]]
    lo, hi = interval(pr, lambda r: r["s"], lambda r: r["n"], 0.05); assert lo <= 0 <= hi, (fam, lo, hi)
    if fam == "qwen25":
        m = sum(r["s"] for r in pr) / sum(r["n"] for r in pr)
        assert (round(m, 4), round(lo, 4), round(hi, 4)) == (0.0007, -0.001, 0.0025), (m, lo, hi)
print("OK: per-family pooled sampling check covers 0 in all three families")
pos = [d for d in R["qwen25"]["m1"]["drafters"].values() if d["diag_mean"] > 0]
assert len(pos) == 4 and all(1.95 <= d["direct2"] / d["cov2"] <= 3.3 for d in pos)
assert round(c["direct2"] / c["cov2"], 1) == 2.7
print(f"run 6 under run 5's gate: {fail_r5} of 14 fail; at unadjusted 95%: {fail95[0][0]} fails, interval [{u[2]:+.4f}, {u[3]:+.4f}]")
# run 5: 9 of 14 fail its own gate (6 threshold, 1 interval, 7 covariance); largest bias 1.17%
V5 = load(os.path.join(here, "run5_failed_gate", "result_v5.jsonl")); cnt = [0, 0, 0]; f5 = 0; w5 = 0.0
for o in V5.values():
    for d in o["m1"]["drafters"].values():
        g = run5_gate_ok(d); f5 += not all(g); cnt = [c_ + (not x) for c_, x in zip(cnt, g)]
        w5 = max(w5, max(abs(d[f"K{K}"]["bias_pct"]) for K in (2, 4, 8)))
assert (f5, cnt, round(w5, 2)) == (9, [6, 1, 7], 1.17), (f5, cnt, w5)
c5 = V5["qwen25"]["m1"]["drafters"]["Qwen2.5-Coder-0.5B-Instruct@T1.0"]
assert (round(c5["direct2"], 4), round(c5["cov2"], 4), round(c5["direct2"] / c5["cov2"], 1)) == (0.0066, 0.0029, 2.3)
pos5 = [d for d in V5["qwen25"]["m1"]["drafters"].values() if d["diag_mean"] > 0]
assert len(pos5) == 4 and all(1.95 <= d["direct2"] / d["cov2"] <= 3.3 for d in pos5)
s5 = V5["smollm2"]["m1"]["drafters"]["SmolLM2-360M@T1.0"]["diag_ci"]; assert [round(x, 4) for x in s5] == [0.0004, 0.0078]
print("OK: run 5 fails its gate for 9 of 14 drafters (6 threshold, 1 interval, 7 covariance); its largest bias 1.17%")
import csv, re
rows = {r["run"]: r for r in csv.DictReader(open(os.path.join(os.path.dirname(here), "cost", "gpu_runs.tsv")), delimiter="\t")}
for run, sub in (("5", "run5_failed_gate"), ("6", "")):
    r = rows[run]
    secs = max(float(s) for s in re.findall(r'"seconds": ([0-9.]+)', open(os.path.join(here, sub, f"result_v{run}.jsonl")).read()))
    gpu = re.search(r"GPU NVIDIA (\w+)", open(os.path.join(here, sub, f"run_v{run}.log")).read()).group(1)
    assert f"{secs / 60:.1f}" == r["minutes_to_last_result"] and gpu == r["gpu"], (run, secs, gpu)
print("OK: cost/gpu_runs.tsv rows 5 and 6 match the result files and logs")
print("OK: run 6 table")
