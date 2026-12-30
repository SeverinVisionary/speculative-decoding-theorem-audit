#!/usr/bin/env python3
"""Real-model measurement, run 6: larger fresh-prompt rerun of run 5 (run once on Colab A100).
Rules fixed in advance in a preregistration (not shipped; the deposit build rewrote this line, see README.md, run6/). Same code as run 5 except: 480 prompts disjoint from run 5, sampling seed 1087, per-prompt rows saved. Run 5 changes over run 4:
(i)  the target law p used for every metric is the softmax the sampling loop itself drew from (KV-cache path),
     so x ~ p exactly; the full-pass softmax is still computed and max|p_cache - p_full| is reported;
(ii) no prompt is dropped for being short: the sampling diagnostic uses every generated token, and each K uses
     every prompt with at least K tokens (counts reported);
(iii) the 2508.15044 SSS TV and the 2606.12370 entropy/max-p figures (from runs 1-2, whose prefixes came from a
     repetition-penalised sampler cut at one EOS id) are recomputed on these clean texts, each cut at the first
     stop on ANY eos id.
One 'RESULT_JSON <family> {...}' line per family on sys.stdout.
Modes: --smoke (random tensors, CPU), --cpu-real (two tiny SmolLM2 models, 3 prompts, CPU)."""
import sys, json, time, signal, random, math, os
SMOKE = "--smoke" in sys.argv
CPU_REAL = "--cpu-real" in sys.argv
T0 = time.time()
if not (SMOKE or CPU_REAL):
    signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(TimeoutError("time cap 140 min")))
    signal.alarm(140 * 60)
import torch
KS = (2, 4, 8); G = 16 if CPU_REAL else 96; N_AL, N_GSM = (2, 1) if CPU_REAL else (320, 160); SEED = 1086; SAMPLE_SEED = 1087; B = 2000
dev = "cuda" if (torch.cuda.is_available() and not (SMOKE or CPU_REAL)) else "cpu"
def log(*a): print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


# ---------------------------------------------------------------- 2510.20064 (as run 4, no prompt filter)
def rounds(p, qs, x):
    out = {}
    px = p.gather(1, x[:, None])[:, 0]
    for name, q in qs.items():
        gam = 1 - 0.5 * (p - q).abs().sum(1)
        a = torch.clamp(q.gather(1, x[:, None])[:, 0] / px, max=1.0)
        r = {"diag_sum": float((gam - a).double().sum()), "diag_n": int(x.shape[0])}
        for K in KS:
            R = x.shape[0] - K + 1
            if R <= 0: continue
            gw = torch.stack([gam[k:k + R] for k in range(K)], 1); aw = torch.stack([a[k:k + R] for k in range(K)], 1)
            r[f"p{K}"] = float((1 + torch.cumprod(gw, 1).sum(1)).double().sum())
            r[f"r{K}"] = float((1 + torch.cumprod(aw, 1).sum(1)).double().sum()); r[f"n{K}"] = R
        R = x.shape[0] - 1
        if R > 0:
            r["cov2"] = float((-(a[:R] - gam[:R]) * gam[1:R + 1]).double().sum())
        out[name] = r
    return out

def boot(rows, f, Bn=B):
    rng = random.Random(SEED); vals = []
    for _ in range(Bn):
        idx = [rng.randrange(len(rows)) for _ in range(len(rows))]; vals.append(f([rows[i] for i in idx]))
    vals.sort(); return [vals[int(.025 * Bn)], vals[int(.975 * Bn) - 1]]

def ratio(num, den):
    return lambda xs: sum(x[num] for x in xs) / max(sum(x[den] for x in xs), 1)

def summarise(rows):
    names = sorted({n for r in rows for n in r}); res = {"drafters": {}}
    for n in names:
        allr = [r[n] for r in rows if n in r]
        d = {"prompts_all": len(allr), "prompts_ge8": sum(1 for x in allr if "n8" in x)}
        d["diag_mean"] = ratio("diag_sum", "diag_n")(allr); d["diag_ci"] = boot(allr, ratio("diag_sum", "diag_n"))
        ge8 = [x for x in allr if "n8" in x]
        d["diag_mean_ge8"] = ratio("diag_sum", "diag_n")(ge8)
        for K in KS:
            rs = [x for x in allr if f"n{K}" in x]
            pm, rm = ratio(f"p{K}", f"n{K}")(rs), ratio(f"r{K}", f"n{K}")(rs)
            d[f"K{K}"] = {"prompts": len(rs), "paper": pm, "repaired": rm, "bias_pct": 100 * (pm / rm - 1),
                          "bias_ci": boot(rs, lambda xs, K=K: (sum(x[f"p{K}"] for x in xs) - sum(x[f"r{K}"] for x in xs)) / sum(x[f"n{K}"] for x in xs))}
        rs = [x for x in allr if "n2" in x]
        d["direct2"] = (sum(x["p2"] for x in rs) - sum(x["r2"] for x in rs)) / sum(x["n2"] for x in rs)
        d["cov2"] = sum(x["cov2"] for x in rs) / sum(x["n2"] for x in rs)
        d["cov2_ci"] = boot(rs, lambda xs: sum(x["cov2"] for x in xs) / sum(x["n2"] for x in xs))
        res["drafters"][n] = d
    for K in KS:
        ok = [n for n in names if res["drafters"][n][f"K{K}"]["prompts"] >= 10]
        res[f"rank_paper_K{K}"] = sorted(ok, key=lambda n: -res["drafters"][n][f"K{K}"]["paper"])
        res[f"rank_true_K{K}"] = sorted(ok, key=lambda n: -res["drafters"][n][f"K{K}"]["repaired"])
    return res


# ---------------------------------------------------------------- 2508.15044 SSS (R2 closed form, as run 2)
def m2_tv(ref, d, dr):
    ref, d, dr = ref.double(), d.double(), dr.double()
    wz = dr / d
    pstar = ref * wz; pstar = pstar / pstar.sum(1, keepdim=True)
    C = (wz * (d - ref).clamp(min=0)).sum(1, keepdim=True); Bm = (wz * (ref - d).clamp(min=0)).sum(1, keepdim=True)
    P = wz * (torch.minimum(d, ref) + torch.where(Bm > 0, C / Bm, torch.zeros_like(Bm)) * (ref - d).clamp(min=0))
    return (0.5 * (P - pstar).abs().sum(1)).cpu(), (0.5 * (ref - pstar).abs().sum(1)).cpu(), P.sum(1).cpu()

def summarise_m2(m2):
    tv = torch.cat([t for t, _, _ in m2]); base = torch.cat([b for _, b, _ in m2]); mass = torch.cat([m for _, _, m in m2])
    q = lambda v, f: float(v.sort().values[int(f * (len(v) - 1))])
    per = [{"tv": float(t.sum()), "base": float(b.sum())} for t, b, _ in m2]
    return {"n_tokens": len(tv), "tv_mean": float(tv.mean()), "tv_median": q(tv, .5), "tv_p90": q(tv, .9), "tv_max": float(tv.max()),
            "ref_to_opt_mean": float(base.mean()), "ratio_of_means": float(tv.mean() / base.mean()),
            "ratio_ci": boot(per, ratio("tv", "base")), "P_mass_minmax": [float(mass.min()), float(mass.max())]}


# ---------------------------------------------------------------- 2606.12370 entropy vs max p (as run 2)
def ent_max(p):
    pd = p.double(); H = -(pd * torch.log(pd.clamp(min=1e-300))).sum(1); return H.cpu(), pd.max(1).values.cpu()

def summarise_m3(H, M):
    H = torch.cat(H); M = torch.cat(M); n = len(H); rng = random.Random(SEED); disc = 0; tot = 0
    for _ in range(min(200000, n * (n - 1) // 2)):
        i, j = rng.randrange(n), rng.randrange(n)
        if i == j: continue
        dh, dm = float(H[i] - H[j]), float(M[i] - M[j])
        if dh == 0 or dm == 0: continue
        tot += 1; disc += dh * dm > 0
    X = torch.stack([torch.ones_like(H), H], 1); beta = torch.linalg.lstsq(X, M[:, None]).solution[:, 0]
    r2 = 1 - float(((M - X @ beta) ** 2).sum() / ((M - M.mean()) ** 2).sum())
    bins = {}
    for lo in [round(0.1 * k, 1) for k in range(0, 60)]:
        sel = (H >= lo) & (H < lo + 0.1)
        if int(sel.sum()) >= 20: bins[f"H[{lo},{lo+0.1})"] = {"n": int(sel.sum()), "maxp_min": float(M[sel].min()), "maxp_max": float(M[sel].max())}
    return {"n_positions": n, "pairs": tot, "discordant_frac": disc / max(tot, 1), "lin_a": float(beta[0]), "lin_b": float(-beta[1]),
            "lin_r2": r2, "maxp_range_at_fixed_H": bins}


if SMOKE:
    torch.manual_seed(0); V = 30; rows, m2, H, M = [], [], [], []
    for i in range(40):
        g = 3 + (i % 12)                                     # short texts included on purpose
        p = torch.softmax(torch.randn(g, V) * 2, 1); x = torch.multinomial(p, 1)[:, 0]
        qs = {f"d{j}": torch.softmax(torch.randn(g, V) * (0.5 + j), 1) for j in range(2)}
        rows.append(rounds(p, qs, x)); m2.append(m2_tv(p, qs["d0"], qs["d1"])); h, m = ent_max(p); H.append(h); M.append(m)
    s = summarise(rows)
    for n, d in s["drafters"].items():
        assert d["diag_ci"][0] < 0 < d["diag_ci"][1], (n, d["diag_ci"])
        assert d["prompts_all"] == 40 and d["K8"]["prompts"] < 40
    s2 = summarise_m2(m2); assert abs(s2["P_mass_minmax"][0] - 1) < 1e-5 and abs(s2["P_mass_minmax"][1] - 1) < 1e-5
    s3 = summarise_m3(H, M); assert 0 <= s3["discordant_frac"] <= 1
    print("RESULT_JSON smoke", json.dumps({"m1": s, "m2": s2, "m3": s3})[:400], "..."); sys.exit(0)

import subprocess, gc
try:
    import datasets  # noqa
except Exception:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=False)
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
if not CPU_REAL:
    assert torch.cuda.is_available(); log("GPU", torch.cuda.get_device_name(0))
al = load_dataset("tatsu-lab/alpaca", split="train").shuffle(seed=SEED).select(range(80, 80 + N_AL))
gs = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=SEED).select(range(40, 40 + N_GSM))
PROMPTS = [r["instruction"] + (("\n\n" + r["input"]) if r["input"] else "") for r in al] + [r["question"] for r in gs]
FAMILIES = [
    ("qwen25", dict(target="Qwen/Qwen2.5-1.5B-Instruct",
                    pool=[("Qwen/Qwen2.5-0.5B-Instruct", 0.6), ("Qwen/Qwen2.5-0.5B-Instruct", 1.0), ("Qwen/Qwen2.5-0.5B-Instruct", 1.4),
                          ("Qwen/Qwen2.5-0.5B", 1.0), ("Qwen/Qwen2.5-Coder-0.5B-Instruct", 1.0)],
                    m2=("Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"), tpl={})),
    ("qwen3", dict(target="Qwen/Qwen3-1.7B",
                   pool=[("Qwen/Qwen3-0.6B", 0.6), ("Qwen/Qwen3-0.6B", 1.0), ("Qwen/Qwen3-0.6B", 1.4), ("Qwen/Qwen3-0.6B-Base", 1.0)],
                   m2=("Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-0.6B"), tpl={"enable_thinking": False})),
    ("smollm2", dict(target="HuggingFaceTB/SmolLM2-1.7B-Instruct",
                     pool=[("HuggingFaceTB/SmolLM2-360M-Instruct", 0.6), ("HuggingFaceTB/SmolLM2-360M-Instruct", 1.0),
                           ("HuggingFaceTB/SmolLM2-360M-Instruct", 1.4), ("HuggingFaceTB/SmolLM2-135M-Instruct", 1.0),
                           ("HuggingFaceTB/SmolLM2-360M", 1.0)],
                     m2=("HuggingFaceTB/SmolLM2-1.7B", "HuggingFaceTB/SmolLM2-360M", "HuggingFaceTB/SmolLM2-360M-Instruct"), tpl={})),
]
if CPU_REAL:
    FAMILIES = [("tiny", dict(target="HuggingFaceTB/SmolLM2-135M-Instruct",
                              pool=[("HuggingFaceTB/SmolLM2-135M", 1.0), ("HuggingFaceTB/SmolLM2-135M-Instruct", 1.4)],
                              m2=("HuggingFaceTB/SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M-Instruct"), tpl={}))]

def load(name):
    try: m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    except TypeError: m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)   # older transformers
    m = m.to(dev).eval(); log("loaded", name); return m
def dist(model, full, L0, g, VT, T=1.0):
    return torch.softmax(model(full).logits[0, L0 - 1:L0 - 1 + g, :VT].float() / T, -1)
def sample(model, ids, VT, eos):
    """Returns the tokens and the exact per-step law they were drawn from."""
    out = model(ids, use_cache=True); past = out.past_key_values; toks, laws = [], []
    for _ in range(G):
        pr = torch.softmax(out.logits[0, -1, :VT].float(), -1)
        t = int(torch.multinomial(pr, 1)); toks.append(t); laws.append(pr)
        if t in eos: break
        out = model(torch.tensor([[t]], device=dev), past_key_values=past, use_cache=True); past = out.past_key_values
    return toks, torch.stack(laws, 0)

HF_REPO = os.environ.get("Q38_HF_REPO", "<private-dataset>/run6"); OUT = "result_v6.jsonl"
def push(line):
    """Append one result line, upload the file to the private HF dataset, verify size and SHA-256 on the remote."""
    import hashlib
    with open(OUT, "a") as f: f.write(line + "\n")
    if CPU_REAL or not os.environ.get("HF_TOKEN"):
        log("push skipped (no HF_TOKEN or cpu-real)"); return
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(); data = open(OUT, "rb").read(); h = hashlib.sha256(data).hexdigest()
    for attempt in range(3):
        try:
            api.upload_file(path_or_fileobj=OUT, path_in_repo=OUT, repo_id=HF_REPO, repo_type="dataset",
                            commit_message=f"run 6 partial, {len(data)} bytes")
            back = open(hf_hub_download(HF_REPO, OUT, repo_type="dataset", force_download=True), "rb").read()
            ok = len(back) == len(data) and hashlib.sha256(back).hexdigest() == h
            log("PUSH", "verified" if ok else "MISMATCH", len(data), h); 
            if ok: return
        except Exception as e:
            log("PUSH_FAILED", attempt, repr(e)[:200])
        time.sleep(10)

for fam, cfg in FAMILIES:
    models = {}
    try:
        tok = AutoTokenizer.from_pretrained(cfg["target"]); VT = len(tok)
        gc_ = GenerationConfig.from_pretrained(cfg["target"])
        eos = set([gc_.eos_token_id] if isinstance(gc_.eos_token_id, int) else (gc_.eos_token_id or [])) | {tok.eos_token_id}
        log(fam, "eos ids", sorted(eos), "target generation_config (ignored):", {k: getattr(gc_, k, None) for k in ("repetition_penalty", "temperature", "top_p", "top_k")})
        for n in {cfg["target"], *[n for n, _ in cfg["pool"]], *cfg["m2"]}:
            assert AutoTokenizer.from_pretrained(n).get_vocab() == tok.get_vocab(), f"tokenizer differs: {n}"
        models = {n: load(n) for n in [cfg["target"], *sorted({n for n, _ in cfg["pool"]})]}
        torch.manual_seed(SAMPLE_SEED); rows, seqs, H, M, gl = [], [], [], [], []
        dmax, dsum, dn = 0.0, 0.0, 0
        with torch.no_grad():
            for i, pr in enumerate(PROMPTS):
                ids = tok.apply_chat_template([{"role": "user", "content": pr}], add_generation_prompt=True, return_tensors="pt", **cfg["tpl"])
                if not torch.is_tensor(ids): ids = ids["input_ids"]
                ids = ids.to(dev); L0 = ids.shape[1]
                toks, p = sample(models[cfg["target"]], ids, VT, eos); g = len(toks); gl.append(g)
                full = torch.cat([ids, torch.tensor([toks], device=dev)], 1); x = full[0, L0:]
                pf = dist(models[cfg["target"]], full, L0, g, VT)
                dd = 0.5 * (p - pf).abs().sum(1); dmax = max(dmax, float((p - pf).abs().max())); dsum += float(dd.sum()); dn += g
                qs = {f"{n.split('/')[1]}@T{T}": dist(models[n], full, L0, g, VT, T) for n, T in cfg["pool"]}
                rows.append(rounds(p, qs, x)); seqs.append((full.cpu(), L0, g))
                h, m = ent_max(p); H.append(h); M.append(m)
                if i % 5 == 0: log(fam, "phase 1 prompt", i)
            m1res = summarise(rows); m3res = summarise_m3(H, M)
            ref_n, d_n, dr_n = cfg["m2"]
            for n in list(models):
                if n not in (d_n, dr_n): del models[n]
            gc.collect(); torch.cuda.empty_cache() if dev == "cuda" else None
            for n in (ref_n, d_n, dr_n):
                if n not in models: models[n] = load(n)
            m2 = []
            for j, (full, L0, g) in enumerate(seqs):
                full = full.to(dev)
                m2.append(m2_tv(dist(models[ref_n], full, L0, g, VT), dist(models[d_n], full, L0, g, VT), dist(models[dr_n], full, L0, g, VT)))
                if j % 25 == 0: log(fam, "phase 2", j)
        out = {"m1": m1res, "m2_sss": summarise_m2(m2), "m3_target": m3res, "n_prompts": len(rows), "gen_len": gl, "rows": rows,
               "short_prompts": {"g<3": sum(g < 3 for g in gl), "g<8": sum(g < 8 for g in gl)},
               "cache_vs_full": {"max_abs_prob_diff": dmax, "mean_tv": dsum / max(dn, 1)},
               "eos": sorted(eos), "roles_m2": cfg["m2"], "seed": SEED, "sample_seed": SAMPLE_SEED, "seconds": time.time() - T0}
        line = "RESULT_JSON " + fam + " " + json.dumps(out); print(line, flush=True); push(line)
    except TimeoutError:
        raise
    except Exception as e:
        line = "FAMILY_FAILED " + fam + " " + repr(e)[:300]; print(line, flush=True); push(line)
    finally:
        models = {}; gc.collect()
        if dev == "cuda": torch.cuda.empty_cache()
signal.alarm(0); log("all done")
