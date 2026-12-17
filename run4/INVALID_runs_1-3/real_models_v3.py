#!/usr/bin/env python3
"""Real-model measurement, run 3 (covariance term of REPAIRS.md R1c) (run once on Colab via `colab run --gpu T4 --timeout 600`).
Generality across model families of run 1 (run4/INVALID_runs_1-3/real_models.py, Qwen2.5 only, K = 4), plus:
- K sweep {2, 4, 8} for 2510.20064 (paper's 1-TV estimator vs the repaired unbiased one, REPAIRS.md R1);
- 2508.15044 per-token TV(SSS, pi*) per family (R2 closed form, normalised reading);
- 2606.12370 Prop. 1 on real distributions: how often entropy and max-probability are discordant across positions
  (Kendall discordance on random pairs), the R^2 of the linear fit max p ~ a - b H, and the range of max p at fixed H.
One line 'RESULT_JSON <family> {...}' per family on sys.stdout, printed as soon as that family finishes."""
import sys, json, time, signal, random, math
SMOKE = "--smoke" in sys.argv
T0 = time.time()
if not SMOKE:
    signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(TimeoutError("time cap 40 min")))
    signal.alarm(40 * 60)
import torch
KS = (2,); G = 96; N_ALPACA = 70; N_GSM = 30; SEED = 1084
dev = "cuda" if (torch.cuda.is_available() and not SMOKE) else "cpu"
def log(*a): print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

def m1_rounds(p, qs, x):
    """K = 2 per drafter: direct bias (paper - repaired) and the covariance estimate -(a1 - gamma1) * gamma2, overall and
    split by whether the realised token x1 is the drafter's argmax. Returns per drafter sums and counts."""
    out = {}
    px = p.gather(1, x[:, None])[:, 0]
    for name, q in qs.items():
        gam = 1 - 0.5 * (p - q).abs().sum(1)
        a = torch.clamp(q.gather(1, x[:, None])[:, 0] / px, max=1.0)
        top = (q.argmax(1) == x)
        R = x.shape[0] - 1
        if R <= 0: continue
        g1, g2, a1, a2, t1 = gam[:R], gam[1:R + 1], a[:R], a[1:R + 1], top[:R]
        direct = (g1 * g2 - a1 * a2).double()                    # paper - repaired, K = 2 (the 1 + gamma1 vs 1 + a1 terms cancel in mean)
        direct_full = ((1 + g1 + g1 * g2) - (1 + a1 + a1 * a2)).double()
        cov = (-(a1 - g1) * g2).double()
        out[name] = {"n": R, "direct": float(direct_full.sum()), "cov": float(cov.sum()),
                     "cov_top": float(cov[t1].sum()), "n_top": int(t1.sum()), "cov_nontop": float(cov[~t1].sum()),
                     "a1": float(a1.double().sum()), "g2": float(g2.double().sum()),
                     "a1g2": float((a1 * g2).double().sum()), "a1sq": float((a1 * a1).double().sum()), "g2sq": float((g2 * g2).double().sum())}
    return out

def m2_tv(ref, d, dr):
    ref, d, dr = ref.double(), d.double(), dr.double()
    wz = dr / d
    pstar = ref * wz; pstar = pstar / pstar.sum(1, keepdim=True)
    C = (wz * (d - ref).clamp(min=0)).sum(1, keepdim=True); B = (wz * (ref - d).clamp(min=0)).sum(1, keepdim=True)
    P = wz * (torch.minimum(d, ref) + torch.where(B > 0, C / B, torch.zeros_like(B)) * (ref - d).clamp(min=0))
    return (0.5 * (P - pstar).abs().sum(1)).cpu(), (0.5 * (ref - pstar).abs().sum(1)).cpu(), P.sum(1).cpu()

def ent_max(p):
    pd = p.double(); H = -(pd * torch.log(pd.clamp(min=1e-300))).sum(1); return H.cpu(), pd.max(1).values.cpu()

def summarise_m1(rows):
    names = sorted({n for r in rows for n in r}); res = {}
    for n in names:
        rs = [r[n] for r in rows if n in r]
        tot = {k: sum(x[k] for x in rs) for k in rs[0]}
        N = tot["n"]
        # bootstrap over prompts for direct and cov means
        rng = random.Random(SEED); bd, bc = [], []
        for _ in range(1000):
            idx = [rng.randrange(len(rs)) for _ in range(len(rs))]
            nn = sum(rs[i]["n"] for i in idx); bd.append(sum(rs[i]["direct"] for i in idx) / nn); bc.append(sum(rs[i]["cov"] for i in idx) / nn)
        bd.sort(); bc.sort()
        ma, mg = tot["a1"] / N, tot["g2"] / N
        corr = (tot["a1g2"] / N - ma * mg) / math.sqrt(max(tot["a1sq"] / N - ma * ma, 1e-12) * max(tot["g2sq"] / N - mg * mg, 1e-12))
        res[n] = {"rounds": N, "bias_direct": tot["direct"] / N, "bias_direct_ci": [bd[25], bd[974]],
                  "bias_cov": tot["cov"] / N, "bias_cov_ci": [bc[25], bc[974]],
                  "cov_part_top": tot["cov_top"] / N, "cov_part_nontop": tot["cov_nontop"] / N, "frac_top": tot["n_top"] / N,
                  "pooled_corr_a1_g2": corr}
    return res

def summarise_m2(m2):
    tv = torch.cat([t for t, _, _ in m2]); base = torch.cat([b for _, b, _ in m2]); mass = torch.cat([m for _, _, m in m2])
    q = lambda v, f: float(v.sort().values[int(f * (len(v) - 1))])
    return {"n_tokens": len(tv), "tv_mean": float(tv.mean()), "tv_median": q(tv, .5), "tv_p90": q(tv, .9), "tv_max": float(tv.max()),
            "ref_to_opt_mean": float(base.mean()), "ratio_of_means": float(tv.mean() / base.mean()),
            "P_mass_minmax": [float(mass.min()), float(mass.max())]}

def summarise_m3(H, M):
    H = torch.cat(H); M = torch.cat(M); n = len(H); rng = random.Random(SEED); disc = 0; tot = 0
    for _ in range(50000):
        i, j = rng.randrange(n), rng.randrange(n)
        dh, dm = float(H[i] - H[j]), float(M[i] - M[j])
        if abs(dh) < 1e-9 or abs(dm) < 1e-9: continue
        tot += 1; disc += dh * dm > 0          # higher entropy AND higher max-prob: violates "decreasing"
    X = torch.stack([torch.ones_like(H), H], 1); beta = torch.linalg.lstsq(X, M[:, None]).solution[:, 0]
    r2 = 1 - float(((M - X @ beta) ** 2).sum() / ((M - M.mean()) ** 2).sum())
    bins = {}
    for lo in (0.5, 1.0, 2.0):
        sel = (H >= lo) & (H < lo + 0.1)
        if int(sel.sum()) >= 20: bins[f"H[{lo},{lo+0.1})"] = {"n": int(sel.sum()), "maxp_min": float(M[sel].min()), "maxp_max": float(M[sel].max())}
    return {"n_positions": n, "pairs": tot, "discordant_frac": disc / max(tot, 1), "lin_a": float(beta[0]), "lin_b": float(-beta[1]),
            "lin_r2": r2, "maxp_range_at_fixed_H": bins}

if SMOKE:
    torch.manual_seed(0); V = 6; rows = []
    for _ in range(8):
        p = torch.softmax(torch.randn(G, V) * 2, 1); x = torch.multinomial(p, 1)[:, 0]
        qs = {f"d{j}": torch.softmax(torch.randn(G, V) * (0.5 + j), 1) for j in range(2)}
        rows.append(m1_rounds(p, qs, x))
    r = m1_rounds(p, {"same": p}, x)["same"]; assert abs(r["direct"]) < 1e-6 and abs(r["cov"]) < 1e-6
    print("RESULT_JSON smoke", json.dumps(summarise_m1(rows))); sys.exit(0)

import subprocess, gc
try:
    import datasets  # noqa
except Exception:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=False)
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
assert torch.cuda.is_available(); log("GPU", torch.cuda.get_device_name(0))
al = load_dataset("tatsu-lab/alpaca", split="train").shuffle(seed=SEED).select(range(N_ALPACA))
gs = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=SEED).select(range(N_GSM))
PROMPTS = [r["instruction"] + (("\n\n" + r["input"]) if r["input"] else "") for r in al] + [r["question"] for r in gs]
FAMILIES = [
    ("smollm2", dict(target="HuggingFaceTB/SmolLM2-1.7B-Instruct",
                     pool=[("HuggingFaceTB/SmolLM2-360M-Instruct", 0.6), ("HuggingFaceTB/SmolLM2-360M-Instruct", 1.0),
                           ("HuggingFaceTB/SmolLM2-360M-Instruct", 1.4), ("HuggingFaceTB/SmolLM2-135M-Instruct", 1.0),
                           ("HuggingFaceTB/SmolLM2-360M", 1.0)],
                     m2=("HuggingFaceTB/SmolLM2-1.7B", "HuggingFaceTB/SmolLM2-360M", "HuggingFaceTB/SmolLM2-360M-Instruct"), tpl={})),
    ("qwen3", dict(target="Qwen/Qwen3-1.7B",
                   pool=[("Qwen/Qwen3-0.6B", 0.6), ("Qwen/Qwen3-0.6B", 1.0), ("Qwen/Qwen3-0.6B", 1.4), ("Qwen/Qwen3-0.6B-Base", 1.0)],
                   m2=("Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-0.6B"), tpl={"enable_thinking": False})),
    ("qwen25", dict(target="Qwen/Qwen2.5-1.5B-Instruct",
                    pool=[("Qwen/Qwen2.5-0.5B-Instruct", 0.6), ("Qwen/Qwen2.5-0.5B-Instruct", 1.0), ("Qwen/Qwen2.5-0.5B-Instruct", 1.4),
                          ("Qwen/Qwen2.5-0.5B", 1.0), ("Qwen/Qwen2.5-Coder-0.5B-Instruct", 1.0)],
                    m2=("Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"), tpl={})),
]
def load(name): m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(dev).eval(); log("loaded", name); return m
def dist(model, full, L0, g, VT, T=1.0):
    return torch.softmax(model(full).logits[0, L0 - 1:L0 - 1 + g, :VT].float() / T, -1)
for fam, cfg in FAMILIES:
    try:
        tok = AutoTokenizer.from_pretrained(cfg["target"]); VT = len(tok)
        names = sorted({cfg["target"], *[n for n, _ in cfg["pool"]], *cfg["m2"]})
        for n in names:
            assert AutoTokenizer.from_pretrained(n).get_vocab() == tok.get_vocab(), f"tokenizer differs: {n}"
        small = sorted({n for n, _ in cfg["pool"]}); models = {n: load(n) for n in [cfg["target"], *small]}
        torch.manual_seed(SEED); rows, seqs, H, M = [], [], [], []
        with torch.no_grad():
            for i, pr in enumerate(PROMPTS):
                ids = tok.apply_chat_template([{"role": "user", "content": pr}], add_generation_prompt=True, return_tensors="pt", **cfg["tpl"])
                if not torch.is_tensor(ids): ids = ids["input_ids"]
                ids = ids.to(dev)
                gen = models[cfg["target"]].generate(ids, attention_mask=torch.ones_like(ids), do_sample=True, temperature=1.0, top_k=0,
                                                     top_p=1.0, max_new_tokens=G, pad_token_id=tok.eos_token_id)
                L0 = ids.shape[1]; cont = gen[0, L0:]; eos = (cont == tok.eos_token_id).nonzero()
                g = int(eos[0]) + 1 if len(eos) else cont.shape[0]
                if g < 3: continue
                full = gen[:, :L0 + g]; x = full[0, L0:L0 + g]
                p = dist(models[cfg["target"]], full, L0, g, VT)
                qs = {f"{n.split('/')[1]}@T{T}": dist(models[n], full, L0, g, VT, T) for n, T in cfg["pool"]}
                rows.append(m1_rounds(p, qs, x)); seqs.append((full.cpu(), L0, g))
                h, m = ent_max(p); H.append(h); M.append(m)
                if i % 5 == 0: log(fam, "phase 1 prompt", i)
            m1res = summarise_m1(rows); m3res = None
            seqs = []; ref_n, d_n, dr_n = cfg["m2"]
            keep = {n for n in (d_n, dr_n) if n in models}
            for n in list(models):
                if n not in keep: del models[n]
            gc.collect(); torch.cuda.empty_cache()
            m2 = []
            for j, (full, L0, g) in enumerate(seqs):
                full = full.to(dev)
                m2.append(m2_tv(dist(models[ref_n], full, L0, g, VT), dist(models[d_n], full, L0, g, VT), dist(models[dr_n], full, L0, g, VT)))
                if j % 25 == 0: log(fam, "phase 2", j)
        out = {"m1_cov": m1res, "n_prompts": len(rows), "config": cfg, "seconds": time.time() - T0}
        print("RESULT_JSON", fam, json.dumps(out), flush=True)
    except TimeoutError:
        raise
    except Exception as e:
        print("FAMILY_FAILED", fam, repr(e)[:300], flush=True)
    finally:
        models = {}; gc.collect(); torch.cuda.empty_cache()
signal.alarm(0); log("all done")
