#!/usr/bin/env python3
"""Real-model measurement, run 2 (run once on Colab via `colab run --gpu T4 --timeout 600`).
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
    signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(TimeoutError("time cap 52 min")))
    signal.alarm(52 * 60)
import torch
KS = (2, 4, 8); G = 96; N_ALPACA = 100; N_GSM = 50; SEED = 1082
dev = "cuda" if (torch.cuda.is_available() and not SMOKE) else "cpu"
def log(*a): print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

def m1_rounds(p, qs, x):
    out = {}
    px = p.gather(1, x[:, None])[:, 0]
    for name, q in qs.items():
        gam = 1 - 0.5 * (p - q).abs().sum(1)
        a = torch.clamp(q.gather(1, x[:, None])[:, 0] / px, max=1.0)
        for K in KS:
            R = x.shape[0] - K + 1
            if R <= 0: continue
            gw = torch.stack([gam[k:k + R] for k in range(K)], 1); aw = torch.stack([a[k:k + R] for k in range(K)], 1)
            out[(name, K)] = (float((1 + torch.cumprod(gw, 1).sum(1)).double().mean()), float((1 + torch.cumprod(aw, 1).sum(1)).double().mean()))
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
    keys = sorted({k for r in rows for k in r})
    res = {}
    for K in KS:
        names = sorted({n for n, k in keys if k == K})
        per = {n: [r[(n, K)] for r in rows if (n, K) in r] for n in names}
        if not names or min(len(v) for v in per.values()) < 10: continue
        dr = {n: {"paper": sum(a for a, _ in v) / len(v), "repaired": sum(b for _, b in v) / len(v), "n": len(v)} for n, v in per.items()}
        # bootstrap over prompts present for all drafters
        common = [r for r in rows if all((n, K) in r for n in names)]
        rng = random.Random(SEED); Bn = 2000; P = len(common); diff = 0
        pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]; rev = {f"{a}|{b}": 0 for a, b in pairs}
        for _ in range(Bn):
            idx = [rng.randrange(P) for _ in range(P)]
            mp = {n: sum(common[i][(n, K)][0] for i in idx) for n in names}; mr = {n: sum(common[i][(n, K)][1] for i in idx) for n in names}
            diff += max(names, key=mp.get) != max(names, key=mr.get)
            for a, b in pairs: rev[f"{a}|{b}"] += (mp[a] - mp[b]) * (mr[a] - mr[b]) < 0
        res[f"K{K}"] = {"drafters": dr, "n_common": P, "rank_paper": sorted(names, key=lambda n: -dr[n]["paper"]),
                        "rank_repaired": sorted(names, key=lambda n: -dr[n]["repaired"]), "boot_argmax_differs": diff / Bn,
                        "boot_pair_reversal": {k: v / Bn for k, v in rev.items()}}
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
    torch.manual_seed(0); V = 50; rows, m2, H, M = [], [], [], []
    for _ in range(12):
        p = torch.softmax(torch.randn(G, V) * 2, 1); x = torch.multinomial(p, 1)[:, 0]
        qs = {f"d{j}": torch.softmax(torch.randn(G, V) * (0.5 + j), 1) for j in range(3)}
        rows.append(m1_rounds(p, qs, x)); m2.append(m2_tv(p, qs["d0"], qs["d1"])); h, m = ent_max(p); H.append(h); M.append(m)
    tv, _, mass = m2_tv(torch.tensor([[.5, .5]]), torch.tensor([[.75, .25]]), torch.tensor([[6/7, 1/7]]))
    assert abs(float(tv[0]) - 2/21) < 1e-6 and abs(float(mass[0]) - 1) < 1e-6
    r = m1_rounds(p, {"same": p}, x); assert all(abs(a - (K + 1)) < 1e-5 and abs(b - a) < 1e-5 for (n, K), (a, b) in r.items())
    # point-mass target (greedy): both estimators coincide
    pm = torch.nn.functional.one_hot(p.argmax(1), V).float(); xm = pm.argmax(1)
    r = m1_rounds(pm, {"d": qs["d1"]}, xm); assert all(abs(a - b) < 1e-5 for a, b in r.values())
    print("RESULT_JSON smoke", json.dumps({"m1": summarise_m1(rows), "m2": summarise_m2(m2), "m3": summarise_m3(H, M)})); sys.exit(0)

import subprocess, gc
try:
    import datasets  # noqa
except Exception:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=False)
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
assert torch.cuda.is_available(); log("GPU", torch.cuda.get_device_name(0))
al = load_dataset("tatsu-lab/alpaca", split="train").shuffle(seed=SEED + 1).select(range(N_ALPACA))
gs = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=SEED + 1).select(range(N_GSM))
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
            m1res = summarise_m1(rows); m3res = summarise_m3(H, M)
            ref_n, d_n, dr_n = cfg["m2"]
            keep = {n for n in (d_n, dr_n) if n in models}
            for n in list(models):
                if n not in keep: del models[n]
            gc.collect(); torch.cuda.empty_cache()
            for n in (ref_n, d_n, dr_n):
                if n not in models: models[n] = load(n)
            m2 = []
            for j, (full, L0, g) in enumerate(seqs):
                full = full.to(dev)
                m2.append(m2_tv(dist(models[ref_n], full, L0, g, VT), dist(models[d_n], full, L0, g, VT), dist(models[dr_n], full, L0, g, VT)))
                if j % 25 == 0: log(fam, "phase 2", j)
        out = {"m1": m1res, "m2": summarise_m2(m2), "m3_target": m3res, "n_prompts": len(rows), "config": cfg, "seconds": time.time() - T0}
        print("RESULT_JSON", fam, json.dumps(out), flush=True)
    except TimeoutError:
        raise
    except Exception as e:
        print("FAMILY_FAILED", fam, repr(e)[:300], flush=True)
    finally:
        models = {}; gc.collect(); torch.cuda.empty_cache()
signal.alarm(0); log("all done")
