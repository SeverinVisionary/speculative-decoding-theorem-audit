#!/usr/bin/env python3
"""Real-model measurement, run 4: corrected rerun of the 2510.20064 measurement (runs 1-3).
Fixes: (i) target text is sampled by a manual loop from softmax(raw logits[:VT]) at temperature 1, so x ~ p exactly
(run 1-2 Qwen2.5 used the model's default repetition_penalty 1.1); (ii) a stop on ANY eos id ends the text.
Per family and drafter: paper's estimator vs repaired (REPAIRS.md R1) for K in {2,4,8}; the R1c covariance estimate at
K = 2; and a sampling-validity diagnostic: mean(gamma1 - a1) must be 0 when x ~ p (E_p a = 1 - TV).
One 'RESULT_JSON <family> {...}' line per family on sys.stdout."""
import sys, json, time, signal, random, math
SMOKE = "--smoke" in sys.argv
T0 = time.time()
if not SMOKE:
    signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(TimeoutError("time cap 50 min")))
    signal.alarm(50 * 60)
import torch
KS = (2, 4, 8); G = 96; N_PROMPTS = 120; SEED = 1085
dev = "cuda" if (torch.cuda.is_available() and not SMOKE) else "cpu"
def log(*a): print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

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
            r[f"p{K}"] = float((1 + torch.cumprod(gw, 1).sum(1)).double().sum()); r[f"r{K}"] = float((1 + torch.cumprod(aw, 1).sum(1)).double().sum()); r[f"n{K}"] = R
        R = x.shape[0] - 1
        if R > 0:
            r["cov2"] = float((-(a[:R] - gam[:R]) * gam[1:R + 1]).double().sum())
        out[name] = r
    return out

def boot(rows, f, B=1000):
    rng = random.Random(SEED); vals = []
    for _ in range(B):
        idx = [rng.randrange(len(rows)) for _ in range(len(rows))]; vals.append(f([rows[i] for i in idx]))
    vals.sort(); return [vals[int(.025 * B)], vals[int(.975 * B) - 1]]

def summarise(rows):
    names = sorted({n for r in rows for n in r}); res = {"drafters": {}}
    for n in names:
        rs = [r[n] for r in rows if n in r and all(f"n{K}" in r[n] for K in KS)]
        d = {"prompts": len(rs)}
        mean = lambda key, cnt: (lambda xs: sum(x[key] for x in xs) / max(sum(x[cnt] for x in xs), 1))
        d["diag_mean"] = mean("diag_sum", "diag_n")(rs); d["diag_ci"] = boot(rs, mean("diag_sum", "diag_n"))
        for K in KS:
            pm, rm = mean(f"p{K}", f"n{K}")(rs), mean(f"r{K}", f"n{K}")(rs)
            d[f"K{K}"] = {"paper": pm, "repaired": rm, "bias_pct": 100 * (pm / rm - 1),
                          "bias_ci": boot(rs, lambda xs, K=K: (sum(x[f"p{K}"] for x in xs) - sum(x[f"r{K}"] for x in xs)) / sum(x[f"n{K}"] for x in xs))}
        d["cov2"] = sum(x["cov2"] for x in rs) / sum(x["n2"] + 0 for x in rs)
        d["cov2_ci"] = boot(rs, lambda xs: sum(x["cov2"] for x in xs) / sum(x["n2"] for x in xs))
        res["drafters"][n] = d
    for K in KS:
        ok = [n for n in names if res["drafters"][n]["prompts"] >= 10]
        res[f"rank_paper_K{K}"] = sorted(ok, key=lambda n: -res["drafters"][n][f"K{K}"]["paper"])
        res[f"rank_true_K{K}"] = sorted(ok, key=lambda n: -res["drafters"][n][f"K{K}"]["repaired"])
    return res

if SMOKE:
    torch.manual_seed(0); V = 6; rows = []
    for _ in range(30):
        p = torch.softmax(torch.randn(G, V) * 2, 1); x = torch.multinomial(p, 1)[:, 0]
        rows.append(rounds(p, {f"d{j}": torch.softmax(torch.randn(G, V) * (0.5 + j), 1) for j in range(2)}, x))
    s = summarise(rows)
    for n, d in s["drafters"].items():
        assert d["diag_ci"][0] < 0 < d["diag_ci"][1], (n, d["diag_ci"])     # x ~ p: diagnostic centred on 0
    print("RESULT_JSON smoke", json.dumps(s)); sys.exit(0)

import subprocess, gc
try:
    import datasets  # noqa
except Exception:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=False)
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
assert torch.cuda.is_available(); log("GPU", torch.cuda.get_device_name(0))
al = load_dataset("tatsu-lab/alpaca", split="train").shuffle(seed=SEED).select(range(80))
gs = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=SEED).select(range(40))
PROMPTS = [r["instruction"] + (("\n\n" + r["input"]) if r["input"] else "") for r in al] + [r["question"] for r in gs]
FAMILIES = [
    ("qwen25", dict(target="Qwen/Qwen2.5-1.5B-Instruct",
                    pool=[("Qwen/Qwen2.5-0.5B-Instruct", 0.6), ("Qwen/Qwen2.5-0.5B-Instruct", 1.0), ("Qwen/Qwen2.5-0.5B-Instruct", 1.4),
                          ("Qwen/Qwen2.5-0.5B", 1.0), ("Qwen/Qwen2.5-Coder-0.5B-Instruct", 1.0)], tpl={})),
    ("qwen3", dict(target="Qwen/Qwen3-1.7B",
                   pool=[("Qwen/Qwen3-0.6B", 0.6), ("Qwen/Qwen3-0.6B", 1.0), ("Qwen/Qwen3-0.6B", 1.4), ("Qwen/Qwen3-0.6B-Base", 1.0)],
                   tpl={"enable_thinking": False})),
    ("smollm2", dict(target="HuggingFaceTB/SmolLM2-1.7B-Instruct",
                     pool=[("HuggingFaceTB/SmolLM2-360M-Instruct", 0.6), ("HuggingFaceTB/SmolLM2-360M-Instruct", 1.0),
                           ("HuggingFaceTB/SmolLM2-360M-Instruct", 1.4), ("HuggingFaceTB/SmolLM2-135M-Instruct", 1.0),
                           ("HuggingFaceTB/SmolLM2-360M", 1.0)], tpl={})),
]
def load(name): m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(dev).eval(); log("loaded", name); return m
def dist(model, full, L0, g, VT, T=1.0):
    return torch.softmax(model(full).logits[0, L0 - 1:L0 - 1 + g, :VT].float() / T, -1)
def sample(model, ids, VT, eos):
    out = model(ids, use_cache=True); past = out.past_key_values; toks = []
    for _ in range(G):
        pr = torch.softmax(out.logits[0, -1, :VT].float(), -1)
        t = int(torch.multinomial(pr, 1)); toks.append(t)
        if t in eos: break
        out = model(torch.tensor([[t]], device=dev), past_key_values=past, use_cache=True); past = out.past_key_values
    return toks
for fam, cfg in FAMILIES:
    models = {}
    try:
        tok = AutoTokenizer.from_pretrained(cfg["target"]); VT = len(tok)
        gc_ = GenerationConfig.from_pretrained(cfg["target"])
        eos = set([gc_.eos_token_id] if isinstance(gc_.eos_token_id, int) else (gc_.eos_token_id or [])) | {tok.eos_token_id}
        log(fam, "eos ids", sorted(eos), "target generation_config (ignored):", {k: getattr(gc_, k, None) for k in ("repetition_penalty", "temperature", "top_p", "top_k")})
        for n in {n for n, _ in cfg["pool"]}:
            assert AutoTokenizer.from_pretrained(n).get_vocab() == tok.get_vocab(), f"tokenizer differs: {n}"
        models = {n: load(n) for n in [cfg["target"], *sorted({n for n, _ in cfg["pool"]})]}
        torch.manual_seed(SEED); rows = []
        with torch.no_grad():
            for i, pr in enumerate(PROMPTS):
                ids = tok.apply_chat_template([{"role": "user", "content": pr}], add_generation_prompt=True, return_tensors="pt", **cfg["tpl"])
                if not torch.is_tensor(ids): ids = ids["input_ids"]
                ids = ids.to(dev); L0 = ids.shape[1]
                toks = sample(models[cfg["target"]], ids, VT, eos); g = len(toks)
                if g < 3: continue
                full = torch.cat([ids, torch.tensor([toks], device=dev)], 1); x = full[0, L0:]
                p = dist(models[cfg["target"]], full, L0, g, VT)
                qs = {f"{n.split('/')[1]}@T{T}": dist(models[n], full, L0, g, VT, T) for n, T in cfg["pool"]}
                rows.append(rounds(p, qs, x))
                if i % 5 == 0: log(fam, "prompt", i)
        print("RESULT_JSON", fam, json.dumps({**summarise(rows), "n_prompts": len(rows), "eos": sorted(eos), "seconds": time.time() - T0}), flush=True)
    except TimeoutError:
        raise
    except Exception as e:
        print("FAMILY_FAILED", fam, repr(e)[:300], flush=True)
    finally:
        models = {}; gc.collect(); torch.cuda.empty_cache()
signal.alarm(0); log("all done")
