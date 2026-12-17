#!/usr/bin/env python3
"""Real-model consequence measurement (run once on Colab via `colab run --gpu L4`).
M1, 2510.20064 Thm 3: the paper's estimator (gamma_k = 1 - TV(p, q_i) along the verified path) against the repaired
    unbiased estimator (a_k = min(1, q_i(x)/p(x)) at realised tokens, REPAIRS.md R1), on a pool of drafters, target
    Qwen2.5-1.5B-Instruct sampled at temperature 1. Question: does the paper's estimator rank the pool wrongly?
M2, 2508.15044 Thm 1: per-token TV between the SSS output law (R2 closed form, normalised reading) and the RLHF
    optimum, with pi_ref = Qwen2.5-1.5B, pi_draft^SFT = Qwen2.5-0.5B, pi_draft^r = Qwen2.5-0.5B-Instruct
    (so w = pi_draft^r / pi_draft^SFT up to Z_d, and pi* = ref w / Z_ref).
Output: one line 'RESULT_JSON {...}' on sys.stdout. `--smoke` runs the metric code on random tensors on CPU."""
import sys, json, time, signal, math, random
SMOKE = "--smoke" in sys.argv
T0 = time.time()
if not SMOKE:
    signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(TimeoutError("time cap 40 min")))
    signal.alarm(40 * 60)
import torch
K = 4; G = 96; N_ALPACA = 150; N_GSM = 100; SEED = 1082
dev = "cuda" if (torch.cuda.is_available() and not SMOKE) else "cpu"
def log(*a): print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

def m1_rounds(p, qs, x):
    """p: (G,V) target dists at continuation positions; qs: dict name->(G,V); x: (G,) realised tokens.
    Returns per drafter arrays of paper and repaired estimates over rounds t = 0..G-K."""
    out = {}
    px = p.gather(1, x[:, None])[:, 0]
    for name, q in qs.items():
        gam = 1 - 0.5 * (p - q).abs().sum(1)                       # 1 - TV at each position
        a = torch.clamp(q.gather(1, x[:, None])[:, 0] / px, max=1.0)
        R = x.shape[0] - K + 1
        gw = torch.stack([gam[k:k + R] for k in range(K)], 1)      # (R,K)
        aw = torch.stack([a[k:k + R] for k in range(K)], 1)
        out[name] = ((1 + torch.cumprod(gw, 1).sum(1)).double().cpu(), (1 + torch.cumprod(aw, 1).sum(1)).double().cpu())
    return out

def m2_tv(ref, d, dr):
    """Per position TV(P_SSS, pi*) with w/Z_d = dr/d (normalised reading of the hypothesis)."""
    ref, d, dr = ref.double(), d.double(), dr.double()
    wz = dr / d                                                   # w / Z_d
    pstar = ref * wz; pstar = pstar / pstar.sum(1, keepdim=True)
    C = (wz * (d - ref).clamp(min=0)).sum(1, keepdim=True)
    B = (wz * (ref - d).clamp(min=0)).sum(1, keepdim=True)
    P = wz * (torch.minimum(d, ref) + torch.where(B > 0, C / B, torch.zeros_like(B)) * (ref - d).clamp(min=0))
    mass = P.sum(1)
    tv = 0.5 * (P - pstar).abs().sum(1)
    base = 0.5 * (ref - pstar).abs().sum(1)                       # how far the optimum is from pi_ref, for scale
    return tv.cpu(), base.cpu(), mass.cpu()

def summarise(m1, m2):
    names = list(m1[0].keys())
    res = {"K": K, "G_max": G, "n_prompts": len(m1), "n_rounds": sum(len(next(iter(r.values()))[0]) for r in m1), "drafters": {}}
    per = {n: ([float(r[n][0].mean()) for r in m1], [float(r[n][1].mean()) for r in m1]) for n in names}
    for n in names:
        pa, rp = per[n]
        res["drafters"][n] = {"paper_mean": sum(pa) / len(pa), "repaired_mean": sum(rp) / len(rp)}
    rank_p = sorted(names, key=lambda n: -res["drafters"][n]["paper_mean"])
    rank_r = sorted(names, key=lambda n: -res["drafters"][n]["repaired_mean"])
    res["rank_paper"], res["rank_repaired"] = rank_p, rank_r
    # bootstrap over prompts: probability that the paper's argmax differs from the repaired argmax, and pairwise reversals
    rng = random.Random(SEED); B = 2000; P = len(m1); diff = 0
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    rev = {f"{a}|{b}": 0 for a, b in pairs}
    for _ in range(B):
        idx = [rng.randrange(P) for _ in range(P)]
        mp = {n: sum(per[n][0][i] for i in idx) for n in names}; mr = {n: sum(per[n][1][i] for i in idx) for n in names}
        diff += max(names, key=mp.get) != max(names, key=mr.get)
        for a, b in pairs:
            rev[f"{a}|{b}"] += (mp[a] - mp[b]) * (mr[a] - mr[b]) < 0
    res["boot_argmax_differs"] = diff / B
    res["boot_pair_reversal"] = {k: v / B for k, v in rev.items()}
    if m2:
        tv = torch.cat([t for t, _, _ in m2]); base = torch.cat([b for _, b, _ in m2]); mass = torch.cat([m for _, _, m in m2])
        q = lambda v, f: float(v.sort().values[int(f * (len(v) - 1))])
        res["m2"] = {"n_tokens": len(tv), "tv_mean": float(tv.mean()), "tv_median": q(tv, .5), "tv_p90": q(tv, .9),
                     "tv_max": float(tv.max()), "ref_to_opt_mean": float(base.mean()),
                     "ratio_of_means": float(tv.mean() / base.mean()), "P_mass_minmax": [float(mass.min()), float(mass.max())]}
    return res

if SMOKE:
    torch.manual_seed(0); V = 50; m1, m2 = [], []
    for _ in range(5):
        p = torch.softmax(torch.randn(G, V), 1); x = torch.multinomial(p, 1)[:, 0]
        qs = {f"d{j}": torch.softmax(torch.randn(G, V) * (0.5 + j), 1) for j in range(3)}
        m1.append(m1_rounds(p, qs, x)); m2.append(m2_tv(p, qs["d0"], qs["d1"]))
    # unbiasedness sanity: with q = p both estimators equal K+1
    # R2 instance (the verdict record, not shipped, normalised reading): P = (4/7, 3/7), pi* = (2/3, 1/3), TV = 2/21
    tv, _, mass = m2_tv(torch.tensor([[.5, .5]]), torch.tensor([[.75, .25]]), torch.tensor([[6/7, 1/7]]))
    assert abs(float(tv[0]) - 2/21) < 1e-6 and abs(float(mass[0]) - 1) < 1e-6
    r = m1_rounds(p, {"same": p}, x)["same"]; assert torch.allclose(r[0], torch.full_like(r[0], K + 1)) and torch.allclose(r[1], r[0])
    print("RESULT_JSON", json.dumps(summarise(m1, m2))); sys.exit(0)

import subprocess
try:
    import datasets  # noqa
except Exception:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=False)
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
assert torch.cuda.is_available(); log("GPU", torch.cuda.get_device_name(0))
TGT, BASE15, I05, B05, C05 = ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-0.5B-Instruct",
                              "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-Coder-0.5B-Instruct")
tok = AutoTokenizer.from_pretrained(TGT)
for name in (BASE15, I05, B05, C05):
    assert AutoTokenizer.from_pretrained(name).get_vocab() == tok.get_vocab(), name
VT = len(tok)
models = {}
def load(name):
    models[name] = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).to(dev).eval(); log("loaded", name)
for name in (TGT, I05, B05, C05): load(name)                     # phase 1 peak ~12 GB fp32 (fits a T4)
al = load_dataset("tatsu-lab/alpaca", split="train").shuffle(seed=SEED).select(range(N_ALPACA))
gs = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=SEED).select(range(N_GSM))
prompts = [r["instruction"] + (("\n\n" + r["input"]) if r["input"] else "") for r in al] + [r["question"] for r in gs]
torch.manual_seed(SEED)
POOL = [(I05, 0.6), (I05, 1.0), (I05, 1.4), (B05, 1.0), (C05, 1.0)]
def dist(model, full, L0, g, T=1.0):
    lg = model(full).logits[0, L0 - 1:L0 - 1 + g, :VT].float()
    return torch.softmax(lg / T, -1)
m1, m2, seqs = [], [], []
with torch.no_grad():
    for n, pr in enumerate(prompts):                             # phase 1: sample from the target, M1
        ids = tok.apply_chat_template([{"role": "user", "content": pr}], add_generation_prompt=True, return_tensors="pt")
        if not torch.is_tensor(ids): ids = ids["input_ids"]           # newer transformers return a BatchEncoding
        ids = ids.to(dev)
        gen = models[TGT].generate(ids, do_sample=True, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=G,
                                   pad_token_id=tok.eos_token_id)
        L0 = ids.shape[1]; cont = gen[0, L0:]
        eos = (cont == tok.eos_token_id).nonzero()
        g = int(eos[0]) + 1 if len(eos) else cont.shape[0]       # keep the EOS token itself; drop padding
        if g < K + 1: continue
        full = gen[:, : L0 + g]; x = full[0, L0:L0 + g]
        p = dist(models[TGT], full, L0, g)
        qs = {f"{nm.split('/')[1]}@T{T}": dist(models[nm], full, L0, g, T) for nm, T in POOL}
        m1.append(m1_rounds(p, qs, x)); seqs.append((full.cpu(), L0, g))
        if n % 5 == 0: log("phase 1 prompt", n)
    del models[TGT], models[C05]; torch.cuda.empty_cache(); load(BASE15)
    for full, L0, g in seqs:                                     # phase 2: M2 on the same sequences
        full = full.to(dev)
        m2.append(m2_tv(dist(models[BASE15], full, L0, g), dist(models[B05], full, L0, g), dist(models[I05], full, L0, g)))
    log("phase 2 done", len(m2))
signal.alarm(0)
res = summarise(m1, m2); res["models"] = {"target": TGT, "pool": POOL, "m2": [BASE15, B05, I05]}; res["seconds"] = time.time() - T0
print("RESULT_JSON", json.dumps(res), flush=True)
