#!/usr/bin/env python3
"""Fetch arXiv e-print sources for the first N stratum-U ids in draw order and detect numbered formal statements.
Usage: python3 -I fetch_detect.py DRAW_ORDER_TSV SRC_DIR N OUT_TSV   (sources are untrusted: only read as bytes)"""
import sys, os, re, io, time, tarfile, gzip, socket, urllib.request
socket.setdefaulttimeout(60)
draw, src, N, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
ids = [l.split("\t") for l in open(draw).read().splitlines()[1:]]
ids = [(int(r[0]), r[1]) for r in ids if r[2] == "U"][:N]
KIND = r"(theorem|lemma|proposition|corollary)"
def texts(blob):
    try:
        raw = gzip.decompress(blob)
    except Exception:
        raw = blob
    if raw[:5] == b"%PDF-": return None
    try:
        tf = tarfile.open(fileobj=io.BytesIO(raw))
        return [(m.name, tf.extractfile(m).read().decode("utf-8", "replace")) for m in tf.getmembers()
                if m.isfile() and m.name.lower().endswith((".tex", ".sty", ".cls")) and m.size < 5_000_000]
    except Exception:
        return [("main.tex", raw.decode("utf-8", "replace"))]
def detect(files):
    allt = "\n".join(re.sub(r"(?<!\\)%.*", "", t) for _, t in files)
    envs = {}
    for m in re.finditer(r"\\(?:newtheorem|declaretheorem|spnewtheorem|newmdtheoremenv)\*?\s*(?:\[[^\]]*\]\s*)*\{(\w+)\}\s*(?:\[[^\]]*\]\s*)?(?:\{([^}]*)\})?", allt):
        name, title = m.group(1), (m.group(2) or m.group(1))
        k = re.search(KIND, title, re.I) or re.search(r"^(thm|theo|lem|lemm|prop|propo|cor|coro|corol)$", name, re.I)
        if k: envs[name] = k.group(1).lower()[:4]
    for d in ("theorem", "lemma", "proposition", "corollary"): envs.setdefault(d, d[:4])
    c = {}
    for name, kind in envs.items():
        n = len(re.findall(r"\\begin\{%s\}" % re.escape(name), allt))
        if n: c[kind] = c.get(kind, 0) + n
    return c
os.makedirs(src, exist_ok=True)
with open(out, "w") as f:
    f.write("rank\tid\tsource\tthm\tlem\tprop\tcor\thas_formal\n")
    for rank, aid in ids:
        d = os.path.join(src, aid); os.makedirs(d, exist_ok=True); p = os.path.join(d, "src.bin")
        if not os.path.exists(p) or os.path.getsize(p) == 0:
            try:
                req = urllib.request.Request("https://arxiv.org/e-print/" + aid, headers={"User-Agent": "research-script/1.0"})
                data = urllib.request.urlopen(req, timeout=60).read()
                open(p, "wb").write(data)
            except Exception as e:
                f.write(f"{rank}\t{aid}\tfetch-error:{type(e).__name__}\t\t\t\t\tundecided\n"); time.sleep(5); continue
            time.sleep(3)
        fs = texts(open(p, "rb").read())
        if fs is None:
            f.write(f"{rank}\t{aid}\tpdf-only\t\t\t\t\tundecided\n"); continue
        c = detect(fs); g = lambda k: c.get(k, 0)
        tot = g("theo") + g("thm") + g("lemm") + g("lem") + g("prop") + g("coro") + g("cor")
        f.write(f"{rank}\t{aid}\ttex\t{g('theo')+g('thm')}\t{g('lemm')+g('lem')}\t{g('prop')}\t{g('coro')+g('cor')}\t{'yes' if tot else 'no'}\n"); f.flush()
