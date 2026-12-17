#!/usr/bin/env python3
"""Concatenate the .tex/.bbl-free text of one fetched e-print into OUT. Usage: python3 -I dump_tex.py SRC_DIR ID OUT_DIR"""
import sys, os, io, re, gzip, tarfile
src, aid, out = sys.argv[1:4]
blob = open(os.path.join(src, aid, "src.bin"), "rb").read()
try: raw = gzip.decompress(blob)
except Exception: raw = blob
try:
    tf = tarfile.open(fileobj=io.BytesIO(raw))
    fs = [(m.name, tf.extractfile(m).read().decode("utf-8", "replace")) for m in tf.getmembers()
          if m.isfile() and m.name.lower().endswith(".tex") and m.size < 5_000_000]
except Exception:
    fs = [("main.tex", raw.decode("utf-8", "replace"))]
# main file (with \documentclass) first, then the rest by name
fs.sort(key=lambda x: (0 if "\\documentclass" in x[1] else 1, x[0]))
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, aid + ".tex"), "w") as f:
    for n, t in fs:
        t = "\n".join(l for l in t.splitlines() if not l.lstrip().startswith("%"))
        f.write(f"\n%%%%%% FILE {n} %%%%%%\n{t}\n")
print(aid, len(fs), "files", os.path.getsize(os.path.join(out, aid + ".tex")), "bytes")
