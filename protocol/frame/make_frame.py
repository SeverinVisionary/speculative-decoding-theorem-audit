#!/usr/bin/env python3
"""listing.json + touched.txt -> ids.txt, meta.tsv, draw_order.tsv (stratum, sha256 order). Usage: make_frame.py LISTING_JSON"""
import sys, json, hashlib, os
here = os.path.dirname(os.path.abspath(__file__))
L = json.load(open(sys.argv[1]))["papers"]
touched = set(open(os.path.join(here, "touched.txt")).read().split())
ok = lambda r: any(c.startswith("cs.") or c == "stat.ML" for c in r["cats"])
P = [r for r in L if ok(r)]
open(os.path.join(here, "ids.txt"), "w").write("\n".join(r["id"] for r in P) + "\n")
key = lambda i: hashlib.sha256(f"Q38F-2026-11-19|{i}".encode()).hexdigest()
with open(os.path.join(here, "meta.tsv"), "w") as f:
    f.write("id\tlatest\tpublished\tprimary\tstratum\ttitle\tcomment\n")
    for r in P:
        f.write("\t".join([r["id"], str(r["latest"]), r["published"], r["primary"], "T" if r["id"] in touched else "U",
                           r["title"].replace("\t", " "), r["comment"].replace("\t", " ")[:200]]) + "\n")
with open(os.path.join(here, "draw_order.tsv"), "w") as f:
    f.write("rank\tid\tstratum\tsha256_16\n")
    for k, r in enumerate(sorted(P, key=lambda r: key(r["id"])), 1):
        f.write(f"{k}\t{r['id']}\t{'T' if r['id'] in touched else 'U'}\t{key(r['id'])[:16]}\n")
print(len(L), "listed;", len(P), "in cs.*/stat.ML;", sum(r["id"] in touched for r in P), "touched in frame")
