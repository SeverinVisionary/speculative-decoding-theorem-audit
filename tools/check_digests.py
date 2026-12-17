#!/usr/bin/env python3
"""Verifies protocol/frame/FRAME.sha256 (digests fixed before the draw) and, unless REPRO_SKIP_SUMS=1, SHA256SUMS
(every shipped file). Exit 0 only if every listed file is present and matches."""
import hashlib, os, sys
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def check(listing, base):
    bad = 0
    for line in open(listing):
        if not line.strip(): continue
        digest, name = line.split(None, 1); name = name.strip().lstrip("*")
        p = os.path.join(base, name)
        ok = os.path.isfile(p) and hashlib.sha256(open(p, "rb").read()).hexdigest() == digest
        if not ok: print("MISMATCH", name); bad += 1
    return bad
bad = check(os.path.join(root, "protocol", "frame", "FRAME.sha256"), os.path.join(root, "protocol"))
print("FRAME.sha256:", "ok" if not bad else f"{bad} mismatches")
if os.environ.get("REPRO_SKIP_SUMS") != "1":
    b2 = check(os.path.join(root, "SHA256SUMS"), root); bad += b2
    print("SHA256SUMS:", "ok" if not b2 else f"{b2} mismatches")
sys.exit(1 if bad else 0)
