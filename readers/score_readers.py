#!/usr/bin/env python3
"""Reader-stability tables from the extracted reader labels (one row per paper and arm), with assertions on every
number the paper prints for them (Table readers, Sections 5 and 6). Exit 0 only if every assertion holds.
Readers: the blind rater gpt-6.2-sol (rater2_labels.tsv); the frozen-statement runs of amendment A10 and A12 with
gpt-6.2-sol ('sol') and gemini-4-argon-high ('gem') under a literal and a charitable instruction."""
import csv, os, itertools, collections
here = os.path.dirname(os.path.abspath(__file__))
read = lambda f: list(csv.DictReader(open(os.path.join(here, f)), delimiter="\t"))
cls = lambda v: "FAILS" if v.startswith("FAILS") else "UNVERIFIABLE" if v.startswith("UNVERIFIABLE") else v
FS = "FAILS-substantive"
def kappa(pairs):
    n = len(pairs); agree = sum(a == b for a, b in pairs)
    ca = collections.Counter(a for a, _ in pairs); cb = collections.Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in ca) / n / n
    return agree, n, ((agree / n) - pe) / (1 - pe)
ledger = {r["id"]: r for r in csv.DictReader(open(os.path.join(here, "..", "ledger", "LEDGER.tsv")), delimiter="\t")}
ten = {i for i, r in ledger.items() if r["verdict"] == "FAILS" and r["sublabel"] == "substantive" and i != "2608.24411"}
assert len(ten) == 10

# ---- blind rater, all 60 audited papers (plus 8 excluded papers rated for eligibility only)
R2 = read("rater2_labels.tsv")
aud = [r for r in R2 if r["group"] in ("A", "H", "X")]
assert len(aud) == 60 and all(r["rater_eligible"] == "yes" for r in aud)
first43 = [(cls(r["first_verdict_at_rating"]), cls(r["rater_verdict"])) for r in aud if r["group"] in ("A", "H")]
a43, n43, k43 = kappa(first43)
a60, n60, k60 = kappa([(cls(r["first_verdict_at_rating"]), cls(r["rater_verdict"])) for r in aud])
print(f"blind rater: four-class agreement {a43}/{n43} (kappa {k43:.2f}); all 60: {a60}/{n60} (kappa {k60:.2f})")
assert (a43, n43, round(k43, 2)) == (14, 43, 0.14) and (a60, n60, round(k60, 2)) == (22, 60, 0.18)
diff = [r["id"] for r in aud if r["same_result_as_ledger"] == "no"]
assert len(diff) == 8, diff
fs_first = [r for r in aud if r["first_verdict_at_rating"] == FS]
assert len(fs_first) == 7 and all(r["rater_verdict"] == FS for r in fs_first)
assert sum(r["id"] != "2608.24411" for r in fs_first) == 6
print(f"blind rater: chose a different result in {len(diff)}/60; kept {len(fs_first)}/7 first-auditor failures (6/6 without 2608.24411)")

# ---- A10: frozen statement, 7 known failures + 13 others
arms = ["sol_literal", "sol_charitable", "gem_literal", "gem_charitable"]
A10 = read("A10_labels.tsv")
fail = [r for r in A10 if r["group"] == "failure"]; oth = [r for r in A10 if r["group"] == "other"]
assert len(fail) == 7 and len(oth) == 13 and {r["id"] for r in fail} < ten | {"2608.24411"}
assert all(r[a] == FS for r in fail for a in arms)          # 28 runs, 14 of them literal
aud_ids = {i for i, r in ledger.items() if r["gate_n"] not in ("", "-")}
import hashlib
rest = sorted(aud_ids - {r["id"] for r in fail}, key=lambda i: hashlib.sha256(("Q38F-A10-" + i).encode()).hexdigest())
assert len(rest) == 53 and sorted(rest[:13]) == sorted(r["id"] for r in oth)    # A10 sample follows its hash rule
E = [r for r in R2 if r["group"] == "E"]
assert len(E) == 8 and sum(r["rater_eligible"] == "yes" for r in E) == 3 and sum(r["rater_verdict"] == FS for r in E) == 2
retry = {r["id"] for r in A10 if r["gem_note"]}
assert retry == {"2407.09722"}
def tally(rows, arm, excl=()):
    rows = [r for r in rows if r["id"] not in excl]
    return (sum(cls(r[arm]) == "FAILS" for r in rows), sum(r[arm] == FS for r in rows), len(rows))
print("A10 arm            7 failures  others any FAILS  others substantive")
for a in arms:
    t = tally(oth, a, retry if a.startswith("gem") else ()); print(f"  {a:16s} 7/7         {t[0]}/{t[2]}              {t[1]}/{t[2]}")
assert tally(oth, "sol_literal") == (9, 7, 13) and tally(oth, "sol_charitable") == (3, 3, 13)
assert tally(oth, "gem_literal", retry) == (5, 2, 12) and tally(oth, "gem_charitable", retry) == (2, 2, 12)
assert tally(oth, "gem_literal")[0] == 6 and tally(oth, "gem_charitable")[1] == 3     # after the off-protocol retry
print("  (gem rows exclude 2407.09722, whose gem runs exist only from a second retry outside the protocol;"
      " with it: gem literal any FAILS 6/13, gem charitable substantive 3/13)")

# ---- A12: charitable instruction on the other 40; a later literal run on the same 40
A12 = read("A12_labels.tsv")
assert len(A12) == 40 and not ({r["id"] for r in A12} & {r["id"] for r in A10})
sc = {r["id"] for r in A12 if r["sol_charitable"] == FS}; gc = {r["id"] for r in A12 if r["gem_charitable"] == FS}
assert tally(A12, "sol_charitable")[:2] == (2, 2) and tally(A12, "gem_charitable")[:2] == (2, 2)
assert sum(r["gem_charitable"].startswith("UNVERIFIABLE") for r in A12) == 1
assert sum(r["sol_charitable"].startswith("UNVERIFIABLE") for r in A12) == 0
assert not (sc & gc) and not ((sc | gc) & ten)        # no shared flag; none of the four is in the primary count
shared = [r["id"] for r in A10 if r["sol_charitable"] == FS and r["gem_charitable"] == FS]
shared_protocol = [i for i in shared if i not in retry]       # Gemini runs on 2407.09722 exist only from the retry
assert len(shared) == 10 and len(shared_protocol) == 9 and "2608.24411" not in shared
# The ten counted failures are 7 found before the reader runs and 3 admitted under A11 after exact checks of the
# reader flags. A11 admitted exactly the flagged papers, so shared flags = counted failures holds by construction
# and is not independent agreement.
before = {r["id"] for r in fail}; admitted = {"2407.09722", "2509.11628", "2501.19324"}
assert len(before) == 7 and before | admitted == ten and not before & admitted and set(shared) == ten
print(f"charitable, all 60: {len(shared)} shared substantive flags, {len(shared_protocol)} within protocol "
      f"(without the off-protocol retry on 2407.09722); counted ten = 7 before the readers + 3 admitted under A11; "
      f"A12 sol-only {sorted(sc)}, gem-only {sorted(gc)}")
sl = {r["id"] for r in A12 if r["sol_literal"] == FS}; gl = {r["id"] for r in A12 if r["gem_literal"] == FS}
assert (len(sl), len(gl), len(sl & gl)) == (19, 9, 6) and {"2608.24411", "2510.02128"} <= (sl & gl)
print(f"literal, the 40: sol {len(sl)}, gem {len(gl)}, common {len(sl & gl)}: {sorted(sl & gl)}")
L40 = read("literal40_common_flags.tsv")
assert {r["id"] for r in L40} == sl & gl
print("OK: reader tables reproduce")
