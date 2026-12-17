#!/usr/bin/env python3
"""Checks the audit ledger against the frame and asserts the counts the paper prints. Exit 0 only if all hold.
LEDGER.tsv: one row per paper touched, sorted by draw rank. gate_n numbers the 60 audited stratum-U papers. Rows
without a gate_n are EXCLUDED (sub-label = rule letters (a)-(d)), NOT-IN-FRAME (the inclusion detector matched but
extraction found no numbered formal statement, A2(ii), or only definitional ones, A6(iii)), T-STRATUM or
TOUCHED-BY-NAME (stratum T papers met in the draw, A3), or HOLDS for four stratum T papers classified before A4
moved them to T. Column row_source says whether a row comes from the working
ledger or was added from the text of an amendment."""
import csv, os, collections
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(here)
L = list(csv.DictReader(open(os.path.join(here, "LEDGER.tsv")), delimiter="\t"))
D = {r["id"]: r for r in csv.DictReader(open(os.path.join(root, "protocol", "frame", "draw_order.tsv")), delimiter="\t")}
V = {r["id"]: r for r in csv.DictReader(open(os.path.join(here, "versions.tsv")), delimiter="\t")}
for r in L:   # rank and stratum agree with the committed draw order
    assert D[r["id"]]["rank"] == r["rank"], r["id"]
    # A3: papers named in earlier records without an arXiv id were moved to T by hand (verdict TOUCHED-BY-NAME)
    assert D[r["id"]]["stratum"] == r["stratum"] or (r["verdict"] == "TOUCHED-BY-NAME" and r["stratum"] == "T"), r["id"]
    if r["check"] not in ("", "-"):
        assert os.path.exists(os.path.join(root, r["check"])), r["check"]
ranks = [int(r["rank"]) for r in L]
assert ranks == sorted(ranks) and len(set(ranks)) == len(ranks), "ledger must be in draw order, one row per paper"
assert {r["verdict"] for r in L} <= {"HOLDS", "FAILS", "OVERSTATED", "UNVERIFIABLE", "EXCLUDED", "NOT-IN-FRAME",
                                     "T-STRATUM", "TOUCHED-BY-NAME"}
assert all(set(r["sublabel"].split(",")) <= set("abcd") for r in L if r["verdict"] == "EXCLUDED")
added = [r["id"] for r in L if r["row_source"] != "working ledger"]
assert sorted(added) == sorted(["2608.01718", "2601.21116", "2610.05978", "2608.09660", "2505.04916"]), added
# coverage: every stratum-U paper up to the last audited rank whose detector result is not "no" has a row
H = {r["id"]: r["has_formal"] for r in csv.DictReader(open(os.path.join(root, "protocol", "frame", "has_formal_full.tsv")), delimiter="\t")}
have = {r["id"] for r in L}
missing = [i for i, d in D.items() if d["stratum"] == "U" and int(d["rank"]) <= 574
           and not H.get(i, "no").startswith("no") and i not in have]
assert not missing, missing
aud = [r for r in L if r["gate_n"] not in ("", "-")]
assert [int(r["gate_n"]) for r in aud] == list(range(1, 61))     # in rank order, gate_n runs 1 to 60 and all(r["stratum"] == "U" for r in aud)
last = max(int(r["rank"]) for r in aud)
c = collections.Counter(D[i]["stratum"] for i in D if int(D[i]["rank"]) <= last)
assert last == 574 and c["U"] == 450 and c["T"] == 124
fs = [r for r in aud if r["verdict"] == "FAILS" and r["sublabel"] == "substantive"]
ten = [r["id"] for r in fs if r["id"] != "2608.24411"]
assert len(fs) == 11 and len(ten) == 10
tally = collections.Counter("FAILS-" + r["sublabel"] if r["verdict"] == "FAILS" else r["verdict"] for r in aud)
print("verdicts over the 60 audited papers:", dict(tally))
assert tally == {"HOLDS": 37, "FAILS-substantive": 11, "UNVERIFIABLE": 9, "FAILS-trivial-gap": 2, "OVERSTATED": 1}
gate = [r for r in fs if int(r["gate_n"]) <= 20]
assert [r["id"] for r in gate] == ["2510.20064", "2606.12370"]      # stop rule met at exactly two
want = {"2510.20064": "2", "2508.15044": "3", "2601.11652": "2", "2604.15244": "1", "2605.18817": "2",
        "2606.12370": "1", "2506.03700": "1", "2407.09722": "4", "2509.11628": "1", "2501.19324": "3", "2608.24411": "1"}
for i, v in want.items(): assert V[i]["version"] == v, (i, V[i]["version"])
print("ten counted failures:", " ".join(f"{i}v{V[i]['version']}" for i in ten), "| outside the count: 2608.24411v1")
print(f"OK: 60 audited papers from draw ranks 1-{last} ({c['U']} U, {c['T']} T); 10 substantive failures (11 with 2608.24411);"
      " 2 in the first 20")
# frame size and the code catalog (README sections protocol/ and code/)
ids = open(os.path.join(root, "protocol", "frame", "ids.txt")).read().split()
assert len(ids) == len(set(ids)) == 961
repos = list(csv.DictReader(open(os.path.join(root, "code", "repos.tsv")), delimiter="\t"))
meas = list(csv.DictReader(open(os.path.join(root, "code", "measured.tsv")), delimiter="\t"))
assert len({r["paper"] for r in repos}) == 7 and {r["paper"] for r in repos} < set(ten)
assert sorted(r["paper"] for r in meas) == sorted(ten) and all(r["measured_in_the_paper_experiments"].startswith("no") for r in meas)
excl = collections.Counter(r["verdict"] for r in L if r["gate_n"] in ("", "-"))
print("rows outside the 60:", dict(excl), "| rows added from A2(iii):", len(added))
print("OK: frame 961 ids; code catalog 7 repositories, 10 papers, none measures the failed property")
