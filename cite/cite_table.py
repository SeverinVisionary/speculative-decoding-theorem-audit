#!/usr/bin/env python3
"""Citation screen of the ten audited papers: counts per cited paper from citing_records.tsv, with assertions on
the numbers the paper prints (Section 7). Exit 0 only if every assertion holds.
citing_records.tsv has one row per citing record returned by the Semantic Scholar Graph API (fetched 2026-11-24):
cited id, citing arXiv id, year, title, number of citing sentences (contexts), number of those that mention a
guarantee of the cited paper, and number that use one of its false results. The last two columns are labels
assigned by reading the sentences, entered here as input; the keyword screen that checked them is not shipped, so
they are asserted, not recomputed. The sentences themselves are not redistributed; fetch_contexts.py re-fetches them."""
import csv, os, collections
here = os.path.dirname(os.path.abspath(__file__))
R = list(csv.DictReader(open(os.path.join(here, "citing_records.tsv")), delimiter="\t"))
by = collections.defaultdict(list)
for r in R: by[r["cited"]].append(r)
ten = ["2510.20064", "2508.15044", "2601.11652", "2604.15244", "2605.18817", "2606.12370", "2506.03700",
       "2407.09722", "2509.11628", "2501.19324"]
n = lambda rows, k: sum(int(r[k]) for r in rows)
print("cited       records  contexts  no-context  mentions guarantee  uses result")
for c in ten:
    rows = by.get(c, [])
    print(f"{c}  {len(rows):7d}  {n(rows, 'n_contexts'):8d}  {sum(r['n_contexts'] == '0' for r in rows):10d}"
          f"  {n(rows, 'n_guarantee_contexts'):18d}  {n(rows, 'n_uses_result'):11d}")
assert set(by) <= set(ten)
assert len(R) == 232 and len({r["citing_title"] for r in R}) == 229
assert n(R, "n_contexts") == 420 and sum(r["n_contexts"] == "0" for r in R) == 45
assert n(R, "n_uses_result") == 0
g = [r for r in R if int(r["n_guarantee_contexts"]) > 0]
assert n(g, "n_guarantee_contexts") == 3 and len({r["citing_arxiv"] for r in g}) == 2
assert all(r["citing_arxiv"] and r["cited"] == "2510.20064" for r in g)
assert len(by["2501.19324"]) + len(by["2509.11628"]) == 175
# the four papers whose headline claim changes (Table ten: weakens or collapses the guarantee)
assert sum(len(by[c]) for c in ("2510.20064", "2508.15044", "2601.11652", "2407.09722")) == 34
assert len(by.get("2605.18817", [])) == 0
print("OK: 232 records, 229 titles, 420 contexts, 0 uses of a false result, 3 guarantee mentions in 2 papers")
