#!/usr/bin/env python3
"""Re-fetches the citing records and citing sentences (contexts) for the ten audited papers from the Semantic
Scholar Graph API, as the screen did on 2026-11-24. The index changes over time, so counts may differ from
citing_records.tsv. Usage: python3 fetch_contexts.py OUT_DIR. Needs network access; no key required."""
import json, os, sys, time, urllib.request
TEN = ["2510.20064", "2508.15044", "2601.11652", "2604.15244", "2605.18817", "2606.12370", "2506.03700",
       "2407.09722", "2509.11628", "2501.19324"]
API = "https://api.semanticscholar.org/graph/v1/paper/arXiv:{}/citations?fields=contexts,intents,title,year,venue,externalIds&limit=1000"
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
for i in TEN:
    with urllib.request.urlopen(API.format(i), timeout=60) as r:
        data = json.load(r)
    json.dump(data, open(os.path.join(out, f"{i}.json"), "w"), indent=1)
    print(i, len(data.get("data", [])), "citing records")
    time.sleep(3)
