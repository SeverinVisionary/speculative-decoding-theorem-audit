#!/usr/bin/env python3
"""Enumerate the frame listing from the arXiv export API. Usage: build_ids.py OUT_JSON
Frozen query: see QUERY.txt. Low CPU; 3 s between requests."""
import sys, time, json, urllib.request, urllib.parse, xml.etree.ElementTree as ET
PHRASES = ["speculative decoding", "speculative sampling", "speculative generation", "assisted generation"]
WINDOW = "submittedDate:[202301010000 TO 202610312359]"
NS = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom", "o": "http://a9.com/-/spec/opensearch/1.1/"}
def fetch(q, start, n=200):
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {"search_query": q, "start": start, "max_results": n, "sortBy": "submittedDate", "sortOrder": "ascending"})
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-script/1.0"})
            return ET.fromstring(urllib.request.urlopen(req, timeout=60).read())
        except Exception as e:
            print("retry", attempt, e, file=sys.stderr); time.sleep(15 * (attempt + 1))
    raise SystemExit("fetch failed: " + url)
out, counts = {}, {}
for ph in PHRASES:
    q = f'(ti:"{ph}" OR abs:"{ph}") AND {WINDOW}'
    start = 0
    while True:
        root = fetch(q, start); time.sleep(3)
        total = int(root.find("o:totalResults", NS).text)
        ents = root.findall("a:entry", NS)
        if not ents:
            if start < total:  # API sometimes returns an empty page; retry once
                time.sleep(10); root = fetch(q, start); ents = root.findall("a:entry", NS)
            if not ents: break
        for e in ents:
            vid = e.find("a:id", NS).text.rsplit("/abs/", 1)[1]
            aid, ver = vid.rsplit("v", 1)
            c = e.find("x:comment", NS)
            out[aid] = {"id": aid, "latest": int(ver), "published": e.find("a:published", NS).text[:10],
                "title": " ".join(e.find("a:title", NS).text.split()),
                "abstract": " ".join(e.find("a:summary", NS).text.split()),
                "primary": e.find("x:primary_category", NS).get("term"),
                "cats": [k.get("term") for k in e.findall("a:category", NS)],
                "comment": "" if c is None else " ".join(c.text.split()),
                "phrases": sorted(set(out.get(aid, {}).get("phrases", []) + [ph]))}
        start += len(ents)
        if start >= total: break
    counts[ph] = total
    print(ph, total, file=sys.stderr)
json.dump({"counts": counts, "papers": sorted(out.values(), key=lambda r: r["id"])}, open(sys.argv[1], "w"), indent=0)
print("unique", len(out), file=sys.stderr)
