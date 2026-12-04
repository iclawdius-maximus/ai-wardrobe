#!/usr/bin/env python3
"""Normalize approach2_render_cache engine names (cache write/lookup fix)."""
import json, os, urllib.request

d0 = os.path.dirname(os.path.abspath(__file__))
for line in open(os.path.join(d0, "..", "runpod", "env.private")):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, _, v = line.partition("=")
        os.environ[k.strip()] = v.strip().strip('"').strip("'")

key = os.environ["SUPABASE_SERVICE_ROLE_KEY"]
url = os.environ["SUPABASE_URL"].rstrip("/")
hdrs = {"apikey": key, "Authorization": "Bearer " + key, "Content-Type": "application/json"}

req = urllib.request.Request(
    url + "/rest/v1/approach2_render_cache?select=cache_key,engine,outfit_id",
    headers=hdrs,
)
rows = json.load(urllib.request.urlopen(req))
print("existing rows:", len(rows))
from collections import Counter
print(dict(Counter(r["engine"] for r in rows)))

# The engine's cache LOOKUP is cache_key + engine=eq.<requested name> (track2_vton).
# Old rows were written under engine_used (track2_vton_fashn15) -> never matched.
for r in rows:
    if r["engine"] != "track2_vton":
        body = json.dumps({"engine": "track2_vton"}).encode()
        req = urllib.request.Request(
            url + "/rest/v1/approach2_render_cache?cache_key=eq." + r["cache_key"],
            data=body,
            method="PATCH",
            headers=hdrs,
        )
        urllib.request.urlopen(req)
        print("normalized:", str(r["outfit_id"])[:44], "-> track2_vton")

print("done")
