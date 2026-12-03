#!/usr/bin/env python3
"""Read approach2_jobs row(s). Usage: job_row.py <job_id|prefix>"""
import json, os, sys, urllib.request, urllib.parse

d0 = os.path.dirname(os.path.abspath(__file__))
for line in open(os.path.join(d0, "env.private")):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line and not line.startswith("export"):
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

key = os.environ["SUPABASE_SERVICE_ROLE_KEY"]
base = os.environ["SUPABASE_URL"].rstrip("/") + "/rest/v1/approach2_jobs"
q = sys.argv[1]
op = "eq" if "-" in q and q.count("-") == 4 else "ilike"
qs = urllib.parse.urlencode({"id": f"{op}.{q}", "select": "id,status,render_uri,error,inter_pass_qa,result"})
req = urllib.request.Request(base + "?" + qs, headers={"apikey": key, "Authorization": "Bearer " + key})
print(json.dumps(json.load(urllib.request.urlopen(req)), indent=1)[:1200])
