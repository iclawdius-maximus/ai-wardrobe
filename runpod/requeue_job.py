#!/usr/bin/env python3
"""Requeue stale approach2 jobs - args: job_id [stage]"""
import json, os, sys, urllib.request, urllib.parse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
# load env.private manually
env_path = os.path.join(os.path.dirname(__file__), "env.private")
for line in open(env_path):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line and not line.startswith("export"):
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

job_id = sys.argv[1]
key = os.environ["SUPABASE_SERVICE_ROLE_KEY"]
url = os.environ["SUPABASE_URL"].rstrip("/")
base = url + "/rest/v1/approach2_jobs"

qs = urllib.parse.urlencode({"id": f"eq.{job_id}", "select": "id,status,stage"})
req = urllib.request.Request(base + "?" + qs, headers={"apikey": key, "Authorization": f"Bearer {key}"})
cur = json.load(urllib.request.urlopen(req))
print("current:", cur)
if cur and cur[0]["stage"] != "queued":
    body = json.dumps({"stage": "queued", "status": "pending"}).encode()
    req = urllib.request.Request(
        base + f"?id=eq.{job_id}", data=body,
        headers={"apikey": key, "Authorization": f"Bearer {key}",
                 "Content-Type": "application/json", "Prefer": "return=representation"},
        method="PATCH")
    print("requeued:", json.load(urllib.request.urlopen(req)))
else:
    print("already queued, no action")
