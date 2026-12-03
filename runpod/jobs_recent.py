#!/usr/bin/env python3
"""Read latest approach2_jobs rows (env from runpod/env.private). Usage: jobs_recent.py [limit]"""
import json, os, sys, urllib.request

d0 = os.path.dirname(os.path.abspath(__file__))
for line in open(os.path.join(d0, "env.private")):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, _, v = line.partition("=")
        os.environ[k.strip()] = v.strip().strip('"').strip("'")

key = os.environ["SUPABASE_SERVICE_ROLE_KEY"]
base = os.environ["SUPABASE_URL"].rstrip("/") + "/rest/v1/approach2_jobs"
limit = sys.argv[1] if len(sys.argv) > 1 else "6"
req = urllib.request.Request(
    base + f"?order=created_at.desc&limit={limit}&select=id,job_type,status,engine,created_at,render_uri,outfit_id,error,inter_pass_qa,payload",
    headers={"apikey": key, "Authorization": "Bearer " + key},
)
rows = json.load(urllib.request.urlopen(req))
for j in rows:
    print(f"{j['id'][:8]} {j['job_type']:14s} {j['status']:9s} eng={j['engine']:20s} created={j['created_at'][11:19]}")
    if j.get("outfit_id"):
        print("   outfit:", j["outfit_id"])
    if j.get("render_uri"):
        print("   render:", j["render_uri"])
    if j.get("error"):
        print("   error:", str(j["error"])[:200])
    p = j.get("payload") or {}
    for l in p.get("layers", []):
        print(f"   layer slot={l.get('slot')} z={l.get('z_index')} type={l.get('garment_photo_type')} gid={str(l.get('garment_id'))[:24]}")
    qa = j.get("inter_pass_qa") or {}
    if qa:
        print(f"   qa: passed={qa.get('passed')} retried={qa.get('retried')} pass_count={qa.get('pass_count')}")
        for w in (qa.get("warnings") or [])[:4]:
            print("     WARN:", str(w)[:150])
