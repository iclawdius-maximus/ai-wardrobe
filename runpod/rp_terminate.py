#!/usr/bin/env python3
"""Terminate a RunPod pod. Usage: rp_terminate.py <pod_id>"""
import json, os, sys, urllib.request
for line in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "env.private")):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line and not line.startswith("export"):
        k, _, v = line.partition("=")
        os.environ[k.strip()] = v.strip().strip('"').strip("'")
pod_id = sys.argv[1]
req = urllib.request.Request("https://api.runpod.io/graphql",
    data=json.dumps({"query": f'mutation Terminate {{ podTerminate(input: {{podId: "{pod_id}"}}) {{ id }} }}'}).encode(),
    headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["RUNPOD_API_KEY"]},
    method="POST")
resp = json.load(urllib.request.urlopen(req))
print(resp)
