#!/usr/bin/env python3
"""RunPod account status without any key in the command line."""
import json, os, sys, urllib.request
for line in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "env.private")):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line and not line.startswith("export"):
        k, _, v = line.partition("=")
        os.environ[k.strip()] = v.strip().strip('"').strip("'")
req = urllib.request.Request("https://api.runpod.io/graphql",
    data=json.dumps({"query":"{ myself { clientBalance pods { id desiredStatus costPerHr } } }"}).encode(),
    headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["RUNPOD_API_KEY"]},
    method="POST")
d = json.load(urllib.request.urlopen(req))
my = d["data"]["myself"]
print("balance:", round(my["clientBalance"], 4))
for p in (my["pods"] or []):
    print("pod:", p["id"], p["desiredStatus"], p.get("costPerHr"))
if not my["pods"]:
    print("pods: none")
