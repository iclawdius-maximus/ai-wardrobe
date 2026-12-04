#!/usr/bin/env python3
"""Upload a worker bundle zip to Supabase Storage. Usage: upload_bundle.py <zip-path> <name.zip>"""
import os, sys, urllib.request

d0 = os.path.dirname(os.path.abspath(__file__))
for line in open(os.path.join(d0, "..", "runpod", "env.private")):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, _, v = line.partition("=")
        os.environ[k.strip()] = v.strip().strip('"').strip("'")

key = os.environ["SUPABASE_SERVICE_ROLE_KEY"]
url = os.environ["SUPABASE_URL"].rstrip("/")
zip_path, obj_name = sys.argv[1], sys.argv[2]
data = open(zip_path, "rb").read()
headers = {
    "apikey": key,
    "Authorization": "Bearer " + key,
    "Content-Type": "application/zip",
    "x-upsert": "true",
}
req = urllib.request.Request(
    url + "/storage/v1/object/approach2-artifacts/worker/" + obj_name,
    data=data, method="POST", headers=headers,
)
print("upload:", urllib.request.urlopen(req).status)
