#!/usr/bin/env python3
"""Regenerate app/staged/services/exemplarAssetMap.ts from compiled/style_catalog.json.

Copies catalog exemplar files (approved + unrated) from the style-site working
tree into the app asset tree (assets/extra/<style>/... and assets/article/...)
at web-display resolution (420px JPEG q55), then emits the static require()
map Metro needs (dynamic require paths are not supported).

Usage: python3 tools/gen_exemplar_asset_map.py  (from repo root)
"""
import concurrent.futures
import json
import os
import subprocess

catalog = json.load(open('compiled/style_catalog.json'))

jobs = []
for s in catalog['styles']:
    for e in s['exemplars'] + (s.get('unrated') or []):
        src = os.path.join('style-site', e['file'])
        dst = e['file']
        if not os.path.exists(src):
            continue
        if os.path.exists(dst):
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        jobs.append((src, dst))

def copy_resize(job):
    src, dst = job
    subprocess.run(['sips', '-Z', '420', '-s', 'format', 'jpeg',
                    '-s', 'formatOptions', '55', src, '--out', dst],
                   capture_output=True)
    return dst

with concurrent.futures.ThreadPoolExecutor(8) as ex:
    list(ex.map(copy_resize, jobs))

entries = {}
for s in catalog['styles']:
    uris = [e['file'] for e in s['exemplars'] + (s.get('unrated') or [])
            if os.path.exists(e['file'])]
    if uris:
        entries[s['id']] = uris

lines = [
  '/**',
  ' * GENERATED FILE — do not edit by hand (style onboarding exemplars).',
  ' * Metro requires literal require() calls (no dynamic paths), so this map',
  ' * pairs each catalog exemplar file path with its bundled module. Regenerate',
  ' * with tools/gen_exemplar_asset_map.py after catalog changes.',
  ' */',
  '',
  'export const EXEMPLAR_REQUIRE: Record<string, number> = {',
]
for sid, uris in entries.items():
    for idx, path in enumerate(uris):
        lines.append(f"  '{sid}@{idx}': require('../../../{path}'),")
lines.append('};')
lines.append('')
open('app/staged/services/exemplarAssetMap.ts', 'w').write('\n'.join(lines))
print(f"map entries: {sum(len(v) for v in entries.values())}, copied: {len(jobs)}")
