#!/usr/bin/env python3
"""
purge_sam_cache.py — one-shot Colab cell: purge a corrupted SAM 3D Body
checkpoint from the Drive-backed HF cache so the next job re-downloads clean.

Paste the contents of this file into a new cell in the RUNNING Colab worker
notebook (worker keeps polling; no restart needed), run it, then re-run the
M0a job from the app.
"""
import os
import shutil

cache = os.environ.get(
    'HF_HOME',
    '/content/drive/MyDrive/ai-wardrobe-spike-cache/huggingface',
)
target = os.path.join(cache, 'hub', 'models--facebook--sam-3d-body-dinov3')

if os.path.isdir(target):
    size = sum(
        f.stat().st_size
        for root, _dirs, files in os.walk(target)
        for f in [os.path.join(root, name) for name in files]
        if os.path.isfile(f)
    ) / (1024**3)
    shutil.rmtree(target)
    print(f'Purged corrupt SAM 3D Body cache ({size:.1f} GB): {target}')
    print('Re-run M0a from the app — fresh download will rebuild it cleanly.')
else:
    hub = os.path.join(cache, 'hub')
    if os.path.isdir(hub):
        contents = os.listdir(hub)
        print(f'Model dir not found at {target}')
        print(f'Hub cache contains: {contents}')
        # Belt-and-suspenders: any partial-download blobs also break torch.load
        for entry in contents:
            if 'sam-3d-body' in entry:
                shutil.rmtree(os.path.join(hub, entry))
                print(f'Purged related dir: {entry}')
    else:
        print('No HF hub cache exists yet — nothing to purge.')
        print('If M0a still fails after this, the checkpoint lives elsewhere;')
        print('send the full traceback from the Colab worker output.')
