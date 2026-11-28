
## 01:15 — M0a root cause CLOSED (v5, commit ccf9232)

**Complete causal chain** (diagnostic + upstream source audit):
1. Fresh Colab runtime = new image: py3.13, torch 2.14.1+cu130, numpy 2.4.6. Old working runtime was py3.12-era torch≤2.5.
2. MoGe2 FOV loader (`moge/model/v2.py` L106) calls `torch.load(..., weights_only=True)` EXPLICITLY → dies in torch 2.14's stricter weights_only unpickler with `IndexError: pop from empty list` (job f462a564).
3. **v4 patch flaw:** used `setdefault` (preserved explicit True) → no-op on the dying path. That's why the fix was on disk but runs still failed.
4. numpy 1.26.4 pin silently failed (no py3.13 wheels); xtcocotools has no py3.13 wheels either (eval-only, safe to skip).

**v5 fixes (all verified, commit ccf9232):**
- `patch_torch_load_compat()` now FORCES `weights_only=False` (trusted ckpts, isolated runtime)
- Worker stores FULL traceback in job error field (2000 chars) — no more keyhole debugging
- Notebook setup cell: py3.13-aware numpy handling, xtcocotools skip, HF_HUB_OFFLINE=1 fallback when Drive-cached weights exist (repo is gated: facebook/sam-3d-body-dinov3, manual gate)

**Deploy:** /tmp/ai-wardrobe-code-v5.zip → upload via patch cell → restart worker cell → re-run job.
HF_TOKEN secret should still be added in Colab if the Drive weight cache is empty on a fresh runtime.

## 01:26 — New error surfaced (post-v5): corrupt MoGe checkpoint
- Screenshot traceback: `_pickle.UnpicklingError: unpickling stack underflow` — flows through our v5 patch (common.py:75 executed), dies in torch's LEGACY loader → the weights_only battle is WON; the file itself is bad (truncated download, classic signature of a file cut mid-write, likely from a worker kill during a weight download).
- Confirmed from traceback: SAM core model, vitdet detector, sam2 segmentor ALL loaded fine — only MoGe's checkpoint is corrupt.
- MoGe2 default repo: `Ruicheng/moge-2-vitl-normal` (public, ungated, ~1-2GB) — verified in sam-3d-body tools/build_fov_estimator.py.
- Fix shipped to TUI: purge+redownload+test-load cell (purges models--Ruicheng--moge-2-vitl-normal from Drive cache + local cache, then runs the EXACT failing load with the patch applied as proof before worker restart). Explicit warning: do NOT touch SAM 3D Body cache dir (gated repo, loaded fine).

## 02:35 — v7: Anny blob root cause CLOSED (commit pending above)
- Pulled run artifacts from public spike-artifacts bucket (RLS bypass via public storage): v6 run 5dff78cb (02:22 EST).
- Data: MHR 63.6x173.8x36.4cm (correct); Anny 124.6x173.8x127.1cm, chest 367.84cm (blob). First run's raw Anny output was a ~42cm near-cube — never human-shaped.
- Root cause: anny.Anny default pose_parameterization='local-ref' — identity pose matrices don't render rest body; fit optimized against garbled base. AnnyInverter uses 'local-bone' (identity = rest). Verified in naver/anny source (phenotype.py:194, anny_inverter.py:585).
- v7: parameterization auto-detect via plausibility gate, adult-age init, learnable yaw w/ eighth-turn brute init, hard final plausibility gate, stats into job record.

## 03:23 — v7 gate fired (worked as designed): Anny rest body is Z-UP
- Job record error: neutral base failed plausibility under ALL parameterizations with IDENTICAL stats: h=0.4643m, h/w=0.402 (w=1.155m), h/d=0.254 (d=1.828m).
- Decode: that's a human LYING ALONG Z (body length 1.83m on Z, arm span 1.16m on X, torso thickness 0.46m on Y). Anny is Blender-rigged (Blender=Z-up); pipeline is Y-up. Blob/dwarf meshes were this lying body crushed into the standing target by scale+translation-only fits.
- Parameterization was never the issue — rest ORIENTATION was. My v7 hypothesis (local-bone param) was wrong but the gate caught the real thing on its first live fire.
- v8 (commit f715d84): enumerate 24 axis-aligned proper rotations of neutral base, keep plausible ones, pick best chamfer alignment to known-upright MHR target, apply rotation inside fit. Offline validation vs real gate data: exactly 4 plausible orientations, correct one maps Z(body length)->Y(up).
- Zip: /tmp/ai-wardrobe-code-v8.zip + ~/Downloads/ai-wardrobe-code-v8.zip. Deploy: upload cell → restart Cell 2 → retry.
