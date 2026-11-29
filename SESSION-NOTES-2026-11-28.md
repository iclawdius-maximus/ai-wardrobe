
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

## 03:43 — v9: torch.cos float TypeError fixed (commit above)
- Error: TypeError cos() input must be Tensor not float — v8's brute-force yaw init passed frac*2*pi (float) to _yaw_rotate.
- Fix: _yaw_rotate coerces float theta → tensor on verts' device/dtype. Both float (init) and Parameter (learnable) paths work.
- Note: J asked to dispatch to "Gemini Neon" — no such agent configured on gateway (only main). Dispatch failed; fixed directly with full double-check audit of all torch.* call sites (clean, no other landmines).
- Zip: /tmp/ai-wardrobe-code-v9.zip + ~/Downloads/. Deploy: upload cell → restart Cell 2 → retry.

---

# MVP SPIKE ERROR LEDGER — Session 2026-11-27/28 (M0a→M0b Anny saga)

Complete error→solution log for the spike milestone. Ordered as encountered. All commits on spike/mvp-implementation.

| # | Error (as observed) | Root cause | Solution | Commit / artifact |
|---|---|---|---|---|
| 1 | 3D viewer crash: `Property 'FinalizationRegistry' doesn't exist` | Hermes lacks ES2021; three.js references it | Polyfill FinalizationRegistry + WeakRef (no-op impl) | `6423155`, OTA `9983e360` |
| 2 | M0a mesh upside-down | Capture geometry (phone flat) + EXIF orientation ignored | `ImageOps.exif_transpose` pre-inference + `auto_upright_vertices()` + viewer Flip/Yaw controls | `a3161a3`, OTA `336b0a75` |
| 3 | Anny mesh dwarfed (42cm, vertically compressed) | Fit had no global scale; Anny canonical height ceiling below target | Learnable uniform scale + hard post-fit height guarantee, heights logged | `60eadd2` (v3 zip) |
| 4 | `IndexError: pop from empty list` (job f462a564) | torch≥2.6 defaults `torch.load` to weights_only=True; MoGe2 FOV checkpoint unpicklable in restricted mode | `patch_torch_load_compat()` at worker startup | `6560e44` (v4 zip) |
| 5 | Same error persisted post-fix | MoGe passes `weights_only=True` EXPLICITLY (moge/model/v2.py:106) — v4 patch preserved explicit args = no-op; plus new Colab image (py3.13/torch 2.14) broke numpy 1.26 pin & xtcocotools build | FORCE weights_only=False; full tracebacks into job error field; py3.13-aware setup cell; HF_HUB_OFFLINE fallback | `ccf9232` (v5 zip) |
| 6 | `_pickle.UnpicklingError: unpickling stack underflow` | Corrupt (truncated) MoGe checkpoint in Drive weight cache | Purge + fresh re-download + in-cell test-load proof cell (ops, no commit) | purge cell (TUI) |
| 7 | Primary updated but Anny unchanged after new photo | Stage checkpoints hashed input PATHS, not CONTENTS → M0b served stale artifact | Content-hash (sha256_file) signatures in all 5 stages | `d903954` (v6 zip) |
| 8 | Anny mesh blob (124.6×173.8×127.1cm, chest 367.8cm) | Base body garbled: suspected pose_parameterization ('local-ref' class default vs 'local-bone') | Parameterization auto-detect + human-plausibility gate (base + final) | `3f77fb5` (v7 zip) |
| 9 | Gate fired: base mesh h=0.46/w=1.16/d=1.83 under ALL paramz | REAL cause: Anny is Blender Z-up; rest body lies along Z in our Y-up pipeline (all earlier meshes = lying body crushed standing) | 24 axis-aligned rotation auto-detect, best by chamfer to known-upright MHR; rotation applied inside fit | `f715d84` (v8 zip) |
| 10 | `TypeError: cos() argument 'input' must be Tensor, not float` | v8 yaw brute-force passed Python float to torch.cos (torch 2.14 strict) | `_yaw_rotate` coerces float θ→tensor (device/dtype-aware) | `c028b67` (v9 zip) |
| 11 | v9 result: FIRST human-shaped Anny (71.1×173.6×37.2 vs MHR 64.1×173.6×36.2) but visibly different | Fit under-converged (120/100 steps, 2048-pt chamfer) + Anny rest-pose arm abduction vs arms-at-sides photo | v10: 3-stage fit (300/250/150 steps), 4096-pt chamfer, polish stage at low LR | this session (v10 zip) |

**Standing lessons:**
- Debugging through one-line relayed errors cost ~5 fix cycles; full-traceback-in-job-record (v5) + artifact pulls from the public bucket cut it to one cycle per error.
- The plausibility gate converted the worst silent failure (blob export) into a loud diagnostic that cracked root cause in one fire.
- Colab image drift (py3.13/torch2.14) is now pre-hardened: py-version-aware setup + forced weights_only=False.
- Corrupt weight files in the Drive cache = classic silent killer; test-load cell is the template for verifying any cached checkpoint.

## 12:37 — v11: notebook.utils name collision fixed (loader rewritten)
- Error: "SAM 3D Body is not installed" — chained ImportError shows `from notebook.utils import setup_sam_3d_body` resolved to SYSTEM Jupyter `notebook` package (dist-packages), not /content/sam-3d-body/notebook/utils.py. Regular package beats namespace dir.
- Trigger context: runtime recycled overnight (wipes /content) — repo clone likely gone too.
- Fix: loader builds estimator directly from sam_3d_body modules (SAM3DBodyEstimator + load_sam_3d_body_hf + HumanDetector(vitdet) + FOVEstimator(moge2)), explicit sys.path insert, actionable "re-run Cell 1" error when repo dir missing.
- Deploy sequence for recycled runtime: Cell 1 (restores v10+weights from Drive cache) → upload v11 zip (patch cell) → Cell 2 → retry.

---

# ✅ M0a CONFIRMED — 2026-11-28 13:47 EST (J in Gate Dashboard)

Milestone banked. Primary MHR reconstruction from single photo is PROVEN: upright human, 174.5cm, correct proportions, capture protocol validated (see below). The photo→3D-body bridge is real. M0b (MHR→Anny parametric conversion) is the active gate.

---

# M0b PICKUP STATE — for next session

## Where the fit stands (latest run: job 1454b345, 13:34 EST, v10 pipeline)
- **Surface error: 23.68mm** (progression tonight: 40.25mm → 23.68mm)
- **Mesh bounds: MHR 88.3 × 174.5 × 40.2cm vs Anny 88.4 × 174.5 × 44.3cm** — height + width now near-exact; Anny reads ~4cm deeper (hips/torso bulk) and hips measurement inflated (206cm — hip-band slice catches abducted arms)
- Anny is human-shaped, upright, correctly oriented — the blob/dwarf era is over
- Trend of fixes working: v7 gate → v8 orientation (the big unlock) → v9 float fix → v10 arm-pose (40.25→23.68)

## The pending decision (J to make next session)
- **(a) Confirm M0b now:** 23.68mm = passing feasibility signal for spike purposes; residual is production-tier polish
- **(b) One more hone (v12):** girth-weighted chamfer loss (weight torso slices higher) + exclude arm regions from loss (pose-dominated noise) + fix comparison render orientation (panels draw bodies upside-down — cosmetic but impairs visual judgment). My recommendation: (b) once, then confirm either way and move to M2 (garment draping). M0b must not eat M2's budget.

## Why Anny matters (architecture, J asked 13:38)
Primary MHR = one-pose snapshot, no skeleton, topology changes per capture, multi-MB blob. Anny = rigged+skinned (garments drape/move), fixed 14K topology (garments authored once), 11 semantic numbers per user (comparable, tiny, updatable), and IS the body-model IP for the B2B moat. Primary is the input; Anny is the product. M0b = proving the bridge.

## Gate evaluation criteria (J was cross-comparing pills — clarified 13:44)
- M0a: primary GLB ↔ your body in photo (PASS, confirmed)
- M0b: Anny GLB ↔ primary GLB (same person? same height/width/girths within tolerance?)
- ~10mm published benchmark; err is in job record + measurements.json artifact

## Capture protocol (validated)
Phone upright at chest height, rear camera, portrait, 2–3m, full body head-to-toe in frame, plain background, fitted clothing, **arms slightly abducted ~10–15°** (prevents arm-torso silhouette fusion + closest to Anny rest pose), legs shoulder-width, head level.

## Deploy drill (Colab, current: v11)
1. Cell 1 (Setup) — py3.13-aware; restores repo+weights from Drive cache (ai-wardrobe-spike-cache)
2. Upload zip via patch cell (updates Drive cache too) — latest: ai-wardrobe-code-v11.zip (v10 fit + v11 loader)
3. Cell 2 (Start Worker) — worker applies torch compat patch at startup
4. Retry job from app
Gotchas: Colab recycles runtime overnight (wipes /content — full sequence needed); midday GPU lockouts happen ("no backend with gpu available" = Colab capacity, not our bug; retry or switch T4↔premium); MoGe checkpoint can corrupt if worker killed mid-download (purge+test-load cell in TUI history).

## Artifact access (for next-session debugging without Colab)
- Supabase URL + anon key: project .env.local (bucket is PUBLIC-read: storage/v1/object/public/spike-artifacts/runs/public_test/<job_id>/)
- Job folders: measurements.json, m0b_mhr_vs_anny.png (side-by-side), m0a_reconstruct.png, mhr_mesh.glb, anny_mesh.glb
- GLB bounds parseable via header JSON accessors min/max (script pattern in this session, ~20 lines)
- Job record error field carries FULL tracebacks since v5

## Error ledger location
Full 11-error table + lessons: top of this file ("MVP SPIKE ERROR LEDGER"). TL;DR of causes: Hermes polyfill, EXIF/orientation, missing scale, torch≥2.6 weights_only (2 rounds), corrupt cached checkpoint, path-hash checkpoints, pose parameterization, **rest orientation Z-up (the big one)**, float-into-torch.cos, notebook module collision, Colab capacity/runtime recycle.

---

# 14:20 — v12 SHIPPED (commit 8655553): girth-weighted loss + arm-aware measurements

## What changed (validated on real run-1454b345 artifacts before writing)
- **Weighted bidirectional chamfer** in the M0b fit: chest/waist/hips girth bands ×3, geometrically-detected arm points ×0.25 on BOTH meshes. Arm indices detected once on Anny's fixed 14K topology (valid for every predicted pose).
- **Dual error metrics**: `surface_error_mm` (full-mesh, comparable to v10's 23.68mm) + new `torso_surface_error_mm` (arm-excluded, girth-weighted) — both in job record + anny_params.json.
- **M0c slicer arm-contamination fix**: RANSAC conic (ellipse) inlier refinement per band, with anatomical gates (55–160cm, ≥55% of raw, never larger than raw). Validated on real meshes: Anny hips 206.1→128.9cm, chest 144.4→129.0cm; MHR hips keeps raw 210.1 (arms fused at hip level — gate correctly rejects the fit rather than false-fixing). Refinement notes recorded per measurement.
- **Overlay render panel** (MHR+Anny superimposed, alpha blend) added to m0b preview for shape-diff judgment.

## Render-orientation AUDIT — the "upside-down panels" note does NOT reproduce
Ground-truth cone test (red cone glued at Y-max end, rendered through production `render_mesh_panels` with real camera args): head lands at TOP of image for both real meshes. GLB accessor bounds upright (1.745m on Y), no node transforms, `auto_upright_vertices` is identity on upright meshes, and the `[x,z,y]` mpl mapping is correct (mpl Z-up). Earlier session's observation was a viewer-side/app-side impression or has since been fixed; no code change made. Do not re-chase this unless it reproduces in a fresh v12 render.

## RANSAC tuning note
Bands are sparse on Anny (64–190 pts, ~40% torso inliers): 300 iterations plateau on arm-contaminated fits (hips stayed 198cm). 4000 iterations + early-exit at ≥70% consensus finds the torso ellipse (hips → 128.9cm).

## Deploy (v12)
- Zip: `~/Downloads/ai-wardrobe-code-v12.zip` (same layout as v11)
- Colab sequence unchanged: Cell 1 → upload v12 zip via patch cell (updates Drive cache) → Cell 2 → retry job from app
- Expected readouts in the new job: both error metrics, per-measurement refinement notes, 3-panel preview

## Branches
- `spike/m0-confirmation` created at 8655553 — the M0 milestone branch (M1–M5 pattern). LOCAL only: `iclawdius-maximus` is 403-denied on vorousjames/ai-wardrobe (no spike/* branch has ever been on origin; deploys went via zips). J: grant iclawdius-maximus collab access or reconnect GitHub auth if you want spike branches pushed.

## M0b gate numbers to expect (v10-fit mesh, v12 measurements)
- MHR vs Anny torso girths after arm-stripping: chest 103.9 vs 129.0, waist 107.2 vs 148.8, hips 210.1(arms fused, raw) vs 128.9 — the waist/chest gap is exactly what the v12 girth-weighted loss attacks on the Colab re-fit. Height 174.5cm both (near-exact).

---

# 14:50 — v13 SHIPPED (commit 40457dd): Neon-audited fix for fat-Anny + slot reversal

## Root causes (Gemini 4 Neon forensic audit via agy CLI)
1. v12 girth-band 3.0x weighting hit arm-fused MHR hips points (detector corridor started 0.58H; hips band = 0.49-0.55H) -> Anny inflated to 135-154cm chasing the 210cm silhouette.
2. Unbounded/unregularized arm_rotvecs + stage 2/3 floor-pin drop -> contorted poses, run-to-run divergence.
3. worker M0b primary_glb = Anny + app URL dedup hid the "Anny" pill -> "Primary" appeared to swap identity between gates. MHR mesh was NEVER corrupted.

## v13 changes (P1-P4 all applied)
- P1 fit: strict-ellipse torso-core gating (2.0x only on verified torso inliers; real-mesh check: 2899/3109 arm-fused hips pts downweighted to 0.25), arm corridor [0.38H,0.90H] with thigh guard, post-yaw Anny arm mask + skinning-weight hook, bounded (0.75 rad tanh) + regularized (0.015) arm rotvecs, floor pin all 3 stages, m0b_v13 checkpoint busting, arm_mask_stats in record.
- P2 measurements: strict ellipse discriminant (b²-4ac<0), ratio floor 0.55->0.35, refined-hull rings, m0c_v13 busting.
- P3 worker: M0a+M0b primary_glb = mhr_mesh, force re-fit on M0b gate, tuned GLB only when current job produced it.
- P4 app: named pills + ★ on primary, auto-select primary on job switch, filename-only footer. tsc green.

## Shipped
- Commit 40457dd on main; spike/m0-confirmation synced. GitHub push still 403 (credential deleted during 14:09 debugging; J must restore auth or push himself).
- Zip: ~/Downloads/ai-wardrobe-code-v13.zip
- OTA group 0bb4ec08 on preview (ios+android, runtime 1.0.0)

## Colab deploy drill (J) — CRITICAL GOTCHA
- Do NOT re-run Cell 1 on a live runtime (skips extraction if /content/ai-wardrobe exists).
- Interrupt Cell 2 -> delete ONLY /content/ai-wardrobe (keep /content/sam-3d-body, detectron2) -> upload v13 zip -> extract to /content/ai-wardrobe -> refresh Drive backup zip.
- Pre-gate validation in Colab before worker restart: run m0_mhr_to_anny.py --force on Drive's public_test/mhr_params.npz into /tmp/v13_check; PASS = arm_mask_stats outliers>0, max arm <=0.75 rad, waist 100-122cm, hips 95-118cm, all bands "ellipse-inlier hull", torso_surface_error_mm < 20.
- Then restart Cell 2, re-run M0b from app: Primary pill = MHR (clean), Anny pill = v13 fit.

## 15:33 — M0b v13 RUN RESULT: BEST ANNY GLB YET (J-confirmed)
- v13 (commit 40457dd, algo_version m0b_v13) run on Colab after CWD-fix deploy saga (V1/V2/V3 cells, ghost-CWD root cause).
- J verdict: "this run for anny glb was the best." Tagged `spike-v13-best` at 40457dd.
- Job metrics not pulled (Supabase spike_jobs not readable via anon key from iMac) — capture numbers from app/worker log next session.
- v13 changes recap: strict-ellipse torso gating (2.0× only on inliers), full-corridor arm mask [0.38H,0.90H], bounded+regularized arm rotvecs (0.75 rad tanh, 0.015 reg), floor pin all stages, primary_glb=mhr_mesh, named mesh pills in viewer.
- Next accuracy ideas (J asked): multi-angle photos (needs M1a multi-photo pipeline — currently single photo_url), tight-fitting clothes (free win, no code), capture protocol (arms away from torso, 3m distance, chest-height camera).

## 23:12 — M1a subject_01 FAILED: plausibility gate (root cause = arm abduction too wide)
- Job failed CLEAN (v14 safety gate refused export — working as designed). Fitted mesh: 1.583m h, h/w 1.504, h/d 1.841 (squat wide blob). Height correct (target 1.588).
- Root cause: subject's arms held ~12" from body. align_chamfer_m 0.1399 (14cm — good fits are 3-5cm): wide arm-span MHR silhouette broke the local-bone rigid alignment of the Anny template → fit started from bad alignment → contorted mesh → gate catch.
- NOT clothing (tight confirmed by J) and NOT code (public_test passes same gate+code).
- CAPTURE PROTOCOL CORRECTION (supersedes "arms clear of torso" phrasing): arms slightly abducted **10–15°** — a few inches / hand's-width gap at the bicep. 12" is too wide: skews rigid alignment. Validated at M0a confirmation.
- Fix handed to J: recapture subject_01 at 10–15° abduction → Retry Job. Same for subjects 02/03.
