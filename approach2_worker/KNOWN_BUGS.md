# KNOWN BUGS — RunPod Waste Log (Worker Bundle)

**Purpose:** every packaging/infra defect in the v62→v90 line that burned GPU hours
without producing a deliverable, so none of it ever repeats. J funded this work with
$25 on 2026-12-22 and it was ~$1 by 2026-12-23. This file ships **inside the bundle**.

**Cost context:** experiment pods run $0.89–$2.09/hr. One failed L2 attempt costs a
full cold-load cycle (~4 min bootstrap + 10–15 min model load + generation) even when
it dies 3 seconds into the polish stage. Eight of those ≈ $4–6 each on 4090/A100.

---

## A. Worker/Pipeline packaging bugs (the "six-pack" + 2)

| # | Bug | Symptom | Fix | Burned |
|---|-----|---------|-----|--------|
| 1 | `MultiControlNetModel` import missing — **2 sites** (pipeline + `ip_adapter/ip_adapter.py`) | pod dies at InstantID pipeline load; job completes with L1 fallback | v85b (2026-12-23) | ~4 full cold-loads |
| 2 | `get_generator` missing from `ip_adapter/utils.py` | import error at next layer; each fix exposed the next missing symbol | v87 | ~2 cold-loads |
| 3 | `CNAttnProcessor2_0` missing (vendored code incomplete) | same pattern | v87b | (bundled w/ #2) |
| 4 | **Version-pointer assert suicide:** `BUNDLE_URL` said `v85b` but worker cfg said `v85` → evergreen assert **killed every correct pod at boot**; only stale v62 pods survived to process jobs | fresh pods vanish; old pods answer jobs with dead code | v86 | ~3 cold-loads; all "fixed" attempts silently wrong |
| 5 | Wrong pipeline class name: engine imported `PipelineStableDiffusionXLInstantID`; vendored class is `StableDiffusionXLInstantIDImg2ImgPipeline` | `cannot import name ...` at polish; L2 aborts, ships L1 | v89 (2026-12-23) | 1 cold-load |
| 6 | Wrong adapter loader/call: `pipe.load_ip_adapter(...)` doesn't exist on vendored class (`load_ip_adapter_instantid`), and img2img args are `image=` (source) + `control_image=` (kps), not `image=` (kps) + `ip_adapter_scale=` kwarg | would have failed at first generation even after import fix | v89 | (fixed pre-gen) |
| 7 | **ControlNet subfolder case error:** `InstantX/InstantID/controlnet` — repo layout is `ControlNetModel/` | HF "couldn't find config.json"; L2 aborts | v90 (2026-12-23) | 1 cold-load |

**Meta-lesson:** every fix was verified only against the *next* boot. Grepping the
vendored repo + checking actual HF repo file listings (`/api/models/<id>`) BEFORE
bundling would have caught all of these at zero GPU cost. **Verify imports against the
vendored tree on a CPU box before every bundle ship.**

## B. Infra/ops bugs (cost multipliers)

| # | Bug | Symptom | Fix/Rule | Burned |
|---|-----|---------|----------|--------|
| 8 | **Pods fetch bundle AT BOOT ONLY** — after a bundle ship, running pods keep old code | "fixed" jobs keep failing identically while the fix sits unclaimed | after EVERY bundle ship: terminate pods (`rp_terminate.py`, podFindAndDeployOnDemand-shaped mutation); then resubmit | entire afternoon of repeat v89 failures on the v89 pod |
| 9 | **Engine caches bootstrap script bytes in memory** (`_get_bootstrap_b64`) at process start | new pods spawn with the OLD bootstrap → old bundle, no matter what the repo says | full engine machine restart after engine-side deploys (SSH probe: files on disk correct, process serves stale config — Dec 22 incident) | overnight, all of 2026-12-22's "completed" rebuilds |
| 10 | Engine machine serving pre-deploy config (Dec-8 image) while files on disk were current | polish:null runs, no ops applied | flyctl machine destroy+recreate (Dec 22) | ~1 day of null-polish runs |
| 11 | Watcher harvested STALE job completions (race vs fresh worker) | "photo ready" → actually the old rejected artifact | re-read job state immediately before acting; verify `render_uri` mtime > submit time | 2 fake "delivered" moments |
| 12 | `avatar_pose` FAIL-FAST `pose_requires_l40` (int8 OOM on 4090) | pose attempts die only after pod claimed job | pre-check GPU label / force L40 for pose jobs; do not spawn 4090 for pose-capable jobs | several short-lived claims |
| 13 | Perception onnxruntime fell back to CPU (`CUDAExecutionProvider` unavailable in default image) | slow cutout stage, no failure — silently slower | pin/verify CUDA onnxruntime in image OR accept cost knowingly | minor, per-job |
| 14 | Failed-gate L2 attempts re-ran full cold-loads with prompts Qwen could never satisfy (arcface 0.25–0.46 vs 0.72 gate) | generation completes, gate rejects, ship L1 — the whole generation cost wasted | **calibrate gates BEFORE burning GPU**: identity mechanism capability must be proven (Phase 1–5 did this after the fact) | the largest share of the $24 |

## C. Standing burn-prevention rules (enforce before ANY GPU run)

1. **Pre-flight, zero-GPU:** syntax-parse every changed worker file; grep vendored
   imports against actual class/function definitions; verify HF paths via `/api/models`
   listing — all on the iMac (CPU) before bundle build.
2. **One pod per bundle version, never mixed:** after ship → terminate all pods →
   confirm `managed_pods: []` → single warm-up job → verify `BUNDLE vX` log line and
   new-bundle behavior before any paid generation.
3. **Pointer trinity sync check:** `WORKER_BUNDLE_VERSION` (worker cfg) ==
   `DEFAULT_WORKER_BUNDLE_URL` (engine cfg) == `BUNDLE_URL` (bootstrap.sh). The v86
   assert exists for this — never "fix" it to pass silently.
4. **Idle pods bill:** `rp_terminate.py` after every suite; never raw GraphQL.
5. **Watcher honesty:** a green `FINAL complete` is NOT a deliverable. Confirm the
   specific telemetry that proves the new code ran (e.g. `[instantid] ...` lines, L2
   `applied: true` with new backend tag) before announcing anything.
6. **Fail gates early and cheap.** If a generation class cannot mathematically pass a
   gate (no identity mechanism), don't run it N times "to check."

---
_Last updated: 2026-12-23, bundle v90. Maintainer: iClawdius (agent). Owner: J._

## D. Addendum (2026-12-23 21:06 UTC sighting)

- Bug #9 re-manifested AFTER a fly deploy: newly-spawned pod `tdiee5kjotjz27` (4090,
  spawned 21:04 by the autoscaler) booted with the **v62 bootstrap** and fetched the
  v62 bundle — then its second boot (re-adopted pod `1mm9f5d7c9d2oh`) fetched v90.
  Lesson: a fly.io deploy does NOT guarantee every machine/machine-start uses the new
  bootstrap; verify each pod's `[bootstrap] fetching bundle:` line per log file before
  trusting its output. Pod identity ≠ code identity.
- Also: `runpod/orchestrator.py` DEFAULT_BUNDLE_URL held a v62 default separate from
  the pointer trinity — a fourth pointer nobody remembered. Synced in this release.

# 2026-12-23 21:25 UTC — bug #11 (proven via HF API, zero-GPU)
- v91 run job 5fe102d3: L2 died at ControlNet load: "InstantX/InstantID/ControlNetModel is not
  the path to a directory containing config.json" — the v90 'fix' (capitalized path) treated a
  SUBFOLDER as a REPO ID. HF API proves: /api/models/InstantX/InstantID/ControlNetModel → 404;
  /resolve/main/ControlNetModel/config.json → 200. Fix (v92): ControlNetModel.from_pretrained(
  "InstantX/InstantID", subfolder="ControlNetModel").
- Lesson reinforced: the HF path check must use the SAME loader semantics as the worker
  (repo id + subfolder), not just a resolve-URL probe — a 200 on /resolve/ does NOT validate a
  repo-id string.

# 2026-12-23 21:33 UTC — bug #12 (empty-message exception swallowing)
- v92 run job b2850cf9: SDXL+InstantID pipeline LOADED FULLY (controlnet via subfolder
  OK, ip-adapter 1.69GB downloaded, SDXL weights fetched). Then insightface
  FaceAnalysis(antelopev2).prepare(ctx_id=0) — no providers= arg — died with a bare
  exception whose str() is EMPTY, logged as "WARN polish L2 failed: ". Root candidates:
  CUDA EP absent in onnxruntime build (warning at line 482) + zip-extract failure
  surfaced as bare exception. Cost: full SDXL download + load (~4 min GPU) burned for
  nothing, AGAIN, at the LAST init step.
- v93 fix: (a) FaceAnalysis gets explicit providers=["CPUExecutionProvider"] (CPU is
  fine for 640x640 det+embed — milliseconds); (b) worker L2 except now logs exception
  TYPE + traceback tail, empty messages impossible to miss again.
- Meta-lesson (#3 repeat): EVERY init failure so far was the LAST untested step in a
  load chain. Test each init step in isolation (imports → weights → adapters →
  auxiliary models) before bundling.

# 2026-12-23 — bug #13 (assert False in vendored pipeline — diffusers-version branch mismatch)
- v94 run: SDXL+InstantID pipeline loaded cleanly (ControlNetModel via subfolder,
  ip-adapter.bin, SDXL base, InsightFace CPUExecutionProvider), then died inside
  `approach2_worker/instantid/pipeline_stable_diffusion_xl_instantid_img2img.py` (~line 864)
  hitting the bare `else: assert False` fallback branch in control-image preparation on
  diffusers 0.43.x because `controlnet` did not match the vendored file's rigid
  `isinstance(controlnet, ControlNetModel)` / `isinstance(controlnet, MultiControlNetModel)`
  checks. (Also exposed two additional silent issues upon reconciliation with official
  `infer_img2img.py`: vendored img2img `__call__` ignored `ip_adapter_scale`, and
  `instantid_engine.py` referenced undefined `_np` on postprocess + overwrote full-body
  landmarks with face-crop landmarks.)
- v95 fix:
  1. Replaced rigid `isinstance` + `else: assert False` in both vendored InstantID pipelines
     (`pipeline_stable_diffusion_xl_instantid_img2img.py` and `pipeline_stable_diffusion_xl_instantid.py`)
     with a version-safe `_is_multi_controlnet(controlnet)` check (`isinstance(controlnet, MultiControlNetModel)
     or hasattr(controlnet, "nets")`), defaulting non-multi non-None controlnets to the single-ControlNet
     branch (and raising a descriptive `ValueError` only if `controlnet is None`).
  2. Reconciled `StableDiffusionXLInstantIDImg2ImgPipeline.__call__` with official `infer_img2img.py`:
     added explicit `ip_adapter_scale` kwarg support and `int -> float` coercion on
     `controlnet_conditioning_scale` (so `0` in `no_identity` ablation never trips diffusers' float type check).
  3. Fixed `instantid_engine.py` (`np.array`, full-body landmarks preserved, `pipe.cuda()` before
     `load_ip_adapter_instantid`, aspect-preserving canvas, fail-loud on face detection).

# 2026-12-23 — bug #15 (insightface antelopev2 nested-zip layout -> FaceAnalysis __init__ AssertionError)
- v97 run job `b90047dc` (pod log `runpod-logs/20261223_223146.log`): SDXL base (7/7),
  ControlNetModel subfolder, and `ip-adapter.bin` loaded cleanly; `antelopev2.zip` downloaded
  100% (352,210 KB), then `FaceAnalysis(name="antelopev2", providers=["CPUExecutionProvider"])`
  crashed at `insightface/app/face_analysis.py:160` with bare `AssertionError` on
  `assert "detection" in self.models`.
- Root cause (verified zero-GPU via remote ZIP central-directory inspection):
  - `antelopev2.zip` (360,662,982 B) wraps its 5 ONNX files inside a nested `antelopev2/`
    folder (`antelopev2/scrfd_10g_bnkps.onnx`, `antelopev2/glintr100.onnx`, etc.). When
    `insightface 2.2` extracts it into `/root/.insightface/models/antelopev2/`, files land
    one directory too deep (nested `antelopev2/` subdir inside `/root/.insightface/models/antelopev2/`), so
    non-recursive `*.onnx` discovery finds 0 models and `self.models` has no `"detection"`.
  - Meanwhile `buffalo_l.zip` (288,621,354 B) is **flat at the zip root** (`det_10g.onnx`,
    `w600k_r50.onnx`, `2d106det.onnx`, `1k3d68.onnx`, `genderage.onnx`) and already ran
    successfully in `PerceptionSuite` during the exact same v97 job (and is prefetched by
    `runpod/bootstrap.sh` into `/root/.insightface/models/buffalo_l/`).
- v98 fix:
  1. `approach2_worker/instantid_engine.py`: switched `MODEL_IDS_INSTANTID["face_analysis"]`
     to `"buffalo_l"` (keeping `providers=["CPUExecutionProvider"]`, `ctx_id=0`,
     `det_size=(640, 640)`), added explicit `"detection"`/`"recognition"` check + synthetic
     `self._face_app.get(np.zeros((640, 640, 3), np.uint8))` self-test in `_load_pipeline`
     (raising detailed `RuntimeError` on failure; logging `[instantid] face-app self-test OK: buffalo_l loaded`).
  2. `runpod/bootstrap.sh`: hardened the `buffalo_l` prefetch block (zip integrity check,
     curl fallback, required-file unpack guard for `det_10g.onnx` + `w600k_r50.onnx`, nested-dir
     flatten safeguard, and boot directory listing of `/root/.insightface/models/buffalo_l`).
  3. Synced all 4 bundle pointers to `v98`.

# 2026-12-23 23:05 UTC — v98 RESULT + bug #16 (embedding-space mismatch, diagnosed pre-GPU)
- v98 (job 8958fa41): FULL PIPELINE SUCCESS mechanically — buffalo_l load OK, self-test OK,
  SDXL+ControlNet+ip-adapter loaded, 30-step denoise ran, generative image shipped, fail-loud
  never fired. 94.5s, 14.7GB peak. Zero fallback.
- BUT quality metrics: arcface_cosine -0.04, body iou 0.33 / area 1.85x. Face unrecognizable.
- bug #16 ROOT CAUSE (found by reading, zero GPU): InstantID ip-adapter was trained on
  antelopev2/glintr100 embeddings (official infer_img2img.py uses FaceAnalysis(name='antelopev2')).
  v98 conditioned with buffalo_l/w600k_r50 embeddings = different embedding space =
  out-of-distribution for the Resampler -> IdentityNet cannot anchor -> drift.
- **FIXED in v99:**
  1. `runpod/bootstrap.sh`: extended the insightface prefetch block (keeping `buffalo_l` for
     `perception.py` ArcFace QA) to download all 5 `antelopev2` ONNX files (`glintr100.onnx`,
     `scrfd_10g_bnkps.onnx`, `1k3d68.onnx`, `2d106det.onnx`, `genderage.onnx`) FLAT via
     `prefetch_file_with_watchdog` (aria2c + curl fallback) from the ungated mirror
     `https://huggingface.co/DIAMONIK7777/antelopev2/resolve/main/` directly into
     `/root/.insightface/models/antelopev2/` (exact top-level layout insightface 2.2 expects
     for `name="antelopev2"`, no zip extraction -> bug #15 cannot recur), with a boot `ls -lh`
     listing of `/root/.insightface/models/antelopev2/`.
  2. `approach2_worker/instantid_engine.py`: set `MODEL_IDS_INSTANTID["face_analysis"] = "antelopev2"`
     (updating the research-only licensing note), retained `providers=["CPUExecutionProvider"]`,
     `ctx_id=0`, `det_size=(640, 640)`, synthetic self-test (`[instantid] face-app self-test OK: antelopev2 loaded`),
     and `hasattr(pipe, "enable_vae_slicing")` guard, and added defensive raw embedding norm
     logging (`WARNING` if `raw_norm > 4.0`) in `extract_identity_embedding` while continuing to
     condition on unit-normalized `f.normed_embedding`.
  3. Synced all 4 bundle pointers to `v99`.
- Lesson: model-component compatibility is a CONTRACT. Official example's exact component
  choices are the contract; substituting a "similar" model (buffalo_l for antelopev2) breaks
  conditioning invisibly. Record this in verify_pointers-style preflight: check component
  provenance against the reference implementation, not just availability.

# 2026-12-23 23:25 UTC — v99 RESULT (job 37e5e490): glintr100 did NOT fix identity
- antelopev2 pack installed flat + loaded correctly (self-test OK, glintr100.onnx 249M present).
- Conditioning was CORRECT this time: unit-normalized glintr100 embedding fed to ip-adapter.
- Result: arcface_cosine -0.0059 (vs -0.0376 buffalo_l) — statistically ZERO. Face still not the subject.
- raw_embedding_norm 22.5 (pre-norm) is NORMAL for ArcFace inputs; norm=1.0 was conditioned correctly.
- CONCLUSION (bug #17): the problem is NOT the encoder space. The ip-adapter conditioning is
  ingesting the embedding but failing to exert identity influence in the img2img path. Leading
  suspects (per directive section 5's ablation requirement + vendored pipeline call):
  (a) v99 passes `image=src_rs, control_image=kps_rs` — official infer_img2img.py passes the
      face-kps image as `control_image` and ALSO needs `ip_adapter_scale` consumed by the
      vendored __call__ (v95 added support; verify it is actually read, not swallowed by **kwargs),
  (b) `set_ip_adapter_instantid` vs `load_ip_adapter_instantid` load-order: official example calls
      pipe.cuda() BEFORE load_ip_adapter_instantid — v98/v99 call cuda AFTER; IPAttnProcessor
      state_dict load into a CUDA-moved UNet may silently no-op,
  (c) `image_embeds=` shape contract: official passes raw `face_info['embedding']` (un-normalized,
      512-d); v98/v99 pass `normed_embedding`. Resampler was trained on RAW embeddings — the norm
      mismatch changes the conditioning magnitude distribution.
- Next zero-GPU step: line-by-line diff of vendored pipeline __call__ against official
  infer_img2img.py + attention_processor scale plumbing. ABLATION FIRST (no_identity vs none)
  with the SAME seed to measure how much the adapter changes pixels AT ALL before any further
  paid conditioning cycles.

# 2026-12-23 18:22 UTC — DIRECTIVE: BEAUTIFY EFFORT TERMINATED (J, order received after v99)
- v99 completed (job 37e5e490): pipeline mechanically perfect (antelopev2/glintr100 loaded,
  self-test OK, conditioning normalized, 95s denoise) but arcface_cosine -0.0059 — identity
  still absent. Owner directive received: STOP. Remove ALL beautify logic from the avatar
  body-photo path. Body upload goes through BACKGROUND REMOVAL ONLY.
- v100 implemented: 226 lines of polish code deleted from worker.py avatar path (L1, L2,
  backend selection, payload keys, ablation switch). rgb passes untouched to the cutout
  stage (BiRefNet matte). instantid_engine.py/photo_polish.py remain in tree but are no
  longer invoked from any path. enhance_photo payload key is now inert.
- Bundles v88-v99 purged from Supabase (only v100 retained at time of directive); local
  bundle zips purged. RunPod pods terminated. Balance preserved.
- Effort post-mortem summary: v88-v99, ~$2.10 burned on 9 runs; end-to-end pipeline works,
  but InstantID identity conditioning in the vendored img2img path produces zero facial
  influence regardless of encoder (bug #17 unresolved). Background removal (BiRefNet) —
  the only surviving transform — is proven in production.

# 2026-12-23 ~19:00 EST — bug #18 (v100 deletion left dangling refs — caught pre-GPU)
- Zero-GPU audit of committed v100 found the avatar handler still contained
  `rgb = work_rgb` (undefined) and a `"polish": polish_meta` result key (undefined)
  — leftovers of the beautify deletion. Python compiles fine (late binding), but the
  first funded v100 `avatar` job would have died with unconditional NameError at the
  handler's first line, after the full ~4-min cold bootstrap. Exactly the failure
  class KNOWN_BUGS rule #1 (zero-GPU preflight) exists to catch — this time caught
  on the iMac before any GPU burn.
- v101 fix: refs removed; result key replaced with `capture_deleted` telemetry.
- Lesson reinforced: compile-OK is NOT name-check-OK. Pyflakes (or AST name audit)
  on every changed worker file is now part of the pre-bundle gate.

# 2026-12-23 ~19:05 EST — v101 (J directives: capture deletion + 120s pod linger)
1. Raw body capture deletion: after `avatar_twin.png` is persisted, the worker
   deletes the original capture object from `approach2-artifacts` (best-effort;
   delete failure NEVER fails the job) and re-points `subject.avatar_preview_uri`
   at the live twin URL so no consumer ever holds a 404ing reference. Failed jobs
   keep their capture (entitlement/correctness invariant: failure consumes nothing).
2. Pod linger: `POST_JOB_EXIT_SECONDS` 60s -> 120s AND the idle clock is re-armed
   at job completion, so a pod stays active for a full 120s AFTER its last job
   finishes, then exits and RunPod self-terminates (v100 pod was v62: pods: none
   at audit time; next claim after ship = v101 pod).

# 2026-12-24 ~01:15 UTC — weekly storage GC shipped (engine-resident)
- J directive: recurring cleanup added after the 2026-12-23 manual purge (959 objects).
- approach2_engine/storage_gc.py: weekly sweep (default 7d, first pass dry-run,
  later passes enforce; manual POST /v2/gc/run?dry_run=). Rules: pod-log retention
  7d (newest 24 always kept), job-dir GC (no DB row / failed-cancelled >14d, with
  DB-reference safety net), render-cache TTL 30d + dangling-URI drop, generic
  orphan sweep 48h grace, all buckets, worker/ prefix protected, 2000-delete cap.
- Architecture rule honored: runs on the Fly engine, nothing local on the iMac.
- Dry-run evidence: pass 1 post-purge = 440 candidates (stale dirs+1 orphan);
  refactored pass 2 = only 1 candidate — the 439 job objects are still DB-referenced
  (rows exist) and are correctly retained. Zero errors both passes.
