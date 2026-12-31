# Gemini Brief — Watches Layer + Wrist-Forward Pose Spec

You are writing `specs/watches-renderer-spec.md` in this repo (ai-wardrobe). It is a **design specification only** — do NOT implement code. The spec must mirror the Dec 25 hair (v1.2) rollout pattern end to end, because that is the proven handler/endpoint/migration flow in this codebase.

## Repo context you must ground the spec in (all paths verified)

### Job plumbing
- `approach2_worker/poses.py` — single source of truth shared by engine + worker. Contains:
  - `VALID_JOB_TYPES` = interactive (`measure`, `avatar`, `garment_digitize`, `outfit_render`, `vlm_audit`) ∪ fan-out (`avatar_pose`, `garment_pose_render`). Any new watch render job_type must be added here.
  - `POSE_CATALOG: Dict[str, PoseSpec]` — frozen dataclass with `pose_id, label, description, active, is_neutral, rollout, arcface_min_cosine, prompt_template`. Existing poses: `neutral_standing`, `three_quarter_turn` (yaw pose, arcface min 0.45), `hand_on_hip` (frontal, min 0.65). `neutral_standing` never needs a new job.
  - `P1_ACTIVE_POSE_IDS`, `normalize_pose_id`, `is_neutral_pose`, `get_active_poses`, `pose_avatar_storage_path` (`captures/<subj>/poses/<pose>/avatar_pose.png`), `pose_layer_storage_path`.
  - QA constants: `POSE_FRONTAL_MIN_ARCFACE=0.65`, `POSE_YAW_MIN_ARCFACE=0.45`, `POSE_BODY_HEIGHT_TOLERANCE_PCT=0.02`, `POSE_MIN_DISTINCTNESS_DIFF=8.0`, `POSE_MAX_SEED_RETRIES=2` (retry seed offset 17).
  - Fan-out concurrency: `FANOUT_MAX_CONCURRENT_PER_SUBJECT=2`.
- `approach2_worker/hair_render.py` — THE handler pattern to copy for `watch_render.py`. Key structure:
  - Module docstring carries the job contract (payload keys, result keys, app-side reader files).
  - `run_avatar_plate_segmentation(worker, job_id, payload)` and `run_head_render(worker, job_id, payload)` both return `{status, stage, render_uri, result, error}` dicts; failures return `status: "failed"` with machine-readable error codes (`SEGMENT_AUTH_REQUIRED`, `SEAM_CHECK_FAILED`, …).
  - Hard auth gate: reject payloads whose `user_ref` does not start with `auth_` (privacy rule — copied in engine admission too).
  - Plate segmentation uses the existing `PerceptionSuite` (BiRefNet matte + SegFormer parse + DWPose keypoints) — no new model weights. `_split_plates` feathers the split line.
  - Rendering uses Track-1 Qwen-Image-Edit-2511 img2img via `worker.track1_qwen._run_multiref_edit(...)` with `debug_flags` quant mode `int8` + lightning scheduler (NF4 ⇒ mosaic artifacts — document this constraint; 48GB fleet required at headshot scale).
  - QA gate: `_run_seam_check` = ArcFace identity cosine (min 0.35 for hair) + locality mean-|ΔRGB| over masked band (max 0.16), one seeded retry, then fail-with-diagnostics (debug render persisted under `jobs/{job_id}/`).
  - Uploads via `worker._save_and_upload_png_at_path(img, job_id, filename, remote_path)`; asset path convention `hair_plates/{user_ref}/{style}@{color}.png`.
  - Cache marker row upsert into `profiles` (best-effort, `avatar_id = hair_<userRef>_<style>_<color>`).
- `approach2_worker/hair_styles.py` — catalog resolver pattern: worker-bundled snapshot of the app catalog JSON (ids must match app catalog exactly; tests assert parity). A watch catalog (`watch_styles.py` or inside `watch_render.py`) should follow the same resolver shape.
- `approach2_worker/worker.py` — dispatch site (line ~1612): `if job_type == "avatar_plate_segmentation": return hair_render.run_avatar_plate_segmentation(...)`, `if job_type == "head_render": return hair_render.run_head_render(...)`. New watch job types get the same two-line dispatch.

### Engine admission
- `approach2_engine/app.py` — hair admission endpoints at section "10) Hair v1.2": `POST /v2/avatar/{avatar_id}/plates` → `PlateSegmentationAdmission`; `POST /v2/avatar/{avatar_id}/head` → `HeadRenderAdmission`. Pattern to copy: 400 for missing avatar_id, **403 for non-`auth_` user_ref**, 422 for missing/unknown params, idempotent admission via `store.find_active_plate_segmentation_job` / `find_active_head_render_job` (reuse pending job instead of stacking duplicates, with pipeline-stall staleness requeue), `store.enqueue_job(job_type=..., payload={...})`, `autoscaler.nudge()`, `estimated_sec=90`.
- `approach2_engine/models.py` — pydantic schemas at "Hair v1.2" section: `PlateSegmentationRequest`, `PlateSegmentationAdmission`, `HeadRenderRequest`, `HeadRenderAdmission` (admissions carry `avatar_id, job_id, status, estimated_sec: int = 90`). Also `PoseCatalogItem/PoseCatalogResponse`, `AvatarPoseEnqueueResponse`, `SubjectJobItem`. New watch request/admission schemas go in the same file, same shape.

### Supabase migration pattern
- `supabase/migrations/20261225151000_hair_job_types.sql` — the exact pattern to mirror: `alter table public.approach2_jobs drop constraint if exists approach2_jobs_job_type_check;` then re-add the CHECK with the FULL enum list = previous list + new job types. Additive-only.

### GPU fleet rules (spec.md hard rules — the spec MUST comply)
- GPU whitelist only: L40, A40, L4, RTX 4090, RTX 3090, RTX PRO 4500, RTX A6000. **A100 banned** ($2.09/hr real billing). **$1.00/hr hard cap per pod**. **Fleet cap: 2 pods**.
- Ladder precedent: `POST_GPU_LADDER = (A40 $0.59, L40 $0.82, RTX A6000 $0.69)` in `approach2_engine/autoscaler.py`; `HAIR_L40_JOB_TYPES = {"head_render"}` routes head rendering to L40 48GB (mosaic-free int8 config OOMs on 24GB 4090). Segmentation (CPU-light perception) stays on the 4090 ($0.89/hr).
- Cost estimate section must name: which job types route where (segment/plate work vs Qwen edit), $/hr per leg, and stay 100% inside the whitelist/cap.
- Verification: serialize any GPU-touching verification (spec.md rule 6 — no parallel GPU verification cycles); prefer CPU-only unit tests (see `tests/approach2/test_hair_render.py` for the mockable pattern).

### App-side touchpoints
- `app/staged/types.ts` — `PoseId` union type mirrors `poses.py` catalog (`'neutral_standing' | 'three_quarter_turn' | 'hand_on_hip'`) + a local `POSE_CATALOG`-mirror array. New pose id must extend both.
- `lib/approach2/types.ts` — `GarmentSlot` union (watch likely surfaces as a new slot or rides `accessories`; spec must pick and justify), `OutfitLayerSpec`, `AvatarLayerAsset` (`poseId`, `variant: 'plain' | 'context'`).
- Service contracts to mirror: `app/staged/services/hairSegmentation.ts` + `hairJobs.ts` (enqueue → poll job → extract plate URIs → apply/cache), `hairApplyFlow.ts` + `hairCardHydration.ts` (cache marker hydration), `hairRenderGate.ts` (gating heuristics).
- Fan-out chain note: engine auto-advances pose fan-out (`avatar_pose`, `garment_pose_render`) in `GET /v2/jobs` polling; watch renders should either reuse fan-out or be explicitly interactive.

## The deliverable

Write `specs/watches-renderer-spec.md` covering, in this order:

(a) **New `approach2_worker/watch_render.py` handler design** following `hair_render.py`'s pattern — user watch photo → plate segmentation → render onto the posed avatar's wrist → QA metric (propose: ArcFace identity + wrist-band local delta analogous to the neck-band seam gate, with concrete thresholds and the one-retry rule). Name the job types (e.g. `watch_plate_segmentation`, `watch_render` — final names yours, but must be snake_case job_type strings).
(b) **Watch asset pipeline**: user photo → clean plated watch asset (transparent PNG) → R2 storage path convention (mirror `hair_plates/...`; propose `watch_assets/{user_ref}/...`) → cache marker row.
(c) **Pose integration**: new pose in `poses.py` `POSE_CATALOG` — working name (e.g. `wrist_show` / `watch_check`), full `prompt_template` in the exact style of the existing entries (uses the `_POSE_PROMPT_GUARDRAILS` wording, wrist/forearm-forward framing, watch visible and unchanged), `arcface_min_cosine` choice justified against the frontal/yaw precedents, storage path via `pose_avatar_storage_path`.
(d) **Supabase migration** `supabase/migrations/<new-ts>_watch_job_types.sql` adding the new job_type(s) AND any pose-enum/pose-catalog persistence, mirroring `20261225151000_hair_job_types.sql` exactly (drop/re-add CHECK with full list including all existing job types).
(e) **Engine admission endpoint + `models.py` schemas** — request/admission pydantic classes and the FastAPI route(s) with the full guard set (403 auth gate, 422 validation, idempotent admission, `autoscaler.nudge()`).
(f) **`worker.py` dispatch wiring** — the new `if job_type == ...: return watch_render.run_...` branches.
(g) **App-side enum/UX touchpoints** — `PoseId` union, catalog mirror, slot/asset type additions, service file names mirroring `hairSegmentation.ts`/`hairJobs.ts`, renderer wiring in `lib/approach2/pipeline.ts` layer composition (where the watch layer sits in z-order).
(h) **GPU cost estimate + ladder** — compliant GPUs only (L40/A40/L4/4090/3090/4500/A6000, <$1.00/hr, no A100), per-job-type routing, $/render estimate.
(i) **Edge cases + verification plan** — dark-skin/metal glare straps, stacked bracelets vs watch, both wrists, low-light photos, watch on sleeve-covered wrist; CPU-only unit tests (mock pattern from `tests/approach2/test_hair_render.py`) plus a serialized GPU verification checklist per spec.md rule 6.

Also state explicitly at the top: this is a design spec, no code changes; every referenced path above must be cited as a real path in the spec.

Acceptance: the file exists, is ≥100 lines, and references the real repo paths listed above (poses.py, hair_render.py, worker.py, app.py, models.py, the Dec-25 migration, autoscaler GPU constants, and the app-side files).
