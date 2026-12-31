# Watches Layer + Wrist-Forward Pose — Renderer Design Specification (v1)

> **Status:** Design Specification Only — **no code changes are included in this deliverable.**
> **Pattern Baseline:** Mirrors the Dec 25, 2026 Hair v1.2 rollout (`avatar_plate_segmentation` + `head_render`) end-to-end across `approach2_worker/`, `approach2_engine/`, `supabase/migrations/`, `app/staged/`, and `lib/approach2/`.
> **Fleet Compliance:** Strictly bound by `spec.md` GPU whitelist, `$1.00/hr` hard cap, 2-pod fleet ceiling, A100 ban, and Rule 6 serialized GPU verification.

---

## Grounded Repo Touchpoints (Verified Paths)

| Layer | Verified Path | Role in Watches v1 |
|---|---|---|
| Worker pose & job SSoT | `approach2_worker/poses.py` | Add `watch_plate_segmentation` + `watch_render` to `INTERACTIVE_JOB_TYPES` / `VALID_JOB_TYPES`; add `wrist_show` to `POSE_CATALOG` |
| Worker handler pattern | `approach2_worker/hair_render.py` | Template for new `approach2_worker/watch_render.py` |
| Worker catalog resolver | `approach2_worker/hair_styles.py` | Template for new `approach2_worker/watch_styles.py` |
| Worker perception | `approach2_worker/perception.py` | Existing `PerceptionSuite` (BiRefNet matte, SegFormer parse, DWPose `left_wrist`/`right_wrist`/`left_elbow`/`right_elbow`) |
| Worker Track-1 synth | `approach2_worker/track1_synth.py` | Existing `Track1QwenEngine._run_multiref_edit` (`int8` + BF16 skip-modules + Lightning 8-step) |
| Worker dispatch | `approach2_worker/worker.py` | Two-line dispatch branches below `head_render` (~line 1612) |
| Worker z-index compiler | `approach2_worker/zindex_compiler.py` | Add `'watch'` to `GarmentSlot` and `DEFAULT_SLOT_Z` (`45`) |
| Engine FastAPI routes | `approach2_engine/app.py` | Section 11 admission routes mirroring Section 10 Hair v1.2 |
| Engine Pydantic schemas | `approach2_engine/models.py` | Watch request/admission schemas + `GarmentSlot` update |
| Engine persistence | `approach2_engine/storage.py` | Idempotent `find_active_watch_plate_job` / `find_active_watch_render_job` helpers |
| Engine autoscaler | `approach2_engine/autoscaler.py` | `WATCH_L40_JOB_TYPES`, `MOSAIC_FREE_L40_JOB_TYPES`, `POSE_GPU_LADDER` routing |
| Engine storage GC | `approach2_engine/storage_gc.py` | Protect `watch_assets/` in `PROTECTED_PREFIXES` and `captures/auth_*/watch_raw_*` |
| DB migration baseline | `supabase/migrations/20261225151000_hair_job_types.sql` | Template for `supabase/migrations/20261230190000_watch_job_types.sql` |
| Pose migration baseline | `supabase/migrations/20261205140000_approach2_pose_fanout_job_types.sql` | Partial index pattern for watch job lookup |
| App staged types | `app/staged/types.ts` | Extend `PoseId`, `P1_POSE_CATALOG`, `SLOT_Z_INDEX` |
| App pipeline types | `lib/approach2/types.ts` | Extend `GarmentSlot`, `AvatarLayerAsset` |
| App slot defaults | `lib/approach2/fixtures.ts` | Extend `DEFAULT_SLOT_Z_INDEX` with `watch: 45` |
| App pipeline client | `lib/approach2/pipeline.ts` | Update `VALID_SLOTS`, `computeOfflineFitPreview`, layer z-order |
| App hair services | `app/staged/services/hairSegmentation.ts`, `hairJobs.ts`, `hairApplyFlow.ts`, `hairCardHydration.ts`, `hairRenderGate.ts` | Templates for `watchSegmentation.ts`, `watchJobs.ts`, `watchApplyFlow.ts`, `watchCardHydration.ts`, `watchRenderGate.ts` |
| Worker unit tests | `tests/approach2/test_hair_render.py` | Template for CPU-only `tests/approach2/test_watch_render.py` |
| Fleet operational rules | `spec.md` | Hard GPU rules, fuses, and serialized GPU verification standard |

---

## (a) New `approach2_worker/watch_render.py` Handler Design

`approach2_worker/watch_render.py` mirrors `approach2_worker/hair_render.py` structurally: module-level docstring job contract, strict `auth_` privacy gate, zero new model weights, Track-1 Qwen-Image-Edit-2511 (`int8` + Lightning scheduler), deterministic QA seam gate with one seeded retry, fail-with-diagnostics debug artifact upload, and best-effort cache marker upsert.

### Job Types (Added to `approach2_worker/poses.py`)

Both new job types are **interactive** (added to `INTERACTIVE_JOB_TYPES`, hence automatically in `VALID_JOB_TYPES = INTERACTIVE_JOB_TYPES | FANOUT_JOB_TYPES`) so they are never throttled by `FANOUT_MAX_CONCURRENT_PER_SUBJECT = 2`:

1. `watch_plate_segmentation` — converts a raw user-uploaded watch photo into a canonical, transparent RGBA watch plate PNG.
2. `watch_render` — renders the plated watch onto a posed avatar's wrist (default pose `wrist_show`) and validates identity + non-wrist preservation + wrist presence.

### Module Docstring & Job Contracts

```text
watch_plate_segmentation payload:
    user_ref          : str   (REQUIRED; must match `auth_<uid>`)
    avatar_id         : str   (REQUIRED; owning avatar scope)
    subject_id        : str   (optional)
    watch_id          : str   (REQUIRED; stable client/db identifier, e.g. `w_<uuid>`)
    source_image_uri  : str   (REQUIRED; worker-downloadable watch photo URL or r2:// URI)
    watch_style_id    : str   (optional; catalog taxonomy hint from watch_styles.py, e.g. "diver_steel" | "custom_upload")
    case_mm           : float (optional; real-world dial diameter in mm, clamped 26.0..52.0, default 40.0)
    outputs           : dict  (optional; override `{ watch_plate_uri: "watch_assets/<user_ref>/<watch_id>/plate.png" }`)

watch_plate_segmentation result:
    {
      "status": "complete" | "failed",
      "stage": "complete" | "failed",
      "render_uri": "<watch_plate_uri>" | None,
      "result": {
        "avatar_id": str,
        "watch_id": str,
        "watch_plate": {
          "watch_plate_uri": str,
          "width_px": int,
          "height_px": int,
          "fg_coverage": float,
          "dial_aspect_ratio": float,
          "method": "birefnet_watch_plate_v1"
        }
      },
      "error": None | "WATCH_SEGMENT_AUTH_REQUIRED" | "WATCH_SEGMENT_MISSING_AVATAR_ID"
                    | "WATCH_SEGMENT_MISSING_WATCH_ID" | "WATCH_SEGMENT_MISSING_SOURCE_IMAGE"
                    | "WATCH_SEGMENT_SOURCE_UNREADABLE" | "WATCH_SEGMENT_LOW_QUALITY"
                    | "WATCH_SEGMENTATION_FAILED"
    }

watch_render payload:
    user_ref          : str   (REQUIRED; must match `auth_<uid>`)
    avatar_id         : str   (REQUIRED)
    subject_id        : str   (optional)
    watch_id          : str   (REQUIRED)
    watch_plate_uri   : str   (REQUIRED; plated RGBA watch PNG URI)
    base_avatar_uri   : str   (REQUIRED; posed avatar PNG URI, typically `captures/<subj>/poses/wrist_show/avatar_pose.png`)
    pose_id           : str   (optional; default `"wrist_show"`, normalized via `poses.normalize_pose_id`)
    wrist             : str   (optional; `"left"` | `"right"`, default `"left"`)
    watch_style_id    : str   (optional; resolved via `watch_styles.resolve_watch_style`)
    case_mm           : float (optional; default 40.0, scales prompt proportion hint)
    seam_check        : bool  (optional; default True)
    seed              : int   (optional; default 42)

watch_render result:
    {
      "status": "complete" | "failed",
      "stage": "complete" | "failed_seam_check" | "failed",
      "render_uri": "<watch_render_uri>" | None,
      "inter_pass_qa": { "watch_seam": { "pass": bool, "checks": [...] } },
      "result": {
        "watch_render_uri": str,
        "watch_layer_uri": str | None,
        "watch_plate_uri": str,
        "seam_check": bool,
        "attempts": int,
        "render_mode": "qwen_multiref_edit",
        "watch_id": str,
        "pose_id": str,
        "wrist": "left" | "right",
        "user_ref": str
      },
      "error": None | "WATCH_RENDER_AUTH_REQUIRED" | "WATCH_RENDER_MISSING_AVATAR_ID"
                    | "WATCH_RENDER_MISSING_WATCH_ID" | "WATCH_RENDER_MISSING_PLATE"
                    | "WATCH_RENDER_MISSING_BASE_AVATAR" | "WATCH_RENDER_UNKNOWN_POSE"
                    | "WATCH_RENDER_UNKNOWN_STYLE" | "WATCH_RENDER_BASE_UNREADABLE"
                    | "WATCH_RENDER_PLATE_UNREADABLE" | "WATCH_RENDER_GENERATION_FAILED"
                    | "WATCH_SEAM_CHECK_FAILED"
    }
```

### Hard Privacy Gate

Reuse `is_auth_user_ref(user_ref)` verbatim from `approach2_worker/hair_render.py` (`s.startswith("auth_") and len(s) > len("auth_")`). Both `run_watch_plate_segmentation` and `run_watch_render` check this as their very first operation and return `status: "failed"` with `WATCH_SEGMENT_AUTH_REQUIRED` / `WATCH_RENDER_AUTH_REQUIRED` before touching storage or models.

### Watch Catalog Resolver (`approach2_worker/watch_styles.py`)

Mirroring `approach2_worker/hair_styles.py`, bundle a lightweight zero-ML snapshot of watch taxonomy presets (`WATCH_STYLES: Dict[str, Dict[str, Any]]`) matching an app-side catalog JSON (`features/watches/watch_catalog.json`, with unit-test parity assertions):
- Supported archetypes: `custom_upload` (default for user watch photos with no preset), `dress_leather`, `diver_steel`, `chronograph_metal`, `field_nato`, `pilot_leather`, `minimalist_mesh`, `gold_bracelet`, `smartwatch_silicone`.
- Each entry carries `{id, name, case_profile, strap_material, prompt_hint}` (e.g., `diver_steel` reinforces unidirectional rotating bezel + brushed steel links; `dress_leather` reinforces slim case profile tucked cleanly at cuff).
- `resolve_watch_style(style_id: str) -> Optional[Dict[str, Any]]` returns `None` for unknown non-empty IDs so invalid inputs fail cleanly with `WATCH_RENDER_UNKNOWN_STYLE` / HTTP `422`.

### Handler 1: `run_watch_plate_segmentation(worker, job_id, payload)`

1. Validate `user_ref` (`is_auth_user_ref`), `avatar_id`, `watch_id`, `source_image_uri`.
2. Emit stage `"cutout"` via `worker._emit_job_stage(job_id, "cutout")`.
3. Download EXIF-normalized RGB/RGBA via `_load_image_rgb` (same helper contract as `hair_render.py`); fail with `WATCH_SEGMENT_SOURCE_UNREADABLE` if image is `<= 64×64`.
4. Run existing `PerceptionSuite` BiRefNet foreground segmentation (`worker.perception.segment_foreground(rgb)` or `analyze_person` matte extractor — zero new model weights):
   - Extract foreground mask `matte > 0.5`; apply morphological closing (3 px kernel) to seal dark-dial / black-strap holes and light-glare reflections inside the bezel without eroding lugs.
   - Compute foreground coverage (`fg_coverage = fg.mean()`); reject degenerate inputs (`< 0.015` or `> 0.97` full-frame background failure) with `WATCH_SEGMENT_LOW_QUALITY`.
   - Tight-crop to foreground bbox with 6% transparent padding so the lug tips and crown are never clipped.
   - Resize into the Qwen reference sweet band (`WATCH_PLATE_MIN_DIM = 768`, `WATCH_PLATE_MAX_DIM = 1024`, LANCZOS upscale / BILINEAR downscale, matching `HEAD_PLATE_MIN_HEIGHT`/`HEAD_PLATE_MAX_HEIGHT` in `hair_render.py`).
5. Upload transparent RGBA PNG via `worker._save_and_upload_png_at_path(plate_rgba, job_id, "watch_plate.png", remote_path)`.
6. Return `{status: "complete", stage: "complete", render_uri: plate_uri, result: {..., watch_plate: {...}}, error: None}`.

### Handler 2: `run_watch_render(worker, job_id, payload)`

1. Validate `user_ref`, `avatar_id`, `watch_id`, `watch_plate_uri`, `base_avatar_uri`, `pose_id` (via `poses.get_pose_spec`), `wrist` (`"left"` or `"right"`), and optional `watch_style_id` (via `watch_styles.resolve_watch_style`).
2. Download `base_avatar_rgb` and `watch_plate_rgba`; flatten `watch_plate_rgba` onto clean studio white `(255, 255, 255)` for Qwen's 3-channel VAE input while retaining the original alpha mask for diagnostics and optional layer extraction.
3. Run `perc_base = worker.perception.analyze_person(base_avatar_rgb)` to locate DWPose keypoints (`left_wrist` / `right_wrist`, `left_elbow` / `right_elbow`) and SegFormer clothing/arm classes (used to detect sleeve coverage and compute the QA wrist ROI + cuff-collar band).
4. Emit stage `"rendering"` via `worker._emit_job_stage(job_id, "rendering")`.
5. Call Track-1 Qwen-Image-Edit-2511 via `worker.track1_qwen._run_multiref_edit([Image.fromarray(base_avatar_rgb), Image.fromarray(watch_plate_rgb)], prompt, seed=seed, width=..., height=...)`:
   - **Multi-ref conditioning (`ref_mode="multi"`, 2 refs):** Unlike `head_render` (which dropped exemplar celebrity photos and uses `ref_mode="single"`), `watch_render` MUST condition on **2 images**: Picture 1 = the user's posed avatar (`base_avatar_uri`), Picture 2 = the user's own segmented watch plate (`watch_plate_uri`).
   - **Mandatory quantization constraint (documented from `hair_render.py` & `worker.py`):** Explicitly set `debug_flags` with `quant_mode = "int8"` and `lightning_scheduler = True` (unless overridden in `prev_flags`). Plain NF4 produces full-frame Van-Gogh mosaic corruption on both posed full-body and headshot-scale edits (v104 evidence `runpod-logs 20261226_033145`, POSE_TRACK1 attempt 34b); `int8` + BF16 sensitive skip-modules + Lightning 8-step requires the **48GB fleet** (A40/L40/RTX A6000) because 24GB RTX 4090 OOMs at ~20.61 GB peak load.
   - **Prompt construction (`_watch_prompt`):**
     - Instructs Qwen to place the exact timepiece from Picture 2 onto the person's `{wrist}` wrist from Picture 1, wrapping the strap/bracelet anatomically around the wrist circumference with realistic contact shadow, natural metallic/glass reflections matching Picture 1's studio lighting, and realistic case diameter (`~{case_mm}mm`, ~55–75% of wrist width).
     - Locks face, hair, clothing, pose, hands/fingers, other wrist, camera framing, and `#EEF0F3` backdrop pixel-identical to Picture 1.
     - Appends sleeve-handling clause if SegFormer detects sleeve pixels within 0.04 × `body_height_px` of the target wrist keypoint (see section (i)).
6. Run `_run_wrist_seam_check(worker.track1_qwen, base_avatar_rgb, out, perc_base, wrist=wrist)` when `seam_check=True`.

### QA Gate: `_run_wrist_seam_check` (Concrete Thresholds + One-Retry Rule)

Analogous to `_run_seam_check` in `approach2_worker/hair_render.py` (which enforces ArcFace ≥ 0.35 + masked neckband mean `|ΔRGB|` ≤ 0.16), the watch seam gate combines four deterministic checks:

| Check Name | Measurement | Threshold | Rationale |
|---|---|---|---|
| `identity_arcface` | ArcFace cosine between `base_avatar_rgb` and `out` face crops | `>= 0.65` (`WATCH_SEAM_MIN_IDENTITY_COSINE`, or `pose_spec.arcface_min_cosine` if lower on a yaw pose, floored at `0.45`) | Tighter than hair's `0.35` because wrist rendering must never alter the face or hairstyle |
| `wrist_cuff_continuity` | Mean `\|ΔRGB\| / 255` over an annular band (`1.0×R` to `1.8×R` around the target wrist keypoint, masked to base foreground pixels) | `<= 0.14` (`WATCH_SEAM_MAX_CUFF_DELTA_MEAN`) | Direct analog to `SEAM_MAX_NECKDELTA_MEAN = 0.16`; catches forearm warping, cuff tearing, or haloing while ignoring background brightness drift (v103 lesson) |
| `non_wrist_body_preservation` | Mean `\|ΔRGB\| / 255` over all foreground body pixels *outside* `1.8×R` of the target wrist keypoint | `<= 0.08` (`WATCH_SEAM_MAX_BODY_DELTA_MEAN`) | Catches full-frame NF4 mosaic corruption, outfit recoloring, or accidental camera zoom |
| `wrist_roi_presence` | Mean `\|ΔRGB\| / 255` *inside* the inner wrist ROI (`<= 1.0×R` centered on target wrist keypoint, foreground-masked) | `>= 0.04` (`WATCH_MIN_WRIST_ROI_DELTA`) | Prevents silent no-op passes where Qwen ignores Picture 2 and returns an unchanged bare wrist |

*Radius definition:* `R = max(24, int(round(0.055 * body_height_px)))` (falls back to `0.045 * image_h` if `body_height_px` unavailable), centered on DWPose `left_wrist` or `right_wrist` (shifted 15% toward the matching elbow keypoint so the circle centers on the watch-wearing wrist bone rather than the palm).

*One-retry rule (mirrors `hair_render.py` v107):*
- On initial gate failure, retry **once** with `retry_seed = seed + WATCH_RENDER_SEAM_RETRY_SEED_OFFSET` (`137`) and an explicit framing + wrist-anchor lock suffix:
  - If failure was `wrist_roi_presence < 0.04`, append emphasis that the watch from Picture 2 MUST be clearly visible and worn snugly around the `{wrist}` wrist.
  - If failure was `wrist_cuff_continuity`, `non_wrist_body_preservation`, or `identity_arcface`, append strict pixel-identity framing lock (same camera scale, face, clothing, and sleeve cuff unchanged).
- If attempt 2 passes, ship attempt 2 (`attempts = 2`).
- If attempt 2 still fails, keep whichever attempt had the tighter `wrist_cuff_continuity` + `non_wrist_body_preservation` score for operator diagnostics, upload the rejected image ONLY to `jobs/{job_id}/watch_seam_failed_{watch_id}_{wrist}.png` (never under `watch_assets/`), and return:
  - `status: "failed"`, `stage: "failed_seam_check"`, `render_uri: None`, `error: "WATCH_SEAM_CHECK_FAILED"`, `inter_pass_qa: {"watch_seam": seam}`, and full `seam_vector` + `quant_mode` + `failed_render_uri` in `result`.

---

## (b) Watch Asset Pipeline & R2 Storage Convention

### End-to-End Asset Lifecycle

```
User Watch Photo (camera / library)
  │  Client upload (auth-scoped R2 presigned PUT)
  ▼
captures/auth_<uid>/watch_raw_<watch_id>.jpg
  │  POST /v2/avatar/{avatar_id}/watches/plate  →  job_type = watch_plate_segmentation
  ▼
watch_assets/auth_<uid>/<watch_id>/plate.png    (clean transparent RGBA PNG, 768–1024px)
  │  POST /v2/avatar/{avatar_id}/watches/render →  job_type = watch_render (base = wrist_show avatar)
  ▼
watch_assets/auth_<uid>/<watch_id>@<pose_id>_<wrist>.png          (full posed render with watch)
watch_assets/auth_<uid>/<watch_id>@<pose_id>_<wrist>_layer.png    (optional full-frame RGBA wrist cutout layer)
```

### Plated Watch Asset Specification (`plate.png`)
- **Format:** 8-bit RGBA PNG (`mode="RGBA"`), unpremultiplied alpha, sRGB color space.
- **Background:** 100% transparent (`alpha = 0`) outside the BiRefNet-refined watch silhouette, with a 1–2 px anti-aliased edge feather.
- **Orientation:** If the watch strap is captured horizontally (`width > 1.35 * height`), optionally normalize strap axis to vertical (12-o'clock top) using major-axis PCA of the foreground matte, recording `rotated_deg` in `result.watch_plate` metadata; leave square/vertical shots unrotated so dial markings are never accidentally inverted.
- **Resolution:** Longer edge normalized to `[768, 1024]` px to match Qwen's reference latent sweet spot.

### Optional Client-Composable Wrist Layer (`_layer.png`)
To support instant client-side toggling of a watch on/off over a posed avatar without re-invoking the GPU, `run_watch_render` computes a feathered wrist-region RGBA delta cutout around the target wrist ROI (`1.4×R` radial soft mask × foreground matte, alpha-boosted where `|out - base| > 10/255`) and uploads it to `watch_assets/{safe_user}/{safe_watch}@{safe_pose}_{wrist}_layer.png`. The full rendered posed image (`watch_render_uri`) remains the canonical high-fidelity artifact (matching `hair_render.py`'s `head_plate_uri` + optional `composite_uri` pair), while `watch_layer_uri` enables instant z-order layering in `AvatarLayerAsset`.

### R2 Storage Path Convention & GC Protection

All watch artifacts live strictly under an authenticated `auth_<uid>` prefix (never anonymous/shared paths), mirroring `hair_plates/{user_ref}/{style}@{color}.png`:

| Artifact | Canonical R2 Key |
|---|---|
| Raw uploaded watch photo | `captures/auth_<uid>/watch_raw_<watch_id>.jpg` |
| Plated transparent watch PNG | `watch_assets/auth_<uid>/<watch_id>/plate.png` |
| Rendered avatar + watch | `watch_assets/auth_<uid>/<watch_id>@<pose_id>_<wrist>.png` |
| Optional RGBA wrist layer | `watch_assets/auth_<uid>/<watch_id>@<pose_id>_<wrist>_layer.png` |
| Seam-fail diagnostic (ephemeral) | `jobs/<job_id>/watch_seam_failed_<watch_id>_<wrist>.png` |

**Storage GC update (`approach2_engine/storage_gc.py`):**
- Expand `PROTECTED_PREFIXES` from `("worker/", "hair_plates/", "plates/")` to `("worker/", "hair_plates/", "plates/", "watch_assets/")`.
- Extend `_is_protected_orphan_path(path)` to return `True` for `clean.startswith("captures/auth_") and "/watch_raw_" in clean` (exact mirror of `/hair_headshot_`).

### Cache Marker Row Convention

Mirror `_upsert_hair_cache_marker` in `approach2_worker/hair_render.py` (best-effort, never fails the job, test-injectable via `worker.supa.record_marker(key, uri)`):
- Deterministic marker key: `watch_{user_ref}_{watch_id}_{pose_id}_{wrist}` truncated to 80 characters.
- Persisted via best-effort REST upsert into `public.user_watch_assets` (see section (d)) keyed on `(user_ref, watch_id, pose_id, wrist)` — avoiding the production schema mismatch encountered in `hairSegmentation.ts` where `profiles.avatar_id` did not exist as a primary key — while ALSO supporting direct R2 existence probing via `requestR2SignedUrl({ key: "watch_assets/auth_<uid>/<watch_id>@<pose_id>_<wrist>.png", method: "GET", checkExists: true })` so client hydration never breaks even if a marker upsert is missed.

---

## (c) Pose Integration (`approach2_worker/poses.py`)

Add a new wrist-forward pose to `POSE_CATALOG` in `approach2_worker/poses.py`:

### Working Pose ID & Catalog Entry

- **Working `pose_id`:** `"wrist_show"`
- **Label:** `"Wrist Show"`
- **Rollout tag:** `"P2"` (active: `True`, `is_neutral: False`)
- **Storage path:** Uses the existing canonical helper `pose_avatar_storage_path(subject_id, "wrist_show")` → `captures/<subjectId>/poses/wrist_show/avatar_pose.png`, and `pose_layer_storage_path(subject_id, "wrist_show", garment_id, z_index, slot)` for any pose-scoped garment layers.

```python
    "wrist_show": PoseSpec(
        pose_id="wrist_show",
        label="Wrist Show",
        description="Frontal standing pose with one forearm bent forward across the mid-torso so the outer wrist is clearly displayed toward the camera.",
        active=True,
        is_neutral=False,
        rollout="P2",
        arcface_min_cosine=POSE_FRONTAL_MIN_ARCFACE,
        prompt_template=(
            "Reposition the person from Picture 1 into a natural frontal standing pose that showcases the wrist: "
            "raise the LEFT forearm gently across the lower chest / upper waist with the elbow bent ~90 degrees "
            "and the outer wrist and back of the hand angled cleanly toward the camera so the wrist area is fully "
            "visible, unobstructed, and in sharp focus; relax the fingers naturally without clenching a fist. "
            "Keep the right arm relaxed naturally at the side and both feet planted shoulder-width apart "
            "(do NOT cross the ankles). Face the camera squarely with the same head orientation and expression. "
            "If wearing long sleeves, pull the left sleeve cuff slightly back by ~2 cm just above the wrist bone "
            "so the wrist is clearly exposed without altering the garment fabric, color, or fit. "
            "If a watch is already worn on the wrist, keep the watch clearly visible and completely unchanged. "
            "Preserve the EXACT clothing worn in Picture 1 (same t-shirt/top and pants, same colors) and the same face. "
            + _POSE_PROMPT_GUARDRAILS
        ),
    ),
```

*(Note on right-wrist wearers: when `wrist == "right"` is requested on a `watch_render` job, either the user reuses `hand_on_hip` / `neutral_standing` if the right wrist is exposed, or `wrist_show` can be horizontally mirrored at inference/preview time or paired with a future `wrist_show_right` pose if right-wrist adoption justifies a second pose slot. For v1, `wrist_show` standardizes on left-wrist display—covering ~85–90% of watch wearers—while `watch_render` still accepts `wrist="right"` against any pose where `right_wrist` is detected and unoccluded.)*

### Justification of `arcface_min_cosine = 0.65`

- `approach2_worker/poses.py` defines two empirically calibrated thresholds:
  - `POSE_FRONTAL_MIN_ARCFACE = 0.65` — used by `neutral_standing` and `hand_on_hip` (frontal head orientation).
  - `POSE_YAW_MIN_ARCFACE = 0.45` — used by `three_quarter_turn` (~30° head/body yaw, where 5× A100 evidence showed identity-preserving yaw renders score `0.43–0.50`).
- In `wrist_show`, the torso and head remain **frontal** facing the camera; only the forearm lifts across the mid-torso, well below the chin/jawline. Therefore `POSE_FRONTAL_MIN_ARCFACE = 0.65` is the right threshold: it enforces strict frontal facial identity matching `hand_on_hip` without causing yaw-related false rejections.
- Existing pose QA constants apply unchanged: `POSE_BODY_HEIGHT_TOLERANCE_PCT = 0.02`, `POSE_MIN_DISTINCTNESS_DIFF = 8.0`, `POSE_MAX_SEED_RETRIES = 2`, `POSE_RETRY_SEED_OFFSET = 17`.

### Fan-Out Isolation Policy

Unlike `three_quarter_turn` and `hand_on_hip` (which are auto-enqueued during P1 outfit fan-out), `wrist_show` SHOULD be **on-demand (lazy)** by default — triggered only when the user opens Watches and taps "Preview on my wrist" (via existing `POST /v2/avatar/{avatar_id}/poses/wrist_show`). To enforce this cleanly in `poses.py`, split `get_active_non_neutral_poses()` or filter auto-fanout to `spec.rollout == "P1"` so adding `wrist_show` (`rollout="P2"`) never inflates onboarding GPU spend for users who never touch Watches.

---

## (d) Supabase Migration

New additive-only migration file: `supabase/migrations/20261230190000_watch_job_types.sql`.

Mirrors `supabase/migrations/20261225151000_hair_job_types.sql` (exact drop/re-add `approach2_jobs_job_type_check` pattern with the complete cumulative enum list) and `supabase/migrations/20261205140000_approach2_pose_fanout_job_types.sql` (payload lookup index), plus an additive watch-asset cache/metadata table with auth-scoped RLS matching `20261226143000_privacy_scoping.sql`.

*(Pose persistence note: neither `approach2_jobs` nor `approach2_outfits.pose_id` uses a Postgres `ENUM` or `CHECK` constraint on `pose_id` — `20261207071500_outfits_add_accessories_pose_id.sql` defines `pose_id text not null default 'neutral_standing'`. Therefore `'wrist_show'` works immediately in `approach2_outfits` and `approach2_jobs.payload->>'pose_id'` with zero enum migration; the check constraint below explicitly permits `wrist_show` in `user_watch_assets`.)*

```sql
-- Watches v1 (2026-12-30): expand approach2_jobs job_type enum with the two
-- engine watch handlers:
--   watch_plate_segmentation — user watch photo -> clean transparent RGBA plate
--   watch_render             — plated watch onto posed avatar wrist (Track-1 edit)
-- Additive-only, exact pattern of 20261225151000_hair_job_types.sql.

alter table public.approach2_jobs
  drop constraint if exists approach2_jobs_job_type_check;

alter table public.approach2_jobs
  add constraint approach2_jobs_job_type_check
  check (
    job_type in (
      'measure',
      'avatar',
      'avatar_pose',
      'garment_digitize',
      'garment_pose_render',
      'outfit_render',
      'vlm_audit',
      'avatar_plate_segmentation',
      'head_render',
      'watch_plate_segmentation',
      'watch_render'
    )
  );

-- Fast idempotent admission lookup for active watch jobs (mirrors idx_approach2_jobs_pose_lookup)
create index if not exists idx_approach2_jobs_watch_lookup
  on public.approach2_jobs (
    job_type,
    status,
    (payload->>'user_ref'),
    (payload->>'watch_id'),
    (payload->>'pose_id'),
    (payload->>'wrist')
  )
  where job_type in ('watch_plate_segmentation', 'watch_render');

-- Additive cache/metadata table for plated watch assets and pose-scoped watch renders
create table if not exists public.user_watch_assets (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade,
  user_ref text not null check (user_ref like 'auth_%'),
  watch_id text not null,
  avatar_id text,
  pose_id text not null default 'wrist_show',
  wrist text not null default 'left' check (wrist in ('left', 'right')),
  watch_style_id text not null default 'custom_upload',
  case_mm numeric(4,1) not null default 40.0,
  source_image_uri text,
  watch_plate_uri text,
  watch_render_uri text,
  watch_layer_uri text,
  cache_marker_key text unique,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create unique index if not exists idx_user_watch_assets_unique_render
  on public.user_watch_assets (user_ref, watch_id, pose_id, wrist);

alter table public.user_watch_assets enable row level security;

create policy "Users manage own watch assets"
  on public.user_watch_assets
  for all
  using (auth.uid() = user_id)
  with check (auth.uid() = user_id);
```

---

## (e) Engine Admission Endpoints + `approach2_engine/models.py` Schemas

### Pydantic v2 Schemas (`approach2_engine/models.py`)

Add `'watch'` to `GarmentSlot` (see section (g) for slot rationale), and append a new `# --- Watches v1 ---` section directly below `HeadRenderAdmission`:

```python
WatchWristSide = Literal["left", "right"]


class WatchPlateSegmentationRequest(BaseModel):
    """POST /v2/avatar/{avatar_id}/watches/plate body (watchSegmentation.ts contract)."""

    user_ref: str = ""
    avatar_id: str = ""
    subject_id: Optional[str] = None
    watch_id: str
    source_image_uri: str
    watch_style_id: Optional[str] = "custom_upload"
    case_mm: float = Field(default=40.0, ge=26.0, le=52.0)
    outputs: Optional[Dict[str, Any]] = None


class WatchPlateSegmentationAdmission(BaseModel):
    avatar_id: str
    watch_id: str
    job_id: str
    status: str = "pending"
    estimated_sec: int = 90


class WatchRenderRequest(BaseModel):
    """POST /v2/avatar/{avatar_id}/watches/render body (watchJobs.ts contract)."""

    user_ref: str = ""
    avatar_id: str = ""
    subject_id: Optional[str] = None
    watch_id: str
    watch_plate_uri: str
    base_avatar_uri: str
    pose_id: str = "wrist_show"
    wrist: WatchWristSide = "left"
    watch_style_id: Optional[str] = "custom_upload"
    case_mm: float = Field(default=40.0, ge=26.0, le=52.0)
    seam_check: bool = True
    seed: int = 42


class WatchRenderAdmission(BaseModel):
    avatar_id: str
    watch_id: str
    pose_id: str
    wrist: WatchWristSide
    job_id: str
    status: str = "pending"
    estimated_sec: int = 90
```

### FastAPI Routes (`approach2_engine/app.py`, Section 11)

Directly below Section `10) Hair v1.2` (`post_avatar_plates` + `post_avatar_head`), add two routes reusing the same `_is_auth_user_ref` helper, guard matrix, staleness requeue, R2 head-object fallback, and `autoscaler.nudge()`:

1. **`POST /v2/avatar/{avatar_id}/watches/plate` → `WatchPlateSegmentationAdmission`**
   - `400` if `avatar_id` is blank.
   - `403` if `not _is_auth_user_ref(user_ref)` with detail `"WATCH_SEGMENT_AUTH_REQUIRED: user_ref must start with 'auth_'"`.
   - `422` if `watch_id` or `source_image_uri` is blank, or if `watch_style_id` is provided and not found via `approach2_worker.watch_styles.resolve_watch_style`.
   - **Idempotent admission (D3 pattern):** call `store.find_active_watch_plate_job(user_ref=user_ref, watch_id=watch_id)`. If a `pending`/`running` row exists: if `pending` and `compute_pipeline_staleness_sec([existing], None, now=time.time()) >= autoscaler._pipeline_stall_kill_sec()`, refresh `stage="queued"`; call `autoscaler.nudge()` and return the existing `job_id`.
   - Otherwise `store.enqueue_job(job_type="watch_plate_segmentation", payload={...})` with default output `watch_assets/{user_ref}/{watch_id}/plate.png`, call `autoscaler.nudge()`, return `WatchPlateSegmentationAdmission(..., estimated_sec=90)`.

2. **`POST /v2/avatar/{avatar_id}/watches/render` → `WatchRenderAdmission`**
   - `400` if `avatar_id` is blank.
   - `403` if `not _is_auth_user_ref(user_ref)` with detail `"WATCH_RENDER_AUTH_REQUIRED: user_ref must start with 'auth_'"`.
   - `422` if `watch_id`, `watch_plate_uri`, or `base_avatar_uri` is blank; if `poses.get_pose_spec(req.pose_id)` is `None`; or if `watch_style_id` is unknown.
   - **Idempotent admission (D3 pattern):** call `store.find_active_watch_render_job(user_ref=user_ref, avatar_id=aid, watch_id=req.watch_id, pose_id=norm_pose, wrist=req.wrist)`. Reuse active job with staleness touch + `autoscaler.nudge()`.
   - **R2 live-object fallback (mirrors `post_avatar_head` lines 1047–1058):** when `store.r2_connected` is true, check `store.r2.head_object` on `watch_plate_uri` and `base_avatar_uri`; if missing, substitute canonical R2 keys `watch_assets/{user_ref}/{watch_id}/plate.png` and `pose_avatar_storage_path(subject_id, norm_pose)` when present in R2.
   - Enqueue `job_type="watch_render"`, call `autoscaler.nudge()`, return `WatchRenderAdmission(..., estimated_sec=90)`.

### Storage Idempotency Helpers (`approach2_engine/storage.py`)

Add two methods alongside `find_active_plate_segmentation_job` and `find_active_head_render_job` (~line 1190):
- `find_active_watch_plate_job(user_ref, watch_id)` — queries `job_type=eq.watch_plate_segmentation`, `status=in.(pending,running)`, `payload->>user_ref`, `payload->>watch_id`, ordered by `created_at.desc`.
- `find_active_watch_render_job(user_ref, avatar_id, watch_id, pose_id, wrist)` — queries `job_type=eq.watch_render`, `status=in.(pending,running)`, plus the 5 payload keys, ordered by `created_at.desc`.

---

## (f) `approach2_worker/worker.py` Dispatch Wiring

1. Import `watch_render` alongside `hair_render` at the top of `approach2_worker/worker.py`.
2. In `process_job`, immediately after the `head_render` dispatch block (~line 1617):

```python
        # Watches v1: watch_plate_segmentation + watch_render.
        # Handlers live in watch_render.py (mirrors hair_render.py contract).
        if job_type == "watch_plate_segmentation":
            return watch_render.run_watch_plate_segmentation(
                self, job_id, dict(payload or {})
            )

        if job_type == "watch_render":
            return watch_render.run_watch_render(self, job_id, dict(payload or {}))
```

3. **Mosaic-free Track-1 steering:** Consistent with `hair_render.py`, `watch_render._run_edit_attempt` sets `quant_mode="int8"` and `lightning_scheduler=True` inside `worker.track1_qwen.debug_flags` (restoring `prev_flags` in `finally`). Additionally, extend the pose-steering guard at `worker.py` line 607 (`if job_type in ("avatar_pose", "garment_pose_render", "watch_render"):`) so `APPROACH2_QWEN_PRECISION` is guaranteed `int8` before `track1_qwen` lazy-loads on a fresh pod.

---

## (g) App-Side Enum, Type, Service & Renderer Touchpoints

### Slot Decision: First-Class `'watch'` Slot vs. Overloading `'accessories'`

**Decision:** Add `'watch'` as a first-class member of `GarmentSlot` with `z_index = 45` (strictly above `outerwear: 30` and `accessories: 40`), rather than riding `'accessories'`.

**Justification:**
1. **No slot collision with P4 accessories:** A user wearing sunglasses or a bag (`slot: 'accessories', z_index: 40`) must be able to layer a watch simultaneously without clobbering the `'accessories'` slot in `AvatarLayerAsset` maps.
2. **Deterministic z-order above sleeves & accessories:** Placing `watch` at `z_index = 45` guarantees the wrist layer renders above `inner_top (20)`, `mid_layer (25)`, `outerwear (30)`, and generic `accessories (40)`.
3. **Type-safe layer hydration:** `parseAvatarLayersPayload` in `lib/approach2/pipeline.ts` silently falls back unknown slots to `'inner_top'`. Adding `'watch'` to `VALID_SLOTS` and `GarmentSlot` guarantees clean parsing and sorting.
4. **Zero impact on onboarding S3 chips or garment fit math:** `UiGarmentSlot` in `app/staged/types.ts` stays unchanged (watches live in their own Watches surface, just like Hairstyles), and `computeOfflineFitPreview` in `lib/approach2/pipeline.ts` skips circumference ease checks for `'watch'` alongside `'shoes'` and `'accessories'`.

### Exact Type & Z-Order Updates

- **`app/staged/types.ts`:**
  - `export type PoseId = 'neutral_standing' | 'three_quarter_turn' | 'hand_on_hip' | 'wrist_show';`
  - Append `{ poseId: 'wrist_show', label: 'Wrist Show', isNeutral: false }` to `P1_POSE_CATALOG` (preserving existing order so index 0 stays `neutral_standing`).
  - Add `watch: 45` to `SLOT_Z_INDEX`.
- **`lib/approach2/types.ts`:**
  - Add `| 'watch'` to `GarmentSlot`.
  - Add optional metadata fields on `AvatarLayerAsset`: `wrist?: 'left' | 'right'`, `watchId?: string` (keeping `poseId` and `variant: 'plain' | 'context'`).
- **`lib/approach2/fixtures.ts`:**
  - Add `watch: 45` to `DEFAULT_SLOT_Z_INDEX`.
- **`lib/approach2/pipeline.ts`:**
  - Add `'watch'` to `VALID_SLOTS`.
  - In `computeOfflineFitPreview`: exclude `layer.slot === 'watch'` from `isTorso` and skip chest/waist circumference math alongside `shoes` and `accessories`.
  - **Canonical z-order stack (bottom → top):**
    `base posed avatar (0)` → `shoes (5)` → `bottom (10)` → `legwear (12)` → `base_layer (15)` → `inner_top / one_piece (20)` → `mid_layer (25)` → `outerwear (30)` → `accessories (40)` → **`watch (45)`** *(head plate remains independent above the neck split line)*.

### App Service Modules (Mirroring `app/staged/services/hair*.ts`)

| Hair Service (Existing) | Watch Service (New) | Responsibility |
|---|---|---|
| `app/staged/services/hairSegmentation.ts` | `app/staged/services/watchSegmentation.ts` | Upload raw watch photo to `captures/auth_<uid>/watch_raw_<watch_id>.jpg`; enqueue `watch_plate_segmentation` via `POST /v2/avatar/{id}/watches/plate` with Supabase `enqueueJob` fallback; poll via `pollEngineOrSupabaseJob`; probe existing R2 plate via `requestR2SignedUrl({ checkExists: true })` |
| `app/staged/services/hairJobs.ts` | `app/staged/services/watchJobs.ts` | `WATCH_RENDER_JOB_TYPE = 'watch_render'`, `AUTH_REQUIRED_FOR_WATCH_RENDER`, `enqueueWatchRenderJob`, `pollWatchRenderJob`, `renderWatchWithSeamFallback` (one auto-retry on `WATCH_SEAM_CHECK_FAILED`; never replaces previous avatar on failure) |
| `app/staged/services/hairApplyFlow.ts` | `app/staged/services/watchApplyFlow.ts` | Single-tap Apply orchestration: ensure `wrist_show` avatar pose exists (`POST /v2/avatar/{id}/poses/wrist_show` if missing), ensure watch plate exists, check cache (`user_watch_assets` / R2 probe), enqueue one `watch_render` job. **Outfit invariant:** never triggers `outfit_render` or invalidates existing outfit renders |
| `app/staged/services/hairCardHydration.ts` | `app/staged/services/watchCardHydration.ts` | Completed-only AsyncStorage cache (`@ai_wardrobe_watch_card_cache_v1`), R2 presigned GET hydration, `reconcileQueuedWatchCard` using `STALE_QUEUED_CARD_MS = 2h` so stale `queued:<jobId>` markers revert cleanly |
| `app/staged/services/hairRenderGate.ts` | `app/staged/services/watchRenderGate.ts` | **No automatic GPU triggers** on screen open or scroll; explicit user tap ("Try on wrist" / "Generate watch preview") required; hard `auth_` check; session-scoped concurrent tap dedupe |

### Interactive vs. Fan-Out Execution Model

- **`watch_plate_segmentation` and `watch_render` are strictly interactive.** They are NOT enrolled in the engine's `GET /v2/jobs` background pose fan-out chain (`FANOUT_JOB_TYPES = {"avatar_pose", "garment_pose_render"}`).
- When a user initiates their first watch preview, `watchApplyFlow.ts` lazily checks whether `wrist_show` exists on `GET /v2/avatar/{avatar_id}/poses`; if absent, it explicitly enqueues ONE `avatar_pose` job via `POST /v2/avatar/{avatar_id}/poses/wrist_show` before dispatching `watch_render`. Subsequent watches for the same user reuse the cached `wrist_show` avatar pose immediately (`cache_hit: true`).

---

## (h) GPU Cost Estimate & Autoscaler Ladder

All routing complies 100% with `spec.md` and `approach2_engine/autoscaler.py`:
- **Whitelist only (`GPU_WHITELIST_LABELS`):** `L40`, `A40`, `L4`, `RTX-4090`, `RTX-3090`, `RTX-PRO-4500`, `RTX-A6000`.
- **Hard pod cost cap:** `MAX_POD_COST_USD_HR = $1.00/hr`.
- **A100-80 strictly banned** ($2.09/hr real billing).
- **Fleet cap:** `max_pods = 2`.
- **One-instance burst invariant (`DEFAULT_BURST_WINDOW_SEC = 60.0`):** a single user's tap that queues `watch_plate_segmentation` + `avatar_pose(wrist_show)` + `watch_render` clusters into **1 burst → 1 pod**.
- **All kill fuses unchanged (zero new exemptions):** pipeline-stall watchdog (15 min), blocked-idle fuse (10 min), scale-to-zero (60s queue-empty + 180s last-pod linger), hard heartbeat fuse (120s with 480s `BOOTSTRAP_GRACE_SEC`).

### Autoscaler Routing Changes (`approach2_engine/autoscaler.py`)

```python
WATCH_L40_JOB_TYPES = frozenset({"watch_render"})
MOSAIC_FREE_L40_JOB_TYPES = POSE_L40_JOB_TYPES | HAIR_L40_JOB_TYPES | WATCH_L40_JOB_TYPES
```

| Job Type | GPU Routing | Ladder / Pod Class | Hourly Rate | Why |
|---|---|---|---|---|
| `watch_render` | `MOSAIC_FREE_L40_JOB_TYPES` → `POSE_GPU_LADDER` | Tier 1: **A40 (48GB)** → Tier 2: **L40 (48GB)** → Tier 3: **RTX A6000 (48GB)** | **$0.59 / $0.82 / $0.69 /hr** | Track-1 Qwen `int8` + BF16 skip-modules + Lightning 8-step OOMs on 24GB 4090 (20.61 GB load peak); 48GB class is mosaic-free AND cheaper than 4090 ($0.89/hr) |
| `avatar_pose` (`wrist_show`) | `POSE_L40_JOB_TYPES` → `POSE_GPU_LADDER` | Tier 1: **A40 (48GB)** → Tier 2: **L40 (48GB)** → Tier 3: **RTX A6000 (48GB)** | **$0.59 / $0.82 / $0.69 /hr** | Existing pose routing; runs on the exact same warm 48GB pod as `watch_render` |
| `watch_plate_segmentation` | Standalone: **RTX 4090** (or **L4** / **RTX 3090**); In-burst with `watch_render`: runs on the same **A40/L40** pod | 24GB fallback (`GPU_4090` `$0.89/hr`) or co-scheduled on warm 48GB pod (`$0.59–$0.82/hr`) | **$0.59–$0.89/hr** | BiRefNet-only perception (~4–6s warm); `choose_gpu_for_pending` naturally picks `GPU_A40` whenever `watch_render` is in the same burst, avoiding a 2nd pod |

### Per-Render Cost Breakdown (Warm vs. Cold-Start Amortized)

| Operation | Warm GPU Time | A40 (`$0.59/hr`) | RTX A6000 (`$0.69/hr`) | L40 (`$0.82/hr`) | RTX 4090 (`$0.89/hr`) |
|---|---|---|---|---|---|
| `watch_plate_segmentation` (BiRefNet) | ~5 s | $0.0008 | $0.0010 | $0.0011 | $0.0012 |
| `avatar_pose` (`wrist_show`, one-time) | ~35 s | $0.0057 | $0.0067 | $0.0080 | *N/A (24GB OOM)* |
| `watch_render` (pass 1, Qwen int8 Lightning) | ~28 s | $0.0046 | $0.0054 | $0.0064 | *N/A (24GB OOM)* |
| `watch_render` (with 1 seam retry, worst case) | ~58 s | $0.0095 | $0.0111 | $0.0132 | *N/A (24GB OOM)* |
| **Warm Marginal Total (new watch, cached pose)** | **~33 s** | **$0.0054** | **$0.0063** | **$0.0075** | *N/A* |
| **Cold-Start Burst (5 min boot + 1st watch + 3 min linger = 9.5 min)** | ~570 s | **$0.093** | **$0.109** | **$0.130** | *N/A* |

*Key takeaway:* Every tier stays strictly below `$1.00/hr`, warm watch previews cost **<$0.01/render** on A40/L40/A6000, and even a single-watch cold-start burst with 3-minute linger costs **~$0.09–$0.13**.

---

## (i) Edge Cases & Verification Plan

### Edge Cases & Concrete Mitigations

1. **Dark skin tones & high-glare metallic straps / sapphire crystals:**
   - *Segmentation:* BiRefNet can punch alpha holes inside mirror-bright silver bezels or jet-black PVD straps against dark wood. Apply 3 px morphological closing + largest-connected-component fill inside the dial interior while preserving lug cutouts.
   - *QA Gate:* `wrist_cuff_continuity` measures `|ΔRGB|` over the *annular band outside* the watch case (`1.0×R..1.8×R`), NOT the watch interior, and never applies brightness-threshold skin heuristics that discriminate against darker skin tones; foreground masking uses the BiRefNet alpha matte directly.
   - *Prompt:* Explicitly require preserving the subject's exact skin tone and realistic specular highlights on brushed/polished metal and crystal matching Picture 1's studio lighting.

2. **Stacked bracelets / existing wrist jewelry vs. target watch:**
   - *Risk:* If the user's base avatar already has bracelets or an existing watch on the target wrist, Qwen may fuse the two objects or double-stack straps awkwardly.
   - *Mitigation:* Prompt explicitly instructs Qwen to replace any pre-existing watch on the target `{wrist}` wrist with Picture 2's watch while leaving any bracelets on the *opposite* wrist untouched. If a user wears thin bracelets adjacent to the target wrist, instruct Qwen to let the watch sit cleanly proximal to the wrist bone with natural contact spacing (and accept `wrist_cuff_continuity <= 0.14`).

3. **Both wrists (left vs. right wearers):**
   - `watch_render` accepts `wrist: "left" | "right"` and anchors the QA wrist ROI strictly to DWPose `left_wrist`/`left_elbow` or `right_wrist`/`right_elbow`.
   - If the requested wrist keypoint is missing or low-confidence (occluded behind torso on a given pose), fall back to graceful failure (`WATCH_RENDER_WRIST_NOT_VISIBLE`) so the UI can guide the user to generate/select a pose where that wrist is visible rather than hallucinating a floating watch.
   - `wrist_show` displays the left wrist by default; right-wrist wearers can render on `neutral_standing` or `hand_on_hip` (right arm exposed) in v1, with a clean extension slot for `wrist_show_right` in v2 if telemetry shows >15% right-wrist usage.

4. **Low-light, blurry, or steep-angle user watch photos:**
   - *Pre-check in `watch_plate_segmentation`:* compute mean luminance inside the segmented foreground and Laplacian focus variance. Gently apply bounded highlight-safe gamma/white-balance lift (`gamma in [0.75, 1.0]`) if underexposed (`mean_luma < 55`), and reject unreadable/severely clipped captures (`fg_coverage < 0.015` or `min(crop_w, crop_h) < 96`) with `WATCH_SEGMENT_LOW_QUALITY` so the app prompts for a clearer overhead watch photo instead of wasting a 48GB GPU render.

5. **Watch on a sleeve-covered wrist (long-sleeve shirt / jacket):**
   - *Detection:* Check SegFormer upper-clothes / outerwear mask overlap inside `0.8×R` of the target wrist keypoint.
   - *Mitigation:* On `wrist_show`, the pose prompt already asks Qwen to pull the left cuff back ~2 cm at the wrist bone. When rendering onto a long-sleeved outfit where sleeve fabric still reaches the wrist joint, `_watch_prompt` automatically appends a cuff-tuck clause (`"tuck the sleeve cuff edge cleanly just behind the watch case so the watch dial and lugs sit clearly visible at the wrist without distorting the sleeve color or fabric"`), and the annular check allows `WATCH_SEAM_MAX_CUFF_DELTA_MEAN = 0.14` to tolerate that localized 2 cm cuff shift while still rejecting full-sleeve hallucinations.

6. **Watch case scale distortion ("dinner-plate watch"):**
   - Pass `case_mm` (default `40.0`, validated `26..52 mm`) into `_watch_prompt` as a relative anatomical proportion anchor (e.g., `<= 36 mm` → `"compact classic proportion covering ~55% of wrist width"`; `37–42 mm` → `"balanced standard proportion covering ~65% of wrist width"`; `>= 43 mm` → `"bold sport proportion covering ~75% of wrist width"`).

---

### Verification Plan

#### 1. CPU-Only Unit Tests (`tests/approach2/test_watch_render.py`)

Mirror `tests/approach2/test_hair_render.py` (`FakeWorker`, `FakeSupa`, `FakePerc` with `left_wrist`/`right_wrist`/`left_elbow`/`right_elbow`, monkeypatched `track1_qwen._run_multiref_edit`, zero GPU or network calls):

- **Catalog & Pose parity:**
  - `test_watch_catalog_resolver_matches_app_json` (verifies `watch_styles.WATCH_STYLES` matches app JSON and rejects unknown IDs).
  - `test_wrist_show_pose_in_catalog_and_storage_path` (verifies `poses.get_pose_spec("wrist_show")`, `arcface_min_cosine == 0.65`, `_POSE_PROMPT_GUARDRAILS` inclusion, and `pose_avatar_storage_path(subj, "wrist_show")`).
  - `test_watch_job_types_are_interactive_not_fanout` (verifies both job types are in `INTERACTIVE_JOB_TYPES` and `VALID_JOB_TYPES`, not `FANOUT_JOB_TYPES`).
- **Worker handlers (`watch_render.py`):**
  - `test_watch_segmentation_rejects_non_auth_user_ref` (`""`, `"u1"`, `"anon_1"`, `"auth_"` → `WATCH_SEGMENT_AUTH_REQUIRED`).
  - `test_watch_segmentation_success_contract` (transparent 4-channel RGBA plate uploaded to `watch_assets/auth_u1/w1/plate.png`, normalized to 768–1024px).
  - `test_watch_segmentation_low_quality_fails_clean` (blank/tiny matte → `WATCH_SEGMENT_LOW_QUALITY`).
  - `test_watch_render_rejects_non_auth_user_ref` (`WATCH_RENDER_AUTH_REQUIRED`).
  - `test_watch_render_multiref_int8_lightning_and_seam_pass` (verifies 2 refs passed to `_run_multiref_edit`, `ref_mode="multi"`, `quant_mode="int8"`, `lightning_scheduler=True`, output saved to `watch_assets/auth_u1/w1@wrist_show_left.png`, marker written).
  - `test_watch_render_rejects_noop_bare_wrist` (returning identical base image fails `wrist_roi_presence < 0.04` → retries once → `WATCH_SEAM_CHECK_FAILED`).
  - `test_watch_render_retries_once_on_seam_fail_and_passes` (verifies `seed + 137` retry rescues a failed first pass with `attempts == 2`).
  - `test_watch_render_seam_fail_debug_path_isolated` (failed debug image written ONLY under `jobs/{job_id}/`, never under `watch_assets/`).
- **Engine admission, GC & autoscaler:**
  - `test_engine_watch_admission_auth_and_validation` (FastAPI `TestClient`: `403` on non-`auth_`, `422` on unknown pose/style/missing URI, `200` with idempotent job reuse on duplicate POST).
  - `test_engine_watch_admission_r2_fallback_substitution` (missing `watch_plate_uri` substitutes live R2 canonical key via `FakeR2`).
  - `test_storage_gc_protects_watch_assets_and_raw_captures` (`_is_protected_orphan_path` protects `watch_assets/auth_u1/...` and `captures/auth_u1/watch_raw_w1.jpg`).
  - `test_autoscaler_routes_watch_render_to_compliant_48gb_ladder` (`choose_gpu_for_pending` selects `GPU_A40`, all ladder GPUs satisfy `_render_gpu_compliant`, A100 stays banned, and incident-state replay kills stalled pod with pending `watch_render` + fresh heartbeat per `spec.md`).
- **App-side Jest tests (`__tests__/staged/WatchInvariants.test.ts`):**
  - Asserts `watchRenderGate` never enqueues on screen mount/scroll, `watchApplyFlow` never invokes `runOutfitRenderStage`, `parseAvatarLayersPayload` preserves `slot: 'watch'` at `zIndex: 45`, and `computeOfflineFitPreview` ignores `'watch'` for torso/waist ease.

#### 2. Serialized GPU Verification Checklist (`spec.md` Rule 6)

Per `spec.md` Rule 6, **all GPU-touching verification MUST run strictly serially — one mission, one active RunPod cycle at a time, zero parallel verification runs:**

1. **Pre-flight lock check:** Query engine `GET /health` and RunPod pod list; confirm **0 active managed pods** and no concurrent GPU verification mission in flight.
2. **Stage 1 — Segmentation smoke (`watch_plate_segmentation`):** Enqueue 2 representative auth-scoped watch photos (1 dark-dial steel diver on dark surface, 1 leather dress watch with specular glare); verify clean RGBA cutout, `768–1024px` dimensions, and zero alpha holes inside dial.
3. **Stage 2 — Pose smoke (`avatar_pose` with `pose_id="wrist_show"`):** Enqueue 1 `wrist_show` job for an auth test avatar on the compliant 48GB ladder (`A40`/`L40`/`A6000`); inspect `arcface_cosine >= 0.65`, `body_height` within `±2%`, and clear left-wrist visibility.
4. **Stage 3 — Watch render smoke (`watch_render`):** Enqueue 1 `watch_render` job on the same warm 48GB pod using the Stage 1 plate + Stage 2 `wrist_show` avatar; verify `quant_mode == "int8"`, mosaic-free output, `watch_seam.pass == True`, realistic case scale, and R2 artifact availability under `watch_assets/auth_<uid>/`.
5. **Stage 4 — Long-sleeve & failure-path check:** Run 1 `watch_render` against a long-sleeved avatar to validate cuff interaction, and verify a deliberately bad seed/forced-fail uploads diagnostics solely to `jobs/{job_id}/` without corrupting cached user assets.
6. **Post-flight billing & scale-to-zero audit:** Wait for queue drain; verify via engine `/health` `recent_events` and RunPod console that the pod terminated within the 180s linger window, **0 A100 pods** were spawned, and billed hourly rate remained strictly `<= $1.00/hr`.
