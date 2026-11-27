# MVP Technical Proof Plan (Feasibility Spike)

**Source:** Grounded in `SESSION-NOTES-2026-11-27.md` (*MVP Technical Proof Plan* & *MVP Plan v2*)  
**Target Duration:** ~2 weeks (6 milestone groups, 12 visual-first sub-gates `M0a`–`M5`)  
**Compute Environment:** Google Colab (Google AI Ultra plan) with Google Drive-cached weights  
**Test Cadence:** Each sub-gate runs in a single Colab session (or device verification session for `M4`) and is confirmable in minutes by eye.

---

## 1. Overview

### What This Spike Proves
This feasibility spike validates the core 3D-first technical pipeline end-to-end on real human bodies:

> **Clothed photos in → tuned Anny body out → physics garment drape → deterministic multi-garment composition → on-device mobile render → shareable image artifact out.**

Specifically, the spike proves that:
1. Clothed consumer photos can be reconstructed into a commercially-permissive **Naver Anny** body mesh and tuned to real tape measurements within acceptable error.
2. A garment mesh can be physics-draped cleanly onto a tuned Anny body across standard poses at viable time and compute cost.
3. Multiple garments can be layered onto the same body with correct occlusion, layer ordering, and **pixel-identical determinism** across re-renders.
4. The resulting body and draped garments load and rotate smoothly on a real mid-range phone via `expo-gl` / `react-three-fiber`.
5. The full scripted vertical slice produces a share-ready outfit image (which also serves as the B2B brand pitch demo) with measured end-to-end time and cost.

**Explicitly Out of Scope (Not Proved in This Spike):**
- User authentication, account infrastructure, or production scaling
- Brand feeds, B2B routing engine, or catalog ingestion at scale
- Full mobile app shell UX or commissioning the production 20-template garment library

### Sequencing Rationale
The gate order is designed to kill the highest technical risks earliest:
- **`M1` (Real-Body Accuracy)** kills the biggest risk first (clothed-photo body accuracy), confirming published `clad.you` results rather than performing open-ended research.
- **`M3` (Multi-Garment Composition)** proves deterministic one-to-many layering — the exact product requirement that caused the deprecated July 2D diffusion architecture to fail.
- **`M4` (On-Device Delivery)** de-risks the July Expo/native-module lesson by validating the lightest 3D delivery path (`expo-gl` / `react-three-fiber`) before investing in native scene modules.
- **`M5` (Vertical Slice)** stitches the pipeline end-to-end and generates a share artifact that doubles as the working B2B pitch demo.

### Visual-First Rule & Colab Working Rules
- **Visual-First Confirmation:** Every sub-gate defines what you literally **SEE** when it passes. Oversized gates are split into sub-gates of roughly ≤1 day each. Only **two** criteria in the entire plan are non-visual/numeric, and both are explicitly flagged with ⚠️:
  1. **`M1b`** ⚠️ Circumference MAE < 2cm after tuning vs. tape measurements (accompanied by a visual overlay render).
  2. **`M4b`** ⚠️ ~30fps interactive rotation sanity check on a mid-range device (light numeric companion to visual inspection).
- **Two Hard Go/No-Go Gates (⭐):** **`M1b`** (accuracy) and **`M3b`** (deterministic composition). Failure on either halts downstream product spend.
- **Colab Operating Rules:**
  - Mount **Google Drive** to cache model weights (`SAM 3D Body` cold loads take ~66s/session without caching).
  - Because Colab sessions are ephemeral, all spike scripts must be **checkpoint-safe and idempotent**, with outputs and logs captured back into the repository.
  - Sanity-check Google AI Ultra GPU quota against a ~2-week spike workload (a few GPU-hours/day max; `SAM 3D Body` inference is ~80s/subject on L4-class hardware, requiring ~12GB VRAM).

### Dependencies & Current Status

| Dependency | Status | Details |
|---|---|---|
| **Ship Body Model — Naver Anny** | Satisfied | Adopted (Apache 2.0): 11 semantic shape parameters (gender, age, weight, height, muscle, cup size), 256 local blendshapes, 14K vertices, 163 bones, differentiable. Semantic parameters map directly to the planned slider UX. |
| **GPU Compute — Google Colab (AI Ultra)** | Satisfied | Spike runs on high-quality GPUs via Google AI Ultra plan rather than local hardware; weights cached on Google Drive. |
| **Test Subjects (3 Confirmed)** | Confirmed (Capture Blocking) | 3 real subjects confirmed for guided clothed capture (front/side/three-quarter photos in fitted everyday clothes) + chest/waist/hips tape measurements. **Immediate blocker:** completing the 3-subject capture session. |
| **Stand-In Garment Mesh** | Satisfied (Rule Set) | Use free or low-cost stock garment meshes (e.g., CGTrader/Sketchfab commercial-OK, ~$0–$30) with verified commercial-use licenses for draping tests. |
| **Template Library Commission** | Deferred | Artist commissioning of canonical Anny-rigged garment templates is explicitly deferred until after the spike passes. |

### Exit Artifact: `SPIKE-REPORT.md`
At spike completion, all findings are compiled into **`SPIKE-REPORT.md`** in the repository, containing:
- **Accuracy Tables:** Per-subject before-tuning and after-tuning circumference tables (chest, waist, hips) vs. tape measurements, including overall MAE.
- **Cost & Time Measurements:** Wall-clock timings and per-subject / per-garment compute cost measured end-to-end (benchmarking against `<$0.10/subject` total pipeline target and `<$0.05` / `<2 min` per draped garment).
- **Visual Evidence (Screenshots):** Rendered outputs from `M3` (multi-garment composition + solid-black determinism diff), `M4` (dressed avatar running on a real phone), and `M5` (final share-image artifact).
- **Go/No-Go Recommendation:** Explicit verdict on whether to greenlight the product build (canonical garment template commissioning, full app build, and launch).

### Sub-Gate Summary Map

| Gate | Name | Confirmation Type | Hard Gate | Est. Effort |
|---|---|---|---|---|
| `M0a` | SAM 3D Body Bring-Up | Visual | — | ~0.5 day |
| `M0b` | MHR-to-Anny Conversion | Visual | — | ~0.5 day |
| `M0c` | Clad-Body Measurements | Visual | — | ~0.5 day |
| `M1a` | 3-Subject Capture & Recon | Visual | — | ~0.5–1 day |
| `M1b` | Measurement Tuning vs. Tape | ⚠️ Numeric + Visual | ⭐ **GO/NO-GO** | ~0.5–1 day |
| `M2a` | Single-Garment Drape (1 Pose) | Visual | — | ~0.5–1 day |
| `M2b` | 4-Pose Drape Sweep | Visual | — | ~0.5–1 day |
| `M3a` | 2-Garment Layering (Tee + Pants) | Visual | — | ~0.5–1 day |
| `M3b` | 3-Garment Stack & Determinism | Visual (Diff Frame) | ⭐ **GO/NO-GO** | ~0.5–1 day |
| `M4a` | Anny Body in `expo-gl` on Phone | Visual / Feel | — | ~1 day |
| `M4b` | Dressed Avatar on Phone + FPS | Visual + ⚠️ Numeric | — | ~1–1.5 days |
| `M5` | End-to-End Vertical Slice | Visual + Timing/Cost Log | Exit Gate | 2–3 days |

---

## 2. Sub-Gate Specifications

### M0 — Pipeline Bring-Up (1–2 Days Total)

#### M0a — SAM 3D Body Inference Bring-Up
- **Technical Brief:** Set up the reproducible Google Colab notebook with Google Drive mounted for persistent model-weight caching. Install and run **Meta SAM 3D Body** (commercially-permissive SAM License; ~12GB VRAM) on one public test photo to infer **Meta MHR** body parameters (18K vertices, 127 joints) and render the resulting 3D mesh in Colab. Ensure the notebook script is checkpoint-safe and idempotent across ephemeral Colab resets.
- **Visual Confirmation (What You SEE):** A cleanly rendered 3D body mesh in Colab reconstructed from the single public test photo.
- **Pass Criteria:**
  - `SAM 3D Body` executes reproducibly in Colab with weights loaded from the Google Drive cache on repeat runs.
  - One public test photo yields a valid, recognizable 3D MHR body mesh render without runtime errors.
- **Go/No-Go Notes:** Prerequisite bring-up gate (not a hard kill gate). Confirms Colab AI Ultra GPU allocation, VRAM headroom (~12GB), and Drive caching before real-subject work begins.
- **Estimated Effort:** ~0.5 day (half-day gate).

#### M0b — MHR-to-Anny Topology Conversion
- **Technical Brief:** Build and run the in-house **MHR-to-Anny converter** in Colab to map the `M0a` Meta MHR output onto the **Naver Anny** topology (Apache 2.0; 14K vertices, 163 bones, 11 semantic parameters, 256 local blendshapes). Render the converted Anny mesh alongside the original MHR mesh from `M0a` (benchmarking against `clad.you`'s ~10mm conversion surface error).
- **Visual Confirmation (What You SEE):** The same person rendered as an Anny-topology body mesh, displayed side-by-side with the `M0a` MHR render with matching proportions and silhouette.
- **Pass Criteria:**
  - Conversion runs reproducibly in Colab from `M0a` output to valid Anny parameters/mesh.
  - Side-by-side comparison shows faithful preservation of body shape and posture with no severe mesh distortion or topological artifacts.
- **Go/No-Go Notes:** Prerequisite bring-up gate. Validates that the in-house MHR→Anny bridge works cleanly before measurement extraction and real-subject accuracy testing.
- **Estimated Effort:** ~0.5 day (half-day gate).

#### M0c — Clad-Body Measurement Extraction
- **Technical Brief:** Integrate the open-source **`clad-body`** measurement library (ISO 8559-1) into the Colab pipeline and run it on the `M0b` Anny body mesh. Extract primary body circumferences (chest, waist, hips) and render diagnostic overlays directly onto the 3D mesh.
- **Visual Confirmation (What You SEE):** The Anny body mesh rendered with colored circumference bands and numeric measurement callouts at chest, waist, and hips.
- **Pass Criteria:**
  - `clad-body` executes cleanly on the converted Anny mesh inside Colab.
  - Circumference bands sit at anatomically correct landmark locations (chest, waist, hips) and output plausible numeric callouts.
- **Go/No-Go Notes:** Completes `M0` pipeline bring-up. Confirms the full untuned photo → MHR → Anny → measurements chain runs end-to-end reproducibly.
- **Estimated Effort:** ~0.5 day (half-day gate).

---

### M1 — Real-Body Accuracy (1–2 Days Total)

#### M1a — 3-Subject Capture & Untuned Reconstruction
- **Technical Brief:** Complete the blocking capture session with the **3 confirmed test subjects**: collect guided clothed photos (front, side, three-quarter in fitted everyday clothes) along with ground-truth tape measurements (chest, waist, hips). Run each subject's photos through the `M0` Colab pipeline (`SAM 3D Body` → MHR → Anny → `clad-body` baseline measurements) and compile a visual comparison sheet.
- **Visual Confirmation (What You SEE):** A 3-panel visual sheet showing each subject's source photo paired directly beside their reconstructed 3D Anny body render.
- **Pass Criteria:**
  - All 3 subjects are captured with fitted-clothing photos and recorded tape measurements.
  - Every subject produces a clean, recognizable Anny reconstruction in the 3-panel comparison sheet.
- **Go/No-Go Notes:** Prerequisite to `M1b`. Establishes real-world clothed inputs and baseline (untuned) body shapes for ground-truth evaluation.
- **Estimated Effort:** ~0.5–1 day.

#### M1b — Measurement Tuning vs. Tape Measurements ⭐ HARD GO/NO-GO GATE ⚠️
- **Technical Brief:** Apply **measurement tuning** to each of the 3 subjects' Anny bodies using Anny's differentiable semantic parameters and 256 local blendshapes (representing the guided priors + user-adjustable slider mechanism) targeting their recorded tape measurements (chest, waist, hips). Compute before-tuning and after-tuning circumference errors via `clad-body` against tape ground truth, and render before/after visual comparison overlays.
- **Visual Confirmation (What You SEE):** Companion visual renders overlaying the tuned Anny body's measurement bands against the untuned body for each subject, clearly showing the fit correction.
- **Pass Criteria (⚠️ Numeric Gate + Visual Companion):**
  - ⚠️ **Primary Numeric Bar:** Mean Absolute Error (**MAE**) across circumferences is **< 2cm** after tuning compared against tape measurements across the 3 real subjects (benchmark: `clad.you` reports 5–8cm untuned BWH MAE dropping to <1cm after tuning).
  - Per-subject **before/after accuracy table** recorded for `SPIKE-REPORT.md`.
  - Before/after overlay renders visually confirm natural body geometry (no unnatural pinching or distortion introduced by tuning).
- **Go/No-Go Notes:** **⭐ HARD GO/NO-GO GATE #1.** This gate kills the single largest technical risk in the project: inferring accurate personal body geometry from clothed photos. If circumference MAE cannot be brought under 2cm across real subjects via Anny tuning, **STOP** — do not proceed to garment template commissioning or product build without diagnosing and resolving the reconstruction/tuning gap.
- **Estimated Effort:** ~0.5–1 day.

---

### M2 — Garment Drape (1–2 Days Total)

#### M2a — Single-Garment Physics Drape (Single Pose)
- **Technical Brief:** Acquire a commercially-licensed free/low-cost **stock stand-in garment mesh** (e.g., CGTrader/Sketchfab, ~$0–$30, license documented). Rig/position it onto one tuned Anny body from `M1b` and run **physics cloth draping** in Colab in a single standard pose. Record simulation runtime and estimated compute cost.
- **Visual Confirmation (What You SEE):** The draped garment sitting naturally on the tuned Anny body with realistic folds and contact, and **no clipping (body poking through cloth) or floating (unnatural gaps)**.
- **Pass Criteria:**
  - Stock garment drapes cleanly onto the tuned Anny body in one standard pose with visually plausible fit and no clipping or floating.
  - Per-garment drape cost and runtime track within the `M2` budget (**<$0.05** and **<2 minutes** per garment; validated `clad.you` benchmark is ~$0.01/garment on L4).
- **Go/No-Go Notes:** Progression gate validating the physics-drape pipeline on Anny topology before multi-pose sweeps and multi-garment layering.
- **Estimated Effort:** ~0.5–1 day.

#### M2b — 4-Pose Garment Drape Sweep
- **Technical Brief:** Extend the `M2a` physics drape script in Colab to simulate the stand-in garment on each tuned Anny body across **4 standard poses**. Log per-garment simulation time and compute cost across poses, and assemble a multi-pose visual contact sheet.
- **Visual Confirmation (What You SEE):** A 4-pose contact sheet showing the garment following the body naturally across all 4 poses without tearing, clipping, or unnatural stiffness/floating.
- **Pass Criteria:**
  - Visually plausible drape across all 4 standard poses on the tuned subjects (no clipping or floating).
  - Measured drape execution stays under **<$0.05** and **<2 minutes** per garment.
- **Go/No-Go Notes:** Progression gate. Proves the pre-computed drape cache approach works across poses and multiple body shapes, keeping per-user onboarding compute bounded.
- **Estimated Effort:** ~0.5–1 day.

---

### M3 — Multi-Garment Composition (1–2 Days Total)

#### M3a — 2-Garment Layered Composition (Tee + Pants)
- **Technical Brief:** Load two stock stand-in garments (**tee + pants**) onto a tuned Anny body in Colab with explicit layering order and collision/drape handling. Render the composed two-garment outfit from consistent camera angles.
- **Visual Confirmation (What You SEE):** The tee and pants layered together cleanly on the Anny body with correct tuck/overlap behavior at the waist and clean seam junctions (no z-fighting, interpenetration, or bleed-through).
- **Pass Criteria:**
  - Tee and pants compose cleanly with correct waist overlap/tuck semantics and no visual clipping or seam artifacts.
- **Go/No-Go Notes:** Prerequisite to `M3b`. Establishes multi-garment layering mechanics on a two-piece base outfit before adding outerwear and enforcing strict determinism.
- **Estimated Effort:** ~0.5–1 day.

#### M3b — 3-Garment Stack & Deterministic Re-Render ⭐ HARD GO/NO-GO GATE
- **Technical Brief:** Add a third garment layer (**jacket** over **tee + pants**) with deterministic layering order and occlusion rules in Colab. Render the 3-garment outfit, then execute a second independent re-render of the exact same outfit configuration and compute a pixel-by-pixel **diff frame** between render 1 and render 2.
- **Visual Confirmation (What You SEE):**
  1. The jacket occludes the tee and pants properly with accurate layer ordering and no inner-layer bleed-through.
  2. Comparing the initial render against the re-render produces a **solid black diff frame** (confirming pixel-identical output).
- **Pass Criteria:**
  - 3-garment stack (tee + pants + jacket) renders with correct occlusion, clean layering order, and no clipping/bleed.
  - Re-rendering the identical outfit produces a **pixel-identical image** (pixel diff frame = solid black).
  - Screenshots of both the composed outfit and the solid-black diff frame are captured for `SPIKE-REPORT.md`.
- **Go/No-Go Notes:** **⭐ HARD GO/NO-GO GATE #2.** This gate proves the core architectural thesis of the entire revival: deterministic one-to-many composition — the exact requirement that killed the July 2D generative diffusion approach. If layering cannot be made visually clean and strictly deterministic (solid-black diff on re-render), **STOP** — the 3D-first composition claim is not yet proven.
- **Estimated Effort:** ~0.5–1 day.

---

### M4 — On-Device Delivery (2–3 Days Total)

#### M4a — Anny Body Mesh in `expo-gl` on Real Device
- **Technical Brief:** Export a tuned Anny body mesh (glTF/GLB format) from the Colab pipeline and load it into a minimal Expo app screen using **`expo-gl` / `react-three-fiber`** on a **real physical phone** (avoiding heavy native ML modules inside Expo). Enable interactive touch rotation around the 3D body.
- **Visual Confirmation (What You SEE / FEEL):** The tuned Anny body mesh rendered cleanly on the phone screen with smooth, responsive touch-driven interactive rotation.
- **Pass Criteria:**
  - Anny mesh loads cleanly on a real device via `expo-gl` / `react-three-fiber` without Expo native-module build failures.
  - Interactive rotation looks and feels smooth to the eye/hand.
- **Go/No-Go Notes:** De-risks the July Expo delivery failure early. Proves the lightest mobile 3D rendering path works cleanly on real hardware before loading full multi-garment draped meshes.
- **Estimated Effort:** ~1 day (within `M4`'s 2–3 day total budget).

#### M4b — Dressed Avatar Delivery & Frame-Rate Check ⚠️
- **Technical Brief:** Load the full dressed avatar (tuned Anny body + pre-draped multi-garment meshes exported from `M3`) into the `expo-gl` / `react-three-fiber` view on a **mid-range physical phone**. Inspect visual fidelity during interactive rotation and capture a lightweight frame-rate (FPS) reading.
- **Visual Confirmation (What You SEE):** The fully dressed 3D avatar (body + layered draped garments) displayed cleanly on the phone screen, rotating interactively with intact layering and textures.
- **Pass Criteria (Visual + ⚠️ Light Numeric Check):**
  - Fully dressed avatar renders cleanly on-device with no missing meshes, broken normals, or layering regressions compared to Colab renders.
  - ⚠️ **Numeric Sanity Check:** Interactive rotation sustains **~30fps on a mid-range device**.
  - On-device screenshots captured for `SPIKE-REPORT.md`.
- **Go/No-Go Notes:** Operational feasibility gate for mobile delivery (not a core pipeline kill gate, since native 3D modules like ARKit/SceneKit or Filament remain a documented drop-in upgrade path if `expo-gl` hits a performance ceiling). Confirms whether `expo-gl` is adequate for initial launch UX.
- **Estimated Effort:** ~1–1.5 days (completing `M4`'s 2–3 day total budget).

---

### M5 — End-to-End Vertical Slice (2–3 Days Total)

#### M5 — Scripted Vertical Slice & Share Artifact
- **Technical Brief:** Stitch all validated stages into a single scripted end-to-end flow: **subject clothed photo → `SAM 3D Body` (MHR) → in-house MHR→Anny conversion → `clad-body` measurement tuning → select 2 garments → physics drape → deterministic multi-garment composition → render → export final shareable image artifact**. Instrument and log wall-clock execution time and compute cost for every stage end-to-end, and verify the outputs load into the `M4` mobile viewer.
- **Visual Confirmation (What You SEE):** The final exported **share-image artifact** (real subject's tuned Anny avatar wearing the 2-garment draped outfit) accompanied by the complete end-to-end timing and cost log. This output artifact directly doubles as the **B2B pitch demo** (demonstrating a real body wearing a garment without building a slide deck).
- **Pass Criteria:**
  - Complete scripted pipeline runs end-to-end from raw clothed photo to exported share-image artifact without manual mesh surgery.
  - Full end-to-end timing and compute cost are measured and logged, benchmarking against the spike cost target (**<$0.10/subject** total pipeline compute).
  - Final share-image artifact and timing/cost logs are recorded in **`SPIKE-REPORT.md`** alongside `M1b` accuracy tables, `M3b` composition/diff screenshots, `M4b` device screenshots/fps, and the final **go/no-go recommendation**.
- **Go/No-Go Notes:** Final exit gate for the ~2-week feasibility spike. Passing `M5` (with `M1b` and `M3b` hard gates already passed) produces `SPIKE-REPORT.md` and formally unblocks capital commitments: commissioning canonical Anny-rigged garment templates, building the mobile app, and launching the consumer acquisition / B2B pilot loop.
- **Estimated Effort:** 2–3 days.
