# Approach 2 — Digital Wardrobe Re-Approach Recommendation

**Date:** 2026-11-30 | **Status:** RECOMMENDATION FOR SIGN-OFF | **Scope:** Deliverable for `docs/APPROACH-2-BRIEF.md` §4  
**Frozen Path (Untouched):** 3D Mesh / MHR / Anny / M0–M3a / M-R1–M-R7 (preserved solely for A/B visual comparison)

---

## 1. Executive Summary

The 3D mesh pipeline failed the MVP bar for one structural reason: it forced a single 3D geometry representation to simultaneously deliver **metric body accuracy** and **photorealistic human/garment appearance**. Even with studio PBR lookdev and photo textures, 3D avatars read as CGI renders, and small reconstruction errors visibly distort body proportions.

**Core Architectural Thesis for Approach 2:** **Decouple metric fit truth from pixel synthesis, then re-couple them explicitly.**
- **Metric Truth (Geometry & Sizing)** is solved deterministically via orthogonal multi-view photogrammetry, anthropometric cross-section modeling, tape calibration anchoring, and an analytical garment-vs-body Fit Engine.
- **Photoreal Appearance (Avatar & Try-On)** is solved natively by 2D generative VTON / multimodal image-editing models — *explicitly conditioned* on the Fit Engine's outputs and audited against the user's real silhouette so the model cannot hallucinate flattering tailoring.

### Selected Strategy

| Track | Blend (from Brief §3) | Name | Why |
| :--- | :--- | :--- | :--- |
| **Primary** | **C + D + B-light + A** | **Fit-Anchored Photo-Twin VTON** | Fastest path to undeniable photorealism + real sizing intelligence + multi-garment outfits using managed APIs (`Gemini 2.5 Flash`, `Gemini 3.1 Flash Image`, `FASHN v1.6`) with a thin stateless Engine Server and minimal Colab GPU dependence. |
| **Backup** | **C + D + B-clean + A-open** | **Metric-Masked Open-Weight VTON (Colab GPU)** | Shares the exact same Measurement Oracle (`C`) and Garment/Fit Engine (`D`), but swaps try-on synthesis to self-hosted `CatVTON` / `FLUX.2 VTON LoRA` on Colab L4 driven by **metric-scaled spatial inpainting masks**. Immune to commercial API safety-filter refusals and 5–10× cheaper per render at scale. |

### Why Pure Single-Direction Approaches Fall Short

| Direction (Brief §3) | Standalone Verdict | Role in Recommended Blend |
| :--- | :--- | :--- |
| **A — Pure 2D VTON Diffusion** | **Insufficient alone.** Delivers photorealism natively, but is *size-blind* — diffusion models "auto-tailor" an XS or XXL garment to look flattering, failing *"How would this fit me?"* | **Try-on pixel renderer** (Primary: `FASHN v1.6` + `Gemini 3.1 Flash Image`; Backup: `CatVTON`), strictly guided by Fit Engine deltas and post-checked for proportion drift. |
| **B — Photo Twin + Pure 2D Warp** | **Insufficient alone.** Pure geometric cloth warping (TPS/flow) breaks on sleeves, collars, structured outerwear, shadows, and layering — reads like a 2000s paper-doll cutout. | **B-light (`Canonical Photo Twin`)** gives a clean, studio-lit, proportion-locked reference image of the user; **B-mask (Backup)** projects garment length/ease geometrically into the VTON inpainting mask. |
| **C — Vision/VLM Measurement Layer** | **Essential, but not a standalone product.** Pure zero-shot VLMs cannot reliably beat 2 cm MAE; must combine calibrated silhouette photogrammetry + anthropometric priors + tape anchoring + VLM loft audit. | **Decoupled Body Measurement Oracle** feeding both the Analytical Fit Engine and proportion-drift QA gates. |
| **D — Garment Digitization** | **Essential companion.** Without structured garment dimensions + stretch class, no try-on system can distinguish a fitted Medium from an oversized Medium. | **3-Tier Garment Digital Twin** (clean cutout + structured fabric/cut metadata + tiered cm specs from size charts or flat-lay reference photos). |

---

## 2. Primary Approach: Fit-Anchored Photo-Twin VTON (`C + D + B-light + A`)

### End-to-End Architecture

```mermaid
flowchart LR
    subgraph App["Expo App (Capture & Display Only)"]
        C1["4-Slot Capture\nfront/right/back/left"]
        C2["Tape Calibration\nheightIn, waistIn, chestIn"]
        UI["Avatar + Try-On Viewer\n+ Fit Delta Card"]
    end

    subgraph Engine["Engine Server (Stateless Orchestrator + Math)"]
        VAL["Capture QA &\nPixel-to-cm Photogrammetry"]
        FIT["Analytical Fit Engine\nBody vs Garment Ease Math"]
        QA["Proportion & Identity\nDrift Gate"]
        CACHE["Render Cache\nSupabase Storage / R2"]
    end

    subgraph AI["Managed APIs & Optional Colab GPU"]
        SEG["BiRefNet + RTMPose\n(fal.ai API or Colab L4)"]
        VLM["Gemini 2.5 Flash\n(Loft Audit & Garment Parsing)"]
        TWIN["Gemini 3.1 Flash Image\n(Photo Twin & Multi-Garment)"]
        VTON["FASHN v1.6 API\n(Single-Garment High-Fidelity)"]
    end

    C1 --> VAL
    C2 --> VAL
    VAL <--> SEG
    VAL <--> VLM
    VAL -->|"BodyMeasurementProfile"| FIT
    VAL -->|"Canonical Studio Request"| TWIN
    TWIN -->|"Avatar Preview"| QA
    QA -->|"Verified Photo Twin"| CACHE
    FIT -->|"Fit Deltas + Ease Directives"| VTON
    FIT -->|"Fit Deltas + Layering Prompt"| TWIN
    VTON --> QA
    TWIN --> QA
    QA --> CACHE
    CACHE --> UI
```

### Stage-by-Stage Design & Rationale vs. MVP Bar

#### Stage 1 — Capture (`capture`)
- **Inputs:** `front` (required), `right`, `back`, `left` (strongly recommended for orthogonal depth & multi-angle context) plus `heightIn` (required scale anchor) and optional `waistIn` / `chestIn` tape readings.
- **Execution:** Expo app performs fast local validation (`validateCapture`), resizes images to max `1536px` width JPEG (preserving aspect ratio, matching existing upload pattern), and uploads to Supabase Storage (`approach2-artifacts`).

#### Stage 2 — Decoupled Measurement Oracle (`measure` — Direction C)
Answers **MVP Req #2** (*"Understand actual size/geometry of a person's body"*):
1. **High-Precision Silhouettes & Landmarks:** Run `BiRefNet` (binary matte) + `RTMPose` / `MediaPipe Pose` (anatomical joints) on `front` and `right`/`left` views.
2. **Orthogonal Pixel-to-cm Photogrammetry (Engine Server CPU):**
   - Calibrate vertical scale `px_per_cm` from crown-to-heel pixel span vs. user-supplied `heightIn × 2.54` (applying a small camera-perspective correction factor based on subject frame occupancy).
   - Extract horizontal widths $W(y)$ from `front` and anterior-posterior depths $D(y)$ from `right`/`left` at ISO 8559-1 anatomical slice heights (shoulders, chest/bust, natural waist, high hip, full hip, mid-thigh) plus linear lengths (inseam, torso length, shoulder-to-wrist).
   - Compute initial circumferences via Ramanujan's ellipse perimeter formula with an **anthropometric cross-section correction factor** $k_{\text{zone}}$ (derived from ANSUR II / CAESAR torso-shape ratios, since human chests/waists are flattened ovals/super-ellipses, not uniform ellipses).
3. **VLM Capture & Clothing-Loft Audit (`Gemini 2.5 Flash`):**
   - Inspects the multi-view images to flag capture defects (camera tilt > 12°, arm occlusion of waist silhouette, cropped feet/head) and classifies clothing tightness (`skin-tight athletic`: `-0.3 cm`, `fitted everyday`: `-0.8 cm`, `loose/bulky`: flag high uncertainty + suggest recapture).
4. **Tape-Anchor Reconciliation:**
   - When `waistIn` and/or `chestIn` are provided in `ScaleCalibration`, anchor those circumferences directly and propagate a bounded local scale residual (clamped ±8%) to adjacent unmeasured zones (e.g., hips, upper torso) while logging raw vs. anchored deltas for PoC verification.

> **Direct Answer to Brief §3C's Key Question:** *Can measurement accuracy beat the old MAE < 2 cm hard gate using foundation models instead of the MHR pipeline?*
> - **Pure zero-shot VLM estimation alone: NO.** Asking a VLM to guess circumferences directly from photos yields ~4–8 cm MAE due to lack of calibrated spatial rulers and perspective ambiguity.
> - **Orthogonal silhouette photogrammetry (`BiRefNet` + pose landmarks) + height scaling + anthropometric correction + VLM clothing-loft audit + tape calibration anchoring: YES.** Literature and production photogrammetry benchmarks achieve ~3.0–4.5 cm MAE *height-only blind* and **1.0–1.8 cm MAE** once anchored with 1–2 user tape inputs (`waistIn`, `chestIn`) or controlled fitted capture — matching or beating the frozen M1b `< 2.0 cm` hard gate **without** SAM 3D Body's 12 GB VRAM requirement, MHR→Anny conversion error, or upside-down/shattered mesh failure modes.

#### Stage 3 — Photoreal Canonical "Photo Twin" (`avatar` — Direction B-light)
Answers **MVP Req #1 & #4** (*"Photorealistic digital representation of the user that accepts different garments"*):
- **Two-Mode Avatar Builder (Best of Both Worlds):**
  - **Mode 3A — `clean-real-photo` (Default for fitted captures, $0 / <1s):** If Stage 2 VLM QA confirms the user captured in fitted clothing with good lighting and clean A-pose, composite the `front` `BiRefNet` foreground directly onto a clean light-editorial studio backdrop (`#ECEEF2` with soft floor contact shadow). **Result:** 100% real photograph of the user, **0.0% proportion drift**, zero AI uncanny valley.
  - **Mode 3B — `canonical-studio-twin` (Used when capture clothing is loose/bulky or lighting is poor):** Call **`Gemini 3.1 Flash Image`** (`gemini-3.1-flash-image`, "Nano Banana 2"; escalate to **`Gemini 3 Pro Image`** if needed) conditioned on the `front` (+ `right`/`back`) photos to normalize the user into fitted neutral base attire (charcoal athletic tee + dark fitted shorts/leggings) on the editorial studio cyclorama, explicitly preserving face, hair, skin tone, posture, and exact body silhouette.
- **Automated Proportion Lock Gate (Engine Server):** Immediately measure shoulder/waist/hip width-to-height pixel ratios on the generated twin vs. the Stage 2 `front` mask. If any zone drifts by **> 4.0%** (preventing AI "glamorization/slimming"), reject and auto-retry once with stricter silhouette constraints, or fall back to Mode 3A.

#### Stage 4 — Garment Digitization + Analytical Fit Engine + Fit-Conditioned VTON (`tryon` — Directions D + A)
Answers **MVP Req #3** (*"Library of digital clothing items with accurate sizing/geometry"*) and **both core user questions**:

1. **Garment Digitization (Direction D — one-time per item):**
   - **Visual Asset:** `BiRefNet` isolates a clean transparent garment PNG. If the user photographed a crumpled, hanging, or on-body item rather than a flat-lay/retail photo, an optional one-time `Gemini 3.1 Flash Image` pass normalizes it into a clean front flat-lay/ghost-mannequin product image.
   - **Metadata & Fabric/Cut Extraction:** `Gemini 2.5 Flash` extracts category (`top`, `bottom`, `outerwear`, `dress`), fabric class & stretch factor (`rigid`: 0–2%, `low-stretch`: 2–5%, `knit/medium`: 5–12%, `high-stretch`: >12%), intended silhouette (`slim`, `regular`, `relaxed`, `oversized`, `cropped`), and parses any brand/size tag or retail size-chart screenshot.
   - **3-Tier Sizing Truth Hierarchy:**
     - *Tier 1 (Gold — Retail/Brand Chart):* Parsed exact garment/body measurements (chest, waist, hip, length, sleeve, inseam) from product page or photo of size chart.
     - *Tier 2 (Silver — Flat-Lay + Reference Object):* User photographs garment laid flat beside a standard credit card (85.6 × 53.98 mm) or US Letter sheet → Engine Server computes pixel-calibrated flat specs (pit-to-pit × 2, body length, shoulder seam, sleeve, waist flat × 2, inseam).
     - *Tier 3 (Bronze — Category + Brand Prior + Mask Aspect Ratio):* Estimates specs from brand/size/category lookup + observed flat-lay length-to-width ratio, explicitly badged `confidence: "estimated"`.

2. **Analytical Fit Engine (Engine Server CPU, <50 ms, $0):**
   - Compares `BodyMeasurementProfile` vs. `GarmentSpecs` against garment-category ease tables (e.g., woven button-down requires `+8 to +12 cm` chest ease for regular fit; cotton jersey tee `+4 to +8 cm`; rigid jeans `+2 to +4 cm` waist ease).
   - Outputs structured **Per-Zone Fit Deltas** (chest, waist, hips, shoulders, hem length, sleeve/inseam) in **inches and cm**, an overall fit badge (`Too Tight`, `Snug`, `Tailored / Ideal`, `Relaxed`, `Oversized`), and actionable callouts (e.g., *"Chest is -1.4 in under spec for rigid cotton — expect pulling across chest; size up to L"*).

3. **Fit-Conditioned 2D Try-On Composition (Direction A — Dual-Router Strategy):**
   - **Single-Garment High-Fidelity Route (`FASHN Virtual Try-On v1.6` via FASHN API or `fal-ai/fashn/tryon/v1.6`):** Best-in-class preservation of logos, prints, fine patterns, textures, and person identity for 1-item try-on (`top`, `bottom`, or `one-piece`). Supports `garment_photo_type: "flat-lay" | "model"`.
   - **Multi-Garment & Fit-Delta Route (`Gemini 3.1 Flash Image` / `gemini-3.1-flash-image`):** Used whenever (a) combining **2–3 garments** (e.g., tee + jeans + jacket, tucked vs. untucked) in a single coherent lighting/occlusion pass, OR (b) the Analytical Fit Engine detects a **non-standard fit delta** (`Too Tight`, `Cropped`, `Oversized`, short sleeves/inseam) that must be rendered visually via explicit spatial/drape directives derived from the Fit Engine's numbers (e.g., *"Render shirt hem hitting 1.5 in above hip bone, fabric pulled taut across chest with subtle horizontal tension creases, sleeves ending 1.5 in above wrist"*).
   - **Post-Try-On Guardrail & Caching:** Engine runs a fast silhouette-width check against the Photo Twin (`≤ 5%` drift) and caches final renders in Supabase Storage / R2 keyed by `hash(avatar_id + sorted_garment_ids_and_sizes + styling_flags)` for instant **$0** repeat viewing.

### Primary Approach Risks & Concrete Mitigations

| Risk | Severity | Concrete Mitigation |
| :--- | :--- | :--- |
| **Diffusion "Hallucinated Tailoring"** (VTON ignores size and makes an XS look fitted) | High | Never rely on pixels alone for sizing truth: always pair the render with the deterministic **Analytical Fit Delta Card** AND route extreme fit deltas through `Gemini 3.1 Flash Image` with explicit hem/sleeve/tension conditioning (or Backup spatial-mask dilation). |
| **Commercial API Safety-Filter False Positives** on fitted athletic capture photos | Medium–High | Require everyday fitted attire (fitted tee + athletic shorts/leggings — never swimwear/underwear) in Capture Protocol; keep **Backup Approach (`CatVTON` on Colab)** wired behind the same Engine interface as an instant fallback if refusal rate > 5%. |
| **Face / Body Identity Drift** across multi-garment renders | Medium | Anchor every try-on to the single verified **Canonical Photo Twin** (never chain output-of-output across sessions) and enforce automated proportion-drift + face-similarity QA checks. |
| **Per-Render API Cost at Consumer Scale** (~$0.05–$0.075/render) | Medium | Aggressive outfit render caching for MVP; hybrid cost-down path switches routine single-item try-ons to Backup `CatVTON` / `FLUX.2 VTON LoRA` (~$0.01–$0.02/render) post-PMF. |

---

## 3. Backup Approach: Metric-Masked Open-Weight VTON on Colab GPU (`C + D + B-clean + A-open`)

### Architecture
The Backup Approach reuses **100% of Stage 1 (Capture), Stage 2 (Measurement Oracle), Stage 4a (Garment Digitization), and Stage 4b (Analytical Fit Engine)** unchanged. Only pixel synthesis changes:
1. **Avatar (`B-clean`):** Always uses Mode 3A (`BiRefNet` matte of real `front` photo on studio cyclorama) — zero generative avatar step, zero face/proportion drift.
2. **Metric-Scaled Agnostic Mask Generator (Engine Server / Colab):** Using the user's `px_per_cm` scale and Stage 4b's exact garment cm dimensions (`body_length_cm`, `chest_width_cm`, `sleeve_length_cm`, `inseam_cm`), programmatically constructs the exact torso/leg **inpainting mask geometry** on the avatar:
   - An oversized hoodie dilates the torso mask horizontally by the exact ease delta and extends the bottom boundary to the measured hip/thigh pixel row.
   - A cropped or undersized tee shortens the vertical mask boundary and hugs the body contour tightly.
3. **Self-Hosted Open-Weight VTON (`CatVTON` primary / `FLUX.2 VTON LoRA` secondary on Colab L4):**
   - **`CatVTON`** runs natively in **< 12 GB VRAM** on the existing Google AI Ultra **Colab L4** (weights cached on Google Drive, matching the existing spike deployment workflow), generating 1024×768 try-on outputs in ~8–14s at **$0 marginal API cost** (or ~$0.005–$0.01/render on RunPod L4 / `fal-ai/cat-vton` billed at ~$0.0011/compute-sec).
   - **`FLUX.2 Lora Gallery Virtual Try-On`** (`fal-ai`, ~$0.021/MP) or **`IDM-VTON`** serves as a drop-in secondary open-weight renderer when higher fabric texture sharpness is needed.
   - Multi-garment stacks run sequentially (`bottom` pass → `top` pass → `outerwear` pass) with preserved face/hand alpha composite from the original clean photo to guarantee zero facial degradation.

### When to Trigger Primary → Backup Switch
Promote Backup to active production (or hybrid tier) if **any** of the following occur during PoC or early beta:
1. Commercial API safety-filter refusal rate exceeds **5%** on valid fitted-clothing captures.
2. Primary text-conditioned fit deltas fail **Gate A2-4's hemline/sleeve placement threshold** (`> 2.5 cm` error), whereas metric-scaled agnostic masks hit the bar deterministically.
3. Monthly try-on volume exceeds budget where **$0.06–$0.075/render** becomes prohibitive (Backup compresses marginal render cost by **5–10×**).

---

## 4. Concrete Models, APIs & Hosting Topology

### Master Component Stack

| Subsystem | Primary Model / API | Primary Hosting Mode | Backup Model / Tool | Backup Hosting Mode |
| :--- | :--- | :--- | :--- | :--- |
| **1. Capture & Display** | Expo SDK 54 (`ApproachTwoLabScreen`, `expo-image-picker`, `expo-image-manipulator`) | **Expo App** (iOS/Android) | Same (unchanged) | **Expo App** |
| **2a. Silhouette & Pose Landmarks** | `fal-ai/birefnet/v2` (matte) + `MediaPipe Pose` / `RTMPose` | **Managed API** (`fal.ai`) + **Engine Server** (CPU) | `BiRefNet` / `SAM 2` + `Sapiens-Pose` / `RTMPose` | **Colab GPU** (L4, Drive-cached) |
| **2b. Metric Photogrammetry & Fit Solver** | Deterministic orthogonal slice solver (Ramanujan + ANSUR II priors + tape anchoring) + Ease Fit Engine | **Engine Server** (Python/FastAPI or Node, CPU) | Same (unchanged) | **Engine Server** |
| **2c. Capture QA & Clothing-Loft Audit** | **`Gemini 2.5 Flash`** (`gemini-2.5-flash`) | **Managed API** (Google AI / Vertex) | `Qwen2.5-VL-7B-Instruct` | **Colab GPU** (L4) |
| **3. Avatar Photoreal Synth** | Mode 3A: `BiRefNet` real-photo studio composite; Mode 3B: **`Gemini 3.1 Flash Image`** (`gemini-3.1-flash-image`) *(or `Gemini 3 Pro Image`)* | **Engine Server** (3A) + **Managed API** (3B) | Mode 3A only (`BiRefNet` clean real-photo studio composite) | **Colab GPU** + **Engine Server** |
| **4a. Garment Digitization** | `fal-ai/birefnet/v2` (cutout) + **`Gemini 2.5 Flash`** (tag/size-chart/fabric JSON) + optional **`Gemini 3.1 Flash Image`** (flat-lay norm) + reference-card px-to-cm math | **Managed API** + **Engine Server** | `BiRefNet` (Colab) + `Gemini 2.5 Flash` (API) + flat-lay math | **Colab GPU** + **Managed API** + **Engine Server** |
| **4b. Try-On Composition** | Single-item: **`FASHN Virtual Try-On v1.6`** (`POST /v1/run` or `fal-ai/fashn/tryon/v1.6`)<br>Multi-item / Fit-conditioned: **`Gemini 3.1 Flash Image`** (`gemini-3.1-flash-image`) | **Managed API** (FASHN / `fal.ai` + Google AI) | **`CatVTON`** (metric-masked) or **`FLUX.2 VTON LoRA`** (`fal-ai`, $0.021/MP) | **Colab GPU** (L4) / **Managed API** (`fal.ai`) |
| **5. Automated QA & Caching** | Silhouette width-ratio drift check + Supabase Storage / Cloudflare R2 cache | **Engine Server** + **Supabase** | Adds `InsightFace / ArcFace` face cosine similarity gate | **Colab GPU** (L4) + **Supabase** |

> *Lifecycle Note:* Google Cloud Vertex AI `virtual-try-on-001` ($0.06/img) was evaluated and **not** selected as primary because (a) it is scheduled for deprecation in March 2027, (b) it lacks native multi-garment + fit-delta prompt control compared to `Gemini 3.1 Flash Image`, and (c) `FASHN v1.6` matches/exceeds it on logo/pattern fidelity without GCP enterprise setup overhead.

### Deployment Reality & Hard Rules

1. **Expo Mobile App (`app/dev/ApproachTwoLabScreen.tsx` + `lib/approach2/`):**
   - Strictly **capture, local completeness validation, JPEG resize, upload, HTTPS job trigger/poll, and display**.
   - **Zero** vendor AI API keys in app binaries or `EXPO_PUBLIC_*` env vars.
2. **Engine Server (Stateless HTTP Orchestrator — e.g., lightweight FastAPI service on Fly.io / Railway / existing VPS, backed by Supabase Postgres & Storage):**
   - Owns all API secrets. Policy (2026-12-19): NO FASHN paid API key — the engine runs only open-source model weights (FASHN VTON v1.5, Qwen Image Edit, self-hosted); no `FASHN_API_KEY` is provisioned or permitted.
   - Executes all fast deterministic CPU logic (pixel-to-cm photogrammetry, Ramanujan + tape reconciliation, Analytical Fit Engine, proportion-drift checks, render cache lookups).
   - Exposes clean REST endpoints consumed by `lib/approach2/pipeline.ts`:
     - `POST /v2/measure` — runs Stage 2 Measurement Oracle
     - `POST /v2/avatar` — runs Stage 3 Canonical Photo Twin + proportion lock
     - `POST /v2/garments/digitize` — runs Stage 4a Garment Digital Twin
     - `POST /v2/tryon` — runs Stage 4b Fit Engine + Stage 4c VTON (or returns cached render)
   - Enqueues async jobs in Supabase (`approach2_jobs`) whenever delegating heavy open-weight inference to Colab GPU.
3. **Colab GPU Worker (Google AI Ultra, L4 24 GB VRAM, Drive-cached weights):**
   - Used for heavy open-weight GPU steps (`SAM 2` / `Sapiens-Pose` / `InsightFace` QA / Backup `CatVTON`) without buying dedicated 24/7 GPU instances during MVP.
   - Notably, the **Primary Approach can run end-to-end even when the Colab notebook is offline**, because `fal.ai`, `FASHN`, and `Gemini` are all stateless cloud APIs!
4. **iMac Hard Rule (Zero Exceptions):**
   - **Nothing AI-logic lives on the iMac.** No PyTorch, no local diffusion/VTON inference, no local segmentation/pose models, no downloaded weights, no local AI worker daemons. The iMac is strictly for code authoring, Expo/Metro dev serving, and reviewing outputs.

---

## 5. Alignment with the Approach 2 Lab Harness

Inspection of the already-wired harness (`app/dev/ApproachTwoLabScreen.tsx`, `lib/approach2/pipeline.ts`, `lib/approach2/types.ts`) confirms the core boundary is ready, with **four small, backward-compatible seam extensions** recommended when implementation begins (no files modified during this brainstorm):

| Existing Harness Surface | Current State (v0 Stub) | Recommended Extension for PoC Implementation |
| :--- | :--- | :--- |
| **`CaptureBundle` & `ScaleCalibration`** (`lib/approach2/types.ts`) | `front \| right \| back \| left` slots; `heightIn`, `waistIn`, `chestIn` (inches-native). | Keep UI strictly **inches-native**; convert to `cm` (`× 2.54`) inside the Engine API client boundary and return both `cm` and `in` in `measurements` / `raw`. |
| **`Approach2Pipeline` interface** (`lib/approach2/pipeline.ts`) | Has `validateCapture`, `buildAvatar` (combined measure+avatar), and `tryOn`. `ApproachTwoLabScreen` currently hardcodes the `measure` stage row to `fail ('stub: not implemented yet')`. | Add optional `measure?(bundle: CaptureBundle): Promise<Approach2MeasureResult>` (or stage progress callback on `buildAvatar`) so the `measure` and `avatar` rows update independently with real latency & MAE details. |
| **`tryOn` garments input** (`ApproachTwoLabScreen.tsx` L158) | Calls `approach2Pipeline.tryOn(r, [])` with an empty garment array and no garment picker UI. | Add a compact **Test Garment Fixture Selector** (for `G1–G6` + optional photo picker) in `ApproachTwoLabScreen`, and extend garment items with optional `{ category?, sizeLabel?, specsCm?, fabricStretch? }` so the Fit Engine runs cleanly. |
| **Visual Output Display** (`ApproachTwoLabScreen.tsx` L259–263) | Renders JSON `measurements` and `raw` text only; does not display `avatar.previewUri` or `tryon.renderUri` images. | Render `<RNImage>` previews for `avatar.previewUri` and `tryon.renderUri` plus a structured **Fit Delta Summary** card (per-zone ease + verdict) for immediate visual-first grading on device. |

---

## 6. Measurable Proof-of-Concept (PoC) Test Plan

### Test Corpus & Capture Protocol

1. **Subjects (3 Real Test Subjects):**
   - Reuse the 3 real subjects (diverse body types/heights) captured via `ApproachTwoLabScreen`: 4 views (`front`, `right`, `back`, `left`), 1× main rear lens, 2.2–3.0 m distance, chest camera height, plain wall, neutral fitted attire (fitted tee + fitted shorts/leggings), A-pose (~20–30° arm abduction).
   - **Ground-Truth Tape Sheet (Recorded Independently):** `height`, `chest`, `waist`, `hips`, `shoulder_width`, `inseam`, `sleeve_length` (all recorded in inches and cm).
   - **Two Measurement Evaluation Modes per Subject:**
     - **Mode M-Blind (Height-Only):** Only `heightIn` entered in Lab UI (`waistIn = null`, `chestIn = null`) — measures raw vision accuracy across all circumferences.
     - **Mode M-Calibrated (Tape-Anchored):** `heightIn + waistIn + chestIn` entered — measures held-out accuracy (`hips`, `shoulders`, `inseam`, `sleeve`) and anchor fidelity.

2. **Test Garment Set (6 Real Physical Garments):**
   - **G1 — Everyday Fitted Cotton Tee (Subject's True Size):** Baseline single-top photorealism + ideal-fit test.
   - **G2 — Intentionally Undersized Top (1–2 Sizes Too Small, Low-Stretch):** Critical **fit-delta stress test** — must be flagged `Too Tight / Size Up` analytically and visually reflect tight/short fit.
   - **G3 — Intentionally Oversized Hoodie or Jacket (1–2 Sizes Too Large):** Tests loose volume, dropped shoulder/hem, and `Oversized / Relaxed` verdict.
   - **G4 — Graphic / Logo / Striped Top:** Tests fine print, text legibility, and pattern preservation.
   - **G5 — Tailored Pants / Jeans (Known Waist × Inseam Tag):** Tests lower-body try-on + waist/hip/inseam fit calculation.
   - **G6 — Multi-Garment Outfits (`G1 + G5` 2-piece; `G1 + G5 + G3` 3-piece):** Tests layering, waistband transition, and outerwear occlusion.

3. **Physical Try-On Ground Truth:**
   - Photograph each subject physically wearing at least **3 of the test garments** (`G1`, `G2` or `G3`, and `G5`) in the same standing pose. These real photos serve as the objective ground truth for visual believability and visual fit-delta scoring.

---

### Sequential Go / No-Go Gates & Pass/Fail Thresholds

| Gate | Scope | Measurement Protocol | Hard PASS Threshold | Hard FAIL / Escalation Action |
| :--- | :--- | :--- | :--- | :--- |
| **A2-1: Measurement Oracle** *(Direction C)* | `capture → measure` on 3 subjects × 2 modes + repeat capture | Compare extracted cm/in against physical tape sheet across 7 dimensions. | • **Mode M-Calibrated (held-out + anchored):** Overall circumference **MAE < 2.0 cm (< 0.79 in)** *(beats legacy M1b gate)*<br>• **Mode M-Blind (height-only):** Circumference **MAE ≤ 3.5 cm (1.38 in)**<br>• **Linear lengths (inseam/torso/sleeve):** **MAE ≤ 1.8 cm (0.71 in)**<br>• **Repeatability (2 captures 5 min apart):** **≤ ±1.0 cm**<br>• **QA rejection:** 100% catch of missing front / cropped feet / extreme tilt | If M-Blind > 3.5 cm or M-Calibrated ≥ 2.0 cm: calibrate zone shape-factors $k_{\text{zone}}$ on ANSUR II or upgrade segmentation to `SAM 2` + `Sapiens-Pose` on Colab before proceeding. |
| **A2-2: Canonical Photo Twin** *(Direction B-light)* | `avatar` stage on 3 subjects (compare Mode 3A clean-BG vs. Mode 3B studio twin) | Blind review (J + 2 reviewers, 1–5 realism scale) + automated silhouette ratio + ArcFace cosine check. | • **Photoreal believability:** Mean **≥ 4.0 / 5.0**, zero subjects `< 3.5` (*reads as real photo, not 3D render*)<br>• **Proportion drift vs. Stage 2 front mask:** Shoulder/waist/hip width-to-height ratios within **≤ 4.0%**<br>• **Face identity similarity (ArcFace):** **≥ 0.65** | If Mode 3B drifts > 4% or alters face/body shape: default PoC to **Mode 3A (real clean-BG photo)** and restrict Mode 3B to bulky-capture fallback only. |
| **A2-3: Garment Digitization & Analytical Fit** *(Direction D + Fit Engine)* | Digitize `G1–G5`; run Fit Engine across all 3 subjects (15 subject×garment pairs) | Compare extracted garment cm vs. physical tape on garment; compare Fit Verdict vs. real physical try-on. | • **Size-chart parsing:** **≥ 95%** exact numeric field match<br>• **Flat-lay + reference card measurement:** **MAE ≤ 1.5 cm (0.6 in)**<br>• **Fit verdict agreement vs. real try-on:** **≥ 85%** exact/adjacent tier<br>• **Critical mismatch detection:** **100%** (`G2` flagged `Too Tight`; `G3` flagged `Oversized`; zero false `Ideal Fit` on unwearable items) | Tune category ease tables and fabric stretch multipliers; require Tier 1 (chart) or Tier 2 (reference card) input during onboarding if Tier 3 priors miss > 15%. |
| **A2-4: Try-On Photorealism & Fit Delta** *(Direction A)* | 24 renders (3 subjects × `G1–G5` single + `G6` multi) vs. real physical try-on photos | Blind rating (J + 2 reviewers) + color ΔE00 + landmark placement vs. real photo + identity/proportion gate. | • **Photoreal believability:** Mean **≥ 4.0 / 5.0**; **≥ 75%** pass quick-glance real-photo test<br>• **Garment fidelity:** Primary swatch **ΔE00 ≤ 8.0**; `G4` logo/print legible without garbled text in **≥ 85%**; **0%** phantom limbs/melted hands<br>• **Visual fit delta vs. real photo:** Hemline & sleeve-end placement error **≤ 2.5 cm (1.0 in)** equivalent; `G1` vs. `G2` vs. `G3` fit visually distinguishable in **≥ 80%** of comparisons<br>• **Multi-garment (`G6`):** 2-piece **≥ 80%** clean; 3-piece **≥ 70%** clean<br>• **Post-try-on retention:** Face similarity **≥ 0.60**; body-width drift **≤ 5.0%** | If FASHN/Gemini safety filters block > 5% OR hemline/ease visual error > 2.5 cm: activate **Backup Approach (`CatVTON` + metric-scaled agnostic mask on Colab L4)** and re-score the same 24-render matrix. |
| **A2-5: Ops, Latency, Cost & Compliance** | Full timed end-to-end runs logged via Lab harness | Wall-clock timing, API billing logs, static infra audit. | • **Onboarding (`capture → measure → avatar`):** **≤ 45s** p50 (**≤ 75s** p95), **≤ $0.15 / subject**<br>• **Garment digitization:** **≤ 15s** p50, **≤ $0.05 / item**<br>• **Try-on (cache miss):** **≤ 20s** p50 single / **≤ 30s** p50 multi, **≤ $0.10 / render** *(cache hit < 500ms, $0)*<br>• **Hard Rule:** **0%** AI inference/weights on iMac; zero AI keys in Expo bundle | Optimize parallel Stage 2 API calls, enforce 1K default output resolution for MVP, and enable render caching before beta. |

### A/B Comparison Benchmark Against Frozen 3D Path
At completion of `A2-4`, assemble a **3-column visual comparison sheet** per subject:
1. **Real physical try-on photo** (Ground Truth)
2. **Frozen 3D M3a / M-R1 render** (Deprecated Baseline)
3. **Approach 2 Try-On render + Fit Delta Card** (Candidate MVP)

**Exit Decision Rule:** Approach 2 replaces the 3D path permanently if it passes **A2-1 through A2-5** AND beats the frozen 3D render unanimously on photorealism and perceived fit trust in J's side-by-side review.

### Suggested PoC Timeline (~5–7 Working Days)
- **Days 1–2:** Stand up stateless Engine Server endpoints (`/v2/measure`, `/v2/avatar`, `/v2/garments/digitize`, `/v2/tryon`), wire `lib/approach2/pipeline.ts` + minor Lab UI preview/fixture extensions, run **A2-1** on 3 subjects.
- **Days 3–4:** Execute **A2-2** (Photo Twin) and **A2-3** (Garment Digitization + Analytical Fit Engine) on `G1–G5`.
- **Days 5–6:** Execute **A2-4** (24-render matrix on Primary; trigger Backup `CatVTON` Colab comparison if any threshold misses or for cost/fit benchmarking) and **A2-5** timing/cost audit.
- **Day 7:** Compile A/B visual comparison dossier vs. frozen 3D path → **Final Go / No-Go Sign-Off**.

---

## 7. Per-Stage Latency & Cost Estimates (Budget-Conscious MVP)

*Pricing reflects current pay-as-you-go API rates (as of late 2026): `Gemini 2.5 Flash` ($0.30/1M in, $2.50/1M out), `Gemini 3.1 Flash Image` (~$0.04–$0.067 per 1K image), `FASHN v1.6` ($0.075/image on-demand; ~$0.05 committed), `fal.ai` BiRefNet (~$0.002/image) & `FLUX.2 VTON LoRA` (~$0.021/MP), Colab L4 ($0 marginal on existing Google AI Ultra plan; ~$0.005–$0.01/render on RunPod L4 spot).*

### Per-Stage Breakdown

| Pipeline Stage | Frequency | Primary Path (API-First) Latency (p50 / p95) | Primary Cost / Run | Backup Path (Colab L4 / Open-Weight) Latency (p50 / p95) | Backup Cost / Run |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Capture + Resize + Upload** (`capture`) | Once / scan | 1.5–3s / 5s | ~$0.0001 | 1.5–3s / 5s | ~$0.0001 |
| **2. Measurement Oracle** (`measure`: 4× seg + pose + photogrammetry + `Gemini 2.5 Flash` QA) | Once / scan | 5–9s / 14s | **$0.010** *(4× fal BiRefNet $0.008 + Gemini Flash $0.0025)* | 6–10s / 18s *(warm Colab L4)* | **$0.0025** *(Colab $0 + Gemini Flash)* |
| **3a. Avatar — Mode 3A** (`clean-real-photo` studio composite) | Once / scan | 0.5s / 1.5s | **$0.000** | 0.5s / 1.5s | **$0.000** |
| **3b. Avatar — Mode 3B** (`canonical-studio-twin` via `Gemini 3.1 Flash Image`, 1K) | Once / scan *(only if bulky capture)* | 8–14s / 24s | **$0.050–$0.067** *(up to $0.13 w/ Pro)* | N/A *(uses Mode 3A)* | **$0.000** |
| **4a. Garment Digitization** (clean/retail photo: BiRefNet + `Gemini 2.5 Flash` + math) | Once / garment | 3–5s / 9s | **$0.004** | 3–6s / 10s | **$0.002** |
| **4a-norm. Garment Flat-Lay Norm** *(optional, crumpled/on-body uploads only)* | Optional / garment | 8–12s / 20s | **$0.050** | 8–12s / 20s | **$0.050** *(or skip)* |
| **4b. Analytical Fit Engine** (body vs. garment ease math) | Every try-on | <0.05s / 0.1s | **$0.000** | <0.05s / 0.1s | **$0.000** |
| **4c. Try-On — Single Garment** (cache miss) | Per unique outfit | **FASHN v1.6:** 8–15s / 25s | **$0.075** *(~$0.05 vol)* | **CatVTON (Colab):** 8–14s / 22s<br>**FLUX.2 VTON (fal):** 6–12s / 18s | **$0.000** *(Colab)* / **$0.008** *(RunPod)* / **$0.021** *(fal)* |
| **4c. Try-On — Multi-Garment / Fit-Conditioned** (cache miss) | Per unique outfit | **Gemini 3.1 Flash Image:** 9–15s / 26s | **$0.050–$0.067** | **CatVTON 2-pass (Colab):** 16–26s / 40s | **$0.000** *(Colab)* / **$0.016** *(RunPod)* |
| **4c. Try-On — Cache Hit** (Supabase / R2) | Repeat views | **0.2–0.4s** | **$0.000** | **0.2–0.4s** | **$0.000** |

### Budget Rollup (PoC & MVP Unit Economics)

| Scenario | Assumptions | Primary API-First Cost | Hybrid / Backup Scale Cost |
| :--- | :--- | :--- | :--- |
| **Full PoC Validation Run** *(this phase)* | 3 subjects, 6 garments, ~60 total renders (24 scored + retries + A/B tests) | **~$5.50 – $9.50 total** *(hard cap < $20)* | **~$1.50 – $3.00 total** *(on Colab AI Ultra)* |
| **Active User — Month 1 (MVP)** | 1 body scan (50% Mode 3A / 50% Mode 3B) + 10 garments digitized (3 normalized) + 20 unique outfit try-ons | **~$1.40 – $1.65 / user** | **~$0.25 – $0.45 / user** *(RunPod / fal.ai open-weight)* |
| **Active User — Ongoing Month** | 3 new garments + 10 new unique try-ons (rest served from render cache) | **~$0.65 – $0.75 / user / mo** | **~$0.10 – $0.22 / user / mo** |

**Budget Verdict:** The **Primary API-First path** requires **under $10 in total API spend** to execute the entire PoC and prove the MVP bar with zero GPU ops burden. Once validated for consumer scale (where free-tier unit economics matter), shifting routine single-garment try-ons onto the **Backup open-weight tier** cuts variable try-on cost by **70–85%** without changing a single line of mobile UI, measurement logic, or fit math.

---

## 8. Recommended Next Steps (Upon J Sign-Off)

1. **Approve Primary (`C + D + B-light + A`) + Backup (`CatVTON` metric-masked) selection** and provision API keys (no FASHN key — open weights only per 2026-12-19 policy) strictly on the Engine Server (never in Expo or on iMac).
2. **Stand up the minimal Engine Server** (4 stateless endpoints + Supabase Storage `approach2-artifacts` bucket + render cache table).
3. **Wire `lib/approach2/pipeline.ts` + minor Lab UI extensions** (independent `measure` stage status, `G1–G6` test garment picker, preview image cards, and Fit Delta readout).
4. **Run Gate `A2-1` first** on the 3 test subjects to verify `< 2.0 cm` calibrated MAE before spending time on downstream try-on tuning.
5. **Execute `A2-2` → `A2-5` and deliver the A/B Visual Comparison Sheet** (Real Try-On vs. Frozen 3D vs. Approach 2) for the final Go/No-Go decision.
