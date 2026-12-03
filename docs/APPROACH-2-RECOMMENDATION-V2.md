# Approach 2 — Digital Wardrobe Re-Approach Recommendation (V2 — Outfit-First, Self-Hosted Open-Weight Stack)

**Date:** 2026-11-30 | **Status:** SUPERSEDES V1 (`docs/APPROACH-2-RECOMMENDATION.md`) | **Scope:** Refactored deliverable per `docs/APPROACH-2-BRIEF.md` §4 & **§7 ADDENDUM**  
**Frozen Path (Untouched):** 3D Mesh / MHR / Anny / M0–M3a / M-R1–M-R7 (preserved solely for A/B visual comparison)

---

## 0. Supersession Notice & Delta vs. V1

This document **supersedes [APPROACH-2-RECOMMENDATION.md](APPROACH-2-RECOMMENDATION.md) (V1)** wherever V1 conflicts with J's two binding Hard Constraints in `docs/APPROACH-2-BRIEF.md` §7 ADDENDUM:

1. **MULTI-GARMENT IS THE CORE:** Outfit-first architecture; 2–4 garment composition (including tucked/untucked transitions and open outerwear occlusion) is the **primary render path**. Single-garment commercial APIs are rejected. Sequential multi-pass pipelines are allowed **only** with occlusion-aware layering order, deterministic masks, and mandatory inter-pass QA gates.
2. **WE BUILD IT OURSELVES:** All pixel synthesis (multi-garment try-on, avatar normalization, garment flat-lay normalization) and perception utilities run on **self-hosted open weights** deployed to **our own Colab L4 (24 GB VRAM) GPU worker** using the existing spike pattern (Drive-cached weights, zip/repo deploy, Supabase job queue). Hosted inference marketplaces (`fal.ai`, etc.) are **not** primary runtimes (cost/fallback reference only). Closed managed APIs are permitted **only** for non-synthetic QA/parsing roles, each with a named self-hosted open fallback.

### Explicit Survival vs. Supersession Matrix

| V1 Component | Status in V2 | Concrete Change |
| :--- | :--- | :--- |
| **Core Thesis:** Decouple Metric Fit Truth from Pixel Synthesis, then re-couple explicitly | **SURVIVES** | Strengthened for multi-garment stacking (outerwear ease accounts for inner-layer bulk). |
| **Stage 1:** 4-slot Capture (`front/right/back/left`) + Tape Calibration (`heightIn/waistIn/chestIn`) | **SURVIVES** | Unchanged; still inches-native in Expo UI. |
| **Stage 2:** Measurement Oracle (Ramanujan photogrammetry + ANSUR II zone shape factors + tape anchor) | **SURVIVES (Re-hosted)** | Segmentation (`BiRefNet`) & pose (`DWPose`/`RTMPose`) move from `fal.ai` → **self-hosted Colab L4**. VLM capture/loft audit keeps `Gemini 2.5 Flash` (non-synthetic QA) with named open fallback **`Qwen2.5-VL-7B-Instruct` (4-bit)** on Colab L4. |
| **Stage 3:** Canonical Photo Twin (Mode 3A real-photo clean studio composite + Mode 3B studio normalization) | **SURVIVES (Re-hosted)** | Mode 3A stays `$0` real-photo default. Mode 3B replaces closed `Gemini 3.1 Flash Image` with self-hosted **`Qwen-Image-Edit-2511` / `FLUX.2 [klein] 4B`** on Colab L4. |
| **Stage 4a:** 3-Tier Garment Digitization (retail chart / flat-lay + reference card / category prior) | **SURVIVES (Re-hosted)** | Cutout (`BiRefNet`) & optional flat-lay normalization (`Qwen-Image-Edit-2511` / `FLUX.2 [klein] 4B`) move to **Colab L4**. Tag/chart parsing keeps `Gemini 2.5 Flash` (non-synthetic) with **`Qwen2.5-VL-7B-Instruct`** open fallback. |
| **Stage 4b:** Deterministic Analytical Fit Engine (Engine Server CPU, `<50 ms`, `$0`) | **SURVIVES (Extended)** | Extended to **multi-garment stacked fit math** (computes per-garment ease deltas *plus* inter-layer bulk conflicts, e.g. fitted jacket over thick hoodie). |
| **Stage 4c (V1):** `FASHN v1.6` API (single-item) + `Gemini 3.1 Flash Image` (multi-item) | **REJECTED / SUPERSEDED** | Replaced completely by **self-hosted open-weight Outfit-First synthesis on Colab L4** (Track 1 Primary + Track 2 Backup DAG). |
| **Runtime (V1):** `fal.ai` managed perception/VTON APIs | **REJECTED AS RUNTIME** | Demoted strictly to documented **cost/fallback reference**; zero primary runtime dependency. |
| **Harness & QA Gates:** `ApproachTwoLabScreen`, `lib/approach2/`, `A2-1`–`A2-5`, iMac Hard Rule | **SURVIVES (Extended)** | Extended to **Outfit-First** (`OutfitSpec`, persisted combinations, tucked/outerwear controls, inter-pass & multi-garment QA gates). |

---

## 1. Executive Summary & Selected Open-Weight Architecture

### The Honest State of Open-Weight Multi-Garment VTON (2025/2026)

A disciplined build-it-ourselves plan must start with an **unvarnished assessment of the open-weight field** (per Addendum §7.2):

1. **Gap #1 — No turnkey, Apache-2.0, dedicated single-pass 3–4 garment VTON checkpoint exists off the shelf.**
   - Classic dedicated VTON models (`CatVTON`, `IDM-VTON`, `OOTDiffusion`, `StableVITON`, `FitDiT`, `Leffa`, `CatVTON-FLUX`, and self-hosted `FASHN VTON v1.5`) are all fundamentally **single-garment-per-pass** architectures trained on VITON-HD / DressCode.
   - Academic native multi-garment papers (`AnyDressing` CVPR 2025, `Any2AnyTryon` ICCV 2025, `MuGa-VTON`, `AnyFit`) either rely on dated SD 1.5 backbones (capping photorealism at 576×768), carry non-commercial academic licenses, or lack production-grade public checkpoints for arbitrary 3–4 layer tucked/open-outerwear combinations.
2. **Gap #2 — The Commercial Licensing Cliff in Open-Weight VTON.**
   - Nearly every famous academic VTON checkpoint (`CatVTON`, `FitDiT`, `IDM-VTON`, `OOTDiffusion`, `StableVITON`, `CatVTON-FLUX`, `FLUX.1-dev`, `FLUX.2 [dev]`, `FLUX.2 [klein] 9B`, `TryOffDiff` SSPL, and `InsightFace buffalo_l` weights) carries **Non-Commercial (CC-BY-NC / BFL Non-Commercial)** terms. They are legal for our PoC benchmarks and R&D, **not** for commercial app launch without relicensing.
3. **The 2025/2026 Breakthrough That Unlocks Both Constraints:**
   - **Unified Multi-Reference DiT Edit Models** — specifically **`Qwen-Image-Edit-2511`** (20B DiT + Qwen2.5-VL front-end, **Apache-2.0**) and **`FLUX.2 [klein] 4B`** (4B rectified flow transformer, **Apache-2.0**) — natively accept **multiple reference images simultaneously** (`[avatar, bottom, top, outerwear]`) in one joint attention pass, understand tucked/untucked and open-jacket semantics natively, fit inside a **24 GB Colab L4**, and are **Apache-2.0 commercially clean**.
   - Meanwhile, **`FASHN VTON v1.5`** (`fashn-AI/fashn-vton-1.5` — *the self-hosted open-weight Apache-2.0 model, NOT the rejected commercial FASHN v1.6 API*) plus **`FitDiT` / `CatVTON`** provide ultra-sharp, metric-maskable single-pass engines that can be compiled into an **Engineered Occlusion-Aware Multi-Pass DAG** with deterministic masks and inter-pass QA gates.

### Selected Self-Hosted Strategy (Both Tracks on Colab L4)

| Track | Architecture Name | Primary Open-Weight Stack (Colab L4, 24 GB) | Multi-Garment Mechanism | Commercial Path |
| :--- | :--- | :--- | :--- | :--- |
| **PRIMARY (`Track 1`)** | **Outfit-First Unified Multi-Ref DiT + Metric Conditioning** | **`Qwen-Image-Edit-2511`** (NF4/Q4, ~14–16 GB VRAM) + `Qwen-Image-Lightning` (8-step LoRA) — co-benchmarked with fast sibling **`FLUX.2 [klein] 4B`** (~8–13 GB VRAM) | **Native single-pass joint composition** for 2–3 garments (`[avatar + metric fit guide + bottom + top + outerwear]`); 2-stage joint composition for 4-garment stacks. Post-render pixel-lock restores face/hair/hands/background. | **100% Apache-2.0** end-to-end; LoRA-trainable on L4 (`FLUX.2 [klein] 4B`) or rented A100 (`Qwen-Image-Edit-2511`). |
| **BACKUP / PRECISION VARIANT (`Track 2`)** | **Deterministic Occlusion-Aware Multi-Pass VTON DAG** | **`FitDiT`** (PoC leader for dilated size-aware masks & frequency texture loss, ~14 GB) / **`CatVTON`** (~9 GB, explicit masks) + **`FASHN VTON v1.5` open weights** (Apache-2.0, ~8 GB pixel-space MMDiT) | **Topological Z-Index Compiler + Metric-Scaled Deterministic Masks** (auto-inverts pass order for `tucked` vs. `untucked`; uses **split-lapel hollow-center occlusion masks** for open jackets) + **3 mandatory Inter-Pass QA Gates**. | PoC uses `FitDiT`/`CatVTON` for benchmark ceiling; commercial production uses **Apache-2.0 `FASHN VTON v1.5`** (base layers) + **Track 1** (outerwear/harmonization). |

> **Why Track 1 is Primary and Track 2 is Backup (plus Hybrid Option):**
> Track 1 treats **multi-garment outfits as a single joint generative problem** — solving open-jacket overlap, tucked waistbands, cross-garment cast shadows, and Fit Engine text/drape directives natively on Apache-2.0 weights. Track 2 exists on the **exact same Colab L4 worker** as our deterministic safety net (and high-detail logo refiner) if off-the-shelf Track 1 loses micro-print fidelity (`G4`) or metric hem accuracy prior to Phase 2 LoRA fine-tuning.

---

## 2. Evaluation of the 2025/2026 Open-Weight VTON & Multi-Garment Field

All candidates below were evaluated strictly against our **NVIDIA L4 (24 GB VRAM)** ceiling, **2–4 garment outfit-first** requirement, and **self-hosted commercial viability**:

| Model (HF / Repo) | Paradigm & Native Multi-Garment? | Peak VRAM on L4 (24 GB) | Est. L4 Latency (3-Garment Outfit) | Pattern / Logo Fidelity | Fit & Layering Control | Weight License | V2 Role & Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen-Image-Edit-2511`** (`Qwen/Qwen-Image-Edit-2511` + NF4/FP8 + Lightning 8-step) | Unified 20B DiT + Qwen2.5-VL; **YES — native multi-image (2–3 garments in 1 pass)** | **14–16 GB** (NF4/Q4)<br>20–21 GB (FP8, tight) | **22–38s** (8-step Lightning)<br>55–85s (20-step) | **High** (slight softening on tiny text off-the-shelf; fixable w/ LoRA) | **Best** (native tucked/untucked, open jacket, fit-delta prompts + spatial guides) | **Apache-2.0** ✅ | **PRIMARY (`Track 1A`)** — Best native multi-garment open model + unifies Mode 3B avatar & flat-lay norm. |
| **`FLUX.2 [klein] 4B`** (`black-forest-labs/FLUX.2-klein-4B`) | Unified 4B Rectified Flow DiT; **YES — native multi-reference editing** | **8–13 GB** (FP8 / BF16) | **8–16s** (base 28–50 step; ~3s distilled) | **Med–High** (smaller capacity than 20B; shines once LoRA fine-tuned) | **High** (native multi-ref + fast iteration; **LoRA-trainable directly on our 24 GB L4 in ~1 hr**) | **Apache-2.0** ✅ | **PRIMARY FAST SIBLING (`Track 1B`)** — Co-benchmarked in A2-4; top candidate for Phase 2 custom multi-garment LoRA. |
| **`FLUX.2 [klein] 9B` & `FLUX.2 [dev]` (32B)** | Unified Multi-Ref DiT; **YES — native multi-reference** | 9B: ~16–19 GB (FP8)<br>32B: ~22–24 GB (INT4 + CPU offload) | 9B: 18–30s<br>32B: 60–110s | **Very High** | **High** | **BFL Non-Commercial** ❌ | **PoC Quality Ceiling Reference Only** — Blocked from commercial launch without BFL license; 32B too tight/slow on L4. |
| **`FLUX.1 Kontext [dev]`** (12B + Try-On LoRAs) | Context-concat DiT; **Partial** (dual-image context; 3+ garments require tiling/passes) | **16–20 GB** (FP8/NF4) | 35–55s (multi-pass) | **High** | **Med–High** | **FLUX.1 Non-Commercial** ❌ | **Superseded by `FLUX.2 [klein]` & `Qwen-Image-Edit-2511`** (better native multi-ref + Apache-2.0). |
| **`FASHN VTON v1.5` (Open Weights)** (`fashn-AI/fashn-vton-1.5`) *(NOT v1.6 API)* | 972M Pixel-Space MMDiT (no VAE!), maskless; **NO — 1 garment/pass** (`576×864`) | **8–10 GB** (BF16; ~2 GB disk!) | **24–36s** (3 sequential passes + QA) | **Best-in-Class** (pixel-space avoids VAE blur; preserves tattoos & logos) | **Medium** (maskless = great natural drape, *but* harder to force split-lapel open outerwear or exact mask dilation) | **Apache-2.0** ✅ | **BACKUP BASE-LAYER ENGINE (`Track 2-Commercial`)** — Best Apache-2.0 single-pass engine for inner tops/bottoms; pairs with Track 1 for outerwear. |
| **`FitDiT`** (`BoyuanJiang/FitDiT`) | SD3/DiT VTON w/ frequency texture loss + dilated-relaxed masks; **NO — 1 garment/pass** | **12–16 GB** (BF16) | **45–65s** (3-pass DAG) | **Very High** (frequency loss excels on stripes/text) | **Very High** (explicitly designed for size-aware dilated-relaxed masks!) | **CC-BY-NC-SA 4.0** ❌ | **BACKUP BENCHMARK LEADER (`Track 2A`)** — Best off-the-shelf metric-masked multi-pass VTON for PoC; non-commercial blocks prod. |
| **`CatVTON`** (`zhengchong/CatVTON`) | Lightweight UNet spatial concat; **NO — 1 garment/pass** (`1024×768`) | **8–10 GB** (BF16) | **28–42s** (3-pass DAG) | **Medium** (softer micro-text vs. DiT/pixel-space) | **High** (obeys deterministic metric & split-lapel occlusion masks cleanly) | **CC-BY-NC-SA 4.0** ❌ | **BACKUP FAST DAG (`Track 2B`)** — Fastest deterministic-mask multi-pass baseline for PoC mask debugging. |
| **`CatVTON-FLUX`** (`xiaozaa/catvton-flux-alpha`) | FLUX.1-Fill 12B concat; **NO — 1 garment/pass** | **19–23 GB** (NF4/FP8 + offload; OOM risk!) | **75–110s** (3-pass DAG) | **Very High** | **High** | **FLUX.1 Non-Commercial** ❌ | **Rejected for L4 Primary** — Too tight on 24 GB L4, too slow for 3-pass outfits, non-commercial. |
| **`Leffa`** (`franciszzj/Leffa`, CVPR 2025) | Flow-field attention regularization; **NO — 1 garment/pass** | **12–16 GB** (FP16) | **42–60s** (3-pass DAG) | **High** (minimal texture warp distortion) | **Med–High** | **MIT Code** (verify weight license) ⚠️ | **Track 2 Alternate** — Strong drop-in verifier if `FitDiT` fails logo/flow tests. |
| **`AnyDressing`** (CVPR 2025) & **`Any2AnyTryon`** (ICCV 2025) | GarmentsNet+DressingNet (SD1.5) / Adaptive PosEmb (FLUX); **YES — multi-garment** | AnyDressing: ~10–14 GB<br>Any2Any: ~18–21 GB (FP8) | 18–35s | **Med** (`AnyDressing` capped by SD1.5 `768×576`) | **Med** (limited outerwear/tuck control) | **Academic / Non-Commercial** ❌ | **Ruled Out as Primary** — SD1.5 photorealism gap (`AnyDressing`) and early research stability (`Any2AnyTryon`). |
| **`MuGa-VTON` / `AnyFit`** (2025/2026 DiT papers) | Joint A-DiT / Hydra multi-garment tokens; **YES — native multi-garment** | ~16–24 GB (est.) | N/A | High (paper) | High (paper) | **No commercial turnkey weights** ❌ | **Documented Open-Weight Gap** — Watchlist only; architecture inspires our Phase 2 LoRA design. |
| **`OmniGen2`** (BAAI) & **`DreamO`** (ByteDance) | General multimodal / customization; **YES — multi-ref** | 14–20 GB | 25–45s | **Med** (`OmniGen2` weaker cloth realism; `DreamO` FLUX.1-dev NC base) | **Med** | `OmniGen2`: Apache-2.0<br>`DreamO`: Apache-2.0 adapter / NC base | **Ruled Out as Primary** — Outperformed on human/fabric photorealism by `Qwen-Image-Edit-2511` & `FLUX.2 [klein]`. |
| **`IDM-VTON` / `OOTDiffusion` / `StableVITON`** | 2024 SDXL / SD1.5 VTON; **NO — 1 garment/pass** | 12–18+ GB | 45–80s (3-pass) | **Med** (outclassed by `FitDiT` / `FASHN v1.5` / `Leffa`) | **Low–Med** | **CC-BY-NC / Non-Com** ❌ | **Explicitly Retired** — Obsoleted by 2025/2026 DiT & pixel-space models; heavier VRAM & non-commercial. |

---

## 3. Outfit-First Multi-Garment Architecture (2–4 Garments, Tucked/Untucked, Outerwear Occlusion)

### End-to-End Self-Hosted Topology (Zero AI Logic on iMac)

```mermaid
flowchart LR
    subgraph App["Expo App (Capture, Outfit Builder & Display Only)"]
        C1["4-Slot Capture + Tape Calibration"]
        OB["Outfit Builder UI\n(2-4 Garments + Tuck/Closure Flags)"]
        UI["Outfit Viewer + Per-Garment\nFit Delta & Layer Stack Card"]
    end

    subgraph Engine["Engine Server (Stateless CPU Orchestrator + Math)"]
        PHOTO["Photogrammetry Solver\n(Ramanujan + ANSUR II + Tape)"]
        FIT["Stacked Analytical Fit Engine\n(Per-Garment Ease + Layer Bulk)"]
        COMP["Outfit Z-Index Compiler\n& Deterministic Cache Key"]
        QA_CPU["Silhouette Drift & Seam\nMetrics + Job Router"]
        VLM_OPT["Non-Synthetic QA/Parsing\nGemini 2.5 Flash (API)\nFallback: Qwen2.5-VL (Colab)"]
    end

    subgraph Supa["Supabase (State, Job Queue & Artifact Cache)"]
        DB["Postgres: subjects, garments,\noutfits, approach2_jobs"]
        STORE["Storage: approach2-artifacts\n& Cached Outfit Renders"]
    end

    subgraph Colab["Self-Hosted Colab L4 GPU Worker (24 GB VRAM, Drive-Cached Weights)"]
        PERC["Perception Suite (MIT/Apache-2.0)\nBiRefNet + DWPose + SegFormer"]
        T1["Track 1 Primary (Apache-2.0)\nQwen-Image-Edit-2511 NF4\n+ FLUX.2 klein 4B"]
        T2["Track 2 Backup DAG\nFitDiT / CatVTON /\nFASHN VTON v1.5 Open"]
        IPQA["Inter-Pass & Final QA Gate\nArcFace + Occlusion PSNR\n+ Face/Hand Pixel-Lock"]
    end

    C1 --> Engine
    OB --> COMP
    COMP --> FIT
    FIT --> DB
    Engine <--> VLM_OPT
    Engine <--> DB
    DB <-->|"Poll approach2_jobs\n(zip deploy + Drive cache)"| Colab
    PERC -->|"Masks + Keypoints"| PHOTO
    T1 --> IPQA
    T2 --> IPQA
    IPQA -->|"Pass -> Upload"| STORE
    STORE --> UI
```

### First-Class Persisted Entity: `OutfitSpec`

An **Outfit** is never an ephemeral single-garment call; it is a persisted, versioned, deterministically cacheable graph of 1–4 garments + styling state:

```json
{
  "outfit_id": "out_9f4c2a",
  "avatar_id": "av_subj01_v2",
  "cache_key": "sha256(avatar_hash + sorted_layers_with_sizes + styling + engine_ver)",
  "styling": {
    "tuck_mode": "untucked | tucked | french_tuck",
    "outerwear_closure": "open | zipped | buttoned",
    "sleeve_style": "full | rolled"
  },
  "layers": [
    { "garment_id": "g_jeans_32x30", "slot": "bottom", "z_index": 10, "size": "32x30" },
    { "garment_id": "g_tee_M", "slot": "inner_top", "z_index": 20, "size": "M" },
    { "garment_id": "g_jacket_L", "slot": "outerwear", "z_index": 30, "size": "L" }
  ]
}
```

### Multi-Garment Layering & Pass Architecture (2–4 Garments)

#### A. Track 1 Primary — Native Multi-Reference Joint Composition (`Qwen-Image-Edit-2511` / `FLUX.2 [klein] 4B`)

Instead of blindly daisy-chaining 1-item models, Track 1 compiles the `OutfitSpec` + Fit Engine deltas into a **Joint Conditioning Bundle**:

1. **Deterministic Metric Fit Guide Map (Engine Server + Colab Perception, `<0.5s`):**
   - From the avatar's `DWPose` skeleton, `fashn-human-parser` / `SegFormer` 18-class parsing map, and Stage 2 `px_per_cm` ruler, compute exact pixel rows for **each garment's real physical boundaries**:
     - `bottom` waist row & ankle/hem row (`inseam_cm × px_per_cm`),
     - `inner_top` shoulder seam, sleeve end (`sleeve_cm × px_per_cm`), and bottom hem (`body_length_cm × px_per_cm`),
     - `outerwear` dropped shoulder, cuff row, coat length, and **open front lapel geometry**.
   - Translate per-garment Fit Engine deltas into concise, concrete **spatial drape directives** (e.g., *"inner cotton tee tucked cleanly inside high-rise denim waistband with slight fabric blousing; olive chore jacket worn open over the tee revealing the center 35% of the tee's chest graphic; jacket hem ends 2 in below hip bone; sleeves reach wrist bone"*).
2. **Pass Execution by Outfit Complexity:**
   - **2-Garment Outfit (`bottom + top`, tucked or untucked):** **1 Single Joint Pass.** Inputs: `[Photo_Twin, Bottom_Cutout, Top_Cutout]` + structured prompt. Lighting, waistband overlap (tucked vs. untucked), and cast shadows synthesize simultaneously.
   - **3-Garment Outfit (`bottom + inner_top + outerwear`, open or closed):** **1 Single Joint Pass** (4-image context `[Photo_Twin, Bottom, Inner_Top, Outerwear]` in `Qwen-Image-Edit-2511` NF4 or `FLUX.2 [klein] 4B`). *Fallback if 4-image attention dilutes fine print on `inner_top`:* **2-Stage Joint Pass** — Stage A renders `[Photo_Twin + Bottom + Inner_Top]` → **Inter-Pass QA Gate** → Stage B renders `[StageA_Output + Outerwear]` with an explicit center-chest preservation instruction & seam-blended inner-tee pixel protection!
   - **4-Garment Outfit (`bottom + base_top + mid_layer_sweater/vest + outerwear`):** Always **2-Stage Joint Pass** (`[Bottom + Base_Top]` → Inter-Pass QA Gate → `[Mid_Layer + Outerwear]`), keeping max simultaneous garment references ≤ 2 per pass for razor-sharp per-garment attention on 24 GB VRAM.
3. **Deterministic Pixel-Lock Post-Composite (Zero Face/Hand/Background Drift):**
   - Using `BiRefNet` + `SegFormer` (`face`, `hair`, `hands`, `feet`, `background`) masks from the original Canonical Photo Twin, soft-feather composite (`6–10 px` Poisson/alpha feather) untouched face, hands, and studio cyclorama back onto the generated render — **unless** a garment physically covers that region (e.g., long sleeve over wrist, collar over neck, pant hem over shoe top), computed deterministically via mask subtraction (`lock_mask = original_identity_mask - rendered_garment_mask`).

#### B. Track 2 Backup — Deterministic Occlusion-Aware Multi-Pass VTON DAG (`FitDiT` / `CatVTON` / `FASHN VTON v1.5`)

When Track 2 runs (either as A2-4 shootout rival, high-logo fallback, or hybrid inner-layer renderer), it **strictly satisfies Addendum §7.1** via three engineered subsystems:

1. **Z-Index Topological Pass Compiler (Styling-Aware Ordering):**
   - **Case 1 — Untucked (`jeans + tee + open jacket`):**
     - `Pass 1 (bottom)`: Full leg + hip agnostic mask bounded vertically by `inseam_cm`.
     - `Pass 2 (inner_top)`: Metric-scaled torso + sleeve mask overlapping the Pass 1 waistband down to `top_hem_row`. **Pixel-lock:** Pass 1 lower legs below `top_hem_row + 12px` are frozen verbatim!
     - `Pass 3 (outerwear, open)`: **Split-Lapel Hollow-Center Occlusion Mask** — programmatically built from shoulder keypoints + torso centerline. The mask covers shoulders, sleeves, and left/right front jacket panels (`outer 32%` each side + coat drop below hem), while **explicitly masking OUT (freezing) the central `36%` chest/waistband corridor** where Pass 2's tee and Pass 1's belt/waistband remain visible! A `16–20 px` soft feather along the inner lapel edge allows realistic lapel drape and cast shadow onto the tee without mutating the tee's logo or color.
     - `Pass 3 (outerwear, zipped/buttoned)`: Full closed torso/coat mask dilated by outer-over-inner stacked ease (`+3–5 cm`), freezing only collar peek + lower legs below coat hem.
   - **Case 2 — Tucked (`tucked button-down + belted trousers + jacket`):**
     - **Compiler automatically inverts Pass 1 & Pass 2!**
     - `Pass 1 (inner_top)`: Renders shirt full torso + sleeves down past natural waist.
     - `Pass 2 (bottom, waistband-override)`: Renders trousers with top mask boundary set at the **exact natural-waist / high-rise pixel row** (`+12 px` soft tuck-blousing transition band above waistband). Everything above `waist_row - 12px` is **pixel-locked** to Pass 1's shirt — guaranteeing the trouser waistband deterministically occludes the shirt hem with natural tuck folds!
     - `Pass 3 (outerwear)`: Applies the exact same hollow-center open-jacket or closed-coat occlusion mask.
   - **Case 3 — 4-Garment Stack (`base_tee + cardigan/vest + trousers + coat`):**
     - Topological sort: `base_inner → waist-resolved pair → mid_layer (hollow-center if open cardigan/vest, V-neck collar cutout if sweater) → outerwear (wider split-lapel hollow mask)`.

2. **Mandatory Inter-Pass QA Gates (Between Every Pass $k \to k+1$):**
   No pass output advances to Pass $k+1$ (or final delivery) unless all three deterministic gates pass on the Colab L4 worker (`< 0.6s` total):
   - **Gate `IP-1` (Identity & Anatomy Lock):** `ArcFace` cosine similarity `≥ 0.65` vs. Photo Twin + `DWPose` hand/wrist/head keypoint L2 drift `≤ 1.5%` of body height + zero missing hands/extra limbs.
   - **Gate `IP-2` (Occlusion Preservation):** Compute PSNR & L1 pixel diff over the **protected non-mask region** (including visible pixels of Pass $k-1$'s inner garments). Hard threshold: **`PSNR ≥ 38 dB` and `L1 ≤ 0.015`**. Guarantees Pass $k$ never bleeds color, blurs text, or overwrites visible inner layers.
   - **Gate `IP-3` (Layer Boundary & Metric Silhouette Coherence):** Verify (a) rendered garment mask bounding box matches Stage 4b's metric target hem/sleeve/width within `≤ 4.0%`, and (b) boundary Sobel gradient discontinuity along the lapel/waistband seam stays below halo threshold (catching "cut-and-paste sticker" edges).
   - **Failure Recovery:** If any inter-pass gate fails, worker auto-retries that single pass once with adjusted seed + `±4 px` mask feather; if retry fails, escalates that outfit to Track 1 (or flags explicit `qa_warning` with diagnostic metrics — never silently shipping corrupted layers).

---

## 4. What Survives & Non-Synthetic Roles (Compliance with Addendum §7.2)

### Complete Open-Weight Stack & Fallback Matrix

| Subsystem | Role Type | Primary Implementation | Hosting Mode | License | Named Open Fallback (if API) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Capture & Outfit UI** | Client UI | Expo (`ApproachTwoLabScreen` + Outfit Builder) | **Expo App** (iOS/Android) | MIT / App | N/A |
| **2a. Matte, Pose & Human Parsing** | Perception Utility | **`BiRefNet`** (MIT, ~2.5 GB) + **`DWPose`/`RTMPose`** (Apache-2.0, ~1.5 GB) + **`SegFormer-Clothes` / `fashn-human-parser`** (~1.5 GB) | **Colab L4** (self-hosted, Drive-cached) | MIT / Apache-2.0 ✅ | Self-hosted already |
| **2b. Metric Photogrammetry & Stacked Fit Engine** | Deterministic Math | Orthogonal Ramanujan + ANSUR II priors + Tape Anchor + **Stacked Multi-Garment Ease Solver** | **Engine Server** (CPU, Python/FastAPI) | Proprietary (ours) | Self-hosted already |
| **2c. Capture QA & Clothing-Loft Audit** | **Non-Synthetic QA** | **`Gemini 2.5 Flash`** (JSON audit: camera tilt, cropping, clothing tightness) | **Managed API** (Allowed by §7.2) | Commercial API | **`Qwen2.5-VL-7B-Instruct` (4-bit)** on Colab L4 (~7–9 GB VRAM, **Apache-2.0**) |
| **3. Avatar Photoreal Synth** | **Pixel Synthesis** | **Mode 3A (Default):** `BiRefNet` real-photo clean studio composite (`$0`, `0%` drift)<br>**Mode 3B (Bulky Capture):** **`Qwen-Image-Edit-2511` NF4** (or `FLUX.2 [klein] 4B`) | **Colab L4** (self-hosted) | MIT / **Apache-2.0** ✅ | Self-hosted already (Mode 3A fallback if 3B drifts > 4%) |
| **4a. Garment Digitization** | Perception + Non-Synthetic Parse + Optional Pixel Synth | Cutout: **`BiRefNet`** (Colab L4)<br>Tag/Chart/Fabric JSON: **`Gemini 2.5 Flash`** (API)<br>Optional Flat-Lay Norm: **`Qwen-Image-Edit-2511` / `FLUX.2 [klein] 4B`** (Colab L4; *`TryOffDiff` noted as SSPL research-only*)<br>Flat-Lay Ref-Card Math: Engine Server CPU | **Colab L4** + **Engine Server** (+ API for JSON parse only) | MIT / **Apache-2.0** ✅ | For JSON Parse: **`Qwen2.5-VL-7B-Instruct` (4-bit)** on Colab L4 (**Apache-2.0**) |
| **4b. Multi-Garment Outfit Synthesis (CORE)** | **Pixel Synthesis** | **Primary (`Track 1`):** **`Qwen-Image-Edit-2511` NF4 + Lightning 8-step** (co-eval **`FLUX.2 [klein] 4B`**)<br>**Backup (`Track 2`):** **Occlusion-Aware DAG** w/ **`FitDiT`** / **`CatVTON`** (PoC) or **`FASHN VTON v1.5` open weights** (Apache-2.0 prod) | **Colab L4** (self-hosted, Drive-cached) | Track 1 & FASHN v1.5: **Apache-2.0** ✅<br>`FitDiT`/`CatVTON`: CC-BY-NC (PoC only) | Self-hosted already *(Marketplaces like `fal.ai` documented strictly as cost reference in §7)* |
| **5. Inter-Pass & Post-Render QA** | Verification | `ArcFace` cosine similarity (PoC: InsightFace ONNX ~1 GB; Prod: Apache-2.0 AdaFace/FaceNet) + Occlusion PSNR + Silhouette Drift + Seam Checker | **Colab L4** + **Engine Server** | PoC: NC weights / Prod: **Apache-2.0/MIT** | Self-hosted already |

### Stacked Multi-Garment Analytical Fit Engine Upgrade (Stage 4b)
In V1, the Fit Engine evaluated one garment against the naked/base body profile. In V2's outfit-first design, Stage 4b computes **cumulative stacked fit** from inner to outer layer:
- **Inner layer (`base_top`, `bottom`):** Evaluated directly against `BodyMeasurementProfile` (`chest_cm`, `waist_cm`, `hip_cm`, `inseam_cm`, `sleeve_cm`).
- **Mid & Outer layers (`sweater`, `cardigan`, `jacket`, `coat`):** Evaluated against `BodyMeasurementProfile + Σ(inner_layer_loft_cm)`:
  - Thin jersey tee adds `+1.0 cm` effective chest circumference; heavyweight fleece hoodie adds `+4.5 cm` chest & `+2.5 cm` upper-arm bulk.
  - Produces **per-garment fit deltas AND cross-layer warnings** (e.g., *"Denim jacket (M) fits Tailored over cotton tee (+6 cm ease), but becomes Too Tight over heavyweight hoodie (+1.5 cm ease — expect sleeve binding)"*).

---

## 5. Updated Engine Server Endpoints, Colab L4 Worker & Harness Alignment

### A. Engine Server REST API (Outfit-First, Stateless Orchestrator)

The Engine Server (lightweight FastAPI service on Fly.io / Railway / existing VPS; **never on the iMac**) owns deterministic CPU math, Supabase persistence, cache lookups, and job enqueueing to the Colab L4 worker:

| Endpoint | Execution | Purpose & Contract |
| :--- | :--- | :--- |
| `POST /v2/measure` | Async job → Colab Perception (`BiRefNet` + `DWPose`) → Engine CPU Photogrammetry + VLM Loft Audit | Returns `BodyMeasurementProfile` (both `cm` & `in`), capture QA flags, and `px_per_cm` calibration. |
| `POST /v2/avatar` | Sync (Mode 3A) or Async Colab (`Qwen-Image-Edit-2511` Mode 3B) + Proportion Lock QA | Builds & persists `CanonicalPhotoTwin` + precomputed `SegFormer` 18-class parsing map & identity pixel-lock masks (`face/hair/hands/bg`). |
| `POST /v2/garments/digitize` | Async Colab (`BiRefNet` + optional flat-lay norm) + VLM tag/chart JSON + Engine ref-card math | Persists `GarmentDigitalTwin` (transparent PNG, slot/layer defaults, stretch class, Tier 1/2/3 cm specs, confidence badge). |
| `POST /v2/outfits` | **Sync Engine CPU (`< 80 ms`, `$0`)** | Persists an `OutfitSpec` (2–4 garments + `tuck_mode` + `outerwear_closure` + `sleeve_style`), compiles deterministic `cache_key` & topological z-index plan, and immediately returns **Stacked Per-Garment Fit Deltas** + cross-layer conflict warnings before any GPU second is spent! |
| `POST /v2/outfits/{outfit_id}/render` | Cache check → if miss, enqueues `approach2_jobs` row for Colab L4 | Accepts `{ engine: "track1_qwen" | "track1_flux2_klein" | "track2_dag_fitdit" | "track2_dag_fashn15" | "auto", force_rerender?: bool }`. Cache hit returns in **`< 400 ms` (`$0`)**; cache miss returns `job_id`. |
| `GET /v2/jobs/{job_id}` | Sync Supabase read | Streams live stage/pass telemetry (`stage: "pass_2_of_3"`, `inter_pass_qa: { ip1_arcface: 0.78, ip2_psnr_db: 41.2, ip3_drift_pct: 1.9 }`) and final `render_uri` on completion. |
| `GET /v2/outfits/{outfit_id}` | Sync Supabase read | Fetches persisted outfit, garment manifest, fit card, and all cached styling permutations (`tucked` vs. `untucked`, `open` vs. `zipped`). |

### B. Self-Hosted Colab L4 Worker Pattern (Matching `spike/worker.py`)

Directly mirrors the proven deployment workflow in [spike/README.md](../spike/README.md) so J has zero new ops paradigms to learn:
1. **Google Drive Persistent Weight Cache:** Mount `/content/drive/MyDrive/ai-wardrobe-a2-cache/` storing Hugging Face hub cache (`HF_HOME`), pre-quantized NF4/FP8 safetensors, ONNX perception weights (`BiRefNet`, `DWPose`, `SegFormer`, `ArcFace`), and LoRA adapters. **Zero 20 GB re-downloads on Colab runtime resets** — Drive→SSD staging takes ~35–75s once per session.
2. **Zip / Repo Code Deploy:** Package `approach2_worker/` as `a2_worker_bundle.zip` (uploaded to Drive or pulled via `REPO_URL`) launched from a 2-cell notebook (`approach2/a2_worker.ipynb`), polling Supabase `approach2_jobs` (`2s` active burst polling while a job session is hot, backing off to `10s` idle).
3. **VRAM Residency & Eviction Manager (Critical for 24 GB L4):**
   - **Never load two large DiTs simultaneously.** Keep lightweight perception/QA models (`BiRefNet` + `DWPose` + `SegFormer` + `ArcFace`, ~4.5 GB combined) pinned in CPU RAM and move to GPU only during pre/post stages (`<0.3s` H2D transfer), OR keep active synthesis model resident on GPU (~14–16 GB) and swap cleanly with `torch.cuda.empty_cache()` when switching between `Track 1`, `Track 2`, or local `Qwen2.5-VL-7B` fallback.
   - Guarantees peak VRAM stays **`≤ 21.5 GB`** (≥ 2.5 GB safety margin below the 24.0 GB L4 hard wall).

### C. Harness Alignment (`lib/approach2/` & `ApproachTwoLabScreen.tsx`)

The existing Approach 2 Lab harness (`index.dev2.ts`, `lib/approach2/types.ts`, `lib/approach2/pipeline.ts`, `app/dev/ApproachTwoLabScreen.tsx`) stays intact and needs **four focused outfit-first extensions** when implementation begins (no files modified now):

1. **Extend `lib/approach2/types.ts`:** Add `GarmentItemInput` (`id`, `imageUri`, `slot: 'bottom' | 'inner_top' | 'mid_layer' | 'outerwear' | 'one_piece'`, `sizeLabel`, `specsCm?`, `fabricStretch?`), `OutfitStylingFlags` (`tuckMode`, `outerwearClosure`, `sleeveStyle`), `OutfitSpec`, and `InterPassQAMetrics` on `Approach2TryOnResult`.
2. **Extend `Approach2Pipeline` (`lib/approach2/pipeline.ts`):** Add `measure(bundle)` and `renderOutfit(avatar, outfitSpec, engineOverride?)` (keeping `tryOn(avatar, garments)` as a backward-compatible wrapper that builds a default `OutfitSpec`).
3. **Upgrade `ApproachTwoLabScreen.tsx` to Outfit-First Lab:**
   - Replace the empty `tryOn(r, [])` call with a **Multi-Garment Outfit Fixture Picker (`O1–O6`)** + toggles for `Tucked / Untucked`, `Jacket Open / Closed`, and `Engine Track (Track 1 Qwen / Track 1 FLUX.2-klein / Track 2 DAG)` for side-by-side comparison.
   - Display `<RNImage>` previews of `avatar.previewUri` and `tryon.renderUri`, the **Stacked Per-Garment Fit Delta Card**, and live **Inter-Pass QA badge telemetry**.
4. **Hard Rule Preserved:** Zero AI models, weights, or keys on the iMac or in Expo `EXPO_PUBLIC_*` vars.

---

## 6. Updated Proof-of-Concept (PoC) Test Plan & Multi-Garment Gates

### Multi-Garment Outfit Test Corpus (`3 Subjects × 6 Core Garments → 6 Multi-Garment Outfits`)

Reuse the **3 real test subjects** (4 views + tape ground truth across 7 dimensions; evaluated in `M-Blind` height-only and `M-Calibrated` tape-anchored modes) and **6 real physical garments** (`G1` true-size tee, `G2` undersized low-stretch top, `G3` oversized hoodie/jacket, `G4` graphic/logo/striped top, `G5` known-spec jeans/trousers, `G6` structured open jacket/overshirt) composed into **6 mandatory Outfit-First test scenarios**:

| Outfit ID | Garment Stack & Styling | What It Stress-Tests |
| :--- | :--- | :--- |
| **`O1` (2-Piece Untucked)** | `G5` jeans + `G1` true-size tee (`untucked`) | Baseline 2-garment waist overlap, hem placement, photorealism vs. real try-on photo. |
| **`O2` (2-Piece Tucked)** | `G5` jeans + `G4` graphic/striped top (`tucked`) | **Tucked waistband occlusion** (pants must cleanly cut off shirt hem with realistic tuck folds) + **logo/pattern legibility**. |
| **`O3` (3-Piece Open Outerwear)** | `G5` jeans + `G1` tee + `G6` open jacket (`untucked`, `open`) | **Core MVP signature test:** 3-layer z-order, open-lapel occlusion revealing inner tee cleanly, shadow coherence across all 3 layers. |
| **`O4` (3-Piece Tucked + Coat)** | `G5` jeans + `G4` graphic tee (`tucked`) + `G6` open jacket (`open`) | **Compound boundary test:** tucked waistband AND open lapel framing a graphic logo simultaneously! |
| **`O5` (Stacked Fit-Delta Stress)** | `G5` jeans + `G2` undersized top + `G3` oversized outer (`untucked`, `open`) | **Per-garment fit accuracy:** Must visually distinguish tight/short inner layer vs. bulky/dropped-shoulder outer layer AND flag both accurately in Stacked Fit Engine. |
| **`O6` (4-Piece Layered Stack)** | `G5` jeans + `G1` base tee + `G3` mid/hoodie + `G6` outer jacket (`open`) | **Upper-bound layering & stacked bulk test:** Tests 2-stage joint Track 1 vs. 4-pass Track 2 DAG and cross-layer tight-outer-over-hoodie warning. |

*Ground Truth:* Photograph each subject physically wearing at least **`O1`, `O3`, and `O5`** (plus `O2` tucked) in the same standing pose for objective side-by-side scoring.

### Sequential Go / No-Go Gates (Multi-Garment Hard Thresholds)

| Gate | Scope | Hard PASS Threshold | Hard FAIL / Escalation Action |
| :--- | :--- | :--- | :--- |
| **`A2-1`: Measurement Oracle** *(Survives from V1)* | `capture → measure` on 3 subjects (`M-Blind` & `M-Calibrated`) | • **M-Calibrated MAE < 2.0 cm** *(beats frozen M1b gate)*<br>• **M-Blind MAE ≤ 3.5 cm**; linear lengths **≤ 1.8 cm**<br>• **Repeatability ≤ ±1.0 cm**; **100%** bad-capture catch<br>• Self-hosted `BiRefNet`+`DWPose` on Colab L4 verified | Tune ANSUR II zone $k$-factors or upgrade segmentation to `SAM 2` on Colab L4 before proceeding. |
| **`A2-2`: Canonical Photo Twin** *(Self-Hosted)* | `avatar` Mode 3A (real studio matte) & Mode 3B (`Qwen-Image-Edit-2511`) | • Photorealism **≥ 4.0 / 5.0** (J + 2 reviewers)<br>• Proportion drift vs. Stage 2 mask **≤ 4.0%**<br>• Face similarity (`ArcFace`) **≥ 0.65** | Default PoC to **Mode 3A** (`0%` drift) and gate Mode 3B strictly to bulky captures. |
| **`A2-3`: Garment Digitization & Stacked Fit Engine** | Digitize `G1–G6`; evaluate Stacked Fit Engine on `O1–O6` × 3 subjects (18 outfits) | • Size-chart parse **≥ 95%**; ref-card flat-lay **MAE ≤ 1.5 cm**<br>• **Per-garment fit verdict agreement ≥ 85%** vs. real try-on<br>• **100% critical mismatch detection** (`G2` `Too Tight`, `G3` `Oversized`, and `O6` outer-over-hoodie bulk conflict) | Calibrate category ease + inner-layer loft tables; verify `Qwen2.5-VL-7B` fallback matches `Gemini 2.5 Flash` within ±5% field accuracy. |
| **`A2-4`: Multi-Garment Outfit Photorealism, Layering & Fit Delta** *(CORE GATE — Track 1 vs. Track 2 Shootout)* | **18 core multi-garment outfits** (`3 subjects × O1–O6`) rendered on **Track 1A (`Qwen-Image-Edit-2511`)**, **Track 1B (`FLUX.2 [klein] 4B`)**, and **Track 2 (`FitDiT`/`CatVTON`/`FASHN v1.5` DAG)** vs. real photos | • **Photoreal believability:** Mean **≥ 4.0 / 5.0**; **≥ 75%** pass quick-glance real-photo test<br>• **Occlusion correctness (z-order):** **≥ 90%** across `O1–O5` (zero shirt bleeding through tucked waistband in `O2/O4`; zero jacket erasing inner tee in `O3/O4`); Track 2 inter-pass protected-pixel **`PSNR ≥ 38 dB` / `L1 ≤ 0.015`**<br>• **Layer-boundary coherence:** **≥ 85%** clean waistband, collar, lapel, and cuff junctions (zero double-collars, cut-out halos, or ghost sleeves)<br>• **Per-garment fidelity:** Primary swatch **ΔE00 ≤ 8.0** per visible garment; `G4` logo/print legible in **≥ 85%** of `O2/O4` renders; **0%** melted hands/phantom limbs<br>• **Per-garment fit delta accuracy:** Hemline, cuff, and trouser break placement error **≤ 2.5 cm** equivalent per garment; `O5` tight-inner vs. oversized-outer visually distinct in **≥ 85%** of blind comparisons<br>• **4-garment ceiling (`O6`):** **≥ 70%** clean composition<br>• **Identity & body retention:** `ArcFace` **≥ 0.62**; body width drift **≤ 4.5%** | **Decision Protocol:**<br>1. If `Track 1A` or `Track 1B` passes all thresholds off-the-shelf → lock as Primary.<br>2. If `Track 1` misses logo (`<85%`) or hem (`>2.5 cm`) while `Track 2 DAG` passes → promote **Hybrid (`Track 2` base layers + `Track 1` outerwear/harmonizer)** and trigger **Phase 2 LoRA fine-tuning** (§8).<br>3. If both fail `O3/O4` open-outerwear occlusion → narrow Phase 2 LoRA specifically to open-jacket + tucked-waistband triplets. |
| **`A2-5`: Colab L4 Stability, Latency, Cost & Constraint Audit** | 30 consecutive multi-garment outfit jobs (`O1–O6`) on Colab L4 via Lab harness | • **VRAM ceiling:** Peak **≤ 22.5 GB** on 24 GB L4; **0 OOM crashes** across 30 consecutive jobs<br>• **Latency (warm L4, cache miss):** 2-piece **≤ 30s** p50; 3-piece **≤ 45s** p50; 4-piece **≤ 70s** p50 *(cache hit `< 500 ms`)*<br>• **Session cold-start (Drive cache → ready):** **≤ 120s**<br>• **Compliance (Hard Rules):** **0%** closed synthetic APIs; **0%** marketplace primary runtime; **0%** AI logic/weights on iMac; local `Qwen2.5-VL-7B` fallback smoke-tested end-to-end | Tune NF4 quantization, enable `Qwen-Image-Lightning` 8-step LoRA, optimize VRAM eviction cache, and enforce `768×1024` working resolution before upscaling. |

### A/B Exit Rule Against Frozen 3D Path
Assemble the **3-column multi-garment comparison sheet** (`Real Try-On Photo` vs. `Frozen 3D M3a/M3b Multi-Garment Render` vs. `Approach 2 V2 Outfit Render + Stacked Fit Card`) across `O1–O5`. Approach 2 V2 replaces the 3D pipeline permanently upon passing **`A2-1`–`A2-5`** and winning J's side-by-side review unanimously on photorealism, layering believability, and fit trust.

---

## 7. Colab L4 VRAM, Latency & Cost Math

### A. NVIDIA L4 (24.0 GB GDDR6) VRAM Residency Budget

| Worker Execution Phase | Loaded GPU Models | Disk Cache (Google Drive) | Steady / Peak VRAM on L4 | Headroom (24.0 GB) |
| :--- | :--- | :--- | :--- | :--- |
| **Phase P — Perception & QA** | `BiRefNet` (~2.5 GB) + `DWPose` (~1.8 GB) + `SegFormer-Clothes` (~1.2 GB) + `ArcFace ONNX` (~1.0 GB) | ~2.8 GB total | **6.5 GB / 8.5 GB** | **+15.5 GB** ✅ |
| **Phase S1A — Track 1A Primary** | `Qwen-Image-Edit-2511` (**NF4 / Q4**) + `Qwen-Image-Lightning` LoRA *(perception offloaded to CPU RAM)* | ~13.5 GB (NF4) | **14.5 GB / 17.5–19.0 GB** *(2–3 garment refs @ `768×1024`)* | **+5.0–6.5 GB** ✅ |
| **Phase S1A-FP8 (Optional High-Bit)** | `Qwen-Image-Edit-2511` (**FP8**) — *2-ref only; OOM risk at 4-ref!* | ~20.5 GB | **20.5 GB / 23.2 GB** | **+0.8 GB** ⚠️ *(Use NF4 default)* |
| **Phase S1B — Track 1B Fast Sibling** | `FLUX.2 [klein] 4B` (BF16 or FP8) | ~8.5 GB | **9.0 GB / 13.5 GB** *(coexists w/ Perception!)* | **+10.5 GB** ✅ |
| **Phase S2 — Track 2 Backup DAG** | `FitDiT` (~14 GB) **OR** `CatVTON` (~9 GB) **OR** `FASHN VTON v1.5` open (~8.5 GB) | 2.0–8.0 GB each | **9.0–14.5 GB / 12.0–17.5 GB** | **+6.5–12.0 GB** ✅ |
| **Phase V — Open VLM Fallback** | `Qwen2.5-VL-7B-Instruct` (**4-bit AWQ/NF4**) *(swapped in only when `VLM_PROVIDER=local_qwen25vl`)* | ~5.5 GB | **6.0 GB / 9.5 GB** | **+14.5 GB** ✅ |

> **Total Google Drive Cache Footprint:** ~32–40 GB for the entire PoC model suite (`Perception` + `Track 1A NF4` + `Track 1B` + `Track 2` + `Qwen2.5-VL-7B-4bit`). Easily fits on Google AI Ultra Drive; once cached, Colab session startup stages active checkpoints to local NVMe in **~45–90 seconds**.

### B. Per-Stage Wall-Clock Latency on Warm Colab L4

| Pipeline Stage | Frequency | Track 1A (`Qwen-Edit-2511 NF4` + 8-step) p50 / p95 | Track 1B (`FLUX.2 [klein] 4B`) p50 / p95 | Track 2 (`FitDiT` / `CatVTON` / `FASHN v1.5` DAG) p50 / p95 |
| :--- | :--- | :--- | :--- | :--- |
| **1. Capture + Resize + Upload** | Once / scan | 1.5–3s / 5s | 1.5–3s / 5s | 1.5–3s / 5s |
| **2. Measurement Oracle** (4× `BiRefNet` + `DWPose` + Photogrammetry + VLM Loft Audit) | Once / scan | 7–11s / 17s | 7–11s / 17s | 7–11s / 17s |
| **3. Avatar — Mode 3A / Mode 3B** | Once / scan | 3A: **0.8s** / 3B: **18–26s** | 3A: **0.8s** / 3B: **7–12s** | 3A: **0.8s** *(default)* |
| **4a. Garment Digitization** (`BiRefNet` + VLM JSON; optional flat-lay norm) | Once / garment | 3–5s *(+18s if flat-lay norm)* | 3–5s *(+8s if flat-lay norm)* | 3–5s *(+18s via Track 1A norm)* |
| **4b. Stacked Analytical Fit Engine** (Engine CPU) | Every outfit | **< 0.08s** | **< 0.08s** | **< 0.08s** |
| **4c. 2-Garment Outfit** (`O1/O2`, cache miss) | Per unique outfit | **22–30s** / 42s *(1 joint pass)* | **9–14s** / 20s *(1 joint pass)* | **20–32s** / 48s *(2 passes + IP-QA)* |
| **4c. 3-Garment Outfit** (`O3/O4/O5`, cache miss) | Per unique outfit | **26–38s** / 55s *(1 joint pass)* | **11–18s** / 26s *(1 joint pass)* | **32–52s** / 78s *(3 passes + 2× IP-QA)* |
| **4c. 4-Garment Outfit** (`O6`, cache miss) | Per unique outfit | **48–68s** / 95s *(2 joint stages + IP-QA)* | **20–32s** / 45s *(2 joint stages)* | **48–75s** / 105s *(4 passes + 3× IP-QA)* |
| **4c. Cached Outfit Hit** (Supabase Storage) | Repeat views | **0.2–0.4s** | **0.2–0.4s** | **0.2–0.4s** |

### C. Cost Math (Self-Hosted Colab L4 → Dedicated Self-Hosted L4 Scale)

*Self-hosted GPU basis: **Colab L4 on existing Google AI Ultra plan = `$0.00` marginal GPU cost** during PoC/alpha. Post-Colab dedicated self-hosted L4 (RunPod / Modal / Lambda serverless L4 @ `~$0.70/hr = $0.000194/GPU-sec`). Non-synthetic `Gemini 2.5 Flash` QA/parse = `~$0.0025/call` (or `$0.000` when routed to self-hosted `Qwen2.5-VL-7B`).*

| Scenario | Assumptions | PoC on Colab L4 (w/ Gemini QA) | PoC 100% Local (w/ Qwen2.5-VL) | Post-Colab Self-Hosted L4 (RunPod/Modal @ $0.70/hr) | *Reference Only (NOT Runtime):* V1 Closed APIs / Marketplaces |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Full PoC Shootout (`A2-1`→`A2-5`)** | 3 subjects, 6 garments, ~90 multi-garment outfit renders (3 engines × 18 outfits + 30 stress runs) | **~$0.15 total** *(QA JSON only)* | **$0.00 marginal** | ~$0.75 total (~1.1 GPU-hr) | *$5.50–$9.50 (V1 closed APIs)* |
| **Per 3-Garment Outfit (Cache Miss)** | 1× `O3` render + inter-pass QA + pixel-lock | **$0.000** | **$0.000** | **Track 1A (~35s): `$0.0068`**<br>**Track 1B (~15s): `$0.0029`**<br>**Track 2 (~45s): `$0.0087`** | *$0.050–$0.075 (`Gemini Image` / `FASHN v1.6`); fal.ai `FLUX.2` ~$0.021/MP* |
| **Active User — Month 1 (MVP)** | 1 scan + 10 garments + 20 unique multi-garment outfits | **~$0.03 / user** | **$0.00 marginal** | **~$0.10 – $0.18 / user** | *$1.40–$1.65 / user (V1)* |
| **Active User — Ongoing Month** | 3 new garments + 10 unique new outfits (rest cached) | **~$0.01 / user / mo** | **$0.00 marginal** | **~$0.04 – $0.09 / user / mo** | *$0.65–$0.75 / user / mo (V1)* |

**Economic Verdict:** Owning our open-weight stack on Colab L4 drives PoC marginal spend to **essentially `$0`** (`<$0.20` total) and compresses future production unit economics by **85–92% vs. V1** (`~$0.003–$0.009` per full 3-garment outfit on self-hosted L4 GPUs).

---

## 8. Honest Build-Effort Plan: Off-the-Shelf Weights vs. Fine-Tuning

We should **NOT** train models blindly before measuring off-the-shelf ceilings, nor pretend off-the-shelf general edit models will magically nail every tucked/open-jacket/logo edge case without targeted fine-tuning. Here is the honest, staged engineering plan:

### Phase 1 — Off-the-Shelf Self-Hosted PoC (Zero Training | ~7–10 Working Days)

**Goal:** Prove `A2-1` through `A2-5` using **100% pre-trained open weights** + our own engineered orchestration, metric masks, occlusion DAG, and inter-pass QA gates.

| Workstream | Effort | What Is Off-the-Shelf vs. Built by Us |
| :--- | :--- | :--- |
| **1. Colab L4 Worker & Drive Weight Cache (`a2_worker.ipynb`, `approach2_worker/`)** | 2 days | **Off-the-shelf weights:** `BiRefNet`, `DWPose`, `SegFormer`, `ArcFace`, `Qwen-Image-Edit-2511 NF4` + `Lightning LoRA`, `FLUX.2 [klein] 4B`, `FitDiT`/`CatVTON`/`FASHN VTON v1.5`, `Qwen2.5-VL-7B-4bit`.<br>**We build:** Zip deploy bundle, Supabase `approach2_jobs` worker loop, 24 GB VRAM eviction manager. |
| **2. Engine Server (Outfit-First API + Photogrammetry + Stacked Fit Engine)** | 2 days | **We build:** 7 FastAPI endpoints (§5A), Ramanujan+ANSUR II+tape solver, 3-tier garment digitization, stacked multi-garment ease engine, deterministic outfit cache. |
| **3. Multi-Garment Layering Compiler, Deterministic Masks & Inter-Pass QA** | 2–3 days | **We build:** Metric Fit Guide projector (`px_per_cm` → garment pixel rows), z-index topological compiler (`tucked` vs. `untucked`), split-lapel hollow-center outerwear mask generator, pixel-lock face/hand/bg compositor, and `IP-1`/`IP-2`/`IP-3` QA gates. |
| **4. Lab Harness Extensions + Gates `A2-1`→`A2-5` Shootout** | 2–3 days | **We build:** Minor `lib/approach2/` + `ApproachTwoLabScreen` outfit picker & preview cards; capture 3 subjects × `O1–O6`; execute Track 1A vs. Track 1B vs. Track 2 shootout + 3-column A/B vs. frozen 3D. |

### Phase 2 — Targeted Multi-Garment LoRA Fine-Tuning (Conditional on `A2-4` Gaps | ~5–8 Working Days)

**Trigger:** Execute **only** for failure modes observed in Gate `A2-4` (most likely: fine graphic/logo preservation in `O2/O4`, exact tucked-waistband crispness, or adherence to quantitative hem/ease prompts in `O5`).

| Training Target | What We Train | Dataset Needed | Hardware & Cost | Why It Pays Off |
| :--- | :--- | :--- | :--- | :--- |
| **Target A (Fastest — Do First): `FLUX.2 [klein] 4B` Base Multi-Garment VTON LoRA** *(Apache-2.0)* | Rank-32/64 LoRA on **`FLUX.2-klein-4B-Base`** (undistilled!) conditioned on `[avatar + 2–3 garments + tuck/open/fit prompt]` | **500–1,500 curated multi-garment triplets** (open fashion datasets + synthetic paired composites generated via Track 2 `FitDiT`/`FASHN v1.5` on clean stock poses, filtered by our `IP-1`–`IP-3` QA gates!) | **Our own Colab L4 (24 GB)!** `~1–2 hrs/run` via `ai-toolkit` / `diffusers` (`$0` marginal) | Gives us a **proprietary, Apache-2.0, ~12-second native 3-garment renderer** trained specifically on tucked/untucked & open outerwear! |
| **Target B (High-Capacity Quality Upgrade): `Qwen-Image-Edit-2511` QLoRA** *(Apache-2.0)* | 4-bit QLoRA (rank 32) focusing on micro-logo preservation & metric hem adherence | Same curated 1,000–2,000 multi-garment outfit dataset + 200 fit-delta extreme pairs (tight/cropped vs. oversized) | **1× A100 80 GB** (Colab A100 runtime or RunPod ~$1.70/hr × 6–10 hrs = **`~$15 total`**) | Closes the remaining logo/fit fidelity gap on our highest-quality 20B Apache-2.0 backbone. |
| **What We Explicitly Do NOT Train** | Do **not** train a VTON foundation model from scratch; do **not** fine-tune `BiRefNet`, `DWPose`, `SegFormer`, or `Qwen2.5-VL`. | N/A | $0 | Foundation perception & base DiT weights already solve 90% of the problem; LoRA + deterministic metric masks solve the last 10%. |

### Phase 3 — Commercial Production Hardening (~4–6 Working Days, Post-Sign-Off)

1. **100% Apache-2.0 / MIT Production Audit:** Retire any PoC-only non-commercial weights (`FitDiT`, `CatVTON`, `InsightFace buffalo_l`) from the shipping worker image; ship strictly on **`Qwen-Image-Edit-2511`** + **`FLUX.2 [klein] 4B` (+ our custom LoRA)** + **`FASHN VTON v1.5` open weights** + **`BiRefNet`** + **`DWPose`** + **`SegFormer`** + Apache-2.0 face embedding QA.
2. **Colab → Serverless Self-Hosted L4 Migration:** Containerize the exact same `approach2_worker/` code onto RunPod / Modal L4 serverless GPUs (keeping our own weights, zero third-party VTON API lock-in, identical Engine Server contract).

---

## 9. Immediate Next Steps (Upon J Sign-Off)

1. **Sign off on V2 Architecture:** Approve **Track 1 (`Qwen-Image-Edit-2511 NF4` + `FLUX.2 [klein] 4B`, Apache-2.0)** as Primary Outfit-First backbone and **Track 2 (Deterministic Occlusion-Aware Multi-Pass DAG w/ `FitDiT`/`CatVTON`/`FASHN v1.5` open weights)** as Backup/Shootout rival on our Colab L4 worker.
2. **Stage Drive Weight Cache & Boot `a2_worker.ipynb`:** Pre-cache the Phase 1 open weights into `/content/drive/MyDrive/ai-wardrobe-a2-cache/` and run a 24 GB VRAM smoke test verifying `≤ 21.5 GB` peak across all worker phases.
3. **Stand Up Outfit-First Engine Server + Harness Extensions:** Implement the 7 REST endpoints (with Stacked Fit Engine & deterministic outfit cache) and wire the `O1–O6` multi-garment fixture picker into `ApproachTwoLabScreen.tsx`.
4. **Gate `A2-1` First, Then `A2-4` Multi-Garment Shootout:** Confirm `< 2.0 cm` calibrated MAE on 3 real subjects, then run the `O1–O6` Track 1A vs. Track 1B vs. Track 2 shootout to deliver the **3-Column Multi-Garment A/B Dossier** (Real Photo vs. Frozen 3D vs. Approach 2 V2) for final Go / No-Go and Phase 2 LoRA scoping.
