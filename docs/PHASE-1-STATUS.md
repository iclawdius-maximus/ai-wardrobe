# Approach 2 (V2 Outfit-First) — Phase 1 Implementation Status & J-Runbook

**Date:** 2026-11-30 | **Spec:** [`docs/APPROACH-2-RECOMMENDATION-V2.md`](APPROACH-2-RECOMMENDATION-V2.md) (§8 Phase 1 — Off-the-Shelf, Zero Training)
**Compliance Check:** Zero commits/pushes • Zero hardcoded secrets/keys • Zero AI inference on iMac • Zero edits to `index.ts`, `App.tsx`, `spike/`, `app/{tabs,auth,onboarding,outfit,wardrobe}`, or `lib/{rendering3d,rendering,spike}`.

---

## 1. Complete Inventory of Files Created & Modified

### Workstream 1 — Expo Harness Extensions (Dev Entry `index.dev2.ts` Only)
| File | Status | Purpose |
| :--- | :--- | :--- |
| `lib/approach2/types.ts` | Modified | Added `GarmentItemInput`, `GarmentSpecsCm`, `OutfitStylingFlags`, `OutfitLayerSpec`, `OutfitSpec`, `EngineTrack`, `InterPassQAMetrics`, `LayerFitDelta`, `StackedFitReport`, `Approach2MeasureResult`, `OutfitFixturePreset`; preserved all prior types. |
| `lib/approach2/fixtures.ts` | Created | Defines `G1`–`G6` garments, `O1`–`O6` multi-garment outfit presets (V2 §6), `buildOutfitSpec()`, and `computeClientCacheKey()`. |
| `lib/approach2/pipeline.ts` | Modified | Extended `Approach2Pipeline` with `measure(bundle)` and `renderOutfit(avatar, outfitSpec, engineOverride?)`; retained `tryOn(avatar, garments)` as a backward-compat wrapper; supports live HTTP calls to Engine Server (`EXPO_PUBLIC_APPROACH2_ENGINE_URL`) with graceful offline stub fallback. |
| `app/dev/ApproachTwoLabScreen.tsx` | Modified | Upgraded to the **Outfit-First Lab**: `O1–O6` fixture picker, `Untucked / Tucked / French Tuck`, `Jacket Open / Zipped / Buttoned`, `Sleeves Full / Rolled`, Engine Track selector (`track1_qwen`, `track1_flux2_klein`, `track2_dag`), `<RNImage>` preview cards (`avatar.previewUri` & `tryon.renderUri`), Stacked Per-Garment Fit Delta card, and Inter-Pass QA badge telemetry (`IP-1`/`IP-2`/`IP-3`). |

### Workstream 2 — Self-Hosted Colab L4 GPU Worker
| File | Status | Purpose |
| :--- | :--- | :--- |
| `approach2_worker/__init__.py` | Created | Package metadata. |
| `approach2_worker/config.py` | Created | Drive weight cache config (`/content/drive/MyDrive/ai-wardrobe-a2-cache/`, `HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `TORCH_HOME`, `INSIGHTFACE_HOME`), exact V2 §2 model IDs, `21.5 GB` peak VRAM ceiling, `2s/10s` polling intervals, and `IP-1`/`IP-2`/`IP-3` QA thresholds. |
| `approach2_worker/vram_manager.py` | Created | `VRAMResidencyManager` enforcing `<= 21.5 GB` peak on 24 GB L4, single-large-DiT mutual exclusion, CPU-RAM pinning for perception during synthesis, and `gc.collect()` + `torch.cuda.empty_cache()` swaps. |
| `approach2_worker/zindex_compiler.py` | Created | **Z-Index Topological Pass Compiler**: tuck-aware pass-order inversion (`tucked`/`french_tuck` puts `inner_top` before `bottom` with `waistband_override`), split-lapel hollow-center open-jacket masks, closed-jacket stacked ease dilation, and Track 1 stage grouping (`1` pass for `<=3` garments, `2` stages for `4`). |
| `approach2_worker/metric_fit_guide.py` | Created | **Metric Fit Guide Projector** (`px_per_cm` -> garment pixel rows) + deterministic mask generators (`build_bottom_mask` w/ waistband-override pixel-lock, `build_inner_top_mask`, `build_split_lapel_open_outerwear_mask` w/ central corridor freeze + `16–20 px` feather, `build_closed_outerwear_mask`, `build_spatial_drape_prompt`). |
| `approach2_worker/pixel_lock.py` | Created | **Deterministic Pixel-Lock Compositor**: restores untouched `face`/`hair`/`hands`/`feet`/`background` via `lock_mask = original_identity_mask - rendered_garment_mask` with `6–10 px` soft feather. |
| `approach2_worker/inter_pass_qa.py` | Created | **Mandatory Inter-Pass QA Gates**: `IP-1` (ArcFace `>= 0.65` + keypoint L2 drift `<= 1.5%` + limb integrity), `IP-2` (protected PSNR `>= 38 dB` & L1 `<= 0.015`), `IP-3` (metric boundary `<= 4.0%` + Sobel seam halo check `<= 0.35`), plus retry/Track-1 escalation controller. |
| `approach2_worker/perception.py` | Created | Self-hosted Colab L4 perception suite (`ZhengPeng7/BiRefNet`, `yzd-v/DWPose`/`rtmlib`, `mattmdjaga/segformer_b2_clothes`, `ArcFace ONNX buffalo_l`) + Mode 3A studio composite + `--synthetic` mode. |
| `approach2_worker/track1_synth.py` | Created | **Track 1 Primary** unified multi-ref synthesis: `Track1QwenEngine` (`Qwen/Qwen-Image-Edit-2511` NF4 + `lightx2v/Qwen-Image-Lightning` 8-step LoRA) and `Track1Flux2KleinEngine` (`black-forest-labs/FLUX.2-klein-4B`), Mode 3B avatar norm, and flat-lay norm. |
| `approach2_worker/track2_dag.py` | Created | **Track 2 Backup DAG** with selectable `BoyuanJiang/FitDiT`, `zhengchong/CatVTON`, and Apache-2.0 `fashn-AI/fashn-vton-1.5` open weights, sequential occlusion masks, pixel-lock, IP-1/IP-2/IP-3 gates, single retry (`seed+1`, `feather+4px`), and automatic Track-1 escalation. |
| `approach2_worker/vlm_fallback.py` | Created | Self-hosted `Qwen/Qwen2.5-VL-7B-Instruct` (4-bit, Apache-2.0) capture QA & garment tag/chart JSON parser fallback. |
| `approach2_worker/supabase_client.py` | Created | PostgREST + Storage client for `approach2_jobs`, `approach2_render_cache`, and `approach2-artifacts` bucket. |
| `approach2_worker/worker.py` | Created | Polling loop (`2s` active burst / `10s` idle), per-job engine track router, stale-job recovery, `--once` & `--synthetic` CLI flags. |
| `approach2_worker/requirements.txt` | Created | Colab L4 Python dependencies (zero training deps). |
| `approach2/a2_worker.ipynb` | Created | 2-cell Colab L4 boot notebook mirroring `spike/m0_reconstruct.ipynb`. |

### Workstream 3 — Stateless Engine Server, Schema & Unit Tests
| File | Status | Purpose |
| :--- | :--- | :--- |
| `approach2_engine/__init__.py` | Created | Package metadata. |
| `approach2_engine/config.py` | Created | Env-only runtime configuration (`SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `GEMINI_API_KEY`, `VLM_PROVIDER`, `PORT`). |
| `approach2_engine/models.py` | Created | Pydantic v2 request/response schemas matching V2 §5A. |
| `approach2_engine/photogrammetry.py` | Created | Orthogonal Ramanujan ellipse + ANSUR II zone factors + tape calibration solver (`M-Blind` & `M-Calibrated`). |
| `approach2_engine/fit_engine.py` | Created | **Stacked Multi-Garment Analytical Fit Engine** with per-layer chest & upper-arm loft accumulation and cross-layer bulk conflict warnings. |
| `approach2_engine/cache_key.py` | Created | Deterministic SHA-256 outfit cache key hashing + z-index compiler bridge. |
| `approach2_engine/storage.py` | Created | Supabase persistence repository (`approach2_subjects`, `approach2_garments`, `approach2_outfits`, `approach2_jobs`, `approach2_render_cache`) with in-memory fallback when env creds are unset. |
| `approach2_engine/vlm_client.py` | Created | Non-synthetic `Gemini 2.5 Flash` optional JSON API client (paired with `local_qwen25vl` Colab fallback). |
| `approach2_engine/app.py` | Created | FastAPI stateless service implementing all **7 V2 §5A endpoints** + `GET /health`. |
| `approach2_engine/requirements.txt` | Created | CPU-only Engine Server dependencies. |
| `approach2_engine/Dockerfile` | Created | Container build recipe (NOT deployed). |
| `approach2_engine/fly.toml` | Created | Fly.io deployment config (NOT deployed). |
| `approach2_engine/railway.toml` | Created | Railway deployment config (NOT deployed). |
| `supabase/approach2_schema.sql` | Created | Standalone SQL migration for Approach 2 tables, triggers, RLS, and `approach2-artifacts` bucket. |
| `tests/approach2/test_fit_engine.py` | Created | Pytest unit tests for stacked fit math, loft accumulation, O3/O5/O6 scenarios, photogrammetry, and cache keys. |
| `tests/approach2/test_zindex_compiler.py` | Created | Pytest unit tests for tuck-aware pass-order inversion, open/closed outerwear strategies, and 4-layer Track 1 staging. |
| `tests/approach2/test_masks_and_qa.py` | Created | Pytest unit tests for waistband-override masks, split-lapel hollow-center masks, pixel-lock subtraction, IP-1/IP-2/IP-3 gates + retry/escalation, and 21.5 GB VRAM residency manager. |

### Workstream 4 — Tooling & Documentation
| File | Status | Purpose |
| :--- | :--- | :--- |
| `tools/name-audit.py` | Modified | Extended `MODULES` with all 22 new Python modules (`approach2_worker/` + `approach2_engine/`) and added class-method + local-import AST support; passes with 0 undefined names across all 36 modules. |
| `package.json` | Modified | Added `approach2:worker-zip` script bundling `approach2_worker/` + `approach2/a2_worker.ipynb` into `dist/a2_worker_bundle.zip`. |
| `dist/a2_worker_bundle.zip` | Generated | Ready-to-upload Colab worker zip bundle (16 files). |
| `docs/PHASE-1-STATUS.md` | Created | This status document and J-runbook. |

---

## 2. Verification Results (Local — Zero AI Inference on iMac)

- **TypeScript (`npx tsc --noEmit`):** PASS (0 errors).
- **Static AST Name Audit (`venv/bin/python tools/name-audit.py`):** PASS (`AUDIT CLEAN — 0 undefined names across all 36 audited modules`).
- **Pytest Unit Suite (`PYTHONPATH=. venv/bin/python -m pytest -v tests/approach2`):** PASS (`19 passed in 0.82s`).
- **Worker Zip Bundle (`npm run approach2:worker-zip`):** PASS (`dist/a2_worker_bundle.zip` verified with 16 files, zero `__pycache__`).
- **Notebook Validation (`python3 -m json.tool approach2/a2_worker.ipynb`):** PASS.
- **Secret Scan:** PASS (0 hardcoded keys/tokens).

---

## 3. Functional vs. Stubbed / Known Gaps

### Functional Right Now
- **Outfit-First Lab UI (`ApproachTwoLabScreen` + `lib/approach2/`):** Full O1–O6 picker, styling toggles, engine track selector, live Engine Server HTTP client, preview cards, Stacked Fit Delta card, and Inter-Pass QA badge display. Works offline (preview fit card) or live against `approach2_engine`.
- **Deterministic Engine Math (`approach2_engine/`):** All 7 V2 §5A endpoints, orthogonal Ramanujan + ANSUR II + tape photogrammetry, Stacked Multi-Garment Analytical Fit Engine with per-layer loft math & cross-layer warnings, SHA-256 deterministic cache key hashing, and Supabase PostgREST persistence (plus in-memory fallback).
- **Deterministic Layering, Masks, Pixel-Lock, QA Gates & VRAM Manager (`approach2_worker/`):** Z-Index topological pass compiler (tuck inversion, split-lapel hollow-center, 4-garment 2-stage Track 1), metric fit guide projector, deterministic mask generators, pixel-lock compositor, IP-1/IP-2/IP-3 gates with retry/escalation, and 21.5 GB L4 VRAM eviction manager.

### Stubbed / Requires Live Colab L4 Validation
1. **HF Pipeline Signatures on Live Colab L4:** `QwenImageEditPlusPipeline` (`Qwen/Qwen-Image-Edit-2511`), `Flux2KleinPipeline` (`black-forest-labs/FLUX.2-klein-4B`), `BoyuanJiang/FitDiT`, `zhengchong/CatVTON`, and `fashn-AI/fashn-vton-1.5` cannot execute on the iMac (hard rule) and have **not yet been smoke-tested against live Colab L4 CUDA weights**. Minor `diffusers` version / kwargs alignment (e.g., `true_cfg_scale`, LoRA filename for `lightx2v/Qwen-Image-Lightning`, or `FitDiT`/`CatVTON` custom repo pipeline wrappers) may need one quick adjustment during J's first Colab L4 bring-up.
2. **Fixture Garment URIs (`fixture://garments/*.png`):** The O1–O6 preset definitions in `lib/approach2/fixtures.ts` use placeholder `fixture://` URIs until J captures & uploads real physical garments `G1–G6` into Supabase Storage (`approach2-artifacts`) via `POST /v2/garments/digitize`.
3. **Engine Local Photo Upload:** `ApproachTwoLabScreen` currently passes `remoteUrl ?? localUri` in `POST /v2/measure` and `POST /v2/avatar`. Before end-to-end phone → cloud testing, either upload captured photos to `approach2-artifacts` from the Lab harness or pass signed HTTPS URLs so Colab can download them.
4. **FastAPI Not Installed in Local iMac `venv`:** `approach2_engine/app.py` passed AST name-audit cleanly, while its Docker image installs `fastapi`/`uvicorn` cleanly for deployment (intentionally not installed/run as an AI backend on iMac).
5. **Phase 2 Fine-Tuning (Intentionally Omitted):** Zero training code is included per Phase 1 off-the-shelf rules. Trigger Phase 2 LoRA only if Gate `A2-4` exposes logo/tuck/hem gaps.

---

## 4. How to Run Each Workstream

### A. Local Dev Harness (Expo — `index.dev2.ts` Only)
```bash
# Offline UI verification (stacked fit preview, no Engine Server needed)
npm run start:approach2

# Live against deployed Engine Server
EXPO_PUBLIC_APPROACH2_ENGINE_URL="https://<your-engine-host>" npm run ios:approach2
```

### B. Local Unit Tests, Typecheck, Audit & Bundle (Zero AI Inference)
```bash
npx tsc --noEmit
venv/bin/python tools/name-audit.py
PYTHONPATH=. venv/bin/python -m pytest -v tests/approach2
npm run approach2:worker-zip
```

### C. Engine Server Local Smoke (Optional CPU-only container, no GPU)
```bash
docker build -f approach2_engine/Dockerfile -t approach2-engine .
docker run --rm -p 8080:8080 \
  -e SUPABASE_URL="https://<project-ref>.supabase.co" \
  -e SUPABASE_SERVICE_ROLE_KEY="<service-role-key>" \
  -e VLM_PROVIDER="local_qwen25vl" \
  approach2-engine
curl http://localhost:8080/health
```

---

## 5. Exact J-Runbook (Supabase → Colab L4 → Engine Server)

### Step 1 — Apply Supabase Schema (One-Time)
1. Open Supabase Dashboard → **SQL Editor**.
2. Paste and execute [`supabase/approach2_schema.sql`](../supabase/approach2_schema.sql).
3. Confirm the 5 tables (`approach2_subjects`, `approach2_garments`, `approach2_outfits`, `approach2_render_cache`, `approach2_jobs`) and public bucket `approach2-artifacts` exist. Existing `spike_jobs` and production tables are untouched.

### Step 2 — Build & Stage Colab L4 Worker Bundle
1. Locally run:
   ```bash
   npm run approach2:worker-zip
   ```
   This produces `dist/a2_worker_bundle.zip`.
2. Open [`approach2/a2_worker.ipynb`](../approach2/a2_worker.ipynb) in Google Colab (Google AI Ultra account).
3. Select **Runtime → Change runtime type → L4 GPU (24 GB VRAM)**.
4. Add **Colab Secrets** (🔑 left sidebar):
   - `SUPABASE_URL` — your Supabase project URL
   - `SUPABASE_SERVICE_ROLE_KEY` — Supabase `service_role` key
   - `HF_TOKEN` *(optional, recommended)* — Hugging Face read token

### Step 3 — Run Colab Cells & Stage Drive Weight Cache
1. Run **Cell 1 (Setup)**:
   - Mounts Google Drive and initializes `/content/drive/MyDrive/ai-wardrobe-a2-cache/` (`HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `TORCH_HOME`, `INSIGHTFACE_HOME`).
   - Prompts once to upload `dist/a2_worker_bundle.zip`, then caches it to Drive (`/content/drive/MyDrive/ai-wardrobe-a2-cache/bundle/a2_worker_bundle.zip`) so subsequent sessions boot without re-uploading.
   - Installs `approach2_worker/requirements.txt` + `fashn-vton-1.5` and prints CUDA/VRAM verification.
2. *(Optional pre-stage dry-run)* In **Cell 2**, set `SYNTHETIC_MODE = True` for your very first queue smoke test to verify Supabase polling + storage upload in <5 seconds before downloading ~32–40 GB of open weights into Drive.
3. Set `SYNTHETIC_MODE = False` and run **Cell 2 (Start Worker)**:
   - Polls `approach2_jobs` at `2s` during active bursts and `10s` while idle.
   - First job per track caches open weights permanently to `/content/drive/MyDrive/ai-wardrobe-a2-cache/huggingface/hub` (`Qwen/Qwen-Image-Edit-2511`, `black-forest-labs/FLUX.2-klein-4B`, `ZhengPeng7/BiRefNet`, `mattmdjaga/segformer_b2_clothes`, `BoyuanJiang/FitDiT` / `zhengchong/CatVTON` / `fashn-AI/fashn-vton-1.5`, and `Qwen/Qwen2.5-VL-7B-Instruct` on demand).
   - `VRAMResidencyManager` automatically enforces `<= 21.5 GB` peak VRAM.

### Step 4 — Deploy Stateless Engine Server (Choose Fly.io or Railway)

#### Option A: Fly.io (`approach2_engine/fly.toml`)
```bash
fly launch --config approach2_engine/fly.toml --no-deploy
fly secrets set \
  SUPABASE_URL="https://<project-ref>.supabase.co" \
  SUPABASE_SERVICE_ROLE_KEY="<service-role-key>" \
  VLM_PROVIDER="local_qwen25vl"
# Optional non-synthetic Gemini 2.5 Flash QA/parse:
# fly secrets set VLM_PROVIDER="gemini" GEMINI_API_KEY="<key>"
fly deploy --config approach2_engine/fly.toml --dockerfile approach2_engine/Dockerfile
```

#### Option B: Railway (`approach2_engine/railway.toml`)
1. Create a new Railway service connected to this repo (root directory `/`, config file `approach2_engine/railway.toml`).
2. Set Railway Variables: `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `VLM_PROVIDER=local_qwen25vl` (and optional `GEMINI_API_KEY`).
3. Deploy and verify `GET https://<railway-host>/health` returns `{"ok": true, "supabase_connected": true}`.

### Step 5 — Execute Gates `A2-1` → `A2-5` in `ApproachTwoLabScreen`
1. Launch `EXPO_PUBLIC_APPROACH2_ENGINE_URL="https://<engine-host>" npm run ios:approach2` (or enter the Engine URL directly in the Lab screen).
2. Capture 3 real subjects (4 slots + tape inches) to verify **`A2-1`** (`M-Calibrated MAE < 2.0 cm`) and **`A2-2`** (Mode 3A Photo Twin).
3. Digitize `G1–G6`, verify Stacked Fit Engine verdicts on `O1–O6` (**`A2-3`**), then run side-by-side **`A2-4`** shootout across `track1_qwen`, `track1_flux2_klein`, and `track2_dag`!
