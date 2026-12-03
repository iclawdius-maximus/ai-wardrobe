# M-R1 Realism Milestone — Studio Lookdev & Deterministic PBR Renderer (2026-11-30)

---

# ⚡ APPROACH-2 PIVOT (2026-11-30 ~19:30–19:50 EST) — NEW PIPELINE + GEMINI HANDOFF

**Trigger:** J declared the 4-day 3D mesh MVP unsatisfactory (photorealism + proportion accuracy). Ordered a **secondary dev entry point** in the Expo app + brainstorm handoff to **Gemini 4 Neon High via anti-gravity CLI (`~/.local/bin/agy`)**.

**Delivered so far (all working-tree, NO commits/pushes):**
- `docs/APPROACH-2-BRIEF.md` — brief with §7 ADDENDUM (J hard constraints 19:42 EST): (1) MULTI-GARMENT IS THE CORE (outfit-first; single-garment APIs rejected as backbone); (2) BUILD IT OURSELVES (open weights on own Colab L4; fal.ai/marketplaces NOT primary runtime; closed APIs only for non-synthetic QA/parsing w/ named open fallback).
- `index.dev2.ts` + `app/dev/ApproachTwoLabScreen.tsx` + `lib/approach2/{types,pipeline}.ts` — secondary dev entry, `EXPO_PUBLIC_DEV_ENTRY=approach2`, scripts `start:approach2` / `ios:approach2` / `android:approach2`. Stub `Approach2Pipeline` seam. `tsc --noEmit` = 0 errors.
- `docs/APPROACH-2-RECOMMENDATION.md` (V1) — Neon High output: Fit-Anchored Photo-Twin VTON. Measurement oracle (BiRefNet+pose photogrammetry, Ramanujan+ANSUR II+tape anchor, 1.0–1.8cm MAE calibrated), Mode 3A real-photo avatar, FASHN/Gemini Image synthesis. **Superseded by V2.**
- `docs/APPROACH-2-RECOMMENDATION-V2.md` (369 lines) — **Outfit-First, self-hosted open-weight stack on Colab L4:** Track 1 Primary = `Qwen-Image-Edit-2511` (NF4, Apache-2.0) + `FLUX.2 [klein] 4B` native multi-ref joint composition (2–3 garments 1 pass, 4-garment 2-stage); Track 2 Backup = deterministic occlusion-aware multi-pass DAG (`FitDiT`/`CatVTON` PoC, `FASHN VTON v1.5` open-weights Apache-2.0 for prod) with Z-index compiler (tuck-aware pass inversion, split-lapel hollow-center open-jacket masks) + IP-1/2/3 inter-pass QA gates; `OutfitSpec` persisted entity w/ deterministic cache keys; stacked multi-garment Fit Engine (layer bulk math); 7 engine endpoints (`/v2/outfits`, `/v2/outfits/{id}/render`, etc.); gates A2-1..A2-5 w/ O1–O6 outfit corpus (occlusion ≥90%, layer-boundary ≥85%, ΔE00 ≤8, photoreal ≥4.0/5.0); PoC cost ~$0.15–$0.75 total; Phase 2 LoRA plan on `FLUX.2-klein-4B` (trainable on our L4, ~1-2hr runs, $0).
- **agy CLI lessons:** `--print` greedily consumes the next arg as prompt — use `--print="$PROMPT"` attached; `--mode auto` unavailable on this account (harmless warning, default mode works); model id `gemini-4-neon-high`, `--effort high` works.
- Antigravity conversation DBs: `~/.gemini/antigravity-cli/conversations/*.db` (SQLite; copy to /tmp before sqlite3 — OpenClaw blocks state-dir access).

**PENDING J SIGN-OFF:** Track 1+Track 2 selection → then engine server endpoints (engine repo per architecture rule) + Drive weight cache + harness extensions (O1–O6 picker, previews, fit cards).

---


## Resolved M-R Design Decisions (J Approved 2026-11-30 17:16 EST)
1. **Studio Backdrop:** Editorial Light Studio default (`#E8EAEF` cyclorama + soft contact shadow) with in-viewer Dark Studio toggle (`#181B22`).
2. **Head Style (M-R4/M-R5 render-side):** Option A — photo-skin-toned sculptural fashion mannequin (mask out Anny interior mouth/eyeball sub-meshes `parts 1–3`, 370 verts, from render meshes; 4-pass Taubin smoothing `λ=0.5, μ=-0.53` on `head_face` only; matte skin shader; optional scalp hair-cap tone). *M-R1 makes zero geometry edits; control mesh stays bit-identical.*
3. **Multi-Photo Payload (M-R5):** Zero-migration JSON fallback inside `measurements._photo_urls` (`photo_url` remains backward-compatible; no Supabase SQL migration in spike).
4. **Execution Cadence:** M-R1 prototype-first complete in repo working tree; **paused for J visual sign-off** before advancing to M-R2.

## What Changed in M-R1 (Working Tree — No Git Push / No Colab Deploy / No OTA Yet)
- **App Viewer (`lib/rendering3d/`, `app/dev/GateDashboardScreen.tsx`):**
  - `lib/rendering3d/materials.ts` [NEW]: Role-based `MeshPhysicalMaterial` calibrator (`anny_body` roughness `0.58` sheen `0.22` `#f5d0bc` envMap `0.65`; `tee` cotton roughness `0.88` sheen `0.45` `DoubleSide` envMap `0.50`; `pants` twill roughness `0.82` sheen `0.30` `DoubleSide`; `jacket` roughness `0.72` metalness `0.02` `DoubleSide`), smooth vertex normals via `computeVertexNormals()` if missing, `castShadow`/`receiveShadow = true`, in-place wireframe toggle (`setObjectWireframe`).
  - `lib/rendering3d/StudioLighting.tsx` [NEW]: Pure-JS `PMREMGenerator` + `RoomEnvironment` procedural IBL (`try/catch` guarded for older mobile GL drivers, disposed on unmount), 3-point + hemisphere studio rig (warm key `#fff6ec` intensity `2.2` pos `[2.4, 3.8, 3.2]` `castShadow` `1024×1024` shadow map `±1.4` ortho bounds; cool fill `#dce9ff` `0.85`; rim `#ffffff` `1.15`; hemisphere `#f3f6fb`/`#3b3f4a` `0.55`), contact-shadow floor disc (`opacity 0.26`) + studio plinth ring at `y = -0.88`.
  - `lib/rendering3d/AvatarScene.tsx` + `types.ts` + `index.ts` + `app/dev/GateDashboardScreen.tsx`: `<Canvas shadows>` with `ACESFilmicToneMapping` (`exposure 1.05`), `SRGBColorSpace`, `antialias: true`, native DPR clamped `[1, 2]` via `onCreated`, `studioTheme` (`'light'` default / `'dark'` toggle in viewer control bar and GateDashboardScreen toggles).
- **Colab / Headless Studio Renderer (`spike/`):**
  - `spike/render_studio.py` [NEW]: Deterministic 2× SSAA (`1440×1800` → PIL `LANCZOS` `720×900`) studio PBR renderer (`pyrender` EGL primary on Colab L4 + vectorized `uint64` Z-buffer GGX + Charlie sheen + 9-tap PCF shadow map fallback on local CPU), shared 6-light softbox rig, cyclorama backdrop, grounded floor shadow, exact `aces_narkowicz` tone map, fixed PNG metadata `Software: ai-wardrobe-studio-deterministic`.
  - `spike/common.py`: Upgraded `export_glb` (backward-compatible 4-tuple + optional 5th PBR dict via `TextureVisuals`/`PBRMaterial`); `render_mesh_panels` adds `renderer="studio"` default when no M0c `rings` are requested (matplotlib preserved for M0c ring overlays).
  - `spike/m2_drape.py`: `render_drape_contact_sheet` routes through `render_studio_panels` (`2×2` grid for 4 poses) with explicit mesh role names.
  - `spike/m3_compose.py`: `_compose_and_render_once` routes through `render_studio_panels`, preserving byte-identical Pass 1 vs Pass 2 `verify_pixel_determinism`; bumped `version` to `m3_v6` to bust stale matplotlib checkpoints.
  - `tools/name-audit.py`: Extended `MODULES` to cover `common.py` and `render_studio.py`.
- **Untouched Hard-Gated Geometry:** Zero edits to `spike/m0_mhr_to_anny.py`, `spike/m0_measurements.py`, or `spike/m0_reconstruct.py`.

## Deploy Notes (Pending J Visual Sign-Off)
- **App Changes (`lib/rendering3d/`, `app/dev/GateDashboardScreen.tsx`):** Zero native modules added (pure-JS Three.js `RoomEnvironment` + `MeshPhysicalMaterial`). Ships via **EAS OTA (`eas update`)** on preview/production channels *after* J signs off on the M-R1 prototype renders.
- **Colab Pipeline (`spike/render_studio.py`, `common.py`, `m2_drape.py`, `m3_compose.py`):** Ships in next Colab code zip after J sign-off; `m3_v6` automatically busts stale matplotlib checkpoints while preserving M0/M1b/M2 geometry caches.
- **FPS Guardrail Review (`>= 28 fps` target):** `AvatarScene` draws the exact unchanged control mesh (`~32K` tris for body + pants + tee), clamps native DPR to `[1, 2]`, uses a single `1024×1024` directional shadow map (`±1.4` tight frustum), and bakes `RoomEnvironment` IBL once on mount (zero per-frame PMREM work).

# 📸 SESSION SNAPSHOT — 2026-11-30 19:26 EST (autosave checkpoint)

## MILESTONE STATUS (end of active session)
- **M0** ✅ CONFIRMED (photo → MHR geometry)
- **M1a** ✅ CONFIRMED (3-subject capture, untuned recon)
- **M1b** ✅ CONFIRMED (tuning vs tape, MAE < 2cm hard gate — v16 body)
- **M2a** ✅ CONFIRMED (single-garment drape, 1 pose, budget <$0.05, <2min)
- **M2b** ✅ CONFIRMED (4-pose drape sweep, all poses 0-clip)
- **M3a** ✅ CONFIRMED (2-garment layering untucked, 0 clip, det identical)
- **M2b/M3b determinism** ✅ (byte-identical QA verified every round)
- Next: **M3b** (3-garment determinism hard gate — already running clean underneath) → **M-R1..M-R6 realism** (partially shipped) → **M-R7 photoreal** (modules landed, waiting for Colab deploy)

## COMMITS THIS SESSION (all local, git push 403 — J's GitHub auth for iclawdius-maximus)
- v13: `40457dd` (spike-v13-best tag)
- v14: M1a merge `f9df036` (OTA cd533724)
- M1a confirmation: session notes `70a7b71`
- v14.1: `b1d3260` (pose-aware alignment sweep)
- v14.2: `1257f62` (M0a depth-debow + arm-aware measurement)
- Session notes: `5442535` (M1b handoff), `583ec11` (session pickup state)
- M1b confirmation: `8aff050` (OTA 54a337dc)
- v14.1→v14.2 Colab re-deploys: `4af2d51`, `26f0749`, `3e86497` (v21 hotfixes)
- M-R1: `dbd040d` (studio PBR lookdev, commit f9141) + OTA b044a22d
- M-R2+M-R3: `8aff050` (photo colors + UV atlas + PBR textures)
- M-R4: `7e3e213` (detail mesh, m2_v6)
- M-R5/M-R6/M-R7a/M-R7b: `9327afd` (photoreal pipeline, m3_v6, OTA b044a22d)
- M-R4 (Neon): `7e3e213` (detail mesh + worker + common)
- M-R7 (photoreal): gbuffer_export.py, photoreal_qa.py, photoreal_still.py, photo_texture_bake.py (in tree, audit clean)

## OTA UPDATES SHIPPED (preview channel)
1. cd533724 — M1a/M1b merged (inches-native, 4-subject capture, M1b GO/NO-GO)
2. 54a337dc — M1b inches-native UI
3. b044a22d — M-R5/M-R7 4-slot capture + photoreal QA + multi-view
4. 22898211 — M-R5/M-R7 same payload (verified duplicate push)

## COLAB STATE
- Worker: running pre-v21.5 code (v13-v16 era M3a, no photoreal modules)
- v21.5 zip in Downloads (103 files, 4.98MB), deploy cell in TUI
- m0b_v17/m0c_v17/m2_v6/m3_v6 checkpoint busts are IN THE CODE but NOT YET ACTIVE on Colab
- Colab runtime may have recycled — if so, Cell 1 → fresh boot → deploy v21.5

## CURRENT M3a RESULTS (post-v21.2 + pre-v21.5 worker)
- subject_01: f349597b (21:46) — QA passing (0 clip, 0 float, det True)
- subject_02: 8e0da945 (21:58) — QA passing (0 clip, 4 float tee, det True)
- NO M-R7 artifacts yet (no gbuffer/photoreal/photo_bake in bucket) — v21.5 not deployed to Colab yet

## PENDING FOR NEXT SESSION
1. **J: deploy v21.5 to Colab** (103 files, 4.98MB — includes photoreal modules)
   - verify: 6 modules OK after extraction
   - restart Cell 2
2. **J: re-run M1b** (forces m0b_v17 refit + m0c_v17 retune)
3. **J: re-run M3a** — photoreal pipeline auto-triggers
4. **I: verify M-R7 outputs** — G-buffer IoU ≥ 0.92, drift ≤ 1.5cm, dE ≤ 8.0, lockback PASS
5. **J: capture 4 photos per subject** (Front / Right / Back / Left) per capture protocol
   - 1× main camera, 2.2-3.0m, chest height, A-pose 20-30° abduction, fitted clothes, plain bg
   - all 4 in one 30s sequence, AE/AF locked
6. **Agent: run tools/name-audit.py clean** before every milestone handoff

## KEY FILES
- repo: /Users/iclawd/.openclaw/workspace/projects/deprecated-ai-wardrobe
- photoreal dossier: /Users/iclawd/.openclaw/workspace/m-r7-photoreal-dossier.md
- v21.5 zip: ~/Downloads/ai-wardrobe-code-v21-5.zip (103 files, 4.98MB)
- NameError audit tool: tools/name-audit.py (0 issues, extended MODULES list)
- session pickup: SESSION-NOTES-2026-11-30.md
- M-R1 render prototype: ~/.gemini/antigravity-cli/brain/df2881cb.../scratch/

## KEY LESSONS (this session)
1. Ratio-only plausibility gates CANNOT detect upside-down meshes — anatomical band checks needed (v20)
2. Winding (front/back faces) needs its OWN check + fix — 2D double-sided renders hide inside-out geometry
3. Topology/connectivity needs a component/orphan/non-manifold audit — shattered meshes hide behind 2D renders
4. Static AST NameError audit needed for every port (tools/name-audit.py) — torch/scipy/etc. import omissions mask in warm interpreters
5. The grader (sanity thresholds, winding, topology) is the product standard — fix garments, never weaken gates
6. Checkpoint busting via algo_version keys — required whenever stage code changes
7. Deploys to Colab via zips + scratch cell; OTA for app; NEVER push to git (Vercel committer policy blocks agent)
8. venv gotchas: cold interpreter ≠ warm (import torch in fn body may be missing); scipy/requests may be missing in new venv
