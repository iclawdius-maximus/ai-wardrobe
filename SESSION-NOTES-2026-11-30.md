# M-R1 Realism Milestone — Studio Lookdev & Deterministic PBR Renderer (2026-11-30)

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
