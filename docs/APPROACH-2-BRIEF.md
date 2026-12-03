# Approach 2 — Digital Wardrobe Re-Approach (v2 brainstorm brief)

**Date:** 2026-11-30 | **Owner:** J (Jim Vorous) | **Facilitator:** iClawdius Maximus
**Status:** ACTIVE — this replaces incremental polish of the 3D mesh pipeline.

## 1. Context — why a second approach

Four days of nonstop work on the 3D mesh pipeline (M0→M3a milestones all
passing hard gates, deterministic renders) has produced a technically clean
but **visually unsatisfying** avatar:

- **Photorealism gap** — even with studio PBR lookdev (M-R1), photo-color
  textures (M-R2/R3), detail mesh (M-R4), and photoreal compositing modules
  (M-R7), the rendered body/clothing reads as "render," not "photo."
- **Proportion inaccuracy** — measurements reconstructed from photos into the
  mesh do not land at acceptable accuracy-to-body vs. tape measurements in
  practice; small mesh artifacts (proportions mapped in the mesh through
  photo being inaccurate) compound visually.

The MVP bar is NOT met by "better tuned 3D." This doc scopes a **different
approach**, tested in the same Expo app via a secondary dev entry point.

## 2. What the MVP must prove (unchanged goals)

**Digital Wardrobe answers:**
- "What COULD this outfit look like on me?"
- "How would this clothing item fit me if I photo'd it and bought it?"

**Product requirements (minimum):**
1. Show a **photorealistic digital representation of the user**.
2. Understand **actual size/geometry of a person's body** and represent it.
3. Store a **library of digital clothing items** with accurate sizing/geometry.
4. From a few photos and/or video of a person, produce a photorealistic
   digital avatar that accepts different garments in different combinations.

**Explicitly NOT needed:**
- 3D spinning model.
- 2000s-video-game-quality clothing representation.

## 3. Approach space to brainstorm (explore, do not pre-commit)

### Direction A — 2D generative try-on (VTON diffusion)
- Person photo + garment photo → photoreal try-on image
  (e.g. IDM-VTON / OOTDiffusion-class models, or Nano Banana style
  imagen-edit pipelines; API-hosted preferred over self-hosting).
- Measurement truth injected via a **separate vision pass** (see C).
- Pros: photorealism is native to diffusion models. Cons: fit accuracy is
  probabilistic — needs measurement anchoring to be credible.

### Direction B — hybrid: photo-real body double + garment warp
- Build a photoreal canonical "photo twin" of the user (from capture set),
  then warp/drape garment imagery onto it with body geometry constraints.
- Sizing computed analytically (garment flat dims vs. body dims) — closer to
  "how would it fit" than pure image generation.

### Direction C — vision-LLM/dense-prediction measurement layer
- Extract real geometry from multi-view photos via a strong VLM or
  monocular/multi-view vision model (not mesh reconstruction for display —
  measurement ONLY). Cross-check against tape calibration (height/waist/chest).
- This layer feeds A or B as a **fit/size oracle**, decoupled from pixel
  synthesis.
- Key question: can measurement accuracy beat the old
  MAE < 2cm hard gate using foundation models instead of the MHR pipeline?

### Direction D — garment digitization side
- "Accurate sizing/geometry of stored garments": garment photos + brand size
  charts + (optionally) a physical flat measurement pass. Decide what
  fidelity is enough to answer "will it fit me."

## 4. Deliverable requested from Gemini (brainstorm output)

Produce a recommendation document that:
1. Picks 1 primary approach (A/B/C/D blend allowed) with concrete rationale
   vs. the MVP bar, plus 1 backup.
2. Names concrete models/APIs (with hosting mode: API, Colab, engine server)
   for: body capture→measure, avatar photoreal synth, garment digitization,
   try-on composition.
3. Defines a measurable proof-of-concept test plan using the new Approach 2
   Lab harness (capture slots front/right/back/left + tape calibration),
   with pass/fail thresholds (photoreal believability, measurement error,
   fit delta vs. real try-on).
4. Keeps deployment reality in mind: Colab GPU for heavy steps, engine
   server for orchestration, Expo app for capture/display only. Nothing
   AI-logic lives on the iMac (hard rule).
5. Estimates per-run latency + cost per stage (budget-conscious MVP).

**Do NOT** redesign the existing 3D pipeline milestones (M0-M3a/M-R1-M-R7);
they are frozen as the deprecated path for comparison.

## 5. Harness entry point (already wired in repo)

- Entry: `index.dev2.ts` — mounted with `EXPO_PUBLIC_DEV_ENTRY=approach2`
  (scripts: `npm run start:approach2` / `ios:approach2` / `android:approach2`).
- Screen: `app/dev/ApproachTwoLabScreen.tsx` — capture slots + calibration +
  stage status UI (capture → measure → avatar → tryon).
- Seam: `lib/approach2/pipeline.ts` (`Approach2Pipeline` interface, stub
  v0) + `lib/approach2/types.ts`.
- Typecheck: clean (`tsc --noEmit` = 0 errors).

## 6. Ground rules

- Repo: `vorousjames/ai` (working dir: this project). J merges anything
  git-hosted; agent does NOT push/merge.
- Session notes: append findings to `SESSION-NOTES-2026-11-30.md`.
- Keep the deprecated 3D path runnable for A/B comparison demos.

## 7. ADDENDUM (J, 2026-11-30 19:42 EST) — HARD CONSTRAINTS that supersede §4 selection

Two binding corrections to the strategy. Any recommendation that leans on
commercial closed VTON APIs or treats multi-garment as an afterthought is
REJECTED.

1. **MULTI-GARMENT IS THE CORE, not a feature.** The MVP's stated purpose is
   an avatar that "accepts different items of clothing being added in
   different combinations." The architecture must be outfit-first:
   - Multi-garment composition (2–3+ layers, e.g. tee + jeans + jacket,
     tucked/untucked) is the PRIMARY render path, not a fallback route.
   - Single-garment renderers (e.g. FASHN v1.6 — one item per call) are NOT
     acceptable as the backbone. Sequential multi-pass approaches are
     acceptable ONLY if engineered with occlusion-aware layering order,
     deterministic masks, and QA gates between passes (occlusion
     preservation, layer-boundary coherence, identity lock).
   - Outfit = a persisted combination of garment items applied to the
     avatar; results must be cacheable and re-renderable per combination.

2. **WE BUILD IT OURSELVES.** No dependence on closed commercial try-on
   generation APIs as the primary path:
   - Pixel-synthesis stack (try-on, avatar normalization, garment
     normalization) must be **self-hosted open weights** (e.g. CatVTON,
     IDM-VTON, OOTDiffusion, StableVITON, FLUX.2 VTON LoRA, Leffa, or newer
     2026 open models) running on **our own Colab L4 GPU worker** per the
     existing spike deployment pattern (Drive-cached weights, zips).
   - Hosted *inference marketplaces* for open weights (fal.ai etc.) may NOT
     be the primary runtime either — self-hosted on Colab is the bar; treat
     marketplaces only as documented cost/fallback references.
   - Commodity perception utilities (segmentation, pose) may be open weights
     we host; closed managed APIs (e.g. Gemini Flash VLM) are acceptable
     ONLY for non-synthetic QA/ parsing roles, and each must have an open
     fallback named.
   - If a capability genuinely has no open-weight equivalent, say so
     explicitly and propose the closest self-buildable path with its gap —
     do not silently substitute a closed API.
   - All AI logic off the iMac (hard rule): Colab GPU + engine server only.

Write the refactored strategy as docs/APPROACH-2-RECOMMENDATION-V2.md,
superseding V1 where in conflict.
