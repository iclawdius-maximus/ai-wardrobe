# AI Wardrobe — Staged UI Implementation Plan (v1)
**Purpose:** a build-ready spec that an AI (or human) can implement as UI graphics/template screens. One input per stage, horizontal paginated slider, zero visual noise.
**Architecture it fronts:** the verified pipeline (bundle v33c/v34b): avatar intake → garment digitize → calibrated outfit render (Track 1 INT8 inner layers + Track 2 FASHN outerwear) with IP-4/IP-5 QA gates, body/garment fit caching, spot-GPU rendering.
**File location for the builder:** implement as React Native screens; this document maps each screen → pipeline job it submits → success/failure UX.

---

## Global design rules (apply to every stage)

| Rule | Value |
|---|---|
| Navigation model | Horizontal paginated slider (one stage fills the viewport; swipe = previous/next stage) |
| Visible stage dots | Yes, top center: `●○○○○` (filled = complete, ring = current, hollow = locked) |
| Inputs per screen | Exactly **one** primary input (camera, pick, or tap) |
| CTA per screen | One big bottom button (e.g. "Capture" / "Continue") — never more than one primary action |
| Retry philosophy | Processing failures resolve **in the stage that owns them** (auto-retry up to 2×, then human-friendly one-tap retake) |
| Async disclosure | All GPU work is hidden behind a single spinner with time estimate; never expose jobs/queues/pods |
| Copy tone | Instruction + reassurance, ≤ 2 short lines per screen |
| Light/dark | Studio-grey palette `#EEF0F3` background (matches render backdrop for visual continuity between UI and renders) |
| First-run | Stage slider is the onboarding itself; no separate tutorial screens |

---

## The stage map (from pipeline data contracts)

```
STAGE 1          STAGE 2            STAGE 3            STAGE 4           STAGE 5
Body capture  →  Auto avatar      →  Garment snap   →  Auto digitize  →  The Reveal
(1 input:        build             (1 input: 1        (no input,         (rendered outfit
 1 video/photo)  (no input,        garment photo)    spinner)            on your body)
                 spinner)
```
Then the loop screen: **Stage 6 — Closet & Outfits** (endless value after the first win).

### Stage → pipeline contract mapping (what the builder must wire)

| Stage | Pipeline input it fulfills | Job type | Success gate shown to user | Failure UX |
|---|---|---|---|---|
| 1 Body capture | `front_image_url` (single front capture, tall framing, full body head-to-feet) | `avatar` (mode3a studio twin) | Preview of your studio twin (matte cutout on grey) with "This is you — Continue?" | Dark frame / partial body → inline retake tip ("Step back to get head + shoes in frame") |
| 2 Auto avatar build | none (consumes Stage 1) | worker `avatar` job | Spinner + fact ticker ("Measuring shoulders… calibrating fit…"), est. 60–90 s | Timeout → "Still working — this takes about a minute"; hard fail → one-tap recapture |
| 3 Garment snap | `garment_image_uri` (+ optional `size` text field, `source: flat-lay or model`) | `garment_digitize` | Live silhouette outline overlay on camera; shutter when outline is 85% covered | Cluttered background → tip "Lay it flat on a plain surface" |
| 4 Auto digitize | none | worker `garment_digitize` job | Spinner + "Cleaned, measured, added to your closet" (stores cutout + fit calibration) | Same async pattern as Stage 2 |
| 5 The Reveal | consumes `avatar_uri` + queued layers | `outfit_render` (Track 1 inner / Track 2 outer, INT8 on L40) | Full-bleed render of user in the garment; dots complete; CTA "Keep this outfit" / "Add another garment" (jumps to Stage 3) | IP-4/IP-5 QA retry happens server-side invisibly (2×); user just sees a slightly longer spinner |
| 6 Closet & Outfits | cache reads only (body profile + per-garment calibration are keyed) | renders reuse cache | Wardrobe grid; tap garments to compose; renders of cached layers cost 1 pass each | n/a |

---

## Screen-by-screen template spec (for graphics generation)

**S1 — Body Capture**
- Full-bleed camera viewfinder; translucent full-body outline overlay (head-to-feet silhouette guide) centered
- Top chip: `Step 1 of 5 · Body`
- One line: `Stand 6–8 ft back. Whole body in frame.`
- CTA: `[ Capture ]` (camera) — secondary: `[ Use photo ]` (gallery)

**S2 — Building your body profile**
- Centered: large animated avatar-matte placeholder (grey silhouette filling pulse)
- Fact ticker lines (`Measuring shoulders ✓ → Calibrating proportions…`)
- Progress ring, est time label. **No buttons except Cancel.**

**S3 — Garment Snap**
- Camera viewfinder; garment-outline overlay guide (tops: torso rectangle; bottoms: legs rectangle)
- Top chip: `Step 2 of 5 · Your garment`
- One line: `Lay it flat, fill the frame.`
- Sub-field (collapsed by default): `Size (optional)` text input — feeds payload `size` (drives fit engine)
- CTA: `[ Snap ]`
- After snap: confirm thumb + `Continue`

**S4 — Adding to closet**
- Same async pattern as S2: garment cutout assembling animation, "Measuring against your body ✓ → Sizing fit calibration ✓"

**S5 — The Reveal**
- Full-bleed render canvas (the money screen); subtle shimmer while first render streams
- Bottom action bar, two buttons max: `[ Save outfit ]` `[ Add garment + ]`
- Top-right: share icon (post-reveal only)
- This is the "first five minutes" payoff: capture → reveal target ≤ 5 min wall clock

**S6 — Closet & Outfits**
- Two-tab grid: `Garments` / `Saved outfits`; tap garment → adds to active outfit & re-render (1-pass cached)
- Slider nav returns here between sessions (stage dots hidden, tab bar appears — onboarding complete)

---

## Implementation notes for the UI AI

1. **The slider is the onboarding**: keep exactly 6 stages; after S5, the app "graduates" (Stage 6 replaces the slider).
2. **One primary input/CTA per screen** is a hard rule — if a screen needs two, split it.
3. **All processing spinners are identical components** (S2/S4/S5 share one `ProcessingStage` template — only ticker text differs).
4. **Camera overlays** (S1 body outline, S3 garment outline) are pre-baked SVG masks — no ML in the UI layer; coverage estimation uses simple silhouette-pixel fill % on-device.
5. **Failure copy never blames the user** ("Let's try that again — we weren't able to see your full body" not "Invalid photo").
6. **Every render/pod cost is invisible to the user**; the only exposed number is the spinner ETA estimate.
7. **Palette/continuity**: renders come back on `#EEF0F3` studio grey — keep it the app's background so UI → render → UI feels seamless.
8. **Data the client must send** (checklist for the builder):
   - S1: `front_image_url` (uploaded to storage `captures/<user_id>/`)
   - S3: `garment_image_uri`, optional `size`, `source` (flat-lay | model), `slot` (auto-suggested by classifier, user-confirmable chips: Top | Bottom | Outerwear)
   - S5 submit: `avatar_uri` (cached), `layers[]` (garment_id, slot, z_index order), `styling` defaults
9. **State machine**: `S1 → S2 (auto) → S3 → S4 (auto) → S5 → S6` with skip rules: avatars/garments cached from prior sessions jump directly into S6 with S5 as the compose view.

---

## Acceptance checklist (definition of done for the UI build)

- [ ] 6 templates implemented, slider + dots pattern
- [ ] One primary input & one CTA per screen (audit passes)
- [ ] S1→S5 flow achievable under 5 minutes with 2 garments (measured on device)
- [ ] All pipeline jobs wired with correct payloads (per table above)
- [ ] QA-gate retries are invisible (server-side only; user sees single spinner)
- [ ] Failure states produce stage-owned retake UX
- [ ] Cache hits render in 1 pass (S6 compose under 30 s)

*End of plan v1.*
