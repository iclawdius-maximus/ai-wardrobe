# Avatar Beautify Stage — Brainstorm & Options Doc

**Date:** 2026-12-07
**Requester:** J (product owner)
**Request:** "I'd like the avatar body upload to go through a slight editing/beautifying stage. It shouldn't remove the likeness & identity of the avatar but only minorly polish it."

**Hard constraints (from J + repo architecture):**
- Preserve facial likeness, body shape, proportions, identity. **No** beautification that changes body geometry (measurements depend on it) or makes the face look like a different person.
- No new local Mac compute (Architecture Rule 2026-11-25).
- Worker bundle changes must be **additive** (pods are ephemeral RunPod pods pulling the bundle from Supabase; "job done +60s → pod dies").
- Cost per avatar **well under $0.02**.
- Latency target **< 30s on the worker**.

---

## 0. Pipeline context — where this can slot

Current avatar flow: `raw photo upload → SegFormer/BiRefNet cutout → measurement extraction → Canonical Photo Twin (Mode 3A real-photo composite, or Mode 3B Qwen-Edit studio normalization) → clothing renders (Track 1 Qwen-Edit / Track 2 FASHN)`.

Three candidate insertion points:

| Slot | Description | Geometry risk | Notes |
|---|---|---|---|
| **S1 — Pre-cutout** (raw upload, before SegFormer/BiRefNet) | Polish the raw photo | Low (if classical-only) | Also improves cutout + measurement input quality. Any generative op here risks silently altering the body the measurements are taken from. |
| **S2 — Post-measurement, pre-twin-save** | Polish the cutout/composite before it becomes the Canonical Photo Twin | **Zero for measurements** (they're already computed) | Measurements locked before polish; the polished image is purely the visual base for renders. |
| **S3 — Twin save, as a user-visible "enhance" toggle** | Same as S2 but opt-in/out via app UI | Zero | Adds product surface; OTA-shippable in the Expo app (no native release needed). |

**Key asymmetry:** any *classical color/exposure* pass is geometry-preserving and safe at S1. Any *generative* pass should only ever run at **S2 or later**, after measurements are locked — even at 0.15 strength, img2img can shift a waistline a couple of pixels, and that must never contaminate the measurement pipeline.

---

## 1. Option A — Classical preprocessing only (auto WB + exposure/contrast normalization)

**(a) How it works.** Pure deterministic image processing, no generative model:
- **Auto white balance / color-cast removal:** gray-world or shade-of-gray assumptions, or thin-plate-spline WB — OpenCV `xphoto::createSimpleWB` / `createBalanceWhite`, or scikit-image. Directly addresses the basement-photo orange/gray cast.
- **Exposure/contrast normalization:** CLAHE (adaptive local histogram equalization, clip limit ~2.0) on the L channel in LAB space, plus gentle gamma lift to pull shadows out of murk.
- **Denoise:** light non-local-means or fastNlMeans (patch-based, detail-preserving, no smoothing of silhouettes — unlike bilateral/median).
- Optional micro-sharpen (unsharp mask, small radius) to counteract phone-camera softness.
- Deliberately **no skin retouch** in this tier (skin smoothing via surface-blur/frequency-separation is doable classically but looks "airbrushed" fast).

**(b) Stack fit.** Runs anywhere — 50–150 ms on CPU. Two additive placements:
- **S1 always-on inside the engine** (Fly CPU shared-1x): OpenCV/Pillow on the uploaded JPEG before it's queued. Adds ~0.2s to the engine request.
- and/or **pre-bootstrap CPU stage on the worker** (pure PIL/OpenCV, no GPU, no model weights) so the polished JPEG is what hits GPU perception.
- Bundle delta: **zero** (opencv/scikit-image already in the worker deps ecosystem; no weights to download; no bundle-version bump of any model payload).

**(c) Identity guardrails.** None needed — deterministic pixel-level relighting/color op. By construction it cannot change geometry, identity, or likeness. Still run the existing ArcFace IP-1 check downstream as usual (it'll pass trivially; classical ops typically shift ArcFace cos-sim by <0.01).

**(d) Cost/latency.** **~$0.0001** (CPU cycles), **<1s**. Two orders of magnitude under budget.

**(e) Failure modes.**
- Over-aggressive CLAHE → banding/noise amplification in flat walls (mitigate: clip limit ≤ 2.0, apply only on L channel).
- WB on heavy monochromatic lighting can overcorrect → skin goes waxy. Mitigate: conservative blend (50–70% of computed correction toward neutral).
- It's also the ceiling of this option: it fixes *light/color*, not *blemishes*. Won't satisfy "skin polish" fully on its own.
- Failure = no-op at worst (gate: if computed correction magnitude below threshold, skip blending).

---

## 2. Option B — Low-strength generative img2img with Qwen-Image-Edit-2511 (already deployed)

**(a) How it works.** Single edit pass with the worker's existing **Track 1A model** (`Qwen/Qwen-Image-Edit-2511`, NF4 + Lightning 8-step LoRA). Instruction-style prompt, e.g.:

> "Relight this photo as if shot in a professional photo studio with soft even lighting. Neutralize the color cast. Clean minor skin blemishes. Keep the person's face, identity, body shape, pose, proportions, clothing, and background exactly the same. Do not change body geometry."

Qien-Image-Edit-2511 (released Dec 2025) is explicitly consistency-oriented: its release notes call out *mitigated image drift* and *improved character consistency* — it is the best-positioned open edit model for "polish without re-imagining." Run at low strength / few steps (8-step Lightning, guidance ~2.0–3.5), then (critically) **composite the original face + hands back** (see guardrails).

**(b) Stack fit.** **Best-in-stack:** the model is already in the bundle and already loads for Mode 3B twins and every Track 1 render. Implementation = a new job type (`avatar_beautify`) or a pre-stage in the existing `avatar` job: load Qwen-Edit → 1 pass (~10–15s warm, 8-step) → QA gate → save. Zero new models; bundle change is a few lines of prompt config + job routing. Reuses `vram_manager` and the Lightning LoRA path.
- Caveat: in **Mode 3A** (default real-photo composite) pods don't currently load Qwen-Edit for the avatar job — first beautify pass on a cold pod adds model staging time (~40–60s HF cache check). Mitigation: bundle the NF4 weights staging in the existing pre-bootstrap step (additive), or piggyback beautify onto jobs that already load the DiT.

**(c) Identity guardrails.** Layered:
1. **Face/hands pixel-lock composite — machinery already exists.** The repo already computes identity pixel-lock masks (`face/hair/hands/bg`) from SegFormer/BiRefNet and does soft-feather (6–10px Poisson/alpha) compositing to protect untouched face/hands region during renders (see docs/APPROACH-2-RECOMMENDATION-V2.md, identity pixel-lock section). Reuse exactly that: after the Qwen pass, paste the **original** face+hair+hands back onto the polished body. Face drift **by construction = 0**.
2. **QA gate reusing IP-1:** compute ArcFace cosine sim polished-vs-original; require **≥ 0.90** (much tighter than the render gate's 0.65 — polish must be near-lossless). PoC baseline is 0.9953 on renders, so ≥0.90 is comfortably above observed noise.
3. **Geometry gate:** DWPose keypoint / silhouette IoU vs. original ≥ 0.97, body width drift ≤ 2% → else discard polish and fall back to Option A output.
4. Fixed prompt template + low strength (no free-form prompts → no model surprises).

**(d) Cost/latency.** Marginal **~$0.002–0.004** (≈10–15s GPU time on a warm pod at RunPod L4-class pricing; amortized within an existing DiT-loading job). Cold-pod worst case adds ~45–75s staging — solve by running beautify *after* the perception stage, while the pod still has the DiT warm for Mode 3B, or accept the one-time hit. **Within budget; borderline on the 30s target when cold** — warm path is ~12–18s. ✅ warm / ⚠️ cold.

**(e) Failure modes.**
- Model "helpfully" slims/tones the body under "studio lighting" prompts → caught by silhouette gate, retried once at even lower strength, else fall back to Option A.
- VRAM contention if Qwen2.5-VL or other models are resident → handled by `vram_manager` but adds swap latency.
- Prompt-injection of unwanted stylistic changes (new hair, jewelry) at higher strengths — mitigate with strength cap (≤0.35 equivalent) and pixel-lock.
- Qwen-Edit rescaling/cropping the image — enforce output size == input size, else reject.

---

## 3. Option C — Dedicated portrait restoration model (GFPGAN / CodeFormer / Real-ESRGAN family)

**(a) How it works.** Run a face-restoration + optional background upscaler over the photo (classic two-stage: restore face crop via GFPGAN v1.4 or CodeFormer w≈0.7, hand non-face regions to Real-ESRGAN).

**(b) Stack fit.** Small ONNX/PyTorch weights (~300MB GFPGAN, ~350MB CodeFormer + Real-ESRGAN ~65MB) — would be additive to the worker bundle and run GPU-cheaply pre-bootstrap. Feasible but a **new model family to the bundle** (a dependency J asked to avoid unless justified).

**(c) Identity guardrails.** CodeFormer's fidelity weight (w ≥ 0.7) + ArcFace gate ≥0.90 as above. But: both GFPGAN/CodeFormer are **trained on close-up frontal portraits** — they degrade sharply below ~80×80 px faces and generate "generic clean faces," a known identity-drift vector for full-body shots where the face is small in frame. Our typical avatar photo (full body, phone) is exactly the regime where they're weakest.

**(d) Cost/latency.** ~$0.001–0.002, +3–6s GPU. Cheap.

**(e) Failure modes.**
- **Body support is effectively absent** — these are face models; skin on arms/legs/torso is untouched, so the polished-face-on-raw-body mismatch can look *worse* (sharp face, noisy body).
- Generative face guessing = identity risk at exactly the small-face scale we'd feed it.
- Verdict: **wrong tool for a full-body avatar photo.** Worth keeping only as a surgical face-crop fixer if Qwen-Edit ever struggles with faces at small scale (its native face handling + pixel-lock is stronger in this stack already).

---

## 4. Option D — Hosted API edits (FASHN / Replicate FLUX.2, etc.)

**(a) How it works.** Send the photo to a hosted image-edit API; get polished photo back.

**(b) Stack fit — audited Dec 2026:**
- **FASHN:** virtual try-on (garment swap) endpoints only — **no general photo-edit/beautify endpoint.** Not applicable here.
- **Replicate FLUX.2 [klein] 4B edit / FLUX.2-dev:** real edit endpoints. Klein ≈ **$0.015/image** on Replicate (~10s); FLUX.2-dev metered ≈ **$0.012/MP** (DeepInfra-style pricing), i.e. ~$0.03+ for a tall 1024×1536 avatar → **blows the $0.02 budget** (klein alone nearly does at $0.015 + egress/queue variance). Also adds a vendor dependency + personal-image privacy surface (user body photos leaving our infra to a third party — a compliance/product smell for a body-metrics app).
- BFL hosted API bills by resolution with credits; comparable magnitude.

**(c) Identity guardrails.** Same QA gate pattern (ArcFace + silhouette) — but you cannot pixel-lock composite as cleanly because you don't control the pipeline; still doable (composite original face back yourself after download).

**(d) Cost/latency.** **$0.015–0.035/avatar** — at or over budget. Latency 8–15s + network, fine, but cold-start queue variance exists.

**(e) Failure modes.** Vendor drift (models deprecated without notice), per-avatar cost at scale, privacy/compliance (user likeness to third party), and no cost headroom. Only defensible if we later want FLUX.2 klein as a *Track-1B shootout* anyway and piggyback the beautify endpoint — but that's a render-track decision, not a beautify driver.

---

## 5. Option E — Hybrid: classical auto-correction (always) + gated light generative pass (conditional)

**(a) How it works.** Tiered by need and by QA outcome:
1. **Stage 1 (always, S1):** Option A's classical pass — WB, exposure/contrast CLAHE, NL-means denoise. Deterministic, geometry-safe, improves cutout AND measurement input quality. (~$0, <1s)
2. **Stage 2 (conditional, S2 — after measurements locked):** compute a *quality score* on the normalized photo (face-crop sharpness via Laplacian variance, exposure histogram, cast severity via mean-chroma). If the photo is already decent → **skip generative**, ship the classical result (most users' indoor photos are "meh," not "ruined" — a strong fraction skips Stage 2 entirely).
3. If quality score is poor → run the Option B Qwen-Edit low-strength pass + pixel-lock + full QA gates (ArcFace ≥0.90, silhouette/keystate drift ≤2%). Any gate failure → fall back to Stage 1 output. Zero tolerance for failed polish.

**(b) Stack fit.** Same as A+B combined; purely additive. Stage 1 = engine-side (Fly CPU, ~0.2s) or worker pre-bootstrap CPU; Stage 2 = existing Qwen-Edit instance on the worker as a conditional pre-twin sub-step, reusing pixel-lock + QA code that already exists (`inter_pass_qa.py`, `pixel_lock.py`). App gets an "Enhance my photos" toggle (S3) defaulting ON for Stage 1, with the generative tier silently behind QA — or a visible toggle later.

**(c) Identity guardrails.** Strongest of all options: generative only fires when needed, with pixel-lock compositing + tight ArcFace + geometry gates + deterministic fallback.

**(d) Cost/latency.** Typical avatar: **$0.0005–0.004** (most skip Stage 2); worst case ≈ Option B. Latency: 1–2s typical, ~12–18s when Stage 2 fires warm. ✅ both constraints.

**(e) Failure modes.** Quality-score misgating (false positives waste GPU seconds, false negatives ship an under-polished photo — both benign, self-correcting via user retry); slightly more code paths to test than pure Option B.

---

## 6. Option F — Polish inside the Twin-build itself (amend Mode 3B prompting)

**(a) How it works.** Rather than a separate beautify pass, fold "studio relight + even skin" into the **existing Mode 3B** studio-normalization prompt (the Qwen-Edit pass that converts a bulky capture into a clean studio-matte twin). No second generative invocation.
- (For Mode 3A twins — composite of the real photo — apply Option A classical polish to the source segments before compositing.)

**(b) Stack fit.** Minimal incremental code (prompt template edit + one QA assertion). But Mode 3B is only the *bulky-capture* path; users with good captures (majority target) run Mode 3A and get no beautify. So F is an *amplifier* of other options, not a standalone answer.

**(c–e)** Identical guardrail surface as B (it *is* a Mode 3B pass); failure mode = Mode 3B proportion-drift gate (>4% → revert to 3A) already exists and subsumes the geometry check.

---

## Comparison matrix

| # | Option | Identity risk | Geometry risk | Cost/avatar | Latency (warm) | Bundle fit | "Skin polish" quality |
|---|---|---|---|---|---|---|---|
| A | Classical-only | Zero | Zero | ~$0.0001 | <1s | Trivial | Color/light only |
| B | Qwen-Edit low-strength | Low (gated+pixel-lock) | Low (gated) | ~$0.003 | 12–18s | Best (model already there) | Good |
| C | GFPGAN/CodeFormer | Medium (small faces) | Zero | ~$0.002 | 4–6s | New weights | Face-only, mismatched body |
| D | Hosted API (FLUX.2/FASHN) | Low–medium | Low | $0.015–0.035 ❌ | 8–15s + queue | New vendor | Good → over budget |
| E | **Hybrid A + gated B** | Lowest of generative tiers | Zero/gated | $0.0005–0.004 | 1–18s | Additive, reuses QA | Best overall |
| F | Fold into Mode 3B | Low (existing gates) | Existing 4% gate | ~$0 | +0s | Trivial | Only for 3B users |

---

## RECOMMENDATION

**Adopt Option E (hybrid), with Options A–B as its two tiers and F as a free rider.**

Concretely: (1) an always-on **classical** auto-WB/exposure/denoise pass on the raw upload **before cutout** — deterministic, geometry-safe by construction, ~$0, <1s, and it actually improves the *measurement and cutout* inputs too, not just the visual base; (2) a **conditional low-strength Qwen-Image-Edit-2511 pass** that fires only when the normalized photo still scores poorly, placed at **S2 — after measurements are locked** (so no generative op can ever touch the body geometry measurements depend on), reusing the repo's existing identity pixel-lock compositing and a tightened ArcFace gate (**≥ 0.90 vs. the render gate's 0.65**, vs. the PoC's 0.9953 baseline) plus a silhouette/DWPose drift check (≤2%) — any gate failure falls back silently to the classical-only result.

This keeps the worker bundle purely additive (Qwen-Edit is already the Track 1A model — no new weights, no new vendors, no user body photos leaving our infra), lands at **$0.0005–0.004/avatar** (well under the $0.02 cap) and **1–18s warm** (under 30s), and guarantees the face never drifts by construction thanks to pixel-lock compositing. Dedicated restoration models (GFPGAN/CodeFormer) are the wrong fit for full-body shots — they're close-up-face specialists — and hosted APIs (FLUX.2 klein at ~$0.015, FASHN with no edit endpoint) blow the budget or don't exist; revisit only if Qwen-Edit polishing underperforms on real user photos in a Phase-2 A/B against the classical-only baseline.

*Research basis: Qwen-Image-Edit-2511 release notes (HF + qwen.ai, Dec 2025 — drift mitigation & character consistency), ComfyUI 2511 docs, GFPGAN/CodeFormer capability reviews (2026), Replicate/BFL FLUX.2 pricing pages (2026), FASHN capability audit (no edit endpoint).*
