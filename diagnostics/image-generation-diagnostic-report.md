# IMAGE GENERATION DIAGNOSTIC REPORT FOR EXTERNAL REVIEW

**Prepared by:** iClawd (pipeline owner/operator) for external review by ChatGPT
**Date:** 2026-12-22
**Scope:** avatar photo-upload "polish" pipeline (the path that produced the rejected full-body reconstruction outputs)
**Instruction compliance:** no image was generated for this report; analysis is from code inspection, logged inference parameters, and QA telemetry from four measured runs.

Legend: **[CONFIRMED]** = verified in source code or logs. **[INFERRED]** = strong inference from observed behavior. **[UNKNOWN]** = cannot inspect from this environment.

---

## 1. Exact Model and Provider

| Item | Value | Status |
|---|---|---|
| Provider | Self-hosted on RunPod GPU pods (RTX 4090 24GB / L40 48GB / A100 80GB) | CONFIRMED |
| Model family | Qwen-Image-Edit (Alibaba), loaded via Hugging Face `diffusers` | CONFIRMED |
| Pipeline class | `diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus.QwenImageEditPlusPipeline` (diffusers 0.43.x) | CONFIRMED (import in `track1_synth.py`) |
| Exact checkpoint hash / revision | UNKNOWN (weights pulled from HF cache on the worker's network volume; revision not pinned in code) | UNKNOWN |
| Architecture type | Flow-matching diffusion (FlowMatchEulerDiscreteScheduler), multimodal (Qwen2.5-VL-style VLM text/image encoder conditions the denoiser) | CONFIRMED (scheduler construction in code; VLM conditioning inferred from pipeline class docs) |
| Native image editing | Yes — image-edit pipeline; the reference photo is a conditioning input, not just a prompt prompt | CONFIRMED |
| Prompt rewriting by us | None. Prompt passed verbatim to `pipe.encode_prompt(...)`. Any internal VLM-side reformatting is inside the model and cannot be inspected | CONFIRMED (we don't rewrite) / UNKNOWN (model-internal behavior) |

---

## 2. Current Generation Architecture

1. **Type:** flow-matching image-to-image edit. The reference photo is fed two ways **[CONFIRMED]**: (a) as *condition image* to the pipeline's internal VLM (`pipe.encode_prompt(image=[ref], prompt=...)` — the VLM "sees" the photo as Picture 1 and fuses it with the text), and (b) as *VAE image latents* (`call_kwargs["image"]=[images[0]]`), i.e. latent-space img2img.
2. **There is no dedicated identity mechanism** — no IP-Adapter, no InstantID, no face-embedding conditioning, no ControlNet (pose/depth) — in the polish path. Identity preservation rests **entirely on the reference conditioning above**. CONFIRMED (absence in code).
3. **Modes we run [CONFIRMED]:** "Lightning" (8 steps, LoRA enabled, cfg 1.0, no negative prompt) and "control" (40 steps, Lightning LoRA disabled, cfg 4.0, empty-string negative prompt). The v78 L2 path forces control mode.
4. **No separate rendering model.** Output is the diffusion result, post-processed only by deterministic OpenCV (resize-back, feathering in composite paths). CONFIRMED.
5. **No face restoration, no super-resolution/upscaler stage.** CONFIRMED (absence in code).

---

## 3. Actual Image Processing Pipeline (avatar upload path)

Order as executed in `worker.py` / `photo_polish.py` / `track1_synth.py` — all CONFIRMED code inspection:

1. Upload → engine admits job (`POST /v2/avatar`), stores image in Supabase storage.
2. Worker fetches image URL, decodes via PIL → RGB ndarray (`_load_image_rgb`).
3. **L1 deterministic polish** (`polish_photo_l1`): gray-world white balance (gains clamped ±12%), 60%-blend luminance stretch (1%/99.5%), +6% saturation, unsharp local contrast. Global ops only.
4. **L2 generative polish** (when `enhance_photo=true`, mode3a only):
   a. Input resized: `scale = min(1024/w, 1024/h, 1.6)`, then `_resize_pil` to **exactly 1024×1024** — **aspect ratio is forced by stretching, not cropping/padding**. ⚠️ CONFIRMED. A 775×1279 (≈3:5) photo is warped ~1.7× horizontally into a square before the model ever sees it.
   b. Prompt (J's reconstruction spec, translated) + reference image → `pipe.encode_prompt` (VLM conditioning) → `pipe(...)` 40 steps, cfg 4.0, seed **42 (fixed)**, 1024×1024 output.
   c. Output resized back to original aspect (INTER_AREA).
5. **QA gates (all post-generation, none condition the model):**
   - ArcFace (insightface `buffalo_l`) cosine between input/output largest face; threshold 0.72.
   - Body-drift: BiRefNet foreground mattes → silhouette IoU, area ratio, height ratio, centroid dx (v78 thresholds: IoU≥0.68, area 0.82–1.26, height≤1.12).
   - Skin-texture blotch score (high-frequency energy inside skin mask, reference vs output).
   - Rescue ladder: face-paste composite (ArcFace-bbox transfer, color-matched, feathered) and skin restore — only for non-body failures. Body drift = hard reject.
6. **mode3a studio twin** (`compose_mode3a_studio_twin`): original-pixels person matte (BiRefNet) composited onto flat #EEF0F3 — **this is what ships today when L2 is rejected**. No generative touch.
7. Output PNG → Supabase → job result telemetry (`polish.l2` metrics).

**Absent stages:** super-resolution, face restoration, tiled hi-res refinement, pose/depth conditioning, inpainting/masking, tiled VAE, separate identity model. All CONFIRMED absent.

**Under our control:** steps 3–7 entirely (prompt text, steps, cfg, seed, resolution, resize policy, QA thresholds, engine choice Qwen vs FLUX.2-klein 4B which is also wired in the repo). **Not under our control:** model internals (VLM conditioning behavior, VLM prompt handling) — UNKNOWN.

---

## 4. Current Inference Parameters (as actually run, v78)

| Parameter | Actual value | Status |
|---|---|---|
| Model/checkpoint | Qwen-Image-Edit Plus via diffusers 0.43 | CONFIRMED (family); revision UNKNOWN |
| Endpoint | Self-hosted `QwenImageEditPlusPipeline` on RunPod | CONFIRMED |
| Editing mode | img2img edit (reference as VLM condition + VAE latent). No denoise-strength parameter exposed by this pipeline (full redesign each run — see §8) | CONFIRMED |
| Input resolution | Resized/stretched to 1024×1024 | CONFIRMED |
| Generation resolution | 1024×1024 (square) | CONFIRMED |
| Output aspect ratio | Forced back to source aspect by resize | CONFIRMED |
| Denoising strength | UNSUPPORTED by this pipeline API (no strength parameter in `QwenImageEditPlusPipeline.__call__`) | CONFIRMED |
| Guidance / CFG | 4.0 (control mode) | CONFIRMED |
| Sampling steps | 40 (control mode) | CONFIRMED |
| Sampler/Scheduler | FlowMatchEulerDiscreteScheduler, default config (Lightning shift-3 config only in 8-step mode) | CONFIRMED |
| Random seed | 42, fixed, all runs | CONFIRMED |
| Negative prompt | `" "` (empty), because cfg>1.0 in control mode. **J's negative-prompt list was never passed** | CONFIRMED |
| Identity conditioning | Reference image only (VLM + VAE). No embedding-based face ID | CONFIRMED |
| Pose/Depth conditioning | None | CONFIRMED (absent) |
| Inpainting/masking | None | CONFIRMED (absent) |
| Face restoration | None | CONFIRMED (absent) |
| Upscaling | None | CONFIRMED (absent) |
| Prompt rewriting | None (verbatim); note J's spec was translated/condensed by me into one prose prompt (~450 words) — that translation is the only transformation | CONFIRMED |
| Safety processing | Model defaults; no custom post-filter | UNKNOWN (model-internal) |

---

## 5. Reference Image Handling

- Single reference image (the upload), used for both VLM conditioning and VAE latents. CONFIRMED.
- Preconditioning distortion (stretch to square) — CONFIRMED, see §3.4a. **This is the pipeline defect I most strongly suspect**: a wide-shouldered 3:5 body is warped into a square; the VLM/VAE see anatomically distorted proportions, and the model — trained on natural photos — plausibly "corrects" them toward a natural square-frame body, which after resize-back yields the measured +17–34% area drift and height changes. INFERRED (high confidence; not yet experimentally isolated).
- No multi-reference support used (the pipeline class supports `image=[ref1, ref2, ...]` for Edit-Plus; we pass one).
- No separate identity/style/pose reference weighting — UNSUPPORTED in our wiring.

---

## 6. Identity Preservation Mechanism

- **No facial identity embedding** is used anywhere in generation. CONFIRMED.
- Identity = whatever the VLM+VAE conditioning retains. For full-body frames the face occupies ~60–100 px in a 1024² canvas → very low identity signal. INFERRED (supported by measured face cosine 0.03–0.13 across runs).
- The system cannot distinguish "identity" from "photographic appearance" — it has no explicit notion of either; it reproduces a plausible person matching the reference *weakly*. INFERRED (from drift behavior under three different prompts).
- Independent conditioning for face/body/pose/style: UNSUPPORTED in current wiring (would require additional models, see §10).
- **Suitability verdict:** this architecture is suitable for * stylistic edits of a subject that remains largely in-place*, not for "reconstruct lighting/environment substantially while holding identity" at full-body scale. That verdict is INFERENCE backed by four measured failures (arcface 0.03–0.13 vs 0.72 gate; IoU 0.55–0.64; area +17 to +34%).

---

## 7. Supported and Unsupported Reconstruction Capabilities

| Capability (user's list) | Classification |
|---|---|
| 1. Professional studio lighting | Natively supported (model does relight) — but bundled with body drift |
| 2. Rebuild background substantially | Natively supported (clean backdrop achieved in all runs) |
| 3. Preserve recognizable subject | **NOT supported** at full-body scale with this model alone (measured face cosine ≤0.13) |
| 4. Improve facial/hair appearance | Supported in appearance terms, but the "face" is a different face — fails identity |
| 5. Subtle physique/posture change | Supported but uncontrolled: results measured +17–34% area — no fine-grain control |
| 6. Preserve clothing/materials | Partially supported (jeans/belt/boots persisted across runs) |
| 7. Realistic shadows | Supported (visually plausible in outputs) |
| 8. Consistent photographic textures | Supported (skin scores improved vs original: 6.3–15.7 vs 24.0) |

**Core tradeoff observed:** transformation strength and identity fidelity move together — the more the model "improves" the photo, the further the person drifts. There is no knob to separate them (no strength parameter, no identity conditioning) — CONFIRMED by API surface + INFERRED consistent across 3 prompts × 2 modes.

---

## 8. Observed Differences From Target (ChatGPT) Output

Measured across four runs (v74, v76, v77, v78; same input photo, seed 42):

| Dimension | Observed | Likely cause |
|---|---|---|
| Identity similarity | ArcFace 0.03–0.13 (target ≥0.72) | **D** (no identity mechanism) + **E** (architecture) |
| Facial anatomy | Different-looking face (visually confirmed) | D + E |
| Hair/beard reconstruction | Present, style kept, but on the wrong face | D |
| Skin texture | Smooth/clean (score improved) | Not a defect |
| Muscular anatomy | Area +17–34%, height +7–19% (visually confirmed "plausible cousin") | E + suspected **G** (aspect stretch) — hypothesis needing isolation |
| Lighting direction/softness | Good (matches prompt intent) | — |
| Environment | Clean backdrop achieved; full industrial-reconstruction only partially evaluated | B (insufficient conditioning control), needs experiment |
| Color grade | Warm/cinematic as prompted | — |
| Clothing realism | Jeans/belt/boots preserved across all runs | — |
| Shadow consistency | Acceptable | — |
| Overall photorealism | High per-image, but of a *different person* | E |

**CONFIRMED visually:** changed face, changed build, clean/lighting improvements present.
**Hypotheses requiring testing:** aspect-stretch contribution (§3.4a); whether multi-reference or higher-res face crop changes identity retention.

---

## 9. Most Likely Technical Causes (ranked)

1. **[E] Architecture:** Qwen-Image-Edit-Plus has no identity preservation mechanism; full-body + low face-pixel share makes conditioning too weak. (CONFIRMED absence + measured drift)
2. **[G/H] Pipeline:** 1024×1024 forced-stretch preprocessing distorts anatomy pre-conditioning; no face-crop identity channel; no hi-res refine stage. (CONFIRMED code; effect INFERRED)
3. **[F] Configuration:** fixed seed 42 with single-sample policy; empty negative prompt (J's negative list unused). (CONFIRMED; impact UNKNOWN until tested)
4. **[B/C] Conditioning:** Edit-Plus supports multi-image conditions we don't exploit (e.g., a clean-styled reference B per the user's spec §11) — unexplored capability. CONFIRMED available, untested.
5. **[A] Prompt:** *Ruled out as primary cause* — three materially different prompts (concise, editorial, full reconstruction spec) produced the same class of failure. Prompt cannot add an identity mechanism the model lacks.

---

## 10. Recommended Pipeline Modifications

In order of expected impact:

1. **Primary: use a purpose-built image-edit backend with native identity/reference conditioning.** OpenAI `gpt-image-1` images.edit endpoint (the architecture that produced the target output) — reference photo + J's full spec text pass nearly verbatim; multi-turn edit support; no stretching (native aspect handling). Cost ≈ $0.02–0.10/upload. Integration point: swap step 4b behind the same QA gates (which have proven they catch every bad generation).
2. **Self-hosted alternative stack (if avoiding external API):** SDXL/Flux-family img2img **with** IP-Adapter-FaceID or InstantID (face embedding conditioning) + OpenPose ControlNet (pose lock) + SAM-segmented background inpainting + GFPGAN/CodeFormer face pass + tiled upscaler. Note FLUX.2-klein (already in repo, `Track1Flux2KleinEngine`) is a different editor worth one controlled sample, but it is the same "no dedicated face-ID" class — expectations moderate.
3. **Cheap fixes to current pipeline regardless of backend:** pad-to-square instead of stretch (or generate at native 3:5 if supported); pass J's negative list in control mode; seed sweep with best-of-N picked by the QA gates; try Edit-Plus multi-reference (reference B = clean industrial portrait for lighting/style, per spec §11).
4. **Keep the QA gates unchanged** — they correctly rejected 4/4 drifted outputs and are backend-agnostic.

Pseudocode of the current call (as-run) for the reviewer:

```
cond = pipe.encode_prompt(image=[resize_stretch(ref,1024,1024)], prompt=PROMPT, device=cuda, max_sequence_length=512)
neg  = pipe.encode_prompt(image=[...], prompt=" ", ...)          # empty negative, cfg>1.0
out  = pipe(image=[resize_stretch(ref,1024,1024)], prompt=None,
            prompt_embeds=cond, prompt_embeds_mask=...,
            num_inference_steps=40, true_cfg_scale=4.0,
            width=1024, height=1024, generator=torch.Generator().manual_seed(42))
```

## 11. Recommended Configuration Changes (no-code, immediate)

- Enable J's negative prompt list (pass real negatives when cfg>1.0). CONFIRMED trivial wiring.
- Replace stretch with pad-to-square (letterbox) for conditioning; crop back after.
- Best-of-3 seeds (42/43/44), select by arcface+body-drift composite score.
- Try Edit-Plus with two reference images (original + a styled-clean reference).

## 12. Proposed Diagnostic Experiments (NOT RUN — awaiting approval)

**A. Identity preservation isolation.** Same input, same 40-step control config; one run as-is vs one run with the face region upscaled: crop upper-third around the face at 1024² so the face is ~300px, generate, recomposite the body from the original matte. Success = output face arcface ≥0.72 vs input → proves identity failure is signal-starvation (pixel share), not prompt.
**B. Environment/lighting reconstruction.** Two-reference Edit-Plus run: ref A = original photo, ref B = clean staged industrial portrait (from ChatGPT's successful output). All else constant (seed, 40 steps, cfg 4.0). Success = backdrop/environment matches ref B class while identity metrics beat single-ref baseline.
**C. Full reconstruction with identity conditioning.** If A/B inform a stack: InstantID/IP-Adapter-FaceID + OpenPose on the same input, strength sweep (identity 0.8/0.9/1.0), body-drift gate as acceptance. Success = arcface ≥0.72 AND acceptable aesthetic per operator review, across 2 seeds.
Controls: identical input photo, seed 42 where supported, one variable changed per experiment.

## 13. Missing Technical Information

- Exact HF revision hash of the loaded Qwen weights (need: `huggingface-cli scan-cache` or volume manifest from the worker pod).
- VLM-internal prompt handling (model-internal; not inspectable).
- Whether ChatGPT's successful output used multi-image reference (user could supply the exact ChatGPT session settings if known).
- The ChatGPT target output file itself (needed for experiment B and pixel-level gap analysis).

## 14. Final Technical Assessment

The pipeline fails the target task for a structural reason: **an edit model with no identity-conditioning mechanism is being asked to substantially reconstruct a full-body photograph while preserving a recognizable person.** Four measured runs across three prompts and two inference modes produced consistently good aesthetics and consistently unacceptable identity (face cosine ≤0.13, body area +17–34%). Prompt engineering is exhausted as a lever. The fastest path to parity with the ChatGPT result is an identity-capable edit backend (OpenAI images.edit being the proven one), keeping this pipeline's L1 polish and QA gates as the guard. The self-hosted parity stack (face-ID adapter + pose ControlNet + face restore + upscale) is viable but is a multi-model integration effort, not a configuration change.
