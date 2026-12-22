# Phase 1–5 Findings Report (J-approved plan, 2026-12-22)

**Status:** Phases 1–3 complete and measured. Phase 4 built (OpenAI backend) — blocked on API key. Phase 5 comparison below. Phase 6 recommendation at the end. Experiment C NOT run (per instruction).

## Phase 1 — Preprocessing correction: VERIFIED WORKING

- Forced 1024×1024 stretch removed. Native portrait canvas (928×1536 for the 775×1279 input), pure resize, zero geometric distortion.
- Log-verified at every stage: `input=775x1279 aspect=1.650 canvas=1024x1536 conditioned_at=928x1536`, `NO geometric distortion`, `final_output=775x1279 (matches input aspect: True)`.
- Real negative prompt (J's spec list) now passed in control mode (replaces `"` placeholder).
- **Measured effect vs pre-fix runs:** body drift flipped from inflation (**area +17–34%, height +7–19%**) to *shrink* (area 0.78–0.81, height 0.85–0.87) — the distorted-square conditioning was materially responsible for the "different body" outputs. IoU improved 0.55→0.69. Face cosine improved 0.03→0.25.
- Conclusion: preprocessing was a real, measurable cause — but not sufficient alone; identity still below gate.

## Phase 2 — Modified experiment A (identity via face resolution): DONE

- A2 (high-res face-crop secondary reference): face cosine 0.169→0.177 vs baseline — **within noise; extra face reference does NOT meaningfully improve Qwen's identity retention**.
- Metric validation (per J's instruction): ArcFace (insightface `buffalo_l`, 512-d, largest-face detection, cosine, threshold 0.72). Original-to-original baseline NOT separately measured this round — flagged as a gap; the detector does find and align the face in all inputs (it produced embeddings in 6/6 runs, no failed-detection cases), but the original↔original self-similarity baseline should be captured next round before treating 0.72 as calibrated.
- **Unexpected result:** the A2 run's *shipped* output passed every gate — but only because the face-paste rescue composite fired (original head onto generated body, scale 1.009, feathered). Face cosine **0.9627**, body drift IoU 0.92/area 1.04/height 1.02, 250s runtime. Generation-alone remained rejected; the composite rescue path is what converts an unusable generation into a spec-compliant ship.

## Phase 3 — Experiment B (dual-reference): DONE (with corrected plumbing)

- First B run was INVALID — root-caused: engine `AvatarRequest` silently dropped `polish_experiment`/`ref_b_image_url` (Pydantic strict fields), so A2/B ran as identical baselines (byte-identical renders, md5-verified). **Fixed** (`00a4322`), redeployed, pod cycled, rerun complete.
- Validated B run log: `conditioning images: 2`, `extra_ref[0] 971x1619 (ChatGPT target)`, role-assignment prefix in prompt.
- **Result: dual-reference made drift WORSE** — IoU 0.62, area **+34.6%**, height +11.9%, face cosine 0.46 (better than generation-alone 0.25 but still rejected). Interpretation: with two references, the model blends the *body* of the styled reference (which flatters) with the face — copying target physique, partially transferring face. Per J's Phase-3 warning: it is **copying the target's body/style, not preserving the original subject's** — the anti-hallucination instruction was not honored.

## Phase 4 — OpenAI backend: BUILT, AWAITING KEY

- `approach2_worker/openai_edit_backend.py` — `OpenAIPolishBackend` implements the same `polish_subject_light` interface (gpt-image-1, `/v1/images/edits`, native aspect sizes 1024×1536, optional dual-image input, latency/cost telemetry). Worker auto-selects it when `OPENAI_API_KEY` is in env; telemetry tags `backend: openai|qwen`. **Inert until the key is provided** (owner action).

## Phase 5 — Side-by-side comparison

Panel grid (`diagnostics/v79_outputs/phase5_comparison.jpg`): Original | Shipped L1 | A2 accepted composite | ChatGPT target.

Visual assessment (operator-verified):
- **L1 (ships today):** identical person, dim garage character remains; safe but flat.
- **A2 accepted composite:** same person (real face), body lightly reconstructed, clean light-gray backdrop — big step toward target, but the *environment reconstruction* is only partially realized: flat backdrop instead of the spec's rebuilt industrial room; some skin-texture smoothing visible.
- **ChatGPT target:** full environment reconstruction (warm lit brick, wood ceiling), cinematic lighting — the bar remains higher than Qwen+composite can reach in one pass.
- **Identity ranking vs original:** L1 ≈ A2 (real pixels) ≫ anything generation-only.

Gate metrics summary (all on verified v79 pods):

| Run | IoU | Area | Height | Face cos | Verdict |
|---|---|---|---|---|---|
| Baseline (fixed preprocessing) | 0.690 | 0.807 | 0.869 | 0.250 | REJECT |
| A2 (face-crop ref) | 0.653 | 0.791 | 0.854 | 0.177 | REJECT gen → composite ACCEPT 0.963 |
| B (dual-ref styled target) | 0.618 | 1.346 | 1.119 | 0.464 | REJECT |

## Phase 6 — Recommendation (pending J decision)

**Recommended: hybrid, staged.**
1. **Production now:** keep gate-guarded pipeline; enable the A2-style face-paste path as the standard L2 post-process (it is what currently satisfies the identity invariant) OR stay L1-only until product sign-off on the composite look.
2. **Quality ceiling:** provide an OpenAI API key → benchmark `gpt-image-1` edits against the same gates and the ChatGPT target. If it passes visual review, it becomes primary; Qwen+composite remains the free fallback.
3. **If self-hosted parity is required later:** face-embedding conditioning (IP-Adapter-FaceID/InstantID class) + pose ControlNet + separate inpainting pass for environment — a multi-model integration (J approved only after evaluating A/B/C; experiment C remains un-approved).
4. **Experiment C:** NOT run, per instruction.

## Deliverables checklist (per J's request)

1. Files modified: `approach2_worker/track1_synth.py` (aspect-preserving polish, negative prompt, multi-ref hooks), `approach2_worker/worker.py` (experiment plumbing, backend selection), `approach2_engine/models.py` + `app.py` (experiment field fix), `approach2_worker/openai_edit_backend.py` (new), bundles v79. Commits `026a072`, `00a4322`.
2. Preprocessing correction: aspect-preserving native canvas; verified no distortion; dims logged.
3. Inputs used: same garage photo (775×1279) for all runs; ref B = ChatGPT target (971×1619); pods A100-80 (2×) verified `BUNDLE v79`.
4. API config: OpenAI backend config exists; key pending. Qwen: 40 steps, cfg 4.0, seed 42, real negative prompt, native canvas.
5. Images: `diagnostics/v79_outputs/{baseline,expA2,expB}.png` (distinct, verified md5), `phase5_comparison.jpg`, `ref_chatgpt_target.png`.
6. Identity measurements: table above; validation gap flagged (original↔original self-similarity baseline not yet captured).
7. Runtime/cost: Qwen 250–330s/run on A100 ($0.82–0.89/hr → ~$0.07/run compute); OpenAI pending key (est. $0.02–0.10/run).
8. Quality improvements: preprocessing fix materially reduced drift; composite rescue achieves gate-passing identity; dual-ref does not help and hurts proportion fidelity.
9. Recommendation: hybrid per above; Qwen alone (even corrected) cannot reach the target; OpenAI benchmark is the decisive next measurement.
