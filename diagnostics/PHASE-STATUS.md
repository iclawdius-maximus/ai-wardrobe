# Phase status quick-ref (2026-12-22 evening)
- Phase 1 preprocessing fix: DONE, verified (no stretch, native canvas, logged dims)
- Phase 2 A2: DONE — extra face ref doesn't fix identity; composite rescue passes gates (arcface 0.96)
- Phase 3 B: DONE — dual-ref worsens drift (area +34.6%); copies target body
- Phase 4 OpenAI backend: BUILT, inert until OPENAI_API_KEY provided (owner action)
- Phase 5 comparison: DONE (diagnostics/v79_outputs/phase5_comparison.jpg)
- Phase 6 decision: PENDING J — hybrid recommendation in phase-1-5-findings.md
- Experiment C: NOT run, per J instruction
- Engine bug fixed en route: AvatarRequest dropped experiment fields (00a4322)

## v81 bf16 experiment (2026-12-23 00:11–00:18 UTC) — FIRST FULL SINGLE-RUN PASS
- Part 10 (precision): quant_mode=bf16 (no quantization) vs prior NF4 runs —
  ACCEPTED at every gate: arcface 0.9619, body IoU 0.849, area 0.964,
  height 0.954, 399s on 4090. Composite fired at scale 1.0 (face-only).
- Part E (calibration): same-person floor measured: same_min 0.9818
  (self=1.0, aug 0.9818–0.9942); approx cross-floor 0.9389; VALIDATED
  threshold 0.9604 (replaces assumed 0.72 — was 0.22 too loose).
- Verbatim-spec conclusion stands (Qwen single-pass fails identity) —
  but with bf16 + calibrated gates, the composite ladder now SHIPS.
- Next: calibrated gates live in production; structured prompt engine;
  Stage F refinement pass; hi-res finishing.
