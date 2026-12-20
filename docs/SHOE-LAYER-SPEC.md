# Spec: Shoe / Boot / Heels Layer — Proper Implementation

**Status:** Draft for J review (2026-12-19)
**Baseline:** current `deprecated-ai-wardrobe` working tree (staged-flow lineage) + engine v50-class worker
**Predecessor:** `docs/LAYER-EXPANSION-SPEC.md` (2026-12-05) — shoes were P1 there; this spec supersedes its shoe scope with capture guidance, QA gates, and a hard "open weights only" rule.

---

## 0. Non-negotiable rule (J, 2026-12-19)

**The engine runs the free, open-source FASHN VTON v1.5 weights ONLY. No paid FASHN API, ever.**

- ✅ In-repo today: `approach2_worker/track2_dag.py` hosts `fashn-AI/fashn-vton-1.5` locally (`_ensure_fashn15_weights`, weights pulled from HF at pod start). Footwear routing already exists: `resolve_fashn_footwear_category()` inspects the installed `fashn_vton` package at runtime and returns `footwear`/`shoes` if supported, else falls back to a Track-1 Qwen pass. No API keys, no `api.fashn.ai` anywhere in `approach2_worker/` — verified by grep.
- ⚠️ **Violation to clean up (other repo):** `~/workspace/projects/ai-wardrobe/lib/rendering/RenderPipeline.ts` + `FashnService.ts` (prototype flow) call the **paid** `api.fashn.ai` `/v1/run` endpoint (`tryon`, `tryon-max`) with `EXPO_PUBLIC_FASHN_API_KEY` baked into `eas.json`. The live staged app does not ship this path, but the key is embedded in every OTA/build of that app. **Action:** remove the FASHN API key from `eas.json`/that repo, and either stub those services as engine-backed or delete them. Any shoe-layer work happens in THIS repo's engine path only.

---

## 1. What already exists (leverage, don't rebuild)

| Capability | Where | Status |
|---|---|---|
| `shoes` slot in DB + UI | `supabase/migrations/20261207071000_garments_slot_check_include_shoes.sql`, `app/staged/types.ts` (`SLOT_Z_INDEX.shoes = 5`), `GarmentSnapStage.tsx` chips | ✅ shipped |
| Footwear VTON pass w/ runtime category detection + Qwen fallback | `track2_dag.py` `resolve_fashn_footwear_category`, `infer_single_pass` (`backend == "fashn15" and slot == "shoes"`) | ✅ implemented, **never verified on real GPU** |
| Shoe region mask (ankle-to-floor plane) | `metric_fit_guide.py` `build_shoes_mask` | ✅ implemented |
| Shoe QA classes (left/right shoe SegFormer) | `track2_dag.py` `_extract_slot_garment_mask` (`SEGFORMER_LEFT_SHOE`, `RIGHT_SHOE`) | ✅ implemented |
| Mirror overlay band | `MirrorStage.tsx` `SLOT_BANDS.shoes` (top 84%, height 14%) | ✅ shipped |
| Fit copy ("single-break hem on shoes at ankle") | `metric_fit_guide.py` L~865 | ✅ exists |
| Digitalization pipeline w/ cutout-first ordering + flat-lay normalize flag | `worker.py` (BiRefNet cutout, `normalize_flatlay` payload flag) | ✅ exists; **staged app sends `normalize_flatlay: false`** |
| Accessories-style combined post-pass pattern | `zindex_compiler.py` `AccessoriesPostPassPlan` | ✅ pattern to reuse if needed |
| Slot framing copy + reticle in capture | `GarmentSnapStage.tsx` `SLOT_INSTRUCTION.shoes` | ✅ basic; needs upgrade (§2) |
| `checkGarmentCaptureFrame` | `frameCoverage.ts` | ⚠️ still hard-rejects sparse frames (<1300 b64 chars) — hits shoes-on-plain-wall hardest |

**Conclusion:** the architecture was specced correctly on 12-05; what failed was execution of its own §4 verification gate ("before shoes ships") — it never ran, and QA-gate misclassification (tonight's bug) masked engine errors as "step back" copy.

---

## 2. Capture guidance (UI) — user-visible

**File: `app/staged/screens/GarmentSnapStage.tsx`**

Replace the single-line shoes instruction with a per-slot **capture checklist card** (shown while camera active for `shoes`; copy also used for garment slots where applicable):

```
For best results:
• Place the pair side by side, toes pointing up
• Shoot from directly above (top-down), soles flat on a plain surface
• Use a plain, light background (floor/table — no clutter)
• Fill the frame: shoes should span most of the outline
• Even lighting, no harsh shadows
• One pair per photo — don't stack or overlap
• Whole shoes visible: crop nothing, include heels fully
```

- Keep the existing bottom-reticle for shoes; add a subtle **two-shoe side-by-side guide mark** (two rounded rects) if cheap.
- **Auto-source classification:** if `source === 'flat-lay'`, show checklist; if `source === 'worn / model'`, show alternate card: "Shoot the shoe from the side at foot height, plain background, full shoe visible."
- **Soften `checkGarmentCaptureFrame` for shoes** (mirror of tonight's body fix):
  - For `slot === 'shoes'`, the <1300-char density reject becomes an **advisory** ("Looks like the frame is mostly empty — move closer or use a plainer background") with **Use Photo Anyway**. Only a true dark-frame (<600, from the body-fix floor) stays a hard fail.
  - Gallery picks already bypass heuristics; keep that behavior.

## 3. Capture guidance (pipeline) — input quality

1. **Enable `normalize_flatlay: true`** for shoes digitize in `stagedPipeline.ts` (engine already bills +20s for it and writes `cutout_uri` progressively). The engine's BiRefNet cutout + flat-lay normalization is our free, self-hosted equivalent of the "background removal preprocessing" need — use it, don't add any external service.
2. **Left/right pair handling:** confirm the digitize step stores the pair as one image and `build_shoes_mask`'s ankle-anchored bounds handle both feet; no per-shoe splitting in v1.

## 4. Render path (draping) — the actual layer

**Primary:** Track-2 `fashn15` footwear pass (open weights), exactly as coded in `infer_single_pass`:
- `category = resolve_fashn_footwear_category(pipe)` — runtime detection, no hardcode.
- `garment_photo_type` resolved per-layer (`flat-lay`/`model`) — already correct.

**Fallback (unchanged semantics):** if `fashn_vton` lacks `footwear`/`shoes` category OR the pipe throws on it → `track1_qwen` pass (`Qwen/Qwen-Image-Edit-2511`, int8 + BF16 sensitive skip-modules + `lightning_scheduler=True` — the proven mosaic-free config at `worker.py` L552-585).

**New work in the worker:**
1. **Shoes prompt clause for the Track-1 layer-prompt builder** (zindex prompt builder): "place the footwear on the model's feet, anchored to the floor plane at the ankle-to-ground contact line, preserve the model's existing feet pose and leg garment hems, single-break hem at the ankle, no floating or merged shoes." Reuse metric_fit_guide's existing ankle-break phrasing.
2. **Heels/boots subtype hint:** consume the garment `category` free-text field ('heels', 'boots', 'sneakers', 'sandals', 'flats') in the prompt clause (e.g. 'heels: elevate heel, toe contacts floor, preserve arch pitch'); same pattern the spec reserves for skirt hems.
3. **QA gate for the shoes pass** (extend `inter_pass_qa.py`):
   - SegFormer must find ≥1 shoe class in the bottom 20% of frame post-pass (`SEGFORMER_LEFT_SHOE`/`RIGHT_SHOE`);
   - floor-contact check: shoe mask bottom edge within tolerance of person segmentation's lowest silhouette row;
   - classification of QA outcomes as `QA_SHOES_MISSING`/`QA_SHOES_FLOOR_MISMATCH` with **retry-once** (re-run pass with seed+1) before falling back to plain Qwen pass — and QA error text that is **structured**, never free-form "step back" copy (per tonight's fix rule).
4. **Seed policy:** worker already seeds passes; keep `seed` in job payload so a user-facing "retry" reproduces the same composition with drift-free re-runs.

**No chaining:** shoes render within the ONE outfit render compile (z=5, first pass), via `zindex_compiler` `CompiledPass` ordering — no secondary service, no image re-upload loops, no paid calls.

## 5. Types/labels/copy

- `SLOT_INSTRUCTION.shoes` → pointer to the checklist card (§2).
- Size placeholder stays `9.5`; expose free-text size so boots shaft height (e.g. "9.5 wide calf") can inform the prompt clause.
- Mirror overlay band unchanged; verify the 84% band aligns with pose fanout (feet at `neutral_standing` plus all active poses in `poses.py`).

## 6. Verification plan (gate before shipping — this is what was skipped last time)

1. **§4 gate from the old spec, executed for real:** on the pod, run `resolve_fashn_footwear_category(pipe)` with actual weights; record accepted category. If `None` → shoes ship via Track-1 Qwen only (still fine).
2. **Smoke matrix (real GPU pass, human-scored):** 3 shoe types × 2 capture sources:
   - sneakers flat-lay plain bg · heels flat-lay cluttered bg · boots model-worn;
   - each digitized → included in one `neutral_standing` outfit render (top+bottom+shoes);
   - score: identity (ArcFace ≥0.65 existing gate), shoe presence, floor contact, hem/ankle break, no mosaic artifacts.
3. **Pose fanout:** re-render one shoes outfit across 3 active poses; confirm feet/shoes don't drift or vanish (this exercises the pose steering path).
4. **Regression tests (mock-level, in-repo):** fallback routing (`fashn15 → track1_qwen`) for `slot='shoes'`; QA classification returns structured codes; capture advisory (`Use Photo Anyway`) for sparse shoes frames; `normalize_flatlay: true` present in staged pipeline payloads.

## 7. Cleanup / guardrails

- **Remove `EXPO_PUBLIC_FASHN_API_KEY` from the ai-wardrobe repo** `eas.json` + strip paid-API services (see §0). Add a repo-level grep guard in CI/docs: `api.fashn.ai` must never appear in either wardrobe repo.
- Document in `README`/`TOOLING` that renders are 100% self-hosted open weights (FASHN v1.5, Qwen Edit, CatVTON/FitDiT backups).

## 8. Phasing

1. **P0 (now):** capture checklist + advisory softening in `GarmentSnapStage`/`frameCoverage` (client OTA, no engine deploy).
2. **P1:** enable `normalize_flatlay: true` for shoes digitize.
3. **P2 (engine):** shoes QA gate + retry + Track-1 shoes prompt clause + subtype hints (boots/heels).
4. **P3:** verification matrix on pod → then flag shoes chips as "production" in S3.
5. **P4 (independent):** strip paid-API path from the prototype repo.

## 9. Open questions for J

1. Boots with shaft height — treat as pure prompt clause, or do we need a `shaft_height_cm` spec field for the mask bounds? (Build-shoes-mask currently anchors ankle-to-floor only.)
2. Do we want a dedicated "shoes quality" user-facing retry (re-render shoes only) or reuse the generic per-layer retry in Mirror?
3. Confirm P0/P1 can ship via OTA immediately once you approve — engine changes (P2) follow your merge-triggers-deploy flow.
