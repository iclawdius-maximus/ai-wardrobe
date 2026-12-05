# Spec: Outfit Layer Expansion — Shoes, Legwear, Base Layer (+ Women's Layer Plan)

**Status:** Draft for review (J, 2026-12-05) · **Baseline:** `v0.1.0` (`3a5e566`) · **Engine version at writing:** v50

---

## 1. Why

Current garment model covers 5 slots — `bottom`, `inner_top`, `mid_layer`, `outerwear`, `one_piece`
(z-ordered 10→30; `one_piece` shares z=20 with `inner_top`) — but the S3 capture chips only expose
**Top / Bottom / Outerwear**. Women's outfits routinely stack 4–6 physical layers, and footwear is
outright missing. This spec adds the missing slots, defines their render order, and routes each new
slot through the cheapest correct backend.

## 2. Current architecture (verified in-repo)

| Concern | File | Today |
|---|---|---|
| Slot enum (engine) | `lib/approach2/types.ts` | `bottom, inner_top, mid_layer, outerwear, one_piece` |
| UI slot type | `app/staged/types.ts` | `UiGarmentSlot = inner_top \| bottom \| outerwear` |
| Z-order map | `app/staged/types.ts` `SLOT_Z_INDEX` | bottom 10, inner_top 20, mid_layer 25, outerwear 30, one_piece 20 |
| S3 chips | `app/staged/screens/GarmentSnapStage.tsx` `SLOTS` | `['inner_top','bottom','outerwear']` |
| Per-slot size/label/instructions | `GarmentSnapStage.tsx` | size placeholder bottom=`32×30` else `M`; per-slot framing copy |
| Layer sort + z_index payload | `app/staged/services/stagedPipeline.ts` | sorts by `SLOT_Z_INDEX`, passes `z_index` per layer |
| FASHN v1.5 category mapping | `approach2_worker/track2_dag.py` `infer_single_pass` | `bottom→bottoms`, `one_piece→one-pieces`, everything else→`tops` |
| Garment photo type per layer | `track2_dag.py` `resolve_layer_garment_photo_type` | already per-layer (`flat-lay`/`model`) ✓ |
| Occlusion/stack compiling | `approach2_worker/zindex_compiler.py` | LayerInput/StylingFlags, outerwear split-lapel hollow-center masks |
| Category hint | `models.py` + garment records | free-text `category` (e.g. 'jeans','skirt') — **not yet consumed by prompts** |
| Fit copy | `metric_fit_guide.py` | already phrases "single-break hem on shoes at ankle" — shoes-aware copy partially exists |

## 3. Proposed slot set + z-order

Render order low → high:

| z | Slot | Contents | Backend |
|---|---|---|---|
| 5 | `shoes` **NEW** | sneakers, heels, boots, sandals, flats | FASHN footwear pass **if `fashn_vton` supports it** → else Qwen Track-1 pass |
| 10 | `bottom` | pants, shorts, skirts | FASHN `bottoms` (existing) |
| 12 | `legwear` **NEW** | tights, leggings, stockings, socks | Qwen Track-1 pass preferred (skin-tight, FASHN top-category misfit) |
| 15 | `base_layer` **NEW** | slip, camisole, bodysuit, shapewear | Qwen Track-1 (silhouette effect, often sheer — FASHN categories don't fit) |
| 20 | `inner_top` / `one_piece` | tees, shirts; dresses, jumpsuits | FASHN `tops` / `one-pieces` (existing) |
| 25 | `mid_layer` | cardigan, hoodie, vest | Qwen (existing) |
| 30 | `outerwear` | coats, jackets | Qwen (existing) + occlusion masks |
| — | accessories **NEW (group)** | scarf, hat, belt, jewelry, bag | **Post-composite Qwen edit pass** on the final render — 1 pass for all, not N |

Rationale for backend split: FASHN passes cost ~60–70s each on the 4090. Skin-tight/silhouette layers
(legwear, base_layer) render more faithfully as targeted Qwen edits; accessories never need body-aware
try-on. Keeps the common case (top+bottom+shoes) at 3 FASHN-class passes.

## 4. FASHN footwear verification (gate for slot #1)

`track2_dag.py` hosts FASHN v1.5 **weights locally** (`_ensure_fashn15_weights`, `fashn_vton.TryOnPipeline`)
— category support is whatever the local package recognizes, NOT the hosted API.

**Verification plan (before shoes ships):**
1. Inspect installed `fashn_vton` package for accepted `category` values (grep for `footwear` / category enum).
2. If supported: one synthetic-mode + one real 4090 pass with sneakers, ArcFace + hem QA.
3. If unsupported: shoes route via Track-1 Qwen pass with dedicated prompt clause (ankle break already phrased in metric_fit_guide).

## 5. Component work list

**App (Expo):**
- `UiGarmentSlot` + `SLOT_Z_INDEX`: add `shoes`, `legwear`, `base_layer` (+ accessories type if S3 gains an accessory chip later).
- `GarmentSnapStage.tsx`: extend `SLOTS`, per-slot framing copy, size placeholders (shoes `9.5`, legwear `M/L`, base_layer `S`), slot chips row becomes scrollable if space runs out.
- `wardrobeStore`: delete/mirror flows inherit slot changes automatically via maps — verify only.
- Mirror/compositing picker: layer stack panel must show new slots in z-order (it sorts by `SLOT_Z_INDEX` already).

**Engine/worker:**
- `GarmentSlot` enum + `SLOT_Z_INDEX` in `lib/approach2/types.js` parity.
- `track2_dag.infer_single_pass`: category map gains `footwear` (pending §4); reject-or-route for legwear/base_layer.
- Worker job schema (`models.py` digitize/outfit payloads): accept new slot strings; passthrough already generic.
- `zindex_compiler`: new LayerInput z values; accessories post-pass hook after final compile.
- `metric_fit_guide`: legwear/base_layer fit clauses (tights rise, slip neckline under sheer tops).

**Prompts:**
- New per-slot clauses in the Qwen layer-prompt builder: shoes (anchor to floor plane, preserve person's feet pose), legwear (skin-tight, no fabric drape), base_layer (neckline/strap effects), accessories (non-destructive additions).

**Bottom subtypes (independent, same effort class):** pants vs skirt vs shorts hem behavior — consume the existing `category` hint in the drape prompt (skirt hem ≠ cuff logic). Skirts are the single highest-value women's bottom type.

## 6.one_piece composition check

Verify the render path lets `one_piece` (dress) stack with legwear + shoes + mid_layer + outerwear rather
than being treated as mutually exclusive with bottoms. Existing z=20 placement suggests it composes; needs
one test outfit (dress + tights + heels + coat) end-to-end.

## 7. Women's-layer brainstorm (product list for S3 copy + category vocab)

- **Bottoms:** skirts (mini/midi/maxi; A-line, pencil), cullets/culottes — skirt rendering needs its own hem clause.
- **Legwear:** sheer/opaque tights, thigh-highs, ankle socks, leggings (also worn alone).
- **Base layers:** full slips (under dresses/skirts), camisoles (under sheer blouses), bodysuits, shapewear shorts (affects bottom draping!).
- **One-pieces:** already dresses/jumpsuits — formality tiers (cocktail vs casual) live in category vocab, not new slots.
- **Mid/outer:** cardigans (open-front — reuses split-lapel logic), dusters, capes; blazers as outer vs mid vs top is user choice, not new code.
- **Accessories (post-pass):** scarves, belts (changes waist silhouette — may deserve semi-slot status later), hats, earrings/necklaces (tiny — quality gate needed at render res).
- **Skipped by design:** intimate/underwire layering — silhouette effects only via base_layer slot; nothing modeled under base_layer. Keep it that way.

## 8. Cost model

Per layered render (FASHN passes dominate):
- Top+bottom+outer today: 3 passes ≈ 3–4 min warm.
- Added shoes (FASHN if §4 passes): +1 pass.
- Added legwear/base_layer via Qwen: +20–40s each on Track-1 path.
- Accessories: 1 Qwen post-pass regardless of count.
- Worst-case full stack (heels+tights+slip+dress+coat+scarf+belt): ~5–6 min. Mitigation: Mirror's per-garment zero-wait RGBA assets (v45) absorb repeat renders; keep-alive keeps pod warm.

## 9. Phasing

1. **P1 — shoes slot end-to-end** (highest user value, gate on §4 FASHN footwear verification).
2. **P2 — legwear + base_layer slots** via Qwen-track routing.
3. **P3 — skirt bottom subtype** (consume `category` in drape prompt).
4. **P4 — accessories post-pass** + S3 accessory chip.
5. **P5 — one_piece composition test + dress outfit verification.**

No breaking changes: all additions are additive slots; existing saved outfits render unchanged (unknown slots never appear in their layerIds).
