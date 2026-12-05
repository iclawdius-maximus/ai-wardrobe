# Spec: Multi-Pose Avatar & Garment Style Recommendation Engine

**Status:** Draft for review (2026-12-05) · **Baseline:** `bd4a240` · **Engine version:** `a2-v2.0` · **Worker bundle:** `v52`

---

## 1. Why

Today the studio twin is locked to a single frontal standing photo from S1/S2 (`mode3a`), and garments carry only minimal metadata (`slot`, free-text `category`, `size`, `source`, `specs_cm`, `fabric_stretch`). That creates two product ceilings:

1. **Single-pose try-on hides real fit.** A static frontal pose hides jacket back drape, blazer waist taper, trouser side volume, hem break in motion, and how tucked/open layers look naturally. Users want to flip poses quickly on any outfit without re-scanning their body.
2. **Closet scales into choice overload without style intelligence.** Once a user digitizes 10+ garments, swiping Mirror manually stops scaling. Structured garment attributes unlock Closet filtering immediately, improve drape prompts (`LAYER-EXPANSION-SPEC.md` P3), and power an explainable outfit recommender across both the user's closet and future shop items.

This spec designs both features on top of the live Approach 2 architecture (Expo RN + Fly FastAPI + Supabase + RunPod GPU workers), prioritizing zero onboarding latency regression, deterministic cache economics, and independently shippable phases.

---

## 2. Current architecture (verified in-repo)

> Note: `ARCHITECTURE.md` describes an earlier MVP (on-device SD 1.5 + User LoRA + R2). All design decisions below target the **live Approach 2 stack** verified in code.

| Concern | Verified file(s) | Live behavior today |
|---|---|---|
| Avatar build & storage | `approach2_engine/app.py` (`POST /v2/avatar`), `approach2_worker/worker.py` (`job_type="avatar"`), `app/staged/services/stagedPipeline.ts` | Uploads front photo to `approach2-artifacts/captures/<subjectId>/<ts>_front.jpg`; `mode3a` runs BiRefNet matte onto `#EEF0F3` studio backdrop (`perception.compose_mode3a_studio_twin`); `mode3b` runs `Track1QwenEngine.normalize_avatar_mode3b`. Outputs single `avatarUri`, `pxPerCm`, `bodyHeightPx`. |
| Outfit rendering | `approach2_worker/worker.py`, `approach2_worker/track2_dag.py`, `app/staged/services/stagedPipeline.ts` | Routes all staged renders via `engine="track2_vton"` (local `fashn-vton-1.5` sequential passes per garment, ~60–70s/pass on RTX 4090). `Track1QwenEngine` (`Qwen-Image-Edit-2511` NF4 + Lightning 8-step, ~14.5 GB VRAM) handles `mode3b`, flat-lay norm, `legwear`/`base_layer`, and P4 `accessories` post-pass. |
| Render & layer caching | `approach2_engine/cache_key.py`, `approach2_engine/storage.py` | `compute_outfit_cache_key` hashes `avatar_hash + sorted layers + styling + engine_version` (no `pose_id`). Mirror fetches pose-less full-frame RGBA assets (`GET /v2/avatar/{avatar_id}/layers`) keyed by `avatar_hash:garment_id:z_index[:context_hash]-layer`. |
| Inter-pass QA | `approach2_worker/inter_pass_qa.py`, `approach2_worker/config.py` | Enforces IP-1 (`ArcFace cosine >= 0.65`, keypoint drift `<= 1.5%`, anatomy check), IP-2 (PSNR `>= 38 dB`), IP-3 (metric bounds `<= 4%`). Hard-fails job if face + head both fail. |
| Garment digitization & VLM | `approach2_worker/worker.py` (`garment_digitize`), `approach2_worker/vlm_fallback.py`, `approach2_engine/vlm_client.py` | Runs BiRefNet/SegFormer cutout (`perception.cutout_garment`) **and already runs** `Qwen2.5-VL-7B-Instruct` 4-bit (`parse_garment_tag_or_chart`, ~9 GB VRAM) to extract `size_label`, `fabric_stretch`, `specs_cm`, `confidence`. Optional Gemini 2.5 Flash adapter exists in `vlm_client.py` (`VLM_PROVIDER`). |
| GPU autoscaling & keep-alive | `approach2_engine/autoscaler.py`, `approach2_engine/config.py`, `stagedPipeline.ts` | Scale-to-zero RunPod SECURE pods (`NVIDIA GeForce RTX 4090` 24 GB at $0.89/hr for perception/garment/track2; 3-tier mosaic-free pose ladder for `avatar_pose` / `garment_pose_render`: **Tier 1 `NVIDIA L40`** 48 GB at **$0.82/hr** with `int8`+BF16 skip-modules, expected ArcFace **0.77–0.85** → **Tier 2 `NVIDIA A100 80GB PCIe`** at **$1.19/hr** with full `bf16` H3 oracle, expected ArcFace **~0.99**, retried on the same tick on `SUPPLY_CONSTRAINT` → **Tier 3 wait (`waiting_l40`)** rather than burning a 4090). Per-GPU `SUPPLY_CONSTRAINT` cooldown cache (10 min default) skips known-dry tiers while still probing the other tier, and telemetry logs when pose jobs wait past 5 min. Pod spawn injects `GPU_LABEL` (`L40` / `A100-80`) so the worker steers `int8` vs `bf16` automatically. Persistent network volume `z1h1yodfa4` caches weights. `POST /v2/prewarm` runs on onboarding entry (`prewarmOnboardingPod`) and app launch/refocus (`sendPodKeepAlive`); worker self-exits after `POST_JOB_EXIT_SECONDS = 60s`. |
| Supabase schema | `supabase/migrations/20261130215300_approach2_schema.sql` | 5 tables: `approach2_subjects`, `approach2_garments`, `approach2_outfits`, `approach2_render_cache`, `approach2_jobs`. Public bucket `approach2-artifacts`. |
| App UI (S6 post-grad) | `app/staged/screens/ClosetStage.tsx`, `MirrorStage.tsx`, `RevealStage.tsx`, `app/staged/state/wardrobeStore.tsx` | 3-tab shell (`Closet`, `Favorites`, `Mirror`). Closet has horizontal multi-select slot filter chips (`CLOSET_FILTER_SLOTS`) and per-card ellipsis menu (`Select items`, `Delete`). Mirror composites RGBA layers + background-refines after `600ms` debounce. |

---

## 3. Feature 1: Multi-Pose Avatar — Proposed Design

### 3.1 Starter Pose Catalog

Keep the starter catalog to **5 standing poses** (1 default + 4 selectable), chosen strictly for virtual try-on diagnostic value and FASHN v1.5 compatibility:

| `pose_id` | UI Label | Geometry | Virtual Try-On Value | Rollout |
|---|---|---|---|---|
| `neutral_standing` | Neutral | Frontal, arms relaxed at sides (existing S1/S2 twin) | Unoccluded chest/waist/hip silhouette, exact sleeve & hem length, zero extra cost | Existing (Default) |
| `three_quarter_turn` | 3/4 Turn | Torso angled ~30–35°, head turned toward camera | Shows blazer waist suppression, coat back drape, trouser thigh/seat volume, skirt/dress flare | **P1** (Hero alt) |
| `hand_on_hip` | Hand on Hip | One hand on hip, weight shifted to opposite leg | Reveals waist cinch, tucked vs untucked blousing, rise height, open-front outerwear lapel split | **P1** |
| `walking_stride` | Walking | Mid-stride, one foot forward, gentle natural arm swing | Tests movement flare (skirts/coats), trouser hem break over shoes (`z=5`), cuff ride-up | **P2** |
| `hands_in_pockets` | Relaxed | Casual editorial stance, hands tucked at pocket line | Shows everyday drape, shoulder ease, how shirt/jacket hems break at the pocket line | **P2** (QA-gated) |

**Explicitly excluded from starter catalog:**
- **`arms_crossed`:** Occludes the entire chest/midriff and creates severe FASHN v1.5 garment-mask ambiguity (sleeve-over-chest self-occlusion). Defer until a pose-aware inpainting mask is built.
- **`seated`:** Outside FASHN v1.5's standing training distribution; causes extreme thigh/lap foreshortening, breaks hem/inseam fit cues, and trips DWPose/SegFormer parsing. Defer to Phase 3+ if ever revisited.

### 3.2 Technical Approach Comparison & Recommendation

| Option | Mechanism | Pros | Cons |
|---|---|---|---|
| **A. Eager multi-pose at S2 avatar build** | Generate all N pose avatars sequentially during S2 onboarding via Qwen-Image-Edit-2511. | Instant pose switching once user reaches Mirror. | Adds 4×35s (~2.5 min) to S2 onboarding, risking timeout/churn (`STAGE_JOB_TIMEOUT_MS.avatar = 480s`). Pays GPU + storage for poses users never click. |
| **B. On-demand `avatar_pose` job (Qwen-Image-Edit) + cached posed twin → standard FASHN v1.5 render** *(RECOMMENDED)* | S2 builds `neutral_standing` only. First request for `pose_id` runs 1× `Qwen-Image-Edit-2511` NF4 pass on the canonical neutral twin + BiRefNet matte + ArcFace gate, caching the posed twin permanently. Outfits render on the posed twin via existing `track2_vton` (FASHN v1.5). | **Zero onboarding penalty.** Pay-per-use (~$0.006 one-time per pose). Reuses existing `Track1QwenEngine` (already loaded on 24 GB 4090 in NF4 at 14.5 GB). Keeps FASHN v1.5 for garments (avoids Qwen's multi-garment mosaic corruption). | First-ever tap on an ungenerated pose pays ~30–40s extra before outfit passes start. |
| **C. ControlNet / OpenPose pose-conditioned generation per render** | Condition outfit generation on a target DWPose skeleton map every render. | Arbitrary pose flexibility (even seated/back). | Incompatible with local `fashn-vton-1.5` (972M pixel-space MMDiT has no OpenPose ControlNet); forces new model weights inside tight `21.5 GB` VRAM ceiling; pays re-pose compute on *every* outfit render instead of once per pose. |

**Recommendation: Option B**, augmented with **1 opportunistic post-graduation prewarm**:
1. **S1→S2 stays single-pose** (`neutral_standing`). Zero onboarding regression.
2. **On-demand `avatar_pose` & `garment_pose_render` jobs** follow an ordered **3-tier mosaic-free GPU ladder** in `autoscaler.py`:
   - **Tier 1 — `NVIDIA L40` (48 GB, $0.82/hr):** `int8` transformer with BF16 sensitive skip-modules + Lightning scheduler (`GPU_LABEL=L40`), cheaper than RTX 4090 ($0.89/hr) and mosaic-free (**expected ArcFace 0.77–0.85**).
   - **Tier 2 — `NVIDIA A100 80GB PCIe` (80 GB, $1.19/hr):** retried on the **same tick** if L40 fails with `SUPPLY_CONSTRAINT`; worker reads `GPU_LABEL=A100-80` and requests full unquantized `bf16` (2026-12-02 H3 oracle config, **expected ArcFace ~0.99**).
   - **Tier 3 — Wait (`waiting_l40`):** if both L40 and A100-80 are dry, pose jobs stay queued rather than burning a 24 GB RTX 4090 (where `int8` OOM-falls-back to mosaic-prone `nf4_safe_all`). A 10-min per-GPU `SUPPLY_CONSTRAINT` cooldown cache avoids hammering known-dry tiers while still probing the other tier, wait telemetry logs after 5 min queued, and the worker fails fast with `pose_requires_l40` only if quantization would drop below `int8`.
3. **Why re-pose the base avatar, not the dressed outfit?** Re-posing a dressed render with Qwen risks altering fabric weaves, logos, and seams (the exact mosaic/drift failure documented in `stagedPipeline.ts:509-514`). Generating a clean posed base twin *once* (wearing fitted base clothes) and running FASHN v1.5 per garment preserves fabric fidelity across every outfit tried in that pose.
4. **Post-S5 warm-window pre-generation (P2):** Immediately after the user's first S5 Reveal completes — while the 4090 pod is already warm inside `POST_JOB_EXIT_SECONDS = 60s` — the app fires a silent background `POST /v2/avatar/{id}/poses/three_quarter_turn`. By the time the user opens Mirror, the hero alternate pose is already cached.

### 3.3 Worker Pipeline for `job_type="avatar_pose"`

1. Load canonical `neutral_standing` twin (`avatar_uri`) + run `PerceptionSuite.analyze_person` once to capture baseline `face_embedding` (512-d ArcFace) and `body_height_px`.
2. Run `Track1QwenEngine.generate_avatar_pose(neutral_rgb, pose_spec, seed=42)` using a strict pose prompt template (e.g., *"Repose this exact person into a relaxed three-quarter turn angled 30 degrees to the side, looking at the camera, keeping exact face, hair, skin tone, body proportions, height, fitted base clothing, and plain `#EEF0F3` studio backdrop verbatim."*).
3. Re-matte with `perception.compose_mode3a_studio_twin` onto `#EEF0F3` and scale-normalize `body_height_px` to within ±2% of `neutral_standing` so toggling poses in Mirror never visually "jumps" the person's height.
4. Run pose QA gate: ArcFace cosine vs canonical face (`>= 0.65` frontal poses; `>= 0.58` for `three_quarter_turn` yaw), DWPose full-body + both-hands visibility check. On fail: 1 automatic retry with `seed + 17`. On second fail: mark job `failed` with clear error (never silently cache a drifted face).
5. Upload to `captures/<subjectId>/poses/<poseId>/avatar_pose.png` and upsert `approach2_avatar_poses`.

---

## 4. Feature 2: Per-Garment Characteristics & Style Recommendation Engine — Proposed Design

### 4.1 Garment Characteristics Schema & Capture Method

Capture method key: **(a) Auto at digitize** (deterministic pixel CV + existing `Qwen2.5-VL-7B-Instruct` pass), **(b) Quick-tag chip** (1-tap edit in Closet detail sheet), **(c) Deferred/manual** (optional user entry).

| Attribute | Type / Controlled Vocabulary | Capture | Why it matters |
|---|---|---|---|
| `primary_color` + `primary_hex` | 18-color enum (`black, white, off_white, grey, charcoal, navy, blue, light_blue, denim_indigo, beige, tan, brown, olive, green, burgundy, red, pink, yellow_ochre`) + `#RRGGBB` | **(a) Pixel CV** (LAB k-means on BiRefNet cutout `alpha > 200`, <50ms CPU) + VLM tie-break; **(b)** override | Color harmony is 30% of outfit pairing; CV beats VLM under warm room lighting. |
| `secondary_color` + `secondary_hex` | Nullable 18-color enum + `#RRGGBB` (populated only if 2nd cluster >= 18% area) | **(a) Pixel CV** | Handles stripes, color-block, and print accents. |
| `color_temp` / `color_value` | `warm \| cool \| neutral` · `dark \| mid \| light` | **(a) Derived** deterministically from `primary_hex` (LAB) | Drives tonal/contrast pairing rules with zero VLM noise. |
| `formality` + `formality_score` | `athletic (1) \| casual (2) \| smart_casual (3) \| work (4) \| formal (5) \| evening (5)` | **(a) VLM** at digitize; **(b)** quick-tag | Primary compatibility filter (prevents gym shorts + blazer). |
| `pattern` | `solid \| stripe \| plaid \| check \| floral \| graphic \| animal \| geometric \| textured_solid` | **(a) VLM** at digitize; **(b)** override | Prevents clashing double-print outfits. |
| `material` | `cotton \| denim \| knit_wool \| linen \| silk_satin \| leather_suede \| fleece \| synthetic_tech \| corduroy \| tweed \| sheer_mesh` | **(a) VLM** at digitize; **(b)** override | Texture-contrast scoring + informs `fabric_stretch` and drape prompts. |
| `fit_silhouette` | `fitted \| slim \| regular \| relaxed \| oversized \| tailored \| cropped \| wide_leg` | **(a) VLM** (+ cross-checked vs `specs_cm` ease when Tier 1/2); **(b)** quick-tag | Proportion balance (slim bottom + relaxed top). |
| `seasons` | Array subset of `['spring','summer','fall','winter']` (or `all` shorthand in UI) | **(a) VLM** at digitize; **(b)** quick-tag | Prevents summer linen + winter wool pairings; enables weather filtering. |
| `warmth_weight` | Integer `1` (lightweight), `2` (midweight), `3` (heavyweight) | **(a) VLM** at digitize | Layering logic & seasonal coherence. |
| `neckline` *(tops/one_piece/base)* | `crew \| v_neck \| scoop \| mock_turtle \| collared \| boat \| off_shoulder \| hooded \| square \| na` | **(a) VLM** at digitize | Layering collar compatibility (e.g., hoodie under blazer vs crew under cardigan). |
| `sleeve_length` *(tops/outer/one_piece)* | `sleeveless \| short \| three_quarter \| long \| na` | **(a) VLM** at digitize | Layering sleeve rules & seasonal checks. |
| `hem_or_leg_type` *(bottom/one_piece)* | `straight \| slim_tapered \| wide_palazzo \| flare_bootcut \| jogger_cuffed \| mini \| midi \| maxi \| pencil \| a_line \| pleated \| na` | **(a) VLM** at digitize | Pairing shoes with hemlines + directly feeds `LAYER-EXPANSION-SPEC.md` P3 skirt/bottom drape prompts! |
| `rise` *(bottom/legwear)* | `low \| mid \| high \| na` | **(a) VLM** at digitize | Matches cropped tops with high-rise bottoms. |
| `shoe_style` *(shoes)* | `sneaker \| loafer \| oxford_derby \| boot_ankle \| boot_tall \| heel_pump \| sandal \| flat \| na` | **(a) VLM** at digitize | Anchors outfit formality & trouser break. |
| `occasions` | Array subset of `['everyday','office','date_night','weekend','travel','workout','wedding_guest','formal_event']` | **(a) VLM** initial guess; **(b)** quick-tag chips | Drives occasion-filtered recommendations ("What to wear to office"). |
| `brand` | Free-text string (normalized slug stored alongside) | **(c) Manual** (or VLM if tag visible) | Brand affinity in Phase B/C; Closet search. |
| `purchase_price_cents` + `currency` | Optional integer + ISO code | **(c) Manual** | Future cost-per-wear & shop price-tier matching. |

**Key implementation insight:** `approach2_worker/worker.py:402` **already loads and runs `Qwen2.5-VL-7B-Instruct`** during `garment_digitize` (`vlm_fallback.parse_garment_tag_or_chart`). Expanding that prompt (or running one structured attribute JSON call on the cutout while `vlm_qwen25vl` is already resident in VRAM) adds **~2–4 seconds and ~$0.0005** per digitized garment — zero new models or pods.

### 4.2 Staged Recommendation Engine Architecture

Build strictly in three stages. **Ship Phase A first; do not build Phase B/C infrastructure until usage data justifies it.**

#### Phase A — Deterministic Rules-Based Pairing Engine (NOW · Engine CPU · <30ms · $0 GPU)
Implemented in a pure-Python module `approach2_engine/style_engine.py`, served synchronously by Fly CPU:
- **Candidate generation:** Build valid slot combinations from the user's closet (`inner_top + bottom [+ outerwear] [+ shoes]` or `one_piece [+ outerwear] [+ shoes]`). For closets ≤ 80 items, slot-pruned enumeration evaluates top pairs in <20ms; above 80, top-K beam search per slot keeps latency <30ms.
- **Interpretable 100-point scoring rubric:**
  1. **Formality coherence (30 pts):** Full score if max pairwise `|formality_score_i - formality_score_j| <= 1`; steep penalty at diff `>= 2` (hard-exclude `athletic` + `formal`/`evening`).
  2. **Color harmony (30 pts):** Neutral anchor (`black/white/off_white/grey/charcoal/beige/tan/navy/denim_indigo`) + 1 accent = 28–30 pts; monochromatic/tonal (`same hue family, distinct color_value`) = 26 pts; curated classic pairs (`navy+tan/brown`, `olive+off_white`, `burgundy+charcoal`, `denim+white/camel`) = 30 pts; penalize `>= 3` saturated non-neutrals (-15 pts) or low-contrast near-clashes (e.g., `navy+black` outside `evening`/`formal`, -8 pts).
  3. **Pattern & texture balance (15 pts):** Max 1 statement pattern (`plaid/floral/graphic/animal/geometric`); bonus (+5) for complementary texture contrast (e.g., `denim + knit_wool`, `leather_suede + cotton`).
  4. **Proportion / silhouette balance (15 pts):** Bonus for volume contrast (`relaxed/oversized` top + `slim/fitted/straight` bottom, or `fitted/cropped` top + `wide_palazzo/a_line` bottom); mild penalty for double-oversized unless user style tags streetwear.
  5. **Season & warmth coherence (10 pts):** Require non-empty `seasons` intersection (or match requested `season`/`occasion`); penalize `warmth_weight` delta `>= 2` across core layers (e.g., sleeveless linen + heavyweight wool coat).
  6. **Diversity rerank (MMR):** Penalize reusing the exact same hero piece across the top 5 returned outfit cards so recommendations feel fresh.

#### Phase B — Learned Personal Style Vector (LATER · Gate: ≥5 saved Favorites or completed Style Quiz)
- **Cold-start prior (`u_prior`):** 30-second 5-card visual Style Quiz (aesthetics: *Minimalist, Smart Casual, Streetwear, Classic Tailored, Relaxed/Boho, Elevated Athleisure*; fit preference; color temperature bias; primary occasions) maps to a normalized preference vector over the Phase A attribute space.
- **Behavioral feedback loop:** Log implicit/explicit events (`save_favorite`, `try_on_mirror`, `thumbs_up`, `dismiss_rec`) to `approach2_outfit_feedback`.
- **Visual + structured embedding:** On `garment_digitize`, compute a lightweight 512-d `SigLIP-base` (or OpenCLIP ViT-B/32, ~0.6 GB VRAM, <100ms on 4090) embedding on the garment cutout, concatenate with normalized structured attribute features, and project to a 128-d vector stored in `pgvector` (Supabase already supports `vector`). User vector `u = α·u_prior + (1-α)·mean(positive_outfits) - β·mean(dismissed_outfits)`.
- **Hybrid rerank (never pure black-box):**
  `final_score = 0.55 * phaseA_pairing_score + 0.45 * (100 * cosine_sim(outfit_vec, u))`
  Phase A remains a **hard compatibility floor** (`phaseA_pairing_score >= 55` required) so a user's affinity for two individual items never produces an incoherent outfit.

#### Phase C — Shop Item Integration ("Complete the Look" · LATER · Gate: merchant feed ready)
- **Unified ingestion:** External shop items run offline through the exact same BiRefNet cutout + LAB color + VLM attribute + SigLIP embedding pipeline into `approach2_catalog_items`.
- **Wardrobe-gap & pair-with scoring:** Score each catalog item by `(top-3 average Phase A pairing score with user's existing closet) × (Phase B user style cosine) × (closet gap multiplier)` — e.g., surfacing cognac loafers that unlock 5 new outfits with the user's existing navy/beige trousers.
- **Cold-start & Try-on bridge:** Even a brand-new user with 1 digitized garment gets instant Phase A pairings against shop items. Because every catalog item has a clean `cutout_uri` + `slot`, tapping **"Try on with my closet"** injects it into Mirror as a transient garment on the user's real avatar alongside their real closet pieces.

### 4.3 Explainability Contract

Every recommendation includes 1–2 structured `reasons` generated **deterministically from the scoring trace** (zero LLM hallucination, $0 cost):

```json
{
  "outfit_id": "rec_a91f",
  "garment_ids": ["g_inner_top_12", "g_bottom_04", "g_shoes_02"],
  "score": 91.5,
  "reasons": [
    { "code": "color_classic_pair", "label": "Pairs: navy knit + tan chinos" },
    { "code": "silhouette_balance", "label": "Balanced fit: relaxed top over slim leg" },
    { "code": "style_profile_match", "label": "Matches your smart-casual preference" }
  ]
}
```

Rules: show max **2 short pills/lines** per UI card (always lead with 1 pairing reason + 1 personal/occasion reason when available).

---

## 5. Data Model & API Contracts

### 5.1 Storage Layout (`approach2-artifacts` bucket)

Consistent with existing `captures/<subjectId>/<ts>_<slot>.jpg` (`lib/approach2/queue.ts:31`) and `jobs/<jobId>/<file>.png` (`approach2_worker/worker.py:284`):

```text
approach2-artifacts/
  captures/<subjectId>/<ts>_front.jpg                   # existing S1 capture
  captures/<subjectId>/poses/<poseId>/avatar_pose.png   # NEW canonical posed twin (stable path per pose)
  jobs/<jobId>/outfit_render.png                        # existing render artifacts
  catalog/<merchant>/<sku>/cutout.png                   # Phase C shop cutouts
```

### 5.2 Supabase Migration Sketch (Additive Only)

```sql
-- 1. Multi-pose avatar variants (Feature 1)
create table if not exists public.approach2_avatar_poses (
  avatar_id       text not null,
  pose_id         text not null,
  subject_id      text not null references public.approach2_subjects(subject_id) on delete cascade,
  label           text not null,
  source_stage    text not null default 'mirror_on_demand'
                  check (source_stage in ('avatar_build', 'mirror_on_demand', 'post_grad_prewarm')),
  status          text not null default 'pending'
                  check (status in ('pending', 'running', 'complete', 'failed')),
  image_uri       text,
  arcface_cosine  double precision,
  body_height_px  double precision,
  keypoints       jsonb not null default '{}'::jsonb,
  job_id          uuid references public.approach2_jobs(id) on delete set null,
  created_at      timestamptz not null default now(),
  updated_at      timestamptz not null default now(),
  primary key (avatar_id, pose_id)
);
create index if not exists idx_a2_avatar_poses_subject
  on public.approach2_avatar_poses (subject_id, status);

-- Extend outfits + jobs check constraints
alter table public.approach2_outfits
  add column if not exists pose_id text not null default 'neutral_standing';

alter table public.approach2_jobs drop constraint if exists approach2_jobs_job_type_check;
alter table public.approach2_jobs add constraint approach2_jobs_job_type_check
  check (job_type in ('measure', 'avatar', 'avatar_pose', 'garment_digitize', 'outfit_render', 'vlm_audit'));

-- 2. Structured garment attributes (Feature 2 — dedicated 1:1 table, not an opaque blob)
create table if not exists public.approach2_garment_attributes (
  garment_id           text primary key references public.approach2_garments(garment_id) on delete cascade,
  schema_version       integer not null default 1,
  primary_color        text,
  primary_hex          text,
  secondary_color      text,
  secondary_hex        text,
  color_temp           text check (color_temp in ('warm', 'cool', 'neutral')),
  color_value          text check (color_value in ('dark', 'mid', 'light')),
  formality            text check (formality in ('athletic', 'casual', 'smart_casual', 'work', 'formal', 'evening')),
  formality_score      smallint check (formality_score between 1 and 5),
  pattern              text,
  material             text,
  fit_silhouette       text,
  warmth_weight        smallint check (warmth_weight between 1 and 3),
  seasons              text[] not null default '{}',
  occasions            text[] not null default '{}',
  structural_details   jsonb not null default '{}'::jsonb, -- neckline, sleeve_length, hem_or_leg_type, rise, shoe_style
  brand                text,
  purchase_price_cents integer,
  currency             text default 'USD',
  confidence_map       jsonb not null default '{}'::jsonb, -- per-field VLM confidence 0..1
  provenance           jsonb not null default '{}'::jsonb, -- per-field 'cv' | 'vlm' | 'user' (protects user edits on backfill)
  embedding            double precision[],                 -- Phase B: migrate to pgvector vector(128)
  updated_at           timestamptz not null default now()
);
create index if not exists idx_a2_gattr_filters
  on public.approach2_garment_attributes (formality, primary_color, pattern, material);
create index if not exists idx_a2_gattr_seasons   on public.approach2_garment_attributes using gin (seasons);
create index if not exists idx_a2_gattr_occasions on public.approach2_garment_attributes using gin (occasions);

-- 3. Phase B/C tables (created only when P5/P6 ship)
-- approach2_style_profiles (subject_id PK, quiz_answers jsonb, style_vector vector(128), updated_at)
-- approach2_outfit_feedback (id uuid PK, subject_id, outfit_id, layer_ids text[], signal text, created_at)
-- approach2_catalog_items (item_id PK, merchant, product_url, price_cents, slot, cutout_uri, <same attr columns>)
```

### 5.3 Cache Key & Backwards-Compatibility Rules (`approach2_engine/cache_key.py`)

- **Outfit cache key:** `OutfitCreateRequest` and `OutfitRenderRequest` accept `pose_id: str = "neutral_standing"`. Inside `compute_outfit_cache_key()`:
  - When `pose_id == "neutral_standing"`, **omit `pose_id` from the hashed dict** so **100% of existing cached renders stay instant cache hits with zero invalidation**.
  - When `pose_id != "neutral_standing"`, include `"pose_id": pose_id` in the hashed dict.
- **Mirror RGBA layer assets:** `compute_layer_asset_cache_key` and `compute_layer_context_cache_key` follow the same rule (`neutral_standing` unchanged; non-default poses append `:{pose_id}` before hashing and store `inter_pass_qa.pose_id`). `GET /v2/avatar/{avatar_id}/layers?pose_id=neutral_standing` filters strictly by pose so Mirror never composites misaligned RGBA silhouettes from one pose onto another.
- **Dedup guard (`storage.find_active_render_job`):** Scope in-flight deduplication by `cache_key` (not just `outfit_id`) so rendering two poses of the same garment stack never collides.

### 5.4 Backfill & Versioning Strategy (Feature 2)

- **Fill-on-digitize (default):** Every new `garment_digitize` run computes LAB colors + extended `Qwen2.5-VL` JSON in the same job, writes `approach2_garment_attributes` (`schema_version = 1`), and returns `attributes` in the job result so `wardrobeStore` caches them immediately.
- **Backfill existing garments:** Add `task="garment_attributes"` to the existing `vlm_audit` job type (`worker.py:417`). Trigger lazily on Closet hydration for up to 5 garments/session whose `schema_version < CURRENT` (or run a one-shot admin backfill script).
- **User-edit protection:** Backfill merges field-by-field and **skips any attribute where `provenance[field] == "user"`**.

### 5.5 New Engine Endpoints (`approach2_engine/app.py`)

| Method & Path | Purpose | Sync / Async |
|---|---|---|
| `GET /v2/poses/catalog` | Returns active `POSE_CATALOG` metadata + icon hints | Sync CPU |
| `GET /v2/avatar/{avatar_id}/poses` | Lists generated/pending poses for an avatar | Sync CPU |
| `POST /v2/avatar/{avatar_id}/poses/{pose_id}` | Idempotent: returns cached `AvatarPose` or enqueues `avatar_pose` job + nudges autoscaler | Async GPU (cache hit = sync) |
| `PATCH /v2/garments/{garment_id}/attributes` | Persists user attribute edits (`provenance[k] = "user"`) | Sync CPU |
| `POST /v2/recommendations/outfits` | Phase A/B outfit recommendations with `reasons[]` (`subject_id`, `garments[]` or DB lookup, optional `occasion`/`season`/`anchor_garment_id`) | Sync CPU (<30ms) |
| `POST /v2/style/profile` & `POST /v2/style/feedback` | *(P5)* Saves Style Quiz answers and Favorites/Mirror feedback signals | Sync CPU |

---

## 6. UX Flows & Touchpoints

### 6.1 Multi-Pose Picker (Mirror & Reveal)

- **Primary home — Mirror (`MirrorStage.tsx`):** Place a compact floating **Pose Pill** (`Neutral ▾`) at the bottom-left corner inside `stageFrame` (keeps the `header` uncluttered and preserves all vertical space for `layersBlock` swipers). Tapping expands a translucent horizontal strip of the 5 poses inside the stage bottom edge:
  - Generated poses show their real mini-thumbnail (`imageUri`); ungenerated poses show a crisp studio silhouette icon + subtle `+` badge.
  - Switching to a cached pose swaps `displayedUri` immediately. If the current garment combo already has a render for that pose, it displays at `0ms`. Otherwise, Mirror shows the posed base twin with the existing non-blocking `Styling… Xs` chip (`MirrorStage.tsx:1004`) while `outfit_render` runs in the background (**do not** overlay `neutral_standing` RGBA layers onto a different pose).
  - If the user taps an *ungenerated* pose, the chip reads `Posing twin… Xs` (~30–40s warm), swaps to the posed twin as soon as `avatar_pose` completes, and immediately chains `outfit_render` for the active combo.
- **Secondary home — Reveal (`RevealStage.tsx`) & `SavedOutfitDetailModal`:** Add a compact `Pose` pill beside `Share` in `topBar` so a user admiring a rendered outfit can spin up a `3/4 Turn` or `Hand on Hip` view of that exact look and save it as a Favorite.
- **Body retake invalidation (`retakeBody`):** Retaking S1/S2 generates a new `avatarId`/timestamp and automatically orphans old poses; stale `approach2_avatar_poses` rows are never mixed across subjects/captures.

### 6.2 Garment Characteristics, Closet Filters & Recommendations

- **Garment Detail / Edit Sheet (`ClosetStage.tsx`):** Extend the existing per-card ellipsis `inlineMenu` (`ClosetStage.tsx:228-255`) from `[Select items, Delete]` to **`[Edit details, Select items, Delete]`**. `Edit details` opens a bottom sheet showing the cutout, editable name/size/brand/price, and tappable chip groups for Formality, Color, Pattern, Material, Fit, Season, Occasion. Auto-extracted chips show a quiet `Auto` dot that clears on manual tap.
- **Closet Filter Bar Synergy (`ClosetStage.tsx:379-424`):** Keep the existing 1-row `CLOSET_FILTER_SLOTS` horizontal scroll bar as the default. Add a compact `Filter` chip at the leading edge (with active-count badge) that opens a lightweight attribute drawer (Color swatches, Formality, Season). Keeps the Monolith Studio layout clean for 3-item closets while scaling cleanly to 50+ items.
- **Style Quiz location (P5):** Never block S1–S5 onboarding. Surface a dismissible `"Tune your style (30s)"` studio card at the top of **Favorites** when no `styleProfile` exists, plus a persistent `Style` action next to the `Body` ghost button in the `ClosetStage` header.
- **Recommendation surfaces:**
  - **Favorites tab (`ClosetStage.tsx`):** Add a `"Styled for You"` horizontal deck above or toggled beside `"Saved Looks"` (hidden until the closet has ≥2 combinable slots). Each card displays the overlapping garment cutouts, an outfit title, 1–2 deterministic why-lines (e.g., *"Pairs: navy knit + tan chinos"*), and a Safety Lime **`Try in Mirror`** CTA that sets `activeLayerIds` and switches straight to Mirror.
  - **Mirror (`MirrorStage.tsx`):** Add a subtle **`Suggest`** pill in `headerRight` beside the `N LAYERS` chip. Tapping snaps the slot swipers directly to the next top-ranked Phase A combo (respecting any slot the user pins/locks) and shows a compact 1-line why-caption above `layersBlock`.

---

## 7. Cost Model

Baseline GPU rates (RunPod Secure Cloud): **3-tier pose ladder** — Tier 1 **NVIDIA L40 (48 GB)** at **$0.82/hr** (`$0.000228/sec`, `int8`+BF16 skip-modules, expected ArcFace **0.77–0.85**), Tier 2 **NVIDIA A100 80GB PCIe** at **$1.19/hr** (`$0.000331/sec`, full `bf16` H3 oracle on L40 `SUPPLY_CONSTRAINT`, expected ArcFace **~0.99**), Tier 3 **wait (`waiting_l40`)** — vs **RTX 4090 (24 GB)** at **$0.89/hr** (`$0.000247/sec`, used for `avatar`, `garment_digitize`, `measure`, `vlm_audit`, and `track2_*`). Because **L40 ($0.82/hr) < 4090 ($0.89/hr)**, primary pose routing is both **cheaper AND mosaic-free**, with A100-80 ($1.19/hr) preventing indefinite queues during regional L40 stockouts (Fly CPU & Supabase PostgREST are effectively `$0` marginal per call).

| Operation | Compute Path | Warm Latency | Marginal Cost | Frequency |
|---|---|---|---|---|
| `avatar_pose` (1 pose, Tier 1 L40) | 1× Qwen-Image-Edit-2511 INT8 (BF16 skip-modules) 8-step + BiRefNet + ArcFace on L40 ($0.82/hr; ArcFace 0.77–0.85) | **~30–40s** | **~$0.008** | One-time per `(avatar, pose)` |
| `avatar_pose` (1 pose, Tier 2 A100-80 fallback) | 1× Qwen-Image-Edit-2511 full BF16 H3 oracle + BiRefNet + ArcFace on A100 80GB PCIe ($1.19/hr; ArcFace ~0.99) | **~30–45s** | **~$0.013** | Only when L40 hits `SUPPLY_CONSTRAINT` |
| Outfit render on posed twin (2 layers, e.g., top+bottom) | 2× FASHN v1.5 (`track2_vton`, ~65s/pass) on 4090 | **~130–145s** | **~$0.023** | One-time per `(avatar, pose, combo)` |
| First-ever click on ungenerated pose + 2-layer outfit | `avatar_pose` + 2× FASHN sequentially | **~165–185s (~3 min)** | **~$0.029** | First time only; repeat views `<400ms` ($0) |
| Post-S5 prewarm of `three_quarter_turn` | Piggybacks on already-warm 60s `POST_JOB_EXIT_SECONDS` window | 0s user-perceived | **~$0.006** | Once per new user |
| Garment attribute extraction (LAB + VLM) | CPU LAB k-means (<50ms) + extended `Qwen2.5-VL-7B` JSON during `garment_digitize` | **+2–4s** (VLM already loaded) | **~$0.0006** | One-time per garment |
| Phase A Style Recommendation query | Pure Python on Fly CPU (`style_engine.py`) | **<30ms** | **$0.0000** | Every Mirror `Suggest` / Favorites open |
| Phase B SigLIP embedding at digitize | 1× forward pass on 4090 during `garment_digitize` | **<0.2s** | **~$0.00003** | One-time per garment |
| Storage growth (5 poses × 20 combos × 600 KB PNG) | Supabase Storage (`approach2-artifacts`) | — | **~$0.001/user/mo** | Capped by 90-day LRU cache pruning |

**Unit economics takeaway:** Even a heavy user who generates all 4 alternate poses (~$0.024) and renders 10 two-layer outfits across poses (~$0.23) stays under **$0.26 total GPU spend**, while Phase A recommendations cost **$0** to serve.

---

## 8. Risks & Mitigations

### Feature 1 — Multi-Pose Avatar
1. **Identity drift across poses:** Qwen re-posing can subtly shift facial structure, hair, or body width.
   - *Mitigation:* Mandatory ArcFace cosine gate against the canonical `neutral_standing` face (`>= 0.65` frontal; `>= 0.58` for `three_quarter_turn`), DWPose shoulder/height ratio lock (±2% `body_height_px`), 1 automatic seed retry, hard-fail on second miss (never cache bad poses).
2. **Pose-specific garment fit inconsistencies:** Angled torsos or hands near pockets can confuse FASHN v1.5's garment warp or clip fingers.
   - *Mitigation:* Exclude `arms_crossed` and `seated` from starter catalog; gate `walking_stride` and `hands_in_pockets` behind an offline 10-outfit QA sweep (IP-1 anatomy + IP-3 metric bounds) before enabling in `POSE_CATALOG`.
3. **Storage & cache fan-out:** `N poses × M combos × K RGBA layers` multiplies bucket storage and render cache rows.
   - *Mitigation:* On-demand generation (no eager 5× fan-out at S2), cap starter catalog at 5 poses, encode cached full renders as lossless/high-quality WebP (cuts size ~60% vs PNG), and apply 90-day LRU TTL on un-favorited `approach2_render_cache` entries (never evict `SavedOutfit` or `approach2_avatar_poses`).

### Feature 2 — Garment Characteristics & Style Engine
4. **VLM attribute extraction accuracy:** 4-bit `Qwen2.5-VL-7B` misreads subtle fabrics (linen vs cotton) or tungsten-lit colors (navy vs black).
   - *Mitigation:* Extract color deterministically via foreground-masked LAB clustering on the BiRefNet cutout (never trust VLM alone for hex/color); enforce strict JSON enums + per-field confidence (`< 0.60` stored as `null`, not guessed); make manual fixes 1-tap in `Edit details` and track override rate per attribute to tune prompts.
5. **Attribute schema churn & user-edit clobbering:** Adding enums or refining prompts later could overwrite manual corrections or break rules.
   - *Mitigation:* `schema_version` integer + per-field `provenance` map (`cv | vlm | user`); backfill jobs strictly skip fields marked `user`; enum additions are additive-only with safe fallback defaults in `style_engine.py`.
6. **Recommendation cold-start:** A user with 1–2 garments cannot get meaningful multi-layer closet recommendations.
   - *Mitigation:* Suppress `"Styled for You"` closet cards until the user has ≥2 combinable slots (e.g., ≥1 top + ≥1 bottom); show a single contextual nudge ("Add pants or a skirt to unlock outfit ideas"), and in Phase C bridge single-garment closets directly to shop pairings.
7. **Scope creep vs core try-on loop:** Prematurely building ML training pipelines or affiliate scrapers starves core VTON latency and quality.
   - *Mitigation:* Hard phase gates — P3/P4 deliver 80% of user value (Closet filtering + explainable Phase A outfit suggestions + better drape prompts) with **zero new infra and ~300 LOC of pure Python**. Phase B and Phase C remain strictly gated on adoption thresholds.

---

## 9. Phasing (Independently Shippable, Zero Breaking Changes)

| Phase | Scope | Ship Gate / Deliverable |
|---|---|---|
| **P1 — Multi-Pose MVP** | `approach2_avatar_poses` migration, `avatar_pose` worker job (Qwen NF4 + BiRefNet + ArcFace QA), pose-aware `cache_key.py` (preserving `neutral_standing` cache hits), Mirror + Reveal Pose Picker with 3 poses (`neutral_standing`, `three_quarter_turn`, `hand_on_hip`). | End-to-end render of 2-layer outfit across all 3 poses passes IP-1/IP-3 QA; zero regression on existing cached outfits. |
| **P2 — Pose Polish & Prewarm** | QA-gated rollout of `walking_stride` + `hands_in_pockets`; post-S5 background warm-window generation of `three_quarter_turn`; pose-scoped Mirror RGBA layer assets (`GET /v2/avatar/{id}/layers?pose_id=...`). | Hero alternate pose loads in `<1s` on first Mirror visit after onboarding; 10-outfit QA pass on new poses. |
| **P3 — Garment Attributes & Closet UI** | `approach2_garment_attributes` migration; LAB color extractor + extended `Qwen2.5-VL` prompt inside `garment_digitize`; `Edit details` sheet in Closet ellipsis menu; secondary Closet attribute filter drawer; lazy backfill via `vlm_audit`. | ≥85% top-1 accuracy on color/formality/pattern across 25 test garments; user overrides survive backfill; feeds `hem_or_leg_type`/`material` into drape prompts. |
| **P4 — Phase A Rules-Based Style Engine** | Pure-CPU `approach2_engine/style_engine.py` + `POST /v2/recommendations/outfits`; deterministic `reasons[]`; `"Styled for You"` deck in Favorites; `"Suggest"` wand in Mirror. | `<30ms` p95 response on 60-garment closet; 100% unit-tested scoring rules; every rec carries 1–2 truthful why-lines. |
| **P5 — Phase B Learned Style Vector** | 30-second Style Quiz (Favorites banner + header icon); `approach2_style_profiles` + `approach2_outfit_feedback`; SigLIP garment embeddings on digitize (`pgvector`); hybrid `0.55·PhaseA + 0.45·StyleCosine` reranker. | Gate: ≥200 active closets with ≥5 saved Favorites; A/B lift in Mirror Try-On / Favorite save rate over Phase A baseline. |
| **P6 — Phase C Shop Item Integration** | `approach2_catalog_items` offline ingestion (shared BiRefNet + LAB + VLM + SigLIP pipeline); wardrobe-gap & pair-with scorer; transient shop-item try-on inside Mirror. | Gate: curated partner feed (≥500 SKUs) with clean product imagery; user can tap "Try on with my closet" and render on their real twin. |

All phases are **strictly additive**: existing `approach2_outfits`, `approach2_render_cache` keys, `SavedOutfit` records, and S1–S5 onboarding flows continue working unchanged.

---

## Addendum A — Proactive garment-pose fan-out + Garment Queue (J, 2026-12-05)

**Decision (supersedes "on-demand only" for P1):** garments are digitized on the neutral pose as today
(zero UX change, zero regression), then the cloud **silently fans out** a background render of that
garment on every active non-neutral pose. Results are cached per (garment, pose) so Mirror toggles are
instant. Progress surfaces in a new **Garment Queue** screen.

### A.1 Fan-out pipeline

- Trigger: `garment_digitize` job success (per garment). The engine enqueues, per active non-neutral pose:
  1. `avatar_pose` — pose the subject's twin (dedup per (avatar_id, pose_id); skip if cached)
  2. `garment_pose_render` — FASHN pass of the garment on the posed twin, writes a pose-scoped RGBA layer asset
- Ordering: an avatar_pose job must complete before garment_pose_render jobs for that pose. Engine emits garment_pose_render jobs only after the pose asset exists (or chains them).
- Concurrency cap: max 2 fan-out (non-interactive) jobs per user in flight; remaining jobs stay queued and process as slots free. One 4090 session absorbs the whole burst of a typical closet import.
- Cost model (P1, 2 active poses): ~62s FASHN pass × 2 ≈ $0.24/garment; avatar pose twin amortized ~$0.012/pose over N garments; no interactive latency added anywhere.
- Fallback: Mirror renders on the neutral pose whenever a pose asset is absent — the queue is visibility, never a blocker.

### A.2 Garment Queue screen + User Settings

- **Garment Queue** screen: reads `approach2_jobs` (all job types: avatar, garment_digitize, avatar_pose, garment_pose_render, outfit_render) for the user's subject; shows per-job friendly title, status chip (pending/running/complete/failed), stage detail, relative time; auto-refresh ~5s while visible; failed rows expandable to error detail. Entry point: **User Settings** (and a small inline activity indicator on the Closet header when jobs are in flight, optional, if it fits the design language).
- **User Settings** screen (new): entry point = gear/skills icon button on the main navigation header (all post-grad screens). Contains: **Avatar Upload** button (launches the existing `retake_body` graduated re-capture flow), **Garment Queue** row, and placeholder rows for future settings (style preferences, appearance).
- Cache keys: pose-scoped layer assets keyed `avatar_hash:garment_id:pose_id:z_index` — neutral pose keys unchanged (zero invalidation, see §pose caching).
- Data: no new tables; `approach2_jobs` gains job_type enum values `avatar_pose`, `garment_pose_render`, with `payload.pose_id`.

### A.3 Phasing impact

- P1 (poses) now = pose catalog + `avatar_pose` + fan-out worker job + Garment Queue + User Settings screen + neutral-fallback Mirror pose pill.
- On-demand regeneration/removal (removing a pose, re-pose after body re-scan) remains as P2 semantics on top of the same job types.
