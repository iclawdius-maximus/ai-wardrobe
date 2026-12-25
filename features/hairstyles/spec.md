# SPEC — Hairstyles (Plan B: head/body composite architecture)
version: v1.0-BAKED · 2026-12-25 · repo: iclawdius-maximus/ai-wardrobe
Owner: J · status: DECIDED, awaiting library-size + fantasy-lane rulings
Everything for this feature lives in features/hairstyles/ (this file + all
future assets, catalogs, migrations notes, test notes). design_brief.md is
the earlier thinking record; this SPEC is authoritative where they differ.

## Decisions locked (J, 2026-12-24/25)
1. Placement: Settings → "Avatar Hair styles" row (row detail shows current
   hairstyle + color) → full-screen picker.
2. Architecture: PLAN B — head-plant composite. NEVER re-render outfits on
   hair change. Head/body plates are the permanent avatar representation.
3. Browse preview: job-free (pre-rendered catalog heads on generic
   silhouette). Render only on Apply (one small head job + ready notification).
4. Lazily backfill the head/body split for existing avatars: first time a
   user opens the hair picker, never a bulk migration.

## Architecture — Plan B
### Plate model
- Avatar splits into BODY PLATE (neck-down) + HEAD PLATE (neck-up incl. hair).
- All outfit try-ons (vton_provider fashn, stagedPipeline.ts:1070) run against
  the BODY PLATE ONLY. Garments never see hair → renders survive hair changes
  forever; zero invalidation.
- Display composition at render time: body plate + head plate overlay.
  Composition lives in app render pipeline, not user-facing.
### Segmentation (one-time per avatar)
- At avatar build (S2) going forward: produce body-plate + head-plate artifacts
  alongside the profile image; store plate asset IDs on the profile record.
- Backfill for existing avatars: on FIRST hair-picker open, queue one
  segmentation job (existing infra), then present picker when done; cache the
  plates. Segmentation failure → picker entry disabled with retry row
  (never block the rest of Settings).
### Head rendering
- Catalog browsing: PRE-RENDERED heads per (hairstyle × color) on a GENERIC
  neutral silhouette; bundled/app-cached; zero jobs while swiping.
- Apply: one SMALL head job — user's head plate base × chosen hairstyle ×
  colorway → new head plate artifact; cache keyed (user, hairstyle, color).
- Ready notification reuses outfitNotifications infra ('Your new hairstyle is
  ready'); tap → Mirror/profile where composition is visible.
### Seam quality rule (the #1 failure band)
- Neck-line/scale/lighting mismatch = auto-reject of a rendered head. Pipeline
  validates composited preview; on failure keep previous head silently and
  requeue once; if second render fails, notify user of retry option.
  NEVER surface a bad composite (fallback-first policy).

## Data layer
- features/hairstyles/hairstyle_catalog.json (source of truth; mirrored into
  app assets like style_catalog):
  { id, name, gender: men|women|unisex, identity_line, colors: [colorway],
    exemplars: [bundled asset paths], exemplar_approved_count }
- Palette v1: black, dark_brown, chestnut, blonde, auburn, gray, silver,
  platinum (+ FANTASY lane pending J: purple/blue/pink).
- Persistence (user record, mirrors user_style_preferences pattern):
  user_hair_preferences: user_ref, hairstyle_id, hair_color, favorites
  text[], updated_at. Migration in repo sequence; apply + CRUD verify.
- settings row detail reads active (hairstyle, color); favorites persist
  across sessions.

## UX
1. Settings → 'Avatar Hair styles' (Studio glass row w/ current style detail).
2. Picker: vertical swipe deck of hairstyle cards (gender-filtered via
   style_gender from onboarding v3; unisex styles both lanes). Each card:
   pre-rendered head preview + color dot row (tap to cycle colorway) +
   identity line. Heart = favorite. Tap Apply = job + close back to Settings.
3. 'My hair' favorites strip at picker top; re-applying a favorite = instant
   if cached (same user+style+color).

## Curation pipeline — HOW THE HAIRSTYLE LIST IS BUILT
1. Taxonomy first (done via domain research): canonical v1 lanes —
   MEN: buzz, crew, crop fade, textured quiff, curtains, messy crop,
   side part, slick back, man-bun/long tied, waves. WOMEN: bob, blunt lob,
   shag, pixie, long waves, curly shoulder, curtain bangs, half-up, sleek
   straight, curly volume. Names stay mainstream-readable (barbershop/salon
   vernacular), no niche jargon.
2. Sourcing agents (same recipe as style exemplars): web_search
   'site:pexels.com photo <hairstyle> man|woman' → CDN recipe → bundle.
3. Curator rulings: images surface on the style-site vote server (✅/❌) on a
   hairstyles page; ONLY ≥3-approved images enter the catalog (J's rule).
4. Render validation pass: 2-3 curated heads per style×color trial-rendered
   on the generic silhouette; drop any style whose renders fail seam checks
   (quality gate before ship, not after).

## Ship plan
- Phase 1: curation agents build hairstyle library; vote page for J.
- Phase 2: plate segmentation + head render pipeline + seam validation.
- Phase 3: picker UX + persistence + settings row + notification reuse.
- Phase 4: OTA (JS) + native build check (no new native deps expected);
  verify via eas branch:list; visible marker 'Hair v1' on picker.

## Open rulings (J)
- Library size: ~10/lane × 4-5 colors ≈ 120 bundled images (~8-10 MB) — OK?
- Fantasy colorway lane in v1 — yes/no?

## Curation appendix A — MEN'S taxonomy definitions (added 09:19, grounds agent vetting)
| lane | visual definition | reject if |
|---|---|---|
| Buzz | uniform ~#1-#3 guard length all over, no taper artistry | fades/tapers/design lines |
| Crew | short back+sides, slightly longer top (2-5cm), straight fronts | if top <3x side length |
| Crop Fade | skin/low fade sides + blunt textured top w/ fringe | no fade OR curly-perm volume |
| Textured Quiff | volume swept up+back from forehead, tapered sides, 5-10cm top | flat tops; pompadours' full vertical roll |
| Curtains | center or slight-side part, face-framing falls L+R, ear-to-chin length | under-ear length; deep side parts |
| Messy Crop | short choppy top w/ fringe, unkempt-in-a-cut-way, faded/textured sides | styled neat/swept-back |
| Side Part | defined part line, 3-6cm top combed to one side, classic taper | hidden/undercut-part variants |
| Slick Back | all length combed back off forehead, product-held, taper/fade sides | quiff volume up top; wet-look only ok if hair shape reads |
| Man-Bun/Long Tied | chin+ length, tied (bun/topknot/pony), or loose past shoulder | shoulder-length loose-but-untied reads as Waves, not this |
| Waves | shoulder-length w/ visible S-curl/wave pattern, natural fall | tight coils (curly); straight lengths |

## Decisions locked (J, 2026-12-25 morning)
5. LOOKBOOK DECK CONFIRMED: one-face design — every card = SAME generic
   neutral male head, front-facing, neck-up; only variable across cards is
   hair. Head-shot-only swipe deck (J 10:42).
6. COLORWAYS: natural palette ONLY in v1 (black, dark_brown, chestnut,
   blonde, auburn, gray, silver, platinum) — fantasy lane deferred (J 10:45).
7. NO new user inputs for v1 (texture/follicle/color): color = the chip row
   itself; hair region fully repainted by mask-inpaint so user texture is
   overwritten; bald->long-hair = add-hair render via same mask (seam-fail
   fallback rule covers wobble). Texture input = possible v2 realism refinement
   only if seam checks demand it.
8. Settings entry "Avatar Hair styles" — already spec'd (Decision 1); the
   picker is that button's destination (J re-affirmed 10:45).

## Vote tally round 1 (men, 2026-12-25 10:45)
GATE: >=3 curator-approved exemplars per lane.
SHIPS (5): buzz(3✓), crop_fade(4✓), man_bun_long(4✓), textured_quiff(3✓), waves(4✓)
SHORT (4): crew(1✓), messy_crop(2✓), side_part(0✓), slick_back(2✓)
UNVOTED: curtains (6 candidates, no rulings — still open to J)
Catalog: hairstyle_catalog.json v1 written from qualified lanes (18 approved
exemplars, natural palette attached). Top-up curation dispatched for short
lanes + fresh curtains images -> re-vote page.

## AMENDMENT (J 14:43, v1.2 direction — supersedes one-face lookbook for cards)
J: "It should ALL be a hairstyle based picker OF THE USERS OWN HEADSHOT — take
the headshot from the existing avatar photo, neckline and up. Then for each
hairstyle, put that hairstyle in the user's headshot so they can see what it
looks like."
- CARD BASE = USER'S OWN AVATAR (headshot, neckline-up crop). NOT generic
  face, NOT catalog exemplar crops (v1.1 interim only).
- Each card = user headshot + style rendered on it (engine head_render job per
  style x color, cached per user). Progressively hydrated: card shows user's
  real headshot + 'rendering' state + exemplar reference thumb; swaps in the
  generated image on completion. When all cards land -> ready notification.
- Catalog exemplars demote to small reference thumbnails on pending cards.
- Engine worker handlers remain the hard dependency; queue rows are designed
  (this flow makes the dependency user-visible but graceful).

## v1.2 IMPLEMENTATION RECORD (2026-12-25, agent)
J amendment 14:43 implemented — deck = USER'S OWN HEADSHOT:
- headshot: app/staged/services/hairHeadshot.ts — client-side neckline-up
  crop of the avatar front photo (expo-image-manipulator; top
  HEADSHOT_CROP_FRACTION=0.42 band, 720px wide, cached per
  avatarId|sourceUri on AsyncStorage). Uploaded once per user to storage
  approach2-artifacts `hair/<userRef>/headshot_<avatarId>.jpg` for the
  engine job to reference. Avatar missing/crop fail → documented fallback:
  bundled exemplar cards + 'Upload your body photo to see styles on you'.
- hydration: app/staged/services/hairCardHydration.ts — card state
  (pending|completed|failed) per (user, style, viewed color chip). LAZY
  enqueue: one `head_render` on FIRST VIEW of a (style × color) combo
  (in-flight dedupe; marker-row hit short-circuits). Engine offline → card
  simply stays PENDING (retry on next view; no hard error). Base image
  priority: segmented head plate when present, else the headshot crop.
- cache: marker rows per hairApplyFlow's convention
  `hair_<userRef>_<style>_<color>` on profiles.head_plate_uri + an
  AsyncStorage mirror (@ai_wardrobe_hair_card_cache_v1) — Apply-path and
  card-path renders share ONE cache in both directions.
- picker: HairstylePickerScreen — pending card = user headshot base +
  small exemplar reference thumb + 'see it on you — rendering' glass chip
  (+ 'queued — renders when the engine is available' sub-line); completed
  swaps the render over the base; failed keeps pending visuals + retry
  copy (a failed render NEVER replaces the base — seam-fail rule).
  Progress note 'N of M styles previewing on you'. Batch completion →
  guarded scheduleHairPreviewsReadyNotification ('Your hairstyle previews
  are ready'). Apply chain (v1.1) unchanged; ungated deck entry preserved.
- engine: NO worker changes. Jobs queue until handlers deploy (schema:
  scripts/enqueue_hair_catalog_batch.mjs `base_head_plate_uri` =
  user headshot URL — parameterized per user). OPEN ITEMS needing engine:
  head_render + avatar_plate_segmentation worker handlers; card renders
  and Apply chain queue gracefully until then.
- tests: __tests__/staged/HairV12Cards.test.ts (21) + HairV11Gate marker
  bump. tsc clean; hair suites 52/52; full suite failures unchanged from
  the 76ac51e baseline (auth.e2e, UploadSpeedAndLiveStatus, app-launch).
