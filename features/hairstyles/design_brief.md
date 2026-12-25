# Hairstyle Feature Design Brief (v1) — decided 2026-12-24 23:44
Status: J-approved placement; awaiting J decisions on 4 opens before dispatch.
Repo: ai-wardrobe (iclawdius-maximus/ai-wardrobe). Design system: Studio glass/lime/mono.

## Placement (DECIDED by J 23:44)
Settings screen → new entry "Avatar Hair styles" → full-screen Hairstyle picker.
NOT Mirror-tab (J overrode that option).

## Concept
"Hairstyle as a wardrobe item for the head." Swipe deck of hairstyle cards
filtered to the user's gender lane (onboarding v3 `style_gender` already
captures men|women|unisex — authoritative), color-dot row per card, heart =
favorite, apply = sets active hairstyle+color on the user record.

## Data layer (mirrors style catalog pattern)
- `assets/data/hairstyle_catalog.json`: {id, name, gender: men|women|unisex,
  colors: [colorway names], exemplars: [bundled asset requires],
  identity_line}. Bundled-in-app (Onboard v2 lesson: remote URIs = blank tiles).
- Standard palette v1: black, dark_brown, chestnut, blonde, auburn/ginger,
  gray, silver, platinum (+fantasy lane pending J open #3: purple/blue/pink).
- Style-lane coverage (draft ~10-12 styles/lane): men — buzz/crop/fade, crew,
  textured quiff, curtains, messy crop, man-bun/long tied; women — bob, blunt
  lob, shag, pixie, long waves, curly shoulder, curtain bangs.
- Persistence: user_hair_preferences (or profile columns) — active
  hairstyle_id + color, favorites[]; keyed/user-scoped like
  user_style_preferences. Migration in repo sequence, applied + verified.

## UX flow (settings → picker)
1. Settings → "Avatar Hair styles" row → full-screen picker (Studio glass).
2. Deck of one hairstyle per card WORN ON THE AVATAR (render path pending
   open #1). Swipe through library (gender-filtered), color dots cycle.
3. Heart = favorite (persists); Apply = active choice, persists + closes.
4. Back = exit without change (unless applied).

## The 4 opens (J to rule)
1. RENDER PATH: (a) re-render via FASHN job per applied hairstyle/color
   (async, reuses "outfit is ready" push infra, tap → Mirror) — recommended;
   or (b) 2D overlay preview fast/instant but janky, render on save only.
2. LIBRARY SIZE V1: ~10 styles × 2 lanes × 4-5 colors (~120 bundled images,
   ~8-10MB) or smaller.
3. FANTASY COLORWAY LANE: include (purple/blue/pink) or natural-only v1.
4. Sub-decided by J's placement: entry = settings button; picker entry row
   shows CURRENT hairstyle+color as the row detail (parity w/ Style
   preferences row count display).

## Build recipe (all proven tonight)
- Curation pipeline: Pexels/web sourcing agents + style-site vote server
  (image-level ✅/❌) -> only >=3-approved images enter hairstyle_catalog.
- Bundled assets + Metro require map (exemplarAssetMap pattern).
- Swipe deck + selection persistence + render job + notification
  (outfitNotifications reuse) + profile-record row.
- Settings row pattern matches Style preferences row live today.
