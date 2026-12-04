# AI Wardrobe — Monolith Studio Design System (Redesign 2026-12)

> **Deliverable scope:** High-fidelity UI redesign graphics & specification for AI Wardrobe (React Native / Expo). Pure design deliverable — zero application, worker, or engine code modified.

---

## 1. Visual Philosophy & Evolution

**Monolith Studio** evolves the existing `#EEF0F3` studio-grey language rather than discarding it:

- **Photo-First Editorial Calm:** Photography (the user's full-body capture, digital studio twin, garment cutouts, and FASHN v1.5 try-on renders) occupies 70–85% of every viewport. Chrome recedes into hairline-bordered plaster/graphite surfaces.
- **Continuity Across Both Themes:**
  - **Light ("Studio Plaster")** preserves `#EEF0F3` verbatim as the base canvas so renders matte seamlessly into UI surfaces, enhanced with a subtle overhead cyclorama falloff.
  - **Dark ("Studio Graphite")** introduces a low-key photographic cyclorama (`#101216` → `#1D2129`) where alpha-keyed studio twins and garments gain gallery-grade contrast without glowing boxes or harsh halos.
- **One Industrial Accent, Used Sparingly:** **Safety Lime (`#C8FF2E`)** nods quietly to concrete, heavy equipment, and job-site hi-vis heritage while reading modern and editorial. It is reserved strictly for:
  1. Primary screen CTAs (`Capture`, `Continue`, `Snap garment`, `Save outfit`, `Try on (n)`, `+ Add`, `Remix in Mirror`)
  2. Active selection rings/checkmarks (selected Closet garment cards, active Mirror layer cards, active S3 slot chip, active onboarding stage dot)
  3. Subtle architectural camera reticle corner brackets & active progress indicator.
- **Hard Functional Parity:** All 5 onboarding stages preserve the sequential horizontal slider + top-center stage dots (`●○○○○`); S1/S3 preserve outline overlays, slot chips, and `Flat-lay | Worn / model` + Size controls; Closet preserves 2 tabs + bottom tab bar; Mirror preserves full-screen studio stage + 3 layer swipers (`Outerwear` / `Shirts` / `Pants`) + `None` cards + edge-peek thumbnails + `Try on (n)` CTA.

---

## 2. Color Tokens (Light + Dark)

### 2.1 Surface, Backdrop & Ink Tokens

| Token | Role | Light (`Studio Plaster`) | Dark (`Studio Graphite`) | Notes |
| --- | --- | --- | --- | --- |
| `bg.canvas` | App root & seamless studio base | `#EEF0F3` | `#101216` | Exact match to Light render backdrop |
| `bg.cyclorama` | Avatar / Reveal / Card photo well | `radial-gradient(#F7F8FA → #EEF0F3 → #E2E6EC)` | `radial-gradient(#1D2129 → #13161C → #0C0E12)` | Soft overhead studio spotlight sweep |
| `bg.surface` | Cards, ticker panels, tab bar | `#FFFFFF` | `#181C22` | Crisp elevation via 1px hairline border |
| `bg.surfaceSubtle` | Control wells, size pills, segmented track | `#E4E8EE` | `#222731` | Recessed chrome without drop-shadows |
| `bg.glass` | Floating telemetry pills & frosted HUDs | `rgba(244, 246, 249, 0.88)` | `rgba(22, 26, 33, 0.88)` | Paired with `backdrop-filter: blur(18–26px)` |
| `bg.sheet` | Modal bottom sheets (Detail, Share) | `rgba(255, 255, 255, 0.94)` | `rgba(24, 28, 34, 0.96)` | Frosted sheet over dimmed canvas |
| `border.hairline` | Primary card/pill/divider border | `rgba(17, 20, 24, 0.10)` | `rgba(255, 255, 255, 0.09)` | 1px crisp architectural line |
| `border.strong` | Secondary buttons, active None card | `rgba(17, 20, 24, 0.22)` | `rgba(255, 255, 255, 0.20)` | Subtle tactile emphasis |
| `ink.primary` | Headlines, card titles, primary labels | `#111418` | `#F3F5F8` | High contrast (16.4:1 Light / 17.1:1 Dark) |
| `ink.secondary` | Instructions, ETAs, metadata, inactive tabs | `#505969` | `#9CA5B6` | WCAG AA+ body contrast |
| `ink.muted` | Locked dots, pending ticker steps, timestamps | `#828C9C` | `#656F82` | Restrained tertiary hierarchy |

### 2.2 Industrial Accent & Semantic Status Tokens

| Token | Role | Light | Dark | Contrast / Usage |
| --- | --- | --- | --- | --- |
| `accent.fill` | Primary CTA fill, active chip, current dot | `#C8FF2E` | `#C8FF2E` | Unified brand signature across themes |
| `accent.onFill` | Text & icons on `accent.fill` | `#0F120A` | `#0D1009` | **16.2:1 WCAG AAA** legibility |
| `accent.border` | Active selection stroke on cards/rings | `#86B300` | `#C8FF2E` | Calibrated deeper olive-lime on white cards |
| `accent.soft` | Outer selection halo (`3px`) | `rgba(188, 240, 38, 0.22)` | `rgba(200, 255, 46, 0.13)` | Subtle tactile focus ring |
| `status.success` | Coverage passed, completed ticker check | `#147A4C` | `#34D399` | Paired with 10–12% tinted pill bg |
| `status.warn` | Mild framing hint / advisory | `#B45309` | `#FBBF24` | Paired with 10–12% tinted pill bg |
| `status.danger` | Framing/crop/pipeline failure banner | `#C42B22` | `#F87171` | Blame-free error cards & reticle feedback |
| `status.dangerBg` | Error card fill | `#FEF2F2` | `rgba(248, 113, 113, 0.13)` | Border `#F8C9C6` (Light) / `rgba(248,113,113,0.30)` (Dark) |
| `cta.disabledBg` | Disabled primary CTA (`Swipe layers...`) | `#D5DCE6` | `#222731` | Ink `#7F8999` (Light) / `#5A6475` (Dark) |

---

## 3. Typography Scale

**Primary Family:** Native neo-grotesk (`SF Pro Display` / `SF Pro Text` on iOS, `Inter` / `Roboto` fallback). Zero decorative or display gimmick fonts.  
**Telemetry / Calibration Accent:** `SF Mono` / `ui-monospace` with `font-variant-numeric: tabular-nums` exclusively for step counters, percentages (`92%`), timers (`01:42`), garment sizes (`32×30`, `XL`), and measurement readouts (`CHEST 108 cm`).

| Role | Size (pt) | Weight | Tracking | Line Height | Example |
| --- | --- | --- | --- | --- | --- |
| **Editorial Title** | `31` | `700` | `-0.032em` | `1.08` | `Closet`, `Saved outfits` |
| **Stage Headline** | `24` | `700` | `-0.025em` | `1.16` | `Building your body profile` |
| **Confirm / Modal Title** | `21` | `700` | `-0.022em` | `1.20` | `This is you — Continue?` |
| **Nav Header Title** | `19` | `700` | `-0.020em` | `1.20` | `Mirror` |
| **Primary CTA** | `16` | `650` | `-0.015em` | `1.00` | `Capture`, `Try on (2)`, `Save outfit` |
| **Instruction / Body** | `15` | `550–600` | `-0.010em` | `1.38` | `Stand 6–8 ft back. Whole body in frame.` |
| **Card Title / Ticker** | `13.5–14` | `600–650` | `-0.010em` | `1.30` | `Smiley Graphic Tee`, `Draping fabric...` |
| **Micro-Kicker / Section** | `11` | `700` | `+0.08em` | `1.00` | `STEP 1 OF 5 · BODY`, `OUTERWEAR`, `SHIRTS` |
| **Telemetry / Size Pill** | `10.5–11` | `600` (Mono) | `+0.04em` | `1.00` | `92%`, `01:42`, `32×30`, `3 LAYERS` |

---

## 4. Spacing, Layout Grid & Export Resolutions

- **Reference Canvas:** iPhone 15 Pro Max logical viewport **`430 × 932 pt`**.
  - **2x / Native Hi-Res Export (`screens/`):** **`1290 × 2796 px`** (`@3x` native device resolution, meeting the brief's 1290×2796 minimum).
  - **1x Review Export (`screens_1x/`):** **`645 × 1398 px`** (Lanczos-downsampled half-scale asset for lightweight inspection).
- **Spacing Scale (4pt base rhythm):** `4 · 6 · 8 · 10 · 12 · 16 · 20 · 22 · 28 · 34`
- **Horizontal Page Margin:** `20pt` (grids, Mirror, Reveal docks) / `22pt` (stage flows, headers).
- **Closet 2-Column Grid:** `2` equal columns, `12pt` column & row gutter, `18pt` card radius.
  - Garment card photo well: `166pt` height (`28pt` top clearance so floating slot pills never collide with collars).
  - Saved outfit card photo well: `238pt` height (tall portrait aspect honoring full-body try-on proportions).
- **Safe Areas:**
  - Top status bar + Dynamic Island clearance: `54pt`; onboarding `StageDots` dock centered at `top: 58pt`; post-grad headers begin at `60–64pt`.
  - Bottom home indicator clearance: `32–34pt` inside bottom sheets/docks; `28pt` bottom inset inside tab bar.

---

## 5. Corner Radii (Concentric Nesting)

| Token | Value | Applied To |
| --- | --- | --- |
| `radius.xs` | `6–7pt` | Size pills (`L`, `32×30`), segmented toggle active inner tab |
| `radius.sm` | `10pt` | Size input well, Mirror inner thumbnail well (`48×52pt`), Share thumb |
| `radius.md` | `14–15pt` | Primary & secondary CTA buttons (`54pt` height), error cards, Mirror swiper cards |
| `radius.lg` | `18pt` | Closet garment & outfit cards, ticker cards (`16pt`) |
| `radius.xl` | `22–24pt` | Full-body preview cards, Mirror center stage, processing silhouette frame, bottom sheets |
| `radius.sheet` | `28pt` | Share modal overlay sheet |
| `radius.pill` | `999pt` | Stage dots housing, step chips, header ghost/accent pills, slot selector chips |

---

## 6. Component & Button States

### 6.1 Buttons
- **Primary CTA (`54pt` height, `14pt` radius):** `accent.fill` (`#C8FF2E`), `accent.onFill` (`#0F120A`), `1px solid rgba(15,18,10,0.12)`. Exactly **one** primary lime button per viewport.
- **Primary CTA Disabled:** `cta.disabledBg` + `cta.disabledInk`, zero shadow (e.g., Mirror empty state `Swipe layers to try on`).
- **Secondary CTA (`54pt` height, `14pt` radius):** `bg.surface` (Light) / `bg.surfaceSubtle` (Dark), `1px solid border.strong`, `ink.primary` text (e.g., `Add garment +`, `Share`, `Cancel` modal).
- **Ghost Pill (`36pt` height, pill radius):** `bg.surface`, `1px solid border.hairline` (`‹ Closet`, `Body`, `Share ↗`).
- **Accent Compact Pill (`36pt` height, pill radius):** `accent.fill` + `accent.onFill` (`+ Add` in Closet & empty Mirror header).
- **Tertiary Text Link:** `14pt` weight `600`, `ink.secondary` (`Retake photo`, `Use photo from library`, `Cancel`).

### 6.2 Onboarding Stage Dots (`●○○○○`)
- Housed in a frosted hairline pill at `top: 58pt` across S1–S5 (hidden after graduation).
- **Completed:** `7×7pt` solid `ink.primary` circle.
- **Active:** `22×7pt` elongated **Safety Lime** pill (`#C8FF2E` with subtle `rgba(15,18,10,0.22)` stroke for Light legibility).
- **Locked:** `7×7pt` hollow circle (`1.5px` stroke `ink.muted` at 60% opacity).

### 6.3 Mirror Layer Swipers (3-Row Stack)
- Fixed top-down z-order: **Outerwear** → **Shirts** → **Pants** (matching physical garment layering).
- Center card width: `244pt` (`~57%` of `430pt` viewport), `68pt` height.
  - **Selected garment card:** `2px` `accent.border` + `3px` `accent.soft` halo + `8pt` lime status dot on right.
  - **`None` card:** Architectural dashed border when inactive, solid subtle border when active (`None · Base layer`).
- **Edge-Peek Thumbnails:** Flush left/right `56×56pt` rounded tabs (`border-radius: 0 13px 13px 0` / `13px 0 0 13px`) displaying the adjacent garment's real cutout thumbnail + high-contrast `16pt` chevron badge (`‹` / `›`).

---

## 7. Imagery Style — Garment Cards, Camera & Avatar Stage

- **Real Rendered Assets Used:** All mockups composite genuine project artifacts from Supabase `approach2-artifacts` & `runpod/audit_20261201/`:
  - Full-body front capture (`jim02_front_original.jpg`)
  - Studio digital twin (`avatar_twin_ref.png` / `482fb72d...avatar_twin.png`)
  - Garment cutouts (`tee_cutout.png` smiley graphic tee, `jeans_cutout.png` indigo straight jeans, `jacket_cutout.png` sherpa work coat, plus `g3_oversized_hoodie_source.jpg` & `g1_fitted_tee_source.jpg` for Closet/Mirror variety)
  - FASHN v1.5 sequential virtual try-on renders (`4662069c` 3-layer combo, `2b85a2a3` 2-layer tee+jeans, `render_34_track2_fashn` coat look).
- **Studio Background Keying & Grounding:**
  - All avatar twins and try-on renders are alpha-keyed from `#EEF0F3` with anti-aliased edge despill so they composite cleanly on both Light (`Studio Plaster`) and Dark (`Studio Graphite`) cycloramas.
  - A subtle elliptical contact shadow (`radial-gradient`, `148–196pt × 22pt`) grounds the twin's boots onto the cyclorama floor so the figure never looks awkwardly pasted.
- **Drafting Grid Cue:** Calibration-phase stages (S2 Twin Confirm, S4 Cutout Reveal, Processing silhouettes) overlay a whisper-quiet `22–28pt` hairline drafting grid (`4%` opacity) reinforcing measurement accuracy without visual clutter.
- **Camera Reticles (S1 & S3):** Upgraded from crude dashed boxes to clean precision corner L-brackets (`#C8FF2E` default, `#F87171` on framing error), subtle `HEAD` / `FEET` datum lines on S1, and distinct continuous SVG silhouettes for Body, Top, Bottom, and Outerwear.

---

## 8. Screen & Asset Inventory (60 Screens + Overview Board)

Every view is exported in **both `light` and `dark` themes** at `1290×2796` (`screens/<name>.png`) and `645×1398` (`screens_1x/<name>.png`):

| # | Screen | Variants (`_light` & `_dark`) | Asset Prefix |
| --- | --- | --- | --- |
| 1 | **S1 Body Capture** | `default`, `error` | `screens/onboarding_s1_capture_<variant>_<theme>.png` |
| 2 | **S1b Captured Confirm** | `default`, `error` | `screens/onboarding_s1b_confirm_<variant>_<theme>.png` |
| 3 | **S2 Avatar Build** | `loading`, `default`, `error` | `screens/onboarding_s2_avatar_<variant>_<theme>.png` |
| 4 | **S3 Garment Snap** | `default` (Top), `bottom`, `outerwear`, `confirm`, `error` | `screens/onboarding_s3_garment_<variant>_<theme>.png` |
| 5 | **S4 Digitize** | `loading`, `default`, `error` | `screens/onboarding_s4_digitize_<variant>_<theme>.png` |
| 6 | **S5 Reveal (Onboarding)** | `loading`, `default`, `error` | `screens/onboarding_s5_reveal_<variant>_<theme>.png` |
| 7 | **Closet (Post-Grad)** | `garments_default`, `garments_empty`, `outfits_default`, `outfits_empty` | `screens/postgrad_closet_<variant>_<theme>.png` |
| 8 | **Mirror (Post-Grad)** | `default` (None + edge peeks), `layered` (3-layer), `empty` | `screens/postgrad_mirror_<variant>_<theme>.png` |
| 9 | **Reveal (Compose)** | `loading`, `default`, `error` | `screens/postgrad_reveal_<variant>_<theme>.png` |
| 10 | **Saved Outfit Detail & Share** | `default`, `share` | `screens/postgrad_outfit_detail_<variant>_<theme>.png` |

- **Overview Board (all 60 screens in one review sheet):** `design/redesign-2026-12/overview_board.png`

---

## 9. Verification Checklist

- [x] All 10 enumerated screens designed with default + loading/progress + error/retry + empty variants where applicable.
- [x] Full Light (`Studio Plaster`) + Dark (`Studio Graphite`) parity across all 30 states (60 screens total).
- [x] Minimum resolution `1290×2796` met for all canonical assets (`screens/`), plus `645×1398` 1x exports (`screens_1x/`).
- [x] Onboarding parity verified: 5-stage dots on S1–S5, full-body & top/bottom/outerwear outline overlays, slot chips + `Size` + `Flat-lay | Worn / model` toggle on S3, error/retake states on S1/S1b/S2/S3/S4/S5.
- [x] Post-grad parity verified: Closet 2 tabs + `Body` / `+ Add` + bottom tab bar; Mirror full-screen stage + 3 swipers (`Outerwear` / `Shirts` / `Pants`) + `None` cards + edge-peek thumbnails + `Try on (n)` CTA; Compose Reveal + Saved Outfit detail & share sheet.
- [x] Zero app, worker, or engine files modified.
