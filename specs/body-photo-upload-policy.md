# SPEC — Body Photo Upload Policy & Avatar-Change Reprocessing
**Feature:** body photo upload (avatar ingest) — `POST /v2/avatar`
**Status:** DRAFT for J review · 2026-12-21
**Owner:** engine (ai-wardrobe-approach2-engine) + worker (approach2_worker)
**Architecture rule (J 2026-11-25):** all logic lives in the repos, deploys via Fly/RunPod/Vercel. Nothing local on the iMac.

---

## 1. Motivation

Uploading a new body photo (photo B after photo A) invalidates every avatar-dependent
composite (posed twins, per-garment layer renders, outfit renders) while leaving all
garment *digitizations* (cutouts, measurements, flat-lays) untouched. Two consequences
this spec governs:

1. **Cost/burst exposure:** a user with 100 garments triggers ~100 layer re-renders +
   N pose-twin regenerations on GPU pods. An unrestricted free tier turns "change
   your photo" into an unbounded GPU bill.
2. **Correctness gap (today's bug):** cache keys derive from a *static* avatar id
   (`av_{subject}_{mode}`), which does not change on re-upload — so after a body
   change, stale body-A composites are served as cache hits until the cache key
   incorporates the actual source photo (§4.1).

## 2. Terminology

| Term | Meaning |
|---|---|
| Avatar upload | One accepted body-photo ingest that produces a canonical avatar twin |
| Digitization | Per-garment processing (cutout/measure/flat-lay). Body-independent. Never re-run on body change |
| Composite | Avatar-dependent render: posed twin, garment-on-avatar layer, outfit render |
| Photo hash | sha256 of the *polished* (L1) upload pixels, hex16 — changes iff pixels change |
| Fan-out | Background cascade of `avatar_pose` + `garment_pose_render` jobs after avatar completion |

## 3. Upload Entitlements (tiers)

Defaults below are J-approval knobs (config table `avatar_upload_policy`), not constants.

| Tier | Avatar uploads | Window | Concurrent pending uploads | Fan-out after change |
|---|---|---|---|---|
| Free | **3** | rolling 30 days | 1 | Pose twins only; garment layers re-render **lazily on view** |
| Pro | 20 | rolling 30 days | 2 | Full fan-out, cap 2, batched |
| Founding / internal | 100 | rolling 30 days | 3 | Full fan-out, cap 4 |

Rules:

- **R3.1** — Enforce at engine admission (`POST /v2/avatar`): count *successful* avatar
  jobs per subject in the trailing window; over-limit → `429` with
  `Retry-After` = seconds until oldest count expires, and a user-readable
  `detail` ("Photo change limit reached — resets in N days").
- **R3.2** — A *failed* upload (job error, identity/QA gate) does **not** consume
  entitlement. Only `complete` counts.
- **R3.3** — Identical-pixel re-uploads are free and unlimited (photo-hash dedupe,
  §4.1): same hash ⇒ no new avatar job, return existing avatar + cached composites.
- **R3.4** — Entitlement reset is rolling (not calendar). Response includes
  `uploads_remaining` and `window_reset_at` so the app can render it.
- **R3.5** — Mode change (mode3a ↔ mode3b) counts as an upload (it produces new
  composites).

## 4. Avatar-change reprocessing pipeline

### 4.1 Cache correctness fix (prerequisite — ship first)

- Extend avatar cache identity from
  `sha256(avatar_id)` → `sha256(avatar_id + ":" + photo_hash)` where `photo_hash`
  is recorded on the subject at ingest (worker computes it from the L1-polished
  image; `subject.photo_hash_v1`).
- Every composite key (`-layer`, `-avatar-pose`, outfit render) already embeds
  `compute_avatar_hash(...)` — the one-line change automatically version-busts
  ALL avatar-dependent caches on body change, with zero key-format churn.
- Re-uploading the *same* photo ⇒ same hash ⇒ 100% cache hits ⇒ no GPU work (R3.3).
- Old-hash assets: keep for 72h (grace/rollback), then retention-sweep purge.

### 4.2 Ingest flow (photo B accepted)

1. Entitlement check (§3) → dedupe check (photo hash) → accept, `202`.
2. Avatar job runs: L1 polish (always) → L2 generative polish (mode3a, ArcFace
   gated) → studio twin. `subject.photo_hash_v1` updated on completion.
3. On avatar `complete`, fan-out orchestrator (existing) enqueues:
   - `avatar_pose` per active non-neutral pose (dedup by new cache key).
   - Then garment layer renders via the recorded chain (existing behavior).
4. Garment digitizations are **never** enqueued (I1).

### 4.3 Fan-out execution policy (the "should not" rules)

- **Cap:** background fan-out concurrency stays `2` per subject (Pro), `4`
  (Founding). Interactive reads are never blocked (existing bypass preserved).
- **Batching window:** after avatar completion, fan-out jobs are released in
  batches of 20, staged `waiting_slot`, promoted FIFO batch-by-batch so a
  100-garment closet trickles instead of stampeding: target ≤ 2 GPU-hours of
  background churn per body change.
- **Priority order (fan-out promotion heuristic):**
  1. Garments in the user's saved outfits
  2. Recently viewed / worn (mirror opens, 7-day window)
  3. Favorites
  4. Rest (chronological upload order)
- **On-view lazy render (Free tier):** no bulk fan-out. When the user opens a
  garment for the first time on the new body, its layer job enqueues
  interactively (renders ~30–60s, queue-jumping). Mirror shows last-known-good
  (body-A) composite with a "refreshing for new photo" badge until replaced —
  then swaps in body-B.
- **Deadline pressure:** garment with an active outfit render request always
  queue-jumps ahead of background batch.
- **Kill switch:** `subject.fanout_paused` (app-settable) halts promotion; used
  when the user is mid-look or on cellular.

### 4.4 Invariants (never violated)

- **I1** — Garment digitize jobs are never triggered by an avatar change.
- **I2** — A body change can never serve a body-A composite as *final* (stale
  may show only with the "refreshing" badge, Free-tier lazy mode).
- **I3** — Upload dedupe by photo-hash: identical pixels never re-bill GPU work.
- **I4** — Failed/QA-gated processing never consumes entitlement.
- **I5** — Fan-out never starves interactive jobs (existing bypass preserved).

## 5. UX contract (app side)

| State | Surface |
|---|---|
| Upload accepted | Progress card with stages + ETA (`stage_estimates`, existing) |
| Entitlement exhausted | "Photo change limit reached — X days until reset"; upgrade CTA |
| Same photo re-sent | Instant: "This photo is already your avatar" (no job) |
| Fan-out running | Mirror tab: per-garment subtle "updating to new photo" badge; layers swap as they land |
| Free-tier lazy mode | Mirror: "Open a garment to render it on your new photo" hint once |

## 6. Observability & cost guardrails

- Metric per avatar change: `avatar_change{subject_id, garments, poses, gpu_sec}`
- Hard background budget: fan-out batch stops enqueuing if the subject's trailing
  24h GPU-sec exceeds tier allowance (Free 0 — lazy only; Pro 1h; Founding 4h);
  resumes next window. Alert at 80% (Telegram).
- Fan-out ledger surfaced by existing `/v2/jobs` polling — no new endpoint.

## 7. Rollout

1. **Phase 1 (correctness):** photo-hash cache keying + identical-upload dedupe (§4.1). Ship alone — fixes the stale-body bug with zero policy attached.
2. **Phase 2 (policy):** entitlement table, 429 contract, engine admission checks.
3. **Phase 3 (fan-out policy):** batching/priority/lazy-view (Free) + GPU-budget guard.

## 8. Open decisions for J

1. Tier numbers above (3/20/100 per 30d) — confirm or adjust.
2. Free-tier default: lazy-on-view (§4.3) vs. small background batch (e.g. top 20 garments)? Spec assumes lazy-on-view.
3. Same-photo retried after *failed* L2 only (L1 ok): counts as upload? Spec assumes no (I4).
4. Grace purge window for old-hash assets: 72h ok?

**End of spec.**
