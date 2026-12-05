# Spec: Upload Speed-Up + Live Job Status + Always-Warm Pod

**Status:** Draft for implementation (J, 2026-12-05) · **Baseline:** `13edd14` · **Worker bundle:** v53
**Companion docs:** `LAYER-EXPANSION-SPEC.md`, `POSES-AND-STYLE-ENGINE-SPEC.md` (+ Addendum A)

---

## 0. Why

Measured today (live `approach2_jobs`, successful runs, incident window excluded):
`garment_digitize` 156–326s (median ~5 min), `outfit_render` 60–420s (most 140–320s).
Warm-GPU processing is only ~60–70s/pass — **60–70% of felt time is cold-pod boot + serial pipeline**.
Separately, two bugs surfaced in J's 14:20 test (see §1) that make the upload screen lie about reality.

This spec: (1) fixes the two live-status bugs, (2) makes the pod effectively always-warm during a
session, (3) splits digitize into staged execution, (4) drives honest progressive UI from real stages.

## 1. Bugs to fix (P1, blocking)

**B1 — Lazy fan-out dispatch.** `fanout.reconcile_subject()` only runs when `GET /v2/jobs` is polled
(`app.py list_subject_jobs`). A digitize that completes while nobody polls leaves the queue empty and
pose fan-out unstarted. Fixes:
- Engine autoscaler tick (15s) calls `fanout.reconcile_subject()` for every subject with a pending/running job (bounded, idempotent).
- Worker post-completion hook: worker's job-finish path calls engine `POST /v2/fanout/reconcile` (new, fire-and-forget, authed with its existing SUPABASE creds context) so dispatch happens within seconds of completion even with zero pollers.
- `POST /v2/garments/digitize` response already triggers `autoscaler.nudge()`; also trigger reconcile there.

**B2 — Upload screen decoupled from job truth.** `DigitizeStage` awaits one synchronous HTTP call with
only an elapsed-seconds clock; a stalled/timed-out client request shows "processing" while the job is
`complete` (J 14:26 symptom: "upload says not done, queue shows no jobs"). Fixes:
- Async admission: `POST /v2/garments/digitize` returns `job_id` **immediately** (it already enqueues the job; stop blocking on pipeline completion — return admission object: `{job_id, garment_id, estimated_sec}`).
- App: `runGarmentDigitizeStage` becomes thin — POST admission, then poll `GET /v2/jobs/{job_id}` every ~2s until terminal. `cutout_uri` in the job result = progressive-reveal trigger (§4). Final digitized payload assembled from job result, same shape as today (zero store churn).
- Failure paths preserved: terminal `failed` → existing copy; client abort → existing CANCELLED handling; job claimed by a pod while poller watches → intermediate stages shown instead of dead silence.

## 2. Always-warm pod while user is in-app (J directive, 14:36)

Contract: **any moment the app is foregrounded, ≥1 warm 4090 exists. The pod dies when the app leaves.**

- **Heartbeat:** `sendPodKeepAlive()` already fires on launch + foreground-refocus. Extend: repeat every **60s** while `AppState === 'active'` (single interval, cleared on background). Engine `POST /v2/prewarm` remains the endpoint (no-op when pod live, v50 fixed).
- **Freshness-tracked grace:** engine tracks `last_heartbeat_at` per subject (in-memory + best-effort Supabase row). While heartbeat fresh (≤180s): the warm pod is protected from idle-terminate even with an empty queue (keep-alive grant, max 1 pod per subject — cap at `max_pods` as today).
- **Release:** new `POST /v2/prewarm/release` — app calls on `AppState → background` (and best-effort on quit via a short-lived background task). Server marks heartbeat stale immediately: keep-alive grace is withdrawn, pod falls back to the normal 60s idle countdown (≤$0.05 tail cost), then self-terminates (existing post-job exit path also covers active-job pods).
- **No new pods on release:** release never spawns; it only shortens protection. App-quit edge (no chance to POST) degrades gracefully to: heartbeat stops → stale after 180s → grace withdrawn → pod idles out within ≤4 min. Physically the fastest possible without a push channel.
- Cost envelope: warm pod while app-open ≈ $0.89/hr foreground session time; vs today's cold boots this *saves* money whenever a session includes ≥2 GPU jobs.

## 3. Staged digitize execution (technical speed-up)

Worker `garment_digitize` becomes **staged** with per-stage status writes (job `stage` field + `result.stage_history[]` with per-stage seconds; additive, backward-compatible):

| stage | work | est. warm | est. cold |
|---|---|---|---|
| `upload_ack` | admission (async, §B2) | 0s | 0s |
| `pod_boot` | existing pod or spawn+bootstrap | 0s | 60–180s |
| `cutout` | BiRefNet/SegFormer cutout | ~15–25s | ~25–35s |
| `measure` | VLM tag/size/spec parse (parallel, see below) | ~10–20s | same |
| `normalize` | Qwen flat-lay normalization (skippable fast-path) | ~15–30s | same |
| `enrich` | attribute extraction (style spec P1) + pose fan-out schedule | ~2–4s | same |
| `complete` | garment usable, pose jobs queued | — | — |

- **Parallelize `measure` ∥ `normalize`** (independent today, run concurrently on the one GPU sequentially only where VRAM forces it).
- **Skip-normalize fast path:** if VLM flat-lay confidence ≥ threshold (e.g. 0.9) and edges clean → skip `normalize` (saves 15–30s/case).
- **Stage A/B split (progressive semantics):** job reaches an intermediate `usable` state as soon as cutout+measure land (garment image + slot + size are enough to display in Closet/Mirror); `enrich` (attributes, pose fan-out) continues in background and patches the record. Pose fan-out (Addendum A) starts from `usable`, not final.
- **Cutout-first ordering:** cutout runs before everything heavy, writes `cutout_uri` to the job result immediately (UI reveal trigger).
- Warm-pod path end-to-end target: **~60–90s to `usable`**; cold first job of a session: boot-dominated but staged-visible.

## 4. UI perceived speed (app)

- **Weighted honest progress bar (DigitizeStage + body-capture avatar path):** progress = Σ stage weights using live stage from poll responses. Weights are server-supplied medians (engine constant or `/v2/jobs` meta — worker emits `result.stage_estimates{}` at admission). Show "≈Ns left" self-correcting; indeterminate shimmer ONLY before first poll tick or during `pod_boot`. Percentages must never go backwards except on stage retry (show retry state instead — `Retrying cutout…`).
- **Progressive garment reveal:** on poll seeing `cutout_uri` (or `usable`), show the real garment image in the upload screen immediately (replacing skeleton), label state: "Enhancing details… ok to leave this screen" — user can navigate to Closet where the garment card shows with an `enhancing` chip until enrich completes (chip clears on later poll).
- **Optimistic capture feedback:** garment thumbnail renders locally the instant the photo is taken (<1s) with "Removing background…" overlay — before any network admission.
- **Body capture (avatar) path:** same async-admission + polling pattern where a job exists; S2 otherwise keeps its existing flow but gains the honest staged progress + warm-pod benefit.
- **Garment Queue:** automatically reflects all of the above (finer stage strings feed the queue rows: `Booting GPU…`, `Removing background…`, `Measure & normalize…`, `Enhancing…`). No new screen work beyond stage-string mapping.
- **Keep-alive UX:** invisible; no UI. Release on background is fire-and-forget; nothing user-visible.

## 5. Data / route changes

- `POST /v2/garments/digitize`: async admission response `{job_id, garment_id, estimated_sec, stage_estimates{}}` (new response model `GarmentDigitizeAdmission`; keep old sync path behind engine flag for the legacy pipeline until P2 cuts over — default ON for staged engine version).
- `GET /v2/jobs/{job_id}`: gains `stage_history[]`, `stage_estimates{}`, `cutout_uri` passthrough (already returns most; add the two estimate/history fields).
- Engine: `POST /v2/fanout/reconcile` (worker hook), `POST /v2/prewarm/release`, heartbeat table in engine state (+ best-effort `approach2_subjects.last_heartbeat_at` column via additive migration if cheap; in-memory acceptable for P1 with reconcile-on-poll fallback).
- Worker: staged handler + stage_history emission + parallel measure/normalize + skip-normalize fast path + eager reconcile call on completion.
- App: polling client + weighted progress component (`stagedPipeline.ts` + `DigitizeStage` + shared `JobProgressBar`), AppState heartbeat interval + background release, optimistic thumbnail.

## 6. Cost model (delta)

- Always-warm pod while app foreground: ~$0.89/hr session GPU (bounded by release + stale-grace ≈ ≤4 min tail). Current spend profile has cold boots costing 4–10 min per session anyway — net flat or saving from session 2 onward.
- Pose fan-out: unchanged (§ Addendum A, ~$0.25/garment), just starts earlier (from `usable`).
- Skip-normalize: −15–30s GPU per eligible garment (negative cost).

## 7. Phasing

- **P1 (this spec's must-ship):** B1 eager reconcile + worker hook route; B2 async admission + app poll loop + live stages; keep-alive heartbeat 60s + freshness grace + release endpoint; fine stage strings in queue.
- **P2:** staged execution internals (parallel measure/normalize, skip-normalize fast path, A/B split states) + progressive reveal states in Closet cards + `stage_history` polish.
- P1 is independently shippable and fixes the lying UI; P2 delivers the bulk of the technical minutes.
