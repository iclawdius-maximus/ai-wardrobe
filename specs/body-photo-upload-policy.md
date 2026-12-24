# SPEC — Body Photo Upload Policy & Avatar-Change Reprocessing
**Feature:** body photo upload (avatar ingest) — `POST /v2/avatar`
**Status:** ACTIVE — refreshed 2026-12-23 to match shipped v101 behavior
**Supersedes:** the 2026-12-21 DRAFT (L1/L2 polish ingest — terminated at v100 by J directive)
**Owner:** engine (ai-wardrobe-approach2-engine) + worker (approach2_worker)
**Architecture rule (J 2026-11-25):** all logic lives in the repos, deploys via Fly/RunPod. Nothing local on the iMac.

---

## 1. What ships today (v101)

**Ingest flow (v100/v101):** raw body photo upload → Supabase `captures/<subject>/` →
`POST /v2/avatar` (Fly engine, 45s cap) → `avatar` job admitted to `approach2_jobs` →
worker claim → **background removal only** (BiRefNet matte; NO polish/beautify —
v100 deleted all L1/L2/InstantID/FLUX/Qwen polish) → studio twin `avatar_twin.png`
persisted to `jobs/<job_id>/`.

**v101 additions (J directives 2026-12-23):**
- **Raw capture deletion:** after the twin is persisted, the worker deletes the
  original capture object (best-effort; a delete failure never fails the job) and
  re-points `subject.avatar_preview_uri` at the live twin, so no consumer ever
  holds a 404ing URL. Failed jobs keep their capture.
- **Pod lifecycle:** worker self-exits 120s after its last job (`POST_JOB_EXIT_SECONDS=120`,
  idle clock re-armed at completion), then `bootstrap.sh` self-terminates the pod
  via RunPod API; autoscaler hard-fuse is the backstop.

## 2. Storage GC (added with this spec refresh)

`approach2_engine/storage_gc.py` — weekly sweep, runs inside the engine
(`gc_interval_sec`, default 7d; first pass dry-run, later passes enforce).
Manual trigger: `POST /v2/gc/run` (`?dry_run=false` to enforce).

| Rule | Scope | Retention |
|---|---|---|
| Pod logs | `runpod-logs/*` | 7 days, newest 24 always kept (KNOWN_BUGS evidence) |
| Job dirs | `jobs/<id>/` no DB row, or failed/cancelled | 14 days after last update |
| Render cache | `approach2_render_cache` rows | 30 days unused, or dangling `render_uri` (404) |
| Generic orphans | any bucket, unreferenced by any DB table | 48h grace window |

Safety: reference-aware keep-set harvested from all DB tables before each sweep;
`worker/` bundle prefix protected (version purges stay manual); per-sweep delete cap (2000);
every rule isolated. Config knobs: `APPROACH2_GC_*` env vars.

## 3. Entitlements (NOT implemented — design intent only)

The tier table (free 3 / Pro 20 / Founding 100 uploads per 30d, 429 contract,
photo-hash dedupe) from the 2026-12-21 draft remains **design intent, unimplemented**.
The photo-hash cache-key fix (draft §4.1) is likewise **not shipped**; avatar cache
keys still derive from the static avatar id. Revisit before public launch —
stale-body composites can still be served as cache hits after a body change.

## 4. Avatar-change reprocessing (design intent)

Fan-out of `avatar_pose` + garment layer re-renders after a body change
(fan-out cap 2, batching, lazy-on-view for free tier) follows the original
draft §4.3–4.4 and is partially implemented via the existing fanout orchestrator.
Invariants I1–I5 carry over. The "photo-hash versioned cache keys" prerequisite
is still open (see §3).

## 5. Open decisions for J (unchanged)

1. Tier numbers (3/20/100 per 30d) — confirm or adjust.
2. Free-tier lazy-on-view vs small background batch.
3. Photo-hash cache keying ship date (correctness gap until then).

**End of spec.**
