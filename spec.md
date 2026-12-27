# SPEC.md

Operational specifications and hard-won rules for the ai-wardrobe GPU fleet.
Origin: the 2026-12-26/27 GPU overspend incident (~$9 of idle burn, zero render output).

## GPU Cost

Learnings from the incident — each one now structural in `approach2_engine/autoscaler.py`, not just noted:

1. **Unproven guardrails are decorative.** Every kill path (fuse, watchdog, sweep) must be replayed against a simulated worst-case incident state *before* deploy. Code review alone shipped three failed fuses in one night. The pipeline-stall watchdog earned its deploy by killing a synthetic 5-hour idle pod in test.

2. **One exemption defeats the whole ladder.** The "app-open heartbeat" carve-out made every downstream fuse moot — a single innocent exemption (protect pods while the user is active) was the entire breach. Kill-path exemptions must be scoped to *actively working*, never *actively present*. Any new exemption needs an incident-state test of its own.

3. **Bookkeeping lies; the database doesn't.** The autoscaler trusted its in-memory keep-alives and linger clocks — the exact data the failure kept refreshing. Termination authority must read external truth (DB job-row timestamps), never self-reported in-memory state.

4. **Retry loops can be self-sustaining.** A spawn failure that resets its own cooldown is a permanent deadlock by construction. Backoff must use first-failure-wins semantics; only an explicit success clears the cooldown.

5. **Silent burns will not page anyone.** The 5-hour idle pod never triggered an alarm — the human found it by looking. Kill-sweep and watchdog events must be loud and auditable (engine `/health` recent_events), and cost anomalies must surface in the daily audit rather than wait for a human to notice.

6. **(Agent operations) Concurrent GPU testing multiplies cost invisibly.** There is no inherent problem with GPU concurrency driven by real app users — the autoscaler owns that. The failure mode is *AI-agent missions running parallel GPU verification cycles*: three agents each testing renders stacked demand into a 5-pod burst. Mission briefs must serialize GPU-touching verification; one mission's render test must never stack with another's.

### Hard rules (enforced live in the autoscaler)

- **GPU whitelist:** only L40, A40, L4, RTX 4090, RTX 3090, RTX PRO 4500, RTX A6000 may be spawned or kept. Everything else is non-compliant.
- **Hard cost cap:** no pod above $1.00/hr, ever. The compliance kill-sweep terminates violators every reconcile tick — spawned or adopted.
- **A100 is banned** (billed $2.09/hr on the real account, regardless of ladder listing).
- **Pipeline-stall watchdog:** pending jobs + no DB job-row progress anywhere for 15 minutes → terminate ALL pods. Immune to heartbeats, keep-alives, GPU cooldowns, and prewarm status.
- **Blocked-idle fuse:** pending-with-nothing-running for 10 minutes → pods die, app-open heartbeats notwithstanding.
- **Scale-to-zero:** queue empty for 60s → pods gone. Last-pod linger caps at 180s post-job.
- **Hard fuse:** stale heartbeats (120s) → all pods terminate in the same tick.
- **Fleet cap:** 2 pods, hard-limited — no combination of queued work can exceed it.

### Verification standard

Before any new kill path or exemption change deploys, it must pass a replay of the worst-case incident state it exists to prevent (idle pod + fresh heartbeat + cooldown + stale jobs → must die).
