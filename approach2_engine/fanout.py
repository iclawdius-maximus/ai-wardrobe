"""Proactive Garment-Pose Fan-Out Orchestrator (Addendum A).

When an `avatar` job completes:
  - For each ACTIVE non-neutral P1 pose (`three_quarter_turn`, `hand_on_hip`):
    - If the posed twin asset does NOT exist yet, dedup active `avatar_pose` jobs
      per `(avatar_id, pose_id)` and enqueue `avatar_pose` (garment-less; later
      digitizes chain behind or hit the cached pose twins directly).

When a `garment_digitize` job completes:
  - For each ACTIVE non-neutral P1 pose (`three_quarter_turn`, `hand_on_hip`):
    1. If the posed twin asset does NOT exist yet:
       - Dedup active `avatar_pose` jobs per `(avatar_id, pose_id)`
       - Enqueue `avatar_pose` (never enqueue `garment_pose_render` before pose asset exists)
       - Record the garment on the `avatar_pose` chain so `garment_pose_render` fires
         automatically once `avatar_pose` completes.
    2. If the posed twin asset ALREADY exists:
       - Dedup cached pose-scoped layer asset and active `garment_pose_render` jobs
       - Enqueue `garment_pose_render` directly.
  - Concurrency cap: max `FANOUT_MAX_CONCURRENT_PER_SUBJECT` (2) non-interactive
    fan-out jobs in flight (`status='running'` or `status='pending', stage='queued'`)
    per subject. Additional fan-out jobs are queued with `stage='waiting_slot'` and
    promoted FIFO as slots free.
  - Interactive jobs (`avatar`, `garment_digitize`, `outfit_render`, `measure`,
    `vlm_audit`) bypass this cap completely and are never blocked by fan-out jobs.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from approach2_worker.poses import (
    FANOUT_MAX_CONCURRENT_PER_SUBJECT,
    NEUTRAL_POSE_ID,
    STAGE_QUEUED,
    STAGE_WAITING_SLOT,
    get_active_non_neutral_poses,
    get_fanout_pose_ids,
    get_pose_spec,
    is_neutral_pose,
    normalize_pose_id,
)

from .cache_key import (
    compute_avatar_hash,
    compute_avatar_pose_cache_key,
    compute_layer_asset_cache_key,
)
from .storage import Approach2Repository, job_subject_id, subject_id_from_avatar_id

LAYER_ASSET_ENGINE = "track2_vton"

SLOT_DEFAULT_Z_INDEX: Dict[str, int] = {
    "shoes": 5,
    "bottom": 10,
    "legwear": 12,
    "base_layer": 15,
    "inner_top": 20,
    "mid_layer": 25,
    "outerwear": 30,
    "one_piece": 20,
    "accessories": 40,
    "watch": 45,
}

SLOT_FRIENDLY_LABELS: Dict[str, str] = {
    "shoes": "Shoes",
    "bottom": "Bottom",
    "legwear": "Legwear",
    "base_layer": "Base Layer",
    "inner_top": "Top",
    "mid_layer": "Mid Layer",
    "outerwear": "Outerwear",
    "one_piece": "One Piece",
    "accessories": "Accessories",
    "watch": "Watch",
}


def format_job_friendly_title(job: Dict[str, Any]) -> str:
    """Build a concise human-friendly title for the Garment Queue UI."""
    job_type = str(job.get("job_type") or "").strip().lower()
    payload = job.get("payload") if isinstance(job.get("payload"), dict) else {}
    pose_id = str(payload.get("pose_id") or "").strip()
    pose_spec = get_pose_spec(pose_id) if pose_id else None
    pose_label = pose_spec.label if pose_spec else (pose_id.replace("_", " ").title() if pose_id else "")

    garment_name = str(
        payload.get("garment_name")
        or payload.get("name")
        or ""
    ).strip()
    slot = str(payload.get("slot") or "").strip()
    slot_label = SLOT_FRIENDLY_LABELS.get(slot, slot.replace("_", " ").title() if slot else "Garment")
    item_label = garment_name or slot_label

    if job_type == "avatar":
        mode = str(payload.get("mode") or "mode3a").strip()
        return "Avatar twin (Studio)" if mode == "mode3b" else "Avatar twin"
    if job_type == "garment_digitize":
        return f"Digitize · {item_label}"
    if job_type == "avatar_pose":
        return f"Pose twin · {pose_label or 'Alternate'}"
    if job_type == "garment_pose_render":
        if pose_label:
            return f"{item_label} · {pose_label}"
        return f"Pose render · {item_label}"
    if job_type == "outfit_render":
        layers = payload.get("layers") if isinstance(payload.get("layers"), list) else []
        n = len(layers)
        base = f"Outfit render ({n} {'layer' if n == 1 else 'layers'})" if n > 0 else "Outfit render"
        if pose_label and not is_neutral_pose(pose_id):
            return f"{base} · {pose_label}"
        return base
    if job_type == "measure":
        return "Body measurements"
    if job_type == "vlm_audit":
        return "Quality audit"
    if job_type == "watch_plate_segmentation":
        return "Watch cutout"
    if job_type == "watch_render":
        if pose_label:
            return f"Watch preview · {pose_label}"
        return "Watch preview"
    return job_type.replace("_", " ").title() or "Background job"


class PoseFanoutOrchestrator:
    """Coordinates proactive P1 pose fan-out, chaining, dedup, and per-subject concurrency."""

    def __init__(
        self,
        store: Approach2Repository,
        *,
        on_nudge: Optional[Callable[[], None]] = None,
        max_concurrent_per_subject: int = FANOUT_MAX_CONCURRENT_PER_SUBJECT,
    ) -> None:
        self.store = store
        self._on_nudge = on_nudge
        self.max_concurrent_per_subject = max(1, int(max_concurrent_per_subject))

    def _nudge(self) -> None:
        if self._on_nudge is not None:
            try:
                self._on_nudge()
            except Exception:
                pass

    def _enqueue_fanout_job(
        self,
        *,
        subject_id: str,
        job_type: str,
        engine: str,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Enqueue a non-interactive fan-out job respecting the per-subject in-flight cap."""
        in_flight = self.store.count_in_flight_fanout_jobs(subject_id)
        initial_stage = (
            STAGE_QUEUED if in_flight < self.max_concurrent_per_subject else STAGE_WAITING_SLOT
        )
        job = self.store.enqueue_job(
            job_type=job_type,
            engine=engine,
            payload=payload,
            stage=initial_stage,
        )
        if initial_stage == STAGE_QUEUED:
            self._nudge()
        return job

    def promote_waiting_fanout_jobs(self, subject_id: str) -> List[Dict[str, Any]]:
        """Promote FIFO `waiting_slot` fan-out jobs to `queued` up to the per-subject cap."""
        sid = str(subject_id or "").strip()
        if not sid:
            return []
        in_flight = self.store.count_in_flight_fanout_jobs(sid)
        available = self.max_concurrent_per_subject - in_flight
        if available <= 0:
            return []

        waiting = self.store.list_waiting_fanout_jobs(sid)
        promoted: List[Dict[str, Any]] = []
        for job in waiting[:available]:
            updated = self.store.update_job(
                str(job["id"]),
                {"stage": STAGE_QUEUED},
            )
            promoted.append(updated or {**job, "stage": STAGE_QUEUED})
        if promoted:
            self._nudge()
        return promoted

    def ensure_avatar_pose(
        self,
        *,
        avatar_id: str,
        pose_id: str,
        subject_id: Optional[str] = None,
        chained_garment: Optional[Dict[str, Any]] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Idempotently check cache / active job, or enqueue `avatar_pose` for `(avatar_id, pose_id)`."""
        clean_pose = normalize_pose_id(pose_id)
        spec = get_pose_spec(clean_pose)
        if spec is None:
            raise ValueError(f"Unsupported pose_id: {pose_id!r}")

        aid = str(avatar_id or "").strip()
        sid = str(subject_id or "").strip() or subject_id_from_avatar_id(aid) or ""

        if spec.is_neutral:
            neutral_uri = self.store.resolve_avatar_uri(aid)
            return {
                "status": "complete" if neutral_uri else "missing",
                "pose_id": NEUTRAL_POSE_ID,
                "cache_hit": True,
                "image_uri": neutral_uri,
                "job": None,
            }

        # 1. Cached pose twin hit -> skip job entirely
        cached = self.store.get_cached_avatar_pose(aid, clean_pose)
        if cached and cached.get("render_uri"):
            return {
                "status": "complete",
                "pose_id": clean_pose,
                "cache_hit": True,
                "image_uri": str(cached["render_uri"]),
                "job": None,
            }

        # 2. Active (pending/running) `avatar_pose` job dedup
        active_job = self.store.find_active_pose_job(aid, clean_pose)
        if active_job is not None:
            if chained_garment:
                payload = dict(active_job.get("payload") or {})
                chained = list(payload.get("chained_garments") or [])
                gid = str(chained_garment.get("garment_id") or "")
                if gid and not any(str(c.get("garment_id") or "") == gid for c in chained):
                    chained.append(chained_garment)
                    payload["chained_garments"] = chained
                    self.store.update_job(str(active_job["id"]), {"payload": payload})
            return {
                "status": str(active_job.get("status") or "pending"),
                "pose_id": clean_pose,
                "cache_hit": False,
                "deduped": True,
                "image_uri": None,
                "job": active_job,
            }

        # 3. Resolve canonical neutral avatar URI before enqueuing
        neutral_uri = self.store.resolve_avatar_uri(aid)
        if not neutral_uri:
            return {
                "status": "missing_avatar",
                "pose_id": clean_pose,
                "cache_hit": False,
                "image_uri": None,
                "job": None,
            }

        payload: Dict[str, Any] = {
            "avatar_id": aid,
            "subject_id": sid,
            "avatar_uri": neutral_uri,
            "pose_id": clean_pose,
            "pose_label": spec.label,
            "seed": int(seed),
            "fanout": True,
            "chained_garments": [chained_garment] if chained_garment else [],
        }
        job = self._enqueue_fanout_job(
            subject_id=sid,
            job_type="avatar_pose",
            engine="track1_qwen",
            payload=payload,
        )
        return {
            "status": str(job.get("status") or "pending"),
            "pose_id": clean_pose,
            "cache_hit": False,
            "deduped": False,
            "image_uri": None,
            "job": job,
        }

    def _enqueue_garment_pose_render(
        self,
        *,
        subject_id: str,
        avatar_id: str,
        pose_id: str,
        pose_avatar_uri: str,
        garment_spec: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Enqueue `garment_pose_render` only when pose asset exists and layer is not cached/in-flight."""
        clean_pose = normalize_pose_id(pose_id)
        if is_neutral_pose(clean_pose) or not pose_avatar_uri:
            return None

        garment_id = str(garment_spec.get("garment_id") or "").strip()
        if not garment_id:
            return None

        slot = str(garment_spec.get("slot") or "inner_top").strip()
        z_index = int(garment_spec.get("z_index") or SLOT_DEFAULT_Z_INDEX.get(slot, 20))
        layer_key = compute_layer_asset_cache_key(
            avatar_id=avatar_id,
            garment_id=garment_id,
            z_index=z_index,
            pose_id=clean_pose,
        )
        # Skip if pose-scoped RGBA layer asset is already cached
        cached_layer = self.store.get_cached_render(layer_key, engine=LAYER_ASSET_ENGINE)
        if cached_layer and cached_layer.get("render_uri"):
            return None

        # Dedup against active `garment_pose_render` jobs for (avatar_id, garment_id, pose_id)
        existing = self.store.find_active_garment_pose_job(avatar_id, garment_id, clean_pose)
        if existing is not None:
            return None

        pose_spec = get_pose_spec(clean_pose)
        payload: Dict[str, Any] = {
            "avatar_id": avatar_id,
            "subject_id": subject_id,
            "pose_id": clean_pose,
            "pose_label": pose_spec.label if pose_spec else clean_pose,
            "pose_avatar_uri": pose_avatar_uri,
            "garment_id": garment_id,
            "garment_name": str(garment_spec.get("name") or garment_id),
            "slot": slot,
            "z_index": z_index,
            "size": str(garment_spec.get("size") or "M"),
            "image_uri": str(garment_spec.get("image_uri") or ""),
            "garment_photo_type": str(garment_spec.get("garment_photo_type") or "flat-lay"),
            "garment_source_image_uri": str(
                garment_spec.get("garment_source_image_uri")
                or garment_spec.get("image_uri")
                or ""
            ),
            "layer_cache_key": layer_key,
            "engine": LAYER_ASSET_ENGINE,
            "fanout": True,
        }
        return self._enqueue_fanout_job(
            subject_id=subject_id,
            job_type="garment_pose_render",
            engine=LAYER_ASSET_ENGINE,
            payload=payload,
        )

    def _build_garment_spec_from_digitize_job(
        self,
        job: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        payload = job.get("payload") if isinstance(job.get("payload"), dict) else {}
        result = job.get("result") if isinstance(job.get("result"), dict) else {}
        garment_id = str(payload.get("garment_id") or "").strip()
        if not garment_id:
            return None

        stored = self.store.get_garment(garment_id) or {}
        slot = str(payload.get("slot") or stored.get("slot") or "inner_top").strip()
        z_index = int(payload.get("z_index") or SLOT_DEFAULT_Z_INDEX.get(slot, 20))
        cutout_uri = (
            str(job.get("render_uri") or "").strip()
            or str(result.get("cutout_uri") or "").strip()
            or str(stored.get("cutout_uri") or "").strip()
            or str(payload.get("image_url") or "").strip()
        )
        original_uri = (
            str(result.get("original_image_uri") or "").strip()
            or str(payload.get("image_url") or "").strip()
            or cutout_uri
        )
        photo_type = str(
            result.get("garment_photo_type")
            or payload.get("source")
            or "flat-lay"
        ).strip()
        return {
            "garment_id": garment_id,
            "name": str(payload.get("name") or stored.get("name") or garment_id),
            "slot": slot,
            "z_index": z_index,
            "size": str(payload.get("size_label") or payload.get("size") or stored.get("size_label") or "M"),
            "image_uri": cutout_uri,
            "garment_photo_type": photo_type,
            "garment_source_image_uri": original_uri,
        }

    def on_garment_digitize_complete(self, job: Dict[str, Any]) -> Dict[str, Any]:
        """Trigger proactive P1 pose fan-out upon `garment_digitize` reaching `usable` or `complete`."""
        status = str(job.get("status") or "").strip().lower()
        stage = str(job.get("stage") or "").strip().lower()
        if job.get("job_type") != "garment_digitize" or (status != "complete" and stage != "usable"):
            return {"enqueued": [], "chained": [], "skipped": []}

        result = dict(job.get("result") or {})
        if result.get("fanout_dispatched"):
            return {"enqueued": [], "chained": [], "skipped": ["already_dispatched"]}

        payload = job.get("payload") if isinstance(job.get("payload"), dict) else {}
        garment_spec = self._build_garment_spec_from_digitize_job(job)
        if garment_spec is None:
            return {"enqueued": [], "chained": [], "skipped": ["missing_garment"]}

        subject_id = job_subject_id(job) or ""
        avatar_id = str(payload.get("avatar_id") or "").strip()
        if not avatar_id and subject_id:
            subj = self.store.get_subject(subject_id) or {}
            avatar_id = str(subj.get("avatar_id") or "").strip()
        if not subject_id and avatar_id:
            subject_id = subject_id_from_avatar_id(avatar_id) or ""

        if not avatar_id or not self.store.resolve_avatar_uri(avatar_id):
            return {"enqueued": [], "chained": [], "skipped": ["missing_avatar"]}

        enqueued: List[Dict[str, Any]] = []
        chained: List[str] = []
        skipped: List[str] = []

        # Iterate strictly over ACTIVE non-neutral P1 fan-out poses (neutral_standing and P2 poses NEVER auto-fan-out)
        fanout_pose_ids = set(get_fanout_pose_ids())
        for pose in (p for p in get_active_non_neutral_poses() if p.pose_id in fanout_pose_ids):
            layer_key = compute_layer_asset_cache_key(
                avatar_id=avatar_id,
                garment_id=garment_spec["garment_id"],
                z_index=int(garment_spec["z_index"]),
                pose_id=pose.pose_id,
            )
            cached_layer = self.store.get_cached_render(layer_key, engine=LAYER_ASSET_ENGINE)
            if cached_layer and cached_layer.get("render_uri"):
                skipped.append(f"{pose.pose_id}:layer_cached")
                continue

            cached_pose = self.store.get_cached_avatar_pose(avatar_id, pose.pose_id)
            if cached_pose and cached_pose.get("render_uri"):
                # Pose asset already exists -> enqueue `garment_pose_render` directly
                render_job = self._enqueue_garment_pose_render(
                    subject_id=subject_id,
                    avatar_id=avatar_id,
                    pose_id=pose.pose_id,
                    pose_avatar_uri=str(cached_pose["render_uri"]),
                    garment_spec=garment_spec,
                )
                if render_job is not None:
                    enqueued.append(render_job)
                else:
                    skipped.append(f"{pose.pose_id}:render_deduped")
            else:
                # Pose asset does NOT exist yet -> enqueue/dedup `avatar_pose` ONLY
                # (`garment_pose_render` will chain automatically when `avatar_pose` finishes)
                pose_res = self.ensure_avatar_pose(
                    avatar_id=avatar_id,
                    pose_id=pose.pose_id,
                    subject_id=subject_id,
                    chained_garment=garment_spec,
                )
                if pose_res.get("job") is not None and not pose_res.get("deduped"):
                    enqueued.append(pose_res["job"])
                chained.append(pose.pose_id)

        result["fanout_dispatched"] = True
        self.store.update_job(str(job["id"]), {"result": result})
        return {"enqueued": enqueued, "chained": chained, "skipped": skipped}

    def on_avatar_complete(self, job: Dict[str, Any]) -> Dict[str, Any]:
        """Trigger proactive P1 pose-twin generation when an `avatar` job completes."""
        status = str(job.get("status") or "").strip().lower()
        if job.get("job_type") != "avatar" or status != "complete":
            return {"enqueued": [], "skipped": []}

        result = dict(job.get("result") or {})
        if result.get("pose_fanout_dispatched"):
            return {"enqueued": [], "skipped": ["already_dispatched"]}

        payload = job.get("payload") if isinstance(job.get("payload"), dict) else {}
        subject_id = job_subject_id(job) or ""
        avatar_id = str(payload.get("avatar_id") or result.get("avatar_id") or "").strip()
        if not avatar_id and subject_id:
            subj = self.store.get_subject(subject_id) or {}
            avatar_id = str(subj.get("avatar_id") or "").strip()
        if not subject_id and avatar_id:
            subject_id = subject_id_from_avatar_id(avatar_id) or ""

        if not avatar_id or not self.store.resolve_avatar_uri(avatar_id):
            return {"enqueued": [], "skipped": ["missing_avatar"]}

        enqueued: List[Dict[str, Any]] = []
        skipped: List[str] = []

        # Iterate strictly over ACTIVE non-neutral P1 fan-out poses (neutral_standing and P2 poses NEVER auto-fan-out).
        # Garment-less: only enqueue `avatar_pose` twin jobs; later digitizes chain behind them.
        fanout_pose_ids = set(get_fanout_pose_ids())
        for pose in (p for p in get_active_non_neutral_poses() if p.pose_id in fanout_pose_ids):
            cached_pose = self.store.get_cached_avatar_pose(avatar_id, pose.pose_id)
            if cached_pose and cached_pose.get("render_uri"):
                skipped.append(f"{pose.pose_id}:pose_cached")
                continue

            pose_res = self.ensure_avatar_pose(
                avatar_id=avatar_id,
                pose_id=pose.pose_id,
                subject_id=subject_id,
                chained_garment=None,
            )
            if pose_res.get("job") is not None and not pose_res.get("deduped"):
                enqueued.append(pose_res["job"])
            elif pose_res.get("deduped"):
                skipped.append(f"{pose.pose_id}:pose_deduped")
            elif pose_res.get("cache_hit"):
                skipped.append(f"{pose.pose_id}:pose_cached")
            else:
                skipped.append(f"{pose.pose_id}:{pose_res.get('status') or 'skipped'}")

        result["pose_fanout_dispatched"] = True
        self.store.update_job(str(job["id"]), {"result": result})
        return {"enqueued": enqueued, "skipped": skipped}

    def on_avatar_pose_finished(self, job: Dict[str, Any]) -> Dict[str, Any]:
        """Chain waiting `garment_pose_render` jobs once `avatar_pose` completes, and free slot."""
        if job.get("job_type") != "avatar_pose":
            return {"enqueued": [], "promoted": []}

        status = str(job.get("status") or "").strip().lower()
        if status not in ("complete", "failed"):
            return {"enqueued": [], "promoted": []}

        payload = job.get("payload") if isinstance(job.get("payload"), dict) else {}
        result = dict(job.get("result") or {})
        avatar_id = str(payload.get("avatar_id") or "").strip()
        subject_id = job_subject_id(job) or ""
        pose_id = normalize_pose_id(payload.get("pose_id"))

        enqueued: List[Dict[str, Any]] = []
        if status == "complete" and not is_neutral_pose(pose_id) and not result.get("chain_dispatched"):
            pose_uri = (
                str(job.get("render_uri") or "").strip()
                or str(result.get("pose_uri") or "").strip()
            )
            if pose_uri and avatar_id:
                # Ensure pose cache entry exists so subsequent checks hit immediately
                pose_cache_key = compute_avatar_pose_cache_key(avatar_id, pose_id)
                if not self.store.get_cached_render(pose_cache_key, engine="track1_qwen"):
                    avatar_hash = compute_avatar_hash(avatar_id)
                    qa_meta = dict(job.get("inter_pass_qa") or {})
                    self.store.save_cached_render(
                        cache_key=pose_cache_key,
                        outfit_id=f"pose:{avatar_hash}:{pose_id}",
                        engine="track1_qwen",
                        render_uri=pose_uri,
                        inter_pass_qa={
                            **qa_meta,
                            "asset_kind": "avatar_pose",
                            "avatar_id": avatar_id,
                            "avatar_hash": avatar_hash,
                            "subject_id": subject_id,
                            "pose_id": pose_id,
                        },
                    )

                chained_garments = list(payload.get("chained_garments") or [])
                for g_spec in chained_garments:
                    if not isinstance(g_spec, dict):
                        continue
                    rjob = self._enqueue_garment_pose_render(
                        subject_id=subject_id,
                        avatar_id=avatar_id,
                        pose_id=pose_id,
                        pose_avatar_uri=pose_uri,
                        garment_spec=g_spec,
                    )
                    if rjob is not None:
                        enqueued.append(rjob)

            result["chain_dispatched"] = True
            self.store.update_job(str(job["id"]), {"result": result})

        # Whether `avatar_pose` succeeded or failed, a fan-out slot is now free;
        # promote any waiting jobs (a failed pose never blocks the user).
        promoted = self.promote_waiting_fanout_jobs(subject_id)
        return {"enqueued": enqueued, "promoted": promoted}

    def on_job_observed(self, job: Dict[str, Any]) -> Dict[str, Any]:
        """Idempotent hook called when a job reaches `usable` or a terminal state."""
        if not isinstance(job, dict):
            return {}
        jt = str(job.get("job_type") or "").strip().lower()
        status = str(job.get("status") or "").strip().lower()
        stage = str(job.get("stage") or "").strip().lower()
        if jt == "avatar" and status == "complete":
            return self.on_avatar_complete(job)
        if jt == "garment_digitize" and (status == "complete" or stage == "usable"):
            return self.on_garment_digitize_complete(job)
        if jt == "avatar_pose" and status in ("complete", "failed"):
            return self.on_avatar_pose_finished(job)
        if jt == "garment_pose_render" and status in ("complete", "failed"):
            sid = job_subject_id(job) or ""
            return {"promoted": self.promote_waiting_fanout_jobs(sid)}
        return {}

    def reconcile_subject(self, subject_id: str) -> Dict[str, Any]:
        """Idempotently advance all completed/usable chains and promote waiting fan-out slots for a subject."""
        sid = str(subject_id or "").strip()
        if not sid:
            return {"advanced": 0, "promoted": 0}
        jobs = self.store.list_jobs_for_subject(sid, limit=100)
        advanced = 0
        # Process oldest-first so chains advance in deterministic order
        for job in reversed(jobs):
            jt = str(job.get("job_type") or "")
            st = str(job.get("status") or "")
            stg = str(job.get("stage") or "")
            res = job.get("result") if isinstance(job.get("result"), dict) else {}
            if jt == "avatar" and st == "complete" and not res.get("pose_fanout_dispatched"):
                out = self.on_avatar_complete(job)
                if out.get("skipped") != ["missing_avatar"]:
                    advanced += 1
            elif jt == "avatar_pose" and st in ("complete", "failed") and not res.get("chain_dispatched"):
                self.on_avatar_pose_finished(job)
                advanced += 1
            elif (
                jt == "garment_digitize"
                and (st == "complete" or stg == "usable")
                and not res.get("fanout_dispatched")
            ):
                self.on_garment_digitize_complete(job)
                advanced += 1
        backfilled = self._backfill_missing_garment_pose_renders(sid)
        promoted = self.promote_waiting_fanout_jobs(sid)
        return {"advanced": advanced, "promoted": len(promoted), "backfilled": backfilled}

    def _backfill_missing_garment_pose_renders(self, subject_id: str) -> int:
        """Self-heal (incident 2026-12-24): pose twins can complete with stale or empty
        `chained_garments` (subject purge re-pointing, digitize racing its own avatar_pose
        chain), leaving a completed pose twin with ZERO pose-scoped garment layers —
        Mirror then shows a posed but unclothed body. This re-chains `garment_pose_render`
        for the subject's CURRENT completed digitize jobs on each cached non-neutral pose.

        Idempotent: `_enqueue_garment_pose_render` skips already-cached layers and dedups
        against active jobs, so each (garment, pose) renders exactly once — safe to run on
        every reconcile (subject purge reconciliation, autoscaler tick, worker nudge).
        """
        sid = str(subject_id or "").strip()
        if not sid:
            return 0
        jobs = self.store.list_jobs_for_subject(sid, limit=100)
        # list_jobs_for_subject is newest-first; keep the NEWEST usable digitize per garment
        latest_digitize_by_garment: Dict[str, Dict[str, Any]] = {}
        avatar_ids: List[str] = []
        for job in jobs:
            if str(job.get("job_type") or "") != "garment_digitize":
                continue
            if (
                str(job.get("status") or "").strip().lower() not in ("complete", "usable")
                and str(job.get("stage") or "").strip().lower() != "usable"
            ):
                continue
            payload = job.get("payload") if isinstance(job.get("payload"), dict) else {}
            gid = str(payload.get("garment_id") or "").strip()
            if not gid or gid in latest_digitize_by_garment:
                continue
            latest_digitize_by_garment[gid] = job
            aid = str(payload.get("avatar_id") or "").strip()
            if aid and aid not in avatar_ids:
                avatar_ids.append(aid)
        if not latest_digitize_by_garment or not avatar_ids:
            return 0
        enqueued = 0
        fanout_pose_ids = set(get_fanout_pose_ids())
        for avatar_id in avatar_ids:
            for pose in (p for p in get_active_non_neutral_poses() if p.pose_id in fanout_pose_ids):
                cached_pose = self.store.get_cached_avatar_pose(avatar_id, pose.pose_id)
                if not (cached_pose and cached_pose.get("render_uri")):
                    continue
                for dig in latest_digitize_by_garment.values():
                    spec = self._build_garment_spec_from_digitize_job(dig)
                    if spec is None:
                        continue
                    # Closet gate (v2.5, corrects 2026-12-24 over-enqueue): only garments
                    # that still own a cached NEUTRAL layer for this avatar are live
                    # closet members. Purged/test garments (digitize rows without a
                    # cached neutral layer) are skipped — re-rendering them would waste
                    # GPU on layers nothing can ever display. NOTE: the gate lives ONLY
                    # in this backfill path, NOT in `_enqueue_garment_pose_render`,
                    # because the digitize-advance chain can fire before a garment's
                    # neutral layer row lands (`usable` stage trigger).
                    neutral_ck = compute_layer_asset_cache_key(
                        avatar_id=avatar_id,
                        garment_id=str(spec.get("garment_id") or ""),
                        z_index=int(spec.get("z_index") or 0),
                        pose_id=NEUTRAL_POSE_ID,
                    )
                    if not self.store.get_cached_render(neutral_ck, engine=LAYER_ASSET_ENGINE):
                        continue
                    rjob = self._enqueue_garment_pose_render(
                        subject_id=sid,
                        avatar_id=avatar_id,
                        pose_id=pose.pose_id,
                        pose_avatar_uri=str(cached_pose["render_uri"]),
                        garment_spec=spec,
                    )
                    if rjob is not None:
                        enqueued += 1
        if enqueued:
            self._nudge()
        return enqueued
