"""Approach 2 Stateless FastAPI Engine Server — 7 Outfit-First Endpoints (V2 §5A).

Endpoints implemented exactly per docs/APPROACH-2-RECOMMENDATION-V2.md §5A:
  1. POST /v2/measure
  2. POST /v2/avatar
  3. POST /v2/garments/digitize
  4. POST /v2/outfits
  5. POST /v2/outfits/{outfit_id}/render
  6. GET  /v2/jobs/{job_id}
  7. GET  /v2/outfits/{outfit_id}
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import asyncio
import time
import uuid
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from approach2_worker.poses import (
    NEUTRAL_POSE_ID,
    get_active_poses,
    get_pose_spec,
    is_neutral_pose,
    normalize_pose_id,
    pose_avatar_storage_path,
)

from .autoscaler import RunPodAutoscaler
from .cache_key import build_compiled_plan, compute_avatar_hash, compute_outfit_cache_key
from .storage_gc import StorageGC
from .config import EngineConfig, load_engine_config
from .fanout import (
    PoseFanoutOrchestrator,
    SLOT_DEFAULT_Z_INDEX,
    format_job_friendly_title,
)
from .fit_engine import evaluate_stacked_fit
from .models import (
    AvatarLayerAsset,
    AvatarLayersResponse,
    AvatarPoseEnqueueResponse,
    AvatarPoseItem,
    AvatarPosesResponse,
    AvatarRequest,
    BodyMeasurementProfile,
    CanonicalPhotoTwin,
    FanoutReconcileRequest,
    FanoutReconcileResponse,
    GarmentDigitalTwin,
    GarmentDigitizeAdmission,
    GarmentDigitizeRequest,
    JobStatusResponse,
    MeasureRequest,
    OutfitCreateRequest,
    OutfitRenderRequest,
    OutfitRenderResponse,
    OutfitSpecResponse,
    PoseCatalogItem,
    PoseCatalogResponse,
    PrewarmRequest,
    StackedFitReportResponse,
    SubjectJobItem,
    SubjectJobsResponse,
    PlateSegmentationAdmission,
    PlateSegmentationRequest,
    HeadRenderAdmission,
    HeadRenderRequest,
    WatchPlateSegmentationAdmission,
    WatchPlateSegmentationRequest,
    WatchRenderAdmission,
    WatchRenderRequest,
)
from .photogrammetry import solve_body_measurements
from .storage import Approach2Repository, job_subject_id, subject_id_from_avatar_id

# Standard credit card width = 8.56 cm (ISO/IEC 7810 ID-1) for Tier 2 flat-lay scaling
REFERENCE_CARD_WIDTH_CM: float = 8.56

_MODEL_PHOTO_ALIASES = frozenset({"model", "worn", "on-model", "on_model", "person"})


def compute_digitize_stage_estimates(*, warm_pod: bool, normalize_flatlay: bool) -> Dict[str, int]:
    """Server-supplied median stage durations (seconds) for weighted honest progress (Spec §3-4)."""
    return {
        "upload_ack": 0,
        "pod_boot": 0 if warm_pod else 90,
        "cutout": 20 if warm_pod else 30,
        "measure": 15,
        "normalize": 20 if normalize_flatlay else 0,
        "enrich": 3,
    }


def compute_avatar_stage_estimates(*, warm_pod: bool, mode: str = "mode3a") -> Dict[str, int]:
    """Server-supplied median stage durations (seconds) for S2 avatar build progress (Spec §4)."""
    return {
        "upload_ack": 0,
        "pod_boot": 0 if warm_pod else 90,
        "cutout": 18 if warm_pod else 25,
        "measure": 12,
        "normalize": 25 if mode == "mode3b" else 0,
        "enrich": 3,
    }


def _normalize_garment_photo_type(raw: Any) -> str:
    val = str(raw or "").strip().lower()
    if val in _MODEL_PHOTO_ALIASES:
        return "model"
    return "flat-lay"

# Tier 3 category prior specs (cm) when neither size chart nor flat-lay measurements exist
CATEGORY_PRIOR_SPECS_CM: Dict[str, Dict[str, float]] = {
    "shoes": {"foot_length_cm": 27.0},
    "bottom": {"waist_cm": 84.0, "hip_cm": 102.0, "inseam_cm": 76.0, "rise_cm": 27.5},
    "legwear": {"waist_cm": 72.0, "hip_cm": 92.0, "inseam_cm": 74.0, "rise_cm": 25.0},
    "base_layer": {"chest_cm": 88.0, "waist_cm": 74.0, "body_length_cm": 58.0, "loft_mm": 0.5},
    "inner_top": {"chest_cm": 104.0, "waist_cm": 100.0, "shoulder_cm": 45.5, "sleeve_cm": 22.5, "body_length_cm": 70.0},
    "mid_layer": {"chest_cm": 116.0, "waist_cm": 110.0, "shoulder_cm": 50.0, "sleeve_cm": 64.0, "body_length_cm": 72.0},
    "outerwear": {"chest_cm": 118.0, "waist_cm": 112.0, "shoulder_cm": 50.0, "sleeve_cm": 65.0, "body_length_cm": 74.0},
    "one_piece": {"chest_cm": 98.0, "waist_cm": 84.0, "hip_cm": 104.0, "body_length_cm": 115.0},
    "accessories": {},
    "watch": {},
}


def create_app(config: EngineConfig | None = None, repo: Approach2Repository | None = None) -> FastAPI:
    cfg = config or load_engine_config()
    store = repo or Approach2Repository(
        supabase_url=cfg.supabase_url,
        service_role_key=cfg.supabase_service_key,
        r2_account_id=cfg.r2_account_id,
        r2_access_key_id=cfg.r2_access_key_id,
        r2_secret_access_key=cfg.r2_secret_access_key,
        r2_bucket=cfg.r2_bucket,
    )

    autoscaler = RunPodAutoscaler(cfg=cfg, store=store)
    fanout = PoseFanoutOrchestrator(store=store, on_nudge=autoscaler.nudge)
    autoscaler.set_reconcile_callback(fanout.reconcile_subject)
    gc = StorageGC(
        cfg.supabase_url,
        cfg.supabase_service_key,
        pod_log_retention_days=cfg.gc_pod_log_retention_days,
        terminal_job_retention_days=cfg.gc_terminal_job_retention_days,
        terminal_job_retention_sec=cfg.gc_terminal_job_retention_sec,
        orphan_grace_sec=cfg.gc_orphan_grace_sec,
        render_cache_ttl_days=cfg.gc_render_cache_ttl_days,
        max_deletes_per_sweep=cfg.gc_max_deletes_per_sweep,
        r2_client=store.r2,
    )
    gc_task: Optional[asyncio.Task] = None

    async def _gc_loop() -> None:
        """Weekly storage GC. First pass is dry_run (report-only), subsequent
        passes enforce. Cadence: cfg.gc_interval_sec (default 7d)."""
        first = True
        while True:
            try:
                if cfg.gc_enabled:
                    gc.sweep(dry_run=first)  # first pass observes, later passes enforce
                    first = False
            except Exception as exc:  # noqa: BLE001 — GC must never take the engine down
                print(f"[storage-gc] loop error: {exc}", flush=True)
            await asyncio.sleep(cfg.gc_interval_sec)

    async def _job_cleanup_loop() -> None:
        """J directive 2026-12-24: terminal job rows leave the DB shortly after
        completion. Enforcing sweep of terminal job rows every
        gc_terminal_job_sweep_sec (default 300s)."""
        while True:
            try:
                gc.sweep(dry_run=False)
            except Exception as _exc:
                pass
            await asyncio.sleep(max(60, int(cfg.gc_terminal_job_sweep_sec)))

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        nonlocal gc_task
        autoscaler.start()
        job_cleanup_task: Optional[asyncio.Task] = None
        if cfg.gc_enabled:
            gc_task = asyncio.get_event_loop().create_task(_gc_loop())
            job_cleanup_task = asyncio.get_event_loop().create_task(_job_cleanup_loop())
        try:
            yield
        finally:
            if gc_task is not None:
                gc_task.cancel()
            if job_cleanup_task is not None:
                job_cleanup_task.cancel()
            await autoscaler.stop()

    app = FastAPI(
        title="Approach 2 Outfit-First Engine Server",
        version="2.0.0-phase1",
        description="Stateless CPU orchestrator + Stacked Fit Engine + Supabase job router + RunPod autoscaler (V2 §5A).",
        lifespan=lifespan,
    )
    app.state.autoscaler = autoscaler
    app.state.fanout = fanout
    app.state.store = store
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "ok": True,
            "engine_version": cfg.engine_version,
            "supabase_connected": store.use_supabase,
            "r2_connected": store.r2_connected,
            "r2_bucket": cfg.r2_bucket,
            "gc_enabled": cfg.gc_enabled,
            "gc_interval_sec": cfg.gc_interval_sec,
            "vlm_provider": cfg.vlm_provider,
            "autoscaler": autoscaler.status_snapshot(),
        }

    # 0) POST /v2/prewarm & POST /v2/prewarm/release - always-warm pod keep-alive (Spec §2)
    @app.post("/v2/gc/run")
    def gc_run(dry_run: bool = True) -> Dict[str, Any]:
        """Manual on-demand sweep (J ops). Default dry_run=true — set ?dry_run=false to enforce."""
        report = gc.sweep(dry_run=dry_run)
        return report

    @app.post("/v2/prewarm")
    def post_prewarm(req: Optional[PrewarmRequest] = None) -> Dict[str, Any]:
        """Spawn a warm 4090 worker immediately (if none live) and refresh the
        foreground keep-alive heartbeat grant (protects max 1 warm pod while <=120s
        — J 2026-12-07 hard fuse: freshness IS the kill deadline)."""
        return autoscaler.request_prewarm(
            gpu_id=req.gpu_id if req is not None else None,
            subject_id=req.subject_id if req is not None else None,
        )

    @app.post("/v2/prewarm/release")
    def post_prewarm_release(req: Optional[PrewarmRequest] = None) -> Dict[str, Any]:
        """Withdraw keep-alive protection immediately on AppState -> background.
        Never spawns a pod; tracked pods fall back to the normal 60s idle countdown."""
        return autoscaler.release_prewarm(
            subject_id=req.subject_id if req is not None else None,
        )

    # 0b) POST /v2/fanout/reconcile - eager fan-out dispatch hook (B1 / Spec §1)
    @app.post("/v2/fanout/reconcile", response_model=FanoutReconcileResponse)
    def post_fanout_reconcile(
        req: Optional[FanoutReconcileRequest] = None,
    ) -> FanoutReconcileResponse:
        """Worker/engine hook to eagerly advance pose fan-out chains within seconds of
        digitize/avatar_pose completion without waiting for any client to poll GET /v2/jobs."""
        sid = (req.subject_id or "").strip() if req is not None and req.subject_id else ""
        jid = (req.job_id or "").strip() if req is not None and req.job_id else ""
        advanced = 0
        promoted = 0
        reconciled: List[str] = []

        if jid:
            job = store.get_job(jid)
            if job is not None:
                obs = fanout.on_job_observed(job) or {}
                if obs.get("enqueued"):
                    advanced += 1
                if obs.get("promoted"):
                    promoted += len(obs["promoted"])
                if not sid:
                    sid = job_subject_id(job) or ""

        if sid:
            res = fanout.reconcile_subject(sid)
            advanced += int(res.get("advanced") or 0)
            promoted += int(res.get("promoted") or 0)
            reconciled.append(sid)
        elif not jid:
            sids = store.list_subjects_needing_reconcile(limit=25)
            for subj in sids:
                res = fanout.reconcile_subject(subj)
                advanced += int(res.get("advanced") or 0)
                promoted += int(res.get("promoted") or 0)
                reconciled.append(subj)

        if advanced > 0 or promoted > 0:
            autoscaler.nudge()

        return FanoutReconcileResponse(
            ok=True,
            subject_id=sid or None,
            advanced=advanced,
            promoted=promoted,
            reconciled_subjects=reconciled,
        )

    # 1) POST /v2/measure
    @app.post("/v2/measure", response_model=BodyMeasurementProfile)
    def post_measure(req: MeasureRequest) -> BodyMeasurementProfile:
        cm_prof, in_prof, px_per_cm, mode, qa_flags = solve_body_measurements(
            height_in=req.calibration.height_in,
            waist_in=req.calibration.waist_in,
            chest_in=req.calibration.chest_in,
            silhouette_widths_px=req.silhouette_widths_px,
            side_depths_px=req.side_depths_px,
            body_height_px=req.body_height_px,
        )

        job_id = None
        if req.enqueue_colab_perception or (req.images and not req.silhouette_widths_px):
            job = store.enqueue_job(
                job_type="measure",
                payload={
                    "subject_id": req.subject_id,
                    "images": [i.model_dump() for i in req.images],
                    "calibration": req.calibration.model_dump(),
                },
            )
            job_id = str(job["id"])
            autoscaler.nudge()

        store.save_subject(
            req.subject_id,
            {
                "mode": mode,
                "measurements_cm": cm_prof,
                "measurements_in": in_prof,
                "px_per_cm": px_per_cm,
                "qa_flags": qa_flags,
            },
        )
        return BodyMeasurementProfile(
            subject_id=req.subject_id,
            mode=mode,  # type: ignore[arg-type]
            measurements_cm=cm_prof,
            measurements_in=in_prof,
            px_per_cm=px_per_cm,
            qa_flags=qa_flags,
            method="ramanujan-ansur2-tape",
            job_id=job_id,
        )

    # 2) POST /v2/avatar
    @app.post("/v2/avatar", response_model=CanonicalPhotoTwin)
    def post_avatar(req: AvatarRequest) -> CanonicalPhotoTwin:
        subject = store.get_subject(req.subject_id) or {}
        avatar_id = f"av_{req.subject_id}_{req.mode}"
        stage_estimates = compute_avatar_stage_estimates(
            warm_pod=autoscaler.has_warm_pod(),
            mode=req.mode,
        )
        estimated_sec = sum(stage_estimates.values())
        job = store.enqueue_job(
            job_type="avatar",
            engine="track1_qwen" if req.mode == "mode3b" else "perception",
            payload={
                "avatar_id": avatar_id,
                "subject_id": req.subject_id,
                "front_image_url": req.front_image_url,
                "mode": req.mode,
                "stage_estimates": stage_estimates,
                "enhance_photo": req.enhance_photo,
                "polish_experiment": req.polish_experiment,
                "ref_b_image_url": req.ref_b_image_url,
                "polish_prompt_override": req.polish_prompt_override,
                "polish_negative_override": req.polish_negative_override,
                "quant_mode": req.quant_mode,
                "polish_backend": req.polish_backend,
                "skip_l2_gates": req.skip_l2_gates,
            },
            result={
                "stage_estimates": stage_estimates,
                "estimated_sec": estimated_sec,
                "stage_history": [],
            },
        )
        autoscaler.nudge()
        method = "mode3b-qwen-edit-2511" if req.mode == "mode3b" else "mode3a-real-matte"
        store.save_subject(
            req.subject_id,
            {
                **subject,
                "avatar_id": avatar_id,
                "avatar_preview_uri": req.front_image_url,
                "avatar_mode": req.mode,
            },
        )
        return CanonicalPhotoTwin(
            avatar_id=avatar_id,
            subject_id=req.subject_id,
            mode=req.mode,
            preview_uri=req.front_image_url,
            measurements_cm=subject.get("measurements_cm") or {},
            px_per_cm=subject.get("px_per_cm"),
            method=method,
            job_id=str(job["id"]),
            estimated_sec=estimated_sec,
            stage_estimates=stage_estimates,
        )

    # 3) POST /v2/garments/digitize (B2 Async Admission — Spec §1 & §5)
    @app.post("/v2/garments/digitize", response_model=GarmentDigitizeAdmission)
    def post_garments_digitize(req: GarmentDigitizeRequest) -> GarmentDigitizeAdmission:
        garment_id = req.garment_id or f"g_{uuid.uuid4().hex[:8]}"
        if req.specs_cm:
            specs = {k: float(v) for k, v in req.specs_cm.items()}
            tier = 1
            conf = 0.95
        elif req.reference_card_px and req.reference_card_px > 5 and req.garment_flat_px:
            # Tier 2: Flat-lay + ISO ID-1 credit card reference scaling on Engine CPU
            px_per_cm = req.reference_card_px / REFERENCE_CARD_WIDTH_CM
            specs = {
                k.replace("_px", "_cm"): round(float(v) / px_per_cm, 1)
                for k, v in req.garment_flat_px.items()
            }
            tier = 2
            conf = 0.85
        else:
            specs = dict(CATEGORY_PRIOR_SPECS_CM.get(req.slot, CATEGORY_PRIOR_SPECS_CM["inner_top"]))
            tier = 3
            conf = 0.60

        photo_type = _normalize_garment_photo_type(req.source)
        stage_estimates = compute_digitize_stage_estimates(
            warm_pod=autoscaler.has_warm_pod(),
            normalize_flatlay=req.normalize_flatlay,
        )
        estimated_sec = sum(stage_estimates.values())

        digitize_payload: Dict[str, Any] = {
            "garment_id": garment_id,
            "name": req.name or garment_id,
            "image_url": req.image_url,
            "slot": req.slot,
            "z_index": SLOT_DEFAULT_Z_INDEX.get(req.slot, 20),
            "size_label": req.size_label,
            "source": photo_type,
            "normalize_flatlay": req.normalize_flatlay,
            "stage_estimates": stage_estimates,
        }
        if req.subject_id:
            digitize_payload["subject_id"] = req.subject_id
        if req.avatar_id:
            digitize_payload["avatar_id"] = req.avatar_id
        elif req.subject_id:
            subj = store.get_subject(req.subject_id) or {}
            if subj.get("avatar_id"):
                digitize_payload["avatar_id"] = str(subj["avatar_id"])

        job = store.enqueue_job(
            job_type="garment_digitize",
            engine="track1_qwen" if req.normalize_flatlay else "perception",
            payload=digitize_payload,
            result={
                "stage_estimates": stage_estimates,
                "estimated_sec": estimated_sec,
                "stage_history": [],
                "garment_photo_type": photo_type,
                "original_image_uri": req.image_url,
            },
        )
        autoscaler.nudge()

        # B1: also trigger idempotent fan-out reconcile on admission
        reconcile_sid = str(req.subject_id or "").strip() or (
            subject_id_from_avatar_id(str(digitize_payload.get("avatar_id") or "")) or ""
        )
        if reconcile_sid:
            try:
                fanout.reconcile_subject(reconcile_sid)
            except Exception:
                pass

        record = {
            "name": req.name or garment_id,
            "slot": req.slot,
            "size_label": req.size_label,
            "category": req.category,
            "fabric_stretch": req.fabric_stretch,
            "cutout_uri": req.image_url,
            "specs_cm": specs,
            "spec_tier": tier,
            "confidence": conf,
        }
        store.save_garment(garment_id, record)

        return GarmentDigitizeAdmission(
            job_id=str(job["id"]),
            garment_id=garment_id,
            estimated_sec=estimated_sec,
            stage_estimates=stage_estimates,
            status=str(job.get("status") or "pending"),
            stage=str(job.get("stage") or "queued"),
            name=record["name"],
            slot=req.slot,
            size_label=req.size_label,
            category=req.category,
            fabric_stretch=req.fabric_stretch,
            cutout_uri=req.image_url,
            garment_photo_type=photo_type,
            original_image_uri=req.image_url,
            specs_cm=specs,
            spec_tier=tier,
            confidence=conf,
        )

    # 4) POST /v2/outfits (Sync Engine CPU <80ms, $0)
    @app.post("/v2/outfits", response_model=OutfitSpecResponse)
    def post_outfits(req: OutfitCreateRequest) -> OutfitSpecResponse:
        outfit_id = req.outfit_id or f"out_{uuid.uuid4().hex[:8]}"
        styling_dict = req.styling.model_dump()

        hydrated_layers: List[Dict[str, Any]] = []
        for layer in req.layers:
            ld = layer.model_dump()
            if not ld.get("garment"):
                stored_g = store.get_garment(layer.garment_id)
                if stored_g:
                    ld["garment"] = stored_g
            hydrated_layers.append(ld)

        hydrated_accessories: List[Dict[str, Any]] = []
        for acc in req.accessories:
            ad = acc.model_dump()
            if not ad.get("garment"):
                stored_a = store.get_garment(acc.garment_id)
                if stored_a:
                    ad["garment"] = stored_a
            hydrated_accessories.append(ad)

        cache_layers = hydrated_layers + hydrated_accessories if hydrated_accessories else hydrated_layers
        pose_id = normalize_pose_id(req.pose_id)
        cache_key = compute_outfit_cache_key(
            avatar_id=req.avatar_id,
            layers=cache_layers,
            styling=styling_dict,
            engine_version=cfg.engine_version,
            pose_id=pose_id,
        )
        compiled_plan = build_compiled_plan(
            outfit_id,
            hydrated_layers,
            styling_dict,
            accessories=hydrated_accessories or None,
        )

        body_cm = req.body_measurements_cm
        if not body_cm:
            # Resolve subject measurements if avatar_id follows av_<subject_id>_*
            subj_guess = subject_id_from_avatar_id(req.avatar_id)
            if subj_guess:
                subj = store.get_subject(subj_guess)
                if subj and subj.get("measurements_cm"):
                    body_cm = subj["measurements_cm"]
        fit_dict = evaluate_stacked_fit(outfit_id, body_cm or {}, hydrated_layers)

        store.save_outfit(
            outfit_id,
            {
                "avatar_id": req.avatar_id,
                "pose_id": pose_id,
                "cache_key": cache_key,
                "styling": styling_dict,
                "layers": hydrated_layers,
                "accessories": hydrated_accessories,
                "compiled_plan": compiled_plan,
                "fit_report": fit_dict,
            },
        )
        cached = store.list_cached_renders_for_outfit(outfit_id)
        return OutfitSpecResponse(
            outfit_id=outfit_id,
            avatar_id=req.avatar_id,
            cache_key=cache_key,
            styling=req.styling,
            layers=req.layers,
            accessories=req.accessories,
            compiled_plan=compiled_plan,
            fit_report=StackedFitReportResponse(**fit_dict),
            cached_renders=cached,
        )

    # 5) POST /v2/outfits/{outfit_id}/render
    @app.post("/v2/outfits/{outfit_id}/render", response_model=OutfitRenderResponse)
    def post_outfit_render(outfit_id: str, req: OutfitRenderRequest) -> OutfitRenderResponse:
        outfit = store.get_outfit(outfit_id)
        if not outfit:
            raise HTTPException(status_code=404, detail=f"Outfit '{outfit_id}' not found")

        pose_id = normalize_pose_id(req.pose_id or outfit.get("pose_id"))
        if is_neutral_pose(pose_id):
            cache_key = str(outfit["cache_key"])
        else:
            cache_layers = (
                list(outfit.get("layers") or []) + list(outfit.get("accessories") or [])
                if outfit.get("accessories")
                else list(outfit.get("layers") or [])
            )
            cache_key = compute_outfit_cache_key(
                avatar_id=str(outfit.get("avatar_id") or ""),
                layers=cache_layers,
                styling=outfit.get("styling") or {},
                engine_version=cfg.engine_version,
                pose_id=pose_id,
            )
        engine = "track1_qwen" if req.engine == "auto" else req.engine

        if not req.force_rerender:
            hit = store.get_cached_render(cache_key, engine=engine)
            if hit and hit.get("render_uri"):
                return OutfitRenderResponse(
                    outfit_id=outfit_id,
                    cache_key=cache_key,
                    engine=str(hit.get("engine", engine)),
                    cache_hit=True,
                    render_uri=str(hit["render_uri"]),
                    inter_pass_qa=hit.get("inter_pass_qa"),
                )

        avatar_id = str(outfit.get("avatar_id") or "").strip()
        if is_neutral_pose(pose_id):
            avatar_uri = store.resolve_avatar_uri(avatar_id)
        else:
            cached_pose = store.get_cached_avatar_pose(avatar_id, pose_id)
            avatar_uri = (
                str(cached_pose["render_uri"])
                if cached_pose and cached_pose.get("render_uri")
                else store.resolve_avatar_uri(avatar_id)
            )
        if not avatar_uri:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Avatar reference image not found for avatar_id='{avatar_id}'. "
                    "Complete POST /v2/avatar with a front image before rendering."
                ),
            )

        # Dedup guard (J 2026-12-04): adopt an identical in-flight render instead
        # of enqueuing a duplicate GPU job (incident: 5 identical tee+pants jobs
        # for one combo from repeated Mirror probes).
        in_flight = store.find_active_render_job(outfit_id, cache_key=cache_key)
        if in_flight:
            return OutfitRenderResponse(
                outfit_id=outfit_id,
                cache_key=cache_key,
                engine=engine,
                cache_hit=False,
                job_id=str(in_flight["id"]),
            )

        job = store.enqueue_job(
            job_type="outfit_render",
            engine=engine,
            outfit_id=outfit_id,
            payload={
                "outfit_id": outfit_id,
                "avatar_id": avatar_id,
                "avatar_uri": avatar_uri,
                "pose_id": pose_id,
                "cache_key": cache_key,
                "engine": engine,
                "engine_version": cfg.engine_version,
                "styling": outfit["styling"],
                "layers": outfit["layers"],
                **(
                    {"accessories": outfit["accessories"]}
                    if outfit.get("accessories")
                    else {}
                ),
                "fit_deltas": (outfit.get("fit_report") or {}).get("layers", []),
                "seed": req.seed,
            },
        )
        autoscaler.nudge()
        return OutfitRenderResponse(
            outfit_id=outfit_id,
            cache_key=cache_key,
            engine=engine,
            cache_hit=False,
            job_id=str(job["id"]),
        )

    # 6a) GET /v2/jobs?subject_id=... (Garment Queue — Addendum A)
    @app.get("/v2/jobs", response_model=SubjectJobsResponse)
    def list_subject_jobs(
        subject_id: str,
        limit: int = 50,
    ) -> SubjectJobsResponse:
        sid = (subject_id or "").strip()
        if not sid:
            raise HTTPException(status_code=400, detail="subject_id is required")
        limit = max(1, min(int(limit), 200))
        # Idempotently reconcile any newly completed digitize / avatar_pose chains
        try:
            fanout.reconcile_subject(sid)
        except Exception:
            pass
        # Fetch a wider window (fan-out rows fill the tail after interactive rows).
        rows = store.list_jobs_for_subject(sid, limit=max(limit * 3, 50))
        # J directive 2026-12-24: fan-out pose renders flooded the app's queue with
        # terminal rows, burying interactive jobs (digitize/try-on). Interactive
        # rows always surface first; fan-out rows fill the remaining window.
        interactive_rows = [
            r for r in rows
            if str(r.get("job_type") or "")
            not in ("avatar_pose", "garment_pose_render")
        ]
        fanout_rows = [r for r in rows if r not in interactive_rows]
        ordered_rows = interactive_rows + fanout_rows
        items: List[SubjectJobItem] = []
        for row in ordered_rows:
            payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
            items.append(
                SubjectJobItem(
                    id=str(row["id"]),
                    job_type=str(row.get("job_type") or "outfit_render"),
                    title=format_job_friendly_title(row),
                    status=str(row.get("status") or "pending"),
                    stage=str(row.get("stage") or "queued"),
                    pose_id=str(payload.get("pose_id")) if payload.get("pose_id") else None,
                    garment_id=str(payload.get("garment_id")) if payload.get("garment_id") else None,
                    engine=row.get("engine"),
                    render_uri=row.get("render_uri"),
                    created_at=row.get("created_at"),
                    updated_at=row.get("updated_at") or row.get("created_at"),
                    error=row.get("error"),
                )
            )
        return SubjectJobsResponse(subject_id=sid, jobs=items)

    # 6b) GET /v2/jobs/{job_id}
    @app.get("/v2/jobs/{job_id}", response_model=JobStatusResponse)
    def get_job_status(job_id: str) -> JobStatusResponse:
        job = store.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        # Automatically advance proactive pose fan-out / chains on usable or terminal state
        if job.get("status") in ("complete", "failed") or job.get("stage") == "usable":
            try:
                fanout.on_job_observed(job)
                refreshed = store.get_job(job_id)
                if refreshed:
                    job = refreshed
            except Exception:
                pass
        result_dict = job.get("result") if isinstance(job.get("result"), dict) else {}
        payload_dict = job.get("payload") if isinstance(job.get("payload"), dict) else {}
        stage_history = (
            list(result_dict.get("stage_history") or [])
            if isinstance(result_dict.get("stage_history"), list)
            else []
        )
        raw_estimates = result_dict.get("stage_estimates") or payload_dict.get("stage_estimates")
        if isinstance(raw_estimates, dict) and raw_estimates:
            stage_estimates = {str(k): int(v) for k, v in raw_estimates.items() if isinstance(v, (int, float))}
        elif str(job.get("job_type") or "") == "garment_digitize":
            stage_estimates = compute_digitize_stage_estimates(
                warm_pod=autoscaler.has_warm_pod(),
                normalize_flatlay=bool(payload_dict.get("normalize_flatlay")),
            )
        elif str(job.get("job_type") or "") == "avatar":
            stage_estimates = compute_avatar_stage_estimates(
                warm_pod=autoscaler.has_warm_pod(),
                mode=str(payload_dict.get("mode") or "mode3a"),
            )
        else:
            stage_estimates = {}
        cutout_uri = (
            str(result_dict.get("cutout_uri")).strip()
            if isinstance(result_dict.get("cutout_uri"), str) and str(result_dict.get("cutout_uri")).strip()
            else (str(job.get("render_uri")).strip() if job.get("render_uri") else None)
        )
        return JobStatusResponse(
            job_id=str(job["id"]),
            job_type=str(job.get("job_type", "outfit_render")),
            status=str(job.get("status", "pending")),
            stage=str(job.get("stage", "queued")),
            engine=job.get("engine"),
            render_uri=job.get("render_uri"),
            cutout_uri=cutout_uri,
            inter_pass_qa=job.get("inter_pass_qa") or {},
            result=result_dict,
            stage_history=stage_history,
            stage_estimates=stage_estimates,
            error=job.get("error"),
        )

    # 7) GET /v2/outfits/{outfit_id}
    @app.get("/v2/outfits/{outfit_id}", response_model=OutfitSpecResponse)
    def get_outfit(outfit_id: str) -> OutfitSpecResponse:
        outfit = store.get_outfit(outfit_id)
        if not outfit:
            raise HTTPException(status_code=404, detail=f"Outfit '{outfit_id}' not found")
        cached = store.list_cached_renders_for_outfit(outfit_id)
        return OutfitSpecResponse(
            outfit_id=outfit_id,
            avatar_id=str(outfit["avatar_id"]),
            cache_key=str(outfit["cache_key"]),
            styling=outfit["styling"],
            layers=outfit["layers"],
            accessories=outfit.get("accessories") or [],
            compiled_plan=outfit.get("compiled_plan") or {},
            fit_report=StackedFitReportResponse(**outfit["fit_report"]),
            cached_renders=cached,
        )

    # 8) GET /v2/avatar/{avatar_id}/layers & POST /v2/avatar/{avatar_id}/layers/refresh
    @app.get("/v2/avatar/{avatar_id}/layers", response_model=AvatarLayersResponse)
    def get_avatar_layers(
        avatar_id: str,
        pose_id: Optional[str] = None,
    ) -> AvatarLayersResponse:
        aid = avatar_id.strip()
        if not aid:
            raise HTTPException(status_code=400, detail="avatar_id is required")
        rows = store.list_layer_assets_for_avatar(aid, pose_id=pose_id)
        resolved_pose = (
            "all"
            if str(pose_id or "").strip().lower() == "all"
            else normalize_pose_id(pose_id)
        )
        return AvatarLayersResponse(
            avatar_id=aid,
            avatar_hash=compute_avatar_hash(aid),
            pose_id=resolved_pose,
            layers=[AvatarLayerAsset(**row) for row in rows],
        )

    @app.post("/v2/avatar/{avatar_id}/layers/refresh", response_model=AvatarLayersResponse)
    def post_avatar_layers_refresh(
        avatar_id: str,
        pose_id: Optional[str] = None,
    ) -> AvatarLayersResponse:
        aid = avatar_id.strip()
        if not aid:
            raise HTTPException(status_code=400, detail="avatar_id is required")
        rows = store.list_layer_assets_for_avatar(aid, pose_id=pose_id)
        resolved_pose = (
            "all"
            if str(pose_id or "").strip().lower() == "all"
            else normalize_pose_id(pose_id)
        )
        return AvatarLayersResponse(
            avatar_id=aid,
            avatar_hash=compute_avatar_hash(aid),
            pose_id=resolved_pose,
            layers=[AvatarLayerAsset(**row) for row in rows],
        )

    # 9) P1 Pose Catalog & Avatar Pose endpoints (Spec §5.5 + Addendum A)
    @app.get("/v2/poses/catalog", response_model=PoseCatalogResponse)
    def get_poses_catalog() -> PoseCatalogResponse:
        return PoseCatalogResponse(
            poses=[PoseCatalogItem(**spec.to_catalog_dict()) for spec in get_active_poses()]
        )

    @app.get("/v2/avatar/{avatar_id}/poses", response_model=AvatarPosesResponse)
    def get_avatar_poses(avatar_id: str) -> AvatarPosesResponse:
        aid = avatar_id.strip()
        if not aid:
            raise HTTPException(status_code=400, detail="avatar_id is required")
        items: List[AvatarPoseItem] = []
        for spec in get_active_poses():
            if spec.is_neutral:
                neutral_uri = store.resolve_avatar_uri(aid)
                items.append(
                    AvatarPoseItem(
                        avatar_id=aid,
                        pose_id=spec.pose_id,
                        label=spec.label,
                        status="complete" if neutral_uri else "missing",
                        image_uri=neutral_uri,
                    )
                )
                continue
            cached = store.get_cached_avatar_pose(aid, spec.pose_id)
            if cached and cached.get("render_uri"):
                qa = cached.get("inter_pass_qa") if isinstance(cached.get("inter_pass_qa"), dict) else {}
                items.append(
                    AvatarPoseItem(
                        avatar_id=aid,
                        pose_id=spec.pose_id,
                        label=spec.label,
                        status="complete",
                        image_uri=str(cached["render_uri"]),
                        job_id=cached.get("job_id"),
                        arcface_cosine=qa.get("arcface_cosine"),
                        body_height_px=qa.get("body_height_px"),
                    )
                )
                continue
            active_job = store.find_active_pose_job(aid, spec.pose_id)
            if active_job is not None:
                items.append(
                    AvatarPoseItem(
                        avatar_id=aid,
                        pose_id=spec.pose_id,
                        label=spec.label,
                        status=str(active_job.get("status") or "pending"),
                        job_id=str(active_job["id"]),
                    )
                )
            else:
                items.append(
                    AvatarPoseItem(
                        avatar_id=aid,
                        pose_id=spec.pose_id,
                        label=spec.label,
                        status="not_generated",
                    )
                )
        return AvatarPosesResponse(avatar_id=aid, poses=items)

    @app.post("/v2/avatar/{avatar_id}/poses/{pose_id}", response_model=AvatarPoseEnqueueResponse)
    def post_avatar_pose(avatar_id: str, pose_id: str) -> AvatarPoseEnqueueResponse:
        aid = avatar_id.strip()
        if not aid:
            raise HTTPException(status_code=400, detail=f"Unsupported or inactive pose_id '{pose_id}'")
        spec = get_pose_spec(pose_id)
        if spec is None or not spec.active:
            raise HTTPException(status_code=400, detail=f"Unsupported or inactive pose_id '{pose_id}'")
        res = fanout.ensure_avatar_pose(avatar_id=aid, pose_id=spec.pose_id)
        if res.get("status") == "missing_avatar":
            raise HTTPException(
                status_code=422,
                detail=f"Avatar reference image not found for avatar_id='{aid}'",
            )
        job = res.get("job")
        return AvatarPoseEnqueueResponse(
            avatar_id=aid,
            pose_id=spec.pose_id,
            status=str(res.get("status") or "pending"),
            cache_hit=bool(res.get("cache_hit")),
            image_uri=res.get("image_uri"),
            job_id=str(job["id"]) if isinstance(job, dict) and job.get("id") else None,
        )

    # 10) Hair v1.2 admission endpoints (avatar_plate_segmentation + head_render).
    # Hard privacy gate: BOTH endpoints require an authenticated `auth_<uid>`
    # user_ref — anonymous / subject-scoped / generic enqueues are rejected
    # fast with 403. Headshot-only conditioning (no exemplar style refs).
    def _is_auth_user_ref(raw: Any) -> bool:
        s = str(raw or "").strip()
        return s.startswith("auth_") and len(s) > len("auth_")

    @app.post("/v2/avatar/{avatar_id}/plates")
    def post_avatar_plates(avatar_id: str, req: PlateSegmentationRequest) -> PlateSegmentationAdmission:
        aid = (avatar_id or req.avatar_id or "").strip()
        if not aid:
            raise HTTPException(status_code=400, detail="avatar_id is required")
        user_ref = str(req.user_ref or "").strip()
        if not _is_auth_user_ref(user_ref):
            raise HTTPException(
                status_code=403,
                detail="SEGMENT_AUTH_REQUIRED: user_ref must start with 'auth_'",
            )
        if not (req.source_image_uri or "").strip():
            raise HTTPException(status_code=422, detail="source_image_uri is required")
        # D3 (2026-12-27): idempotent admission — reuse existing pending/running
        # segmentation job for (user_ref, avatar_id) instead of stacking duplicates.
        existing = store.find_active_plate_segmentation_job(
            user_ref=user_ref,
            avatar_id=aid,
        )
        if existing is not None and existing.get("id"):
            if str(existing.get("status") or "").strip().lower() == "pending":
                from .autoscaler import compute_pipeline_staleness_sec as _stale_sec

                age = _stale_sec([existing], None, now=time.time())
                if age is not None and age >= autoscaler._pipeline_stall_kill_sec():
                    store.update_job(str(existing["id"]), {"stage": existing.get("stage") or "queued"})
            autoscaler.nudge()
            return PlateSegmentationAdmission(
                avatar_id=aid,
                job_id=str(existing["id"]),
                status=str(existing.get("status") or "pending"),
                estimated_sec=90,
            )
        outputs = req.outputs or {}
        job = store.enqueue_job(
            job_type="avatar_plate_segmentation",
            payload={
                "user_ref": user_ref,
                "avatar_id": aid,
                **({"subject_id": req.subject_id} if req.subject_id else {}),
                "source_image_uri": req.source_image_uri,
                "outputs": {
                    "head_plate_uri": outputs.get("head_plate_uri") or f"plates/{user_ref}/head.png",
                    "body_plate_uri": outputs.get("body_plate_uri") or f"plates/{user_ref}/body.png",
                },
            },
        )
        autoscaler.nudge()
        return PlateSegmentationAdmission(
            avatar_id=aid,
            job_id=str(job["id"]),
            status=str(job.get("status") or "pending"),
            estimated_sec=min(int(autoscaler.cfg.autoscaler_max_pods), 1) * 0 + 90,
        )

    @app.post("/v2/avatar/{avatar_id}/head")
    def post_avatar_head(avatar_id: str, req: HeadRenderRequest) -> HeadRenderAdmission:
        aid = (avatar_id or req.avatar_id or "").strip()
        if not aid:
            raise HTTPException(status_code=400, detail="avatar_id is required")
        user_ref = str(req.user_ref or "").strip()
        if not _is_auth_user_ref(user_ref):
            raise HTTPException(
                status_code=403,
                detail="HEAD_RENDER_AUTH_REQUIRED: user_ref must start with 'auth_'",
            )
        if not (req.base_head_plate_uri or "").strip():
            raise HTTPException(status_code=422, detail="base_head_plate_uri is required")
        if not (req.hairstyle_id or "").strip():
            raise HTTPException(status_code=422, detail="hairstyle_id is required")
        from approach2_worker.hair_styles import resolve_style as _resolve_hair_style

        style = _resolve_hair_style(req.hairstyle_id)
        if style is None:
            raise HTTPException(status_code=422, detail=f"Unknown hairstyle_id '{req.hairstyle_id}'")
        # D3 (2026-12-27): idempotent admission — reuse existing pending/running
        # head_render job for (user_ref, hairstyle_id, hair_color) instead of
        # creating duplicate waves when the user re-taps Generate.
        existing = store.find_active_head_render_job(
            user_ref=user_ref,
            hairstyle_id=req.hairstyle_id,
            hair_color=req.hair_color,
        )
        if existing is not None and existing.get("id"):
            if str(existing.get("status") or "").strip().lower() == "pending":
                from .autoscaler import compute_pipeline_staleness_sec as _stale_sec

                age = _stale_sec([existing], None, now=time.time())
                if age is not None and age >= autoscaler._pipeline_stall_kill_sec():
                    store.update_job(str(existing["id"]), {"stage": existing.get("stage") or "queued"})
            autoscaler.nudge()
            return HeadRenderAdmission(
                avatar_id=aid,
                job_id=str(existing["id"]),
                status=str(existing.get("status") or "pending"),
                hairstyle_id=req.hairstyle_id,
                hair_color=req.hair_color,
                estimated_sec=90,
            )
        base_head_plate_uri = str(req.base_head_plate_uri or "").strip()
        if store.r2_connected and getattr(store, "r2", None) is not None:
            try:
                from approach2_worker.r2_client import extract_r2_key as _extract_r2_key

                base_key = _extract_r2_key(base_head_plate_uri, include_legacy_supabase=True)
                if base_key and store.r2.head_object(base_key) is None:
                    fallback_plate_key = f"plates/{user_ref}/head.png"
                    if store.r2.head_object(fallback_plate_key) is not None:
                        base_head_plate_uri = store.r2.canonical_uri(fallback_plate_key)
            except Exception:
                pass
        payload: Dict[str, Any] = {
            "user_ref": user_ref,
            "avatar_id": aid,
            "base_head_plate_uri": base_head_plate_uri,
            "hairstyle_id": req.hairstyle_id,
            "hair_color": req.hair_color,
            "seam_check": req.seam_check,
        }
        if req.body_plate_uri:
            payload["body_plate_uri"] = req.body_plate_uri
        job = store.enqueue_job(job_type="head_render", payload=payload)
        autoscaler.nudge()
        return HeadRenderAdmission(
            avatar_id=aid,
            job_id=str(job["id"]),
            status=str(job.get("status") or "pending"),
            hairstyle_id=req.hairstyle_id,
            hair_color=req.hair_color,
            estimated_sec=90,
        )

    # 11) Watches v1 admission endpoints (watch_plate_segmentation + watch_render).
    # Hard privacy gate: BOTH endpoints require an authenticated `auth_<uid>`
    # user_ref — anonymous / subject-scoped / generic enqueues are rejected
    # fast with 403.
    @app.post("/v2/avatar/{avatar_id}/watches/plate", response_model=WatchPlateSegmentationAdmission)
    def post_avatar_watch_plate(
        avatar_id: str,
        req: WatchPlateSegmentationRequest,
    ) -> WatchPlateSegmentationAdmission:
        aid = (avatar_id or req.avatar_id or "").strip()
        if not aid:
            raise HTTPException(status_code=400, detail="avatar_id is required")
        user_ref = str(req.user_ref or "").strip()
        if not _is_auth_user_ref(user_ref):
            raise HTTPException(
                status_code=403,
                detail="WATCH_SEGMENT_AUTH_REQUIRED: user_ref must start with 'auth_'",
            )
        watch_id = str(req.watch_id or "").strip()
        if not watch_id:
            raise HTTPException(status_code=422, detail="watch_id is required")
        source_uri = str(req.source_image_uri or "").strip()
        if not source_uri:
            raise HTTPException(status_code=422, detail="source_image_uri is required")
        watch_style_id = str(req.watch_style_id or "").strip()
        if watch_style_id:
            from approach2_worker.watch_styles import resolve_watch_style as _resolve_watch_style

            if _resolve_watch_style(watch_style_id) is None:
                raise HTTPException(
                    status_code=422,
                    detail=f"Unknown watch_style_id '{watch_style_id}'",
                )
        existing = store.find_active_watch_plate_job(
            user_ref=user_ref,
            watch_id=watch_id,
        )
        if existing is not None and existing.get("id"):
            if str(existing.get("status") or "").strip().lower() == "pending":
                from .autoscaler import compute_pipeline_staleness_sec as _stale_sec

                age = _stale_sec([existing], None, now=time.time())
                if age is not None and age >= autoscaler._pipeline_stall_kill_sec():
                    store.update_job(
                        str(existing["id"]),
                        {"stage": existing.get("stage") or "queued"},
                    )
            autoscaler.nudge()
            return WatchPlateSegmentationAdmission(
                avatar_id=aid,
                watch_id=watch_id,
                job_id=str(existing["id"]),
                status=str(existing.get("status") or "pending"),
                estimated_sec=90,
            )
        outputs = req.outputs or {}
        job = store.enqueue_job(
            job_type="watch_plate_segmentation",
            payload={
                "user_ref": user_ref,
                "avatar_id": aid,
                **({"subject_id": req.subject_id} if req.subject_id else {}),
                "watch_id": watch_id,
                "source_image_uri": source_uri,
                "watch_style_id": watch_style_id or "custom_upload",
                "case_mm": float(req.case_mm),
                "outputs": {
                    "watch_plate_uri": outputs.get("watch_plate_uri")
                    or f"watch_assets/{user_ref}/{watch_id}/plate.png",
                },
            },
        )
        autoscaler.nudge()
        return WatchPlateSegmentationAdmission(
            avatar_id=aid,
            watch_id=watch_id,
            job_id=str(job["id"]),
            status=str(job.get("status") or "pending"),
            estimated_sec=90,
        )

    @app.post("/v2/avatar/{avatar_id}/watches/render", response_model=WatchRenderAdmission)
    def post_avatar_watch_render(
        avatar_id: str,
        req: WatchRenderRequest,
    ) -> WatchRenderAdmission:
        aid = (avatar_id or req.avatar_id or "").strip()
        if not aid:
            raise HTTPException(status_code=400, detail="avatar_id is required")
        user_ref = str(req.user_ref or "").strip()
        if not _is_auth_user_ref(user_ref):
            raise HTTPException(
                status_code=403,
                detail="WATCH_RENDER_AUTH_REQUIRED: user_ref must start with 'auth_'",
            )
        watch_id = str(req.watch_id or "").strip()
        if not watch_id:
            raise HTTPException(status_code=422, detail="watch_id is required")
        watch_plate_uri = str(req.watch_plate_uri or "").strip()
        if not watch_plate_uri:
            raise HTTPException(status_code=422, detail="watch_plate_uri is required")
        base_avatar_uri = str(req.base_avatar_uri or "").strip()
        if not base_avatar_uri:
            raise HTTPException(status_code=422, detail="base_avatar_uri is required")

        raw_pose = str(req.pose_id or "").strip() or "wrist_show"
        norm_pose = normalize_pose_id(raw_pose)
        pose_spec = get_pose_spec(norm_pose)
        if pose_spec is None:
            raise HTTPException(status_code=422, detail=f"Unknown pose_id '{req.pose_id}'")

        watch_style_id = str(req.watch_style_id or "").strip()
        if watch_style_id:
            from approach2_worker.watch_styles import resolve_watch_style as _resolve_watch_style

            if _resolve_watch_style(watch_style_id) is None:
                raise HTTPException(
                    status_code=422,
                    detail=f"Unknown watch_style_id '{watch_style_id}'",
                )

        existing = store.find_active_watch_render_job(
            user_ref=user_ref,
            avatar_id=aid,
            watch_id=watch_id,
            pose_id=norm_pose,
            wrist=req.wrist,
        )
        if existing is not None and existing.get("id"):
            if str(existing.get("status") or "").strip().lower() == "pending":
                from .autoscaler import compute_pipeline_staleness_sec as _stale_sec

                age = _stale_sec([existing], None, now=time.time())
                if age is not None and age >= autoscaler._pipeline_stall_kill_sec():
                    store.update_job(
                        str(existing["id"]),
                        {"stage": existing.get("stage") or "queued"},
                    )
            autoscaler.nudge()
            return WatchRenderAdmission(
                avatar_id=aid,
                watch_id=watch_id,
                pose_id=norm_pose,
                wrist=req.wrist,
                job_id=str(existing["id"]),
                status=str(existing.get("status") or "pending"),
                estimated_sec=90,
            )

        if store.r2_connected and getattr(store, "r2", None) is not None:
            try:
                from approach2_worker.r2_client import extract_r2_key as _extract_r2_key

                plate_key = _extract_r2_key(watch_plate_uri, include_legacy_supabase=True)
                if plate_key and store.r2.head_object(plate_key) is None:
                    fallback_plate_key = f"watch_assets/{user_ref}/{watch_id}/plate.png"
                    if store.r2.head_object(fallback_plate_key) is not None:
                        watch_plate_uri = store.r2.canonical_uri(fallback_plate_key)

                base_key = _extract_r2_key(base_avatar_uri, include_legacy_supabase=True)
                if base_key and store.r2.head_object(base_key) is None:
                    subj_for_pose = (
                        str(req.subject_id or "").strip()
                        or subject_id_from_avatar_id(aid)
                        or user_ref
                    )
                    fallback_pose_key = pose_avatar_storage_path(subj_for_pose, norm_pose)
                    if store.r2.head_object(fallback_pose_key) is not None:
                        base_avatar_uri = store.r2.canonical_uri(fallback_pose_key)
            except Exception:
                pass

        payload: Dict[str, Any] = {
            "user_ref": user_ref,
            "avatar_id": aid,
            **({"subject_id": req.subject_id} if req.subject_id else {}),
            "watch_id": watch_id,
            "watch_plate_uri": watch_plate_uri,
            "base_avatar_uri": base_avatar_uri,
            "pose_id": norm_pose,
            "wrist": req.wrist,
            "watch_style_id": watch_style_id or "custom_upload",
            "case_mm": float(req.case_mm),
            "seam_check": bool(req.seam_check),
            "seed": int(req.seed),
        }
        job = store.enqueue_job(job_type="watch_render", payload=payload)
        autoscaler.nudge()
        return WatchRenderAdmission(
            avatar_id=aid,
            watch_id=watch_id,
            pose_id=norm_pose,
            wrist=req.wrist,
            job_id=str(job["id"]),
            status=str(job.get("status") or "pending"),
            estimated_sec=90,
        )

    return app


app = create_app()
