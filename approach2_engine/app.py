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
import uuid
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .autoscaler import RunPodAutoscaler
from .cache_key import build_compiled_plan, compute_avatar_hash, compute_outfit_cache_key
from .config import EngineConfig, load_engine_config
from .fit_engine import evaluate_stacked_fit
from .models import (
    AvatarLayerAsset,
    AvatarLayersResponse,
    AvatarRequest,
    BodyMeasurementProfile,
    CanonicalPhotoTwin,
    GarmentDigitalTwin,
    GarmentDigitizeRequest,
    JobStatusResponse,
    MeasureRequest,
    OutfitCreateRequest,
    OutfitRenderRequest,
    OutfitRenderResponse,
    OutfitSpecResponse,
    StackedFitReportResponse,
)
from .photogrammetry import solve_body_measurements
from .storage import Approach2Repository, subject_id_from_avatar_id

# Standard credit card width = 8.56 cm (ISO/IEC 7810 ID-1) for Tier 2 flat-lay scaling
REFERENCE_CARD_WIDTH_CM: float = 8.56

_MODEL_PHOTO_ALIASES = frozenset({"model", "worn", "on-model", "on_model", "person"})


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
}


def create_app(config: EngineConfig | None = None, repo: Approach2Repository | None = None) -> FastAPI:
    cfg = config or load_engine_config()
    store = repo or Approach2Repository(
        supabase_url=cfg.supabase_url,
        service_role_key=cfg.supabase_service_key,
    )

    autoscaler = RunPodAutoscaler(cfg=cfg, store=store)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        autoscaler.start()
        try:
            yield
        finally:
            await autoscaler.stop()

    app = FastAPI(
        title="Approach 2 Outfit-First Engine Server",
        version="2.0.0-phase1",
        description="Stateless CPU orchestrator + Stacked Fit Engine + Supabase job router + RunPod autoscaler (V2 §5A).",
        lifespan=lifespan,
    )
    app.state.autoscaler = autoscaler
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
            "vlm_provider": cfg.vlm_provider,
            "autoscaler": autoscaler.status_snapshot(),
        }

    # 0) POST /v2/prewarm - onboarding preboot (spawn warm pod before jobs exist)
    @app.post("/v2/prewarm")
    def post_prewarm() -> Dict[str, Any]:
        """Spawn a warm 4090 worker immediately so the ~4-6min bootstrap hides
        behind the user's photo-taking time. Idempotent + throttled; unused
        pods die via the normal idle countdown."""
        return autoscaler.request_prewarm()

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
        job = store.enqueue_job(
            job_type="avatar",
            engine="track1_qwen" if req.mode == "mode3b" else "perception",
            payload={
                "avatar_id": avatar_id,
                "subject_id": req.subject_id,
                "front_image_url": req.front_image_url,
                "mode": req.mode,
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
        )

    # 3) POST /v2/garments/digitize
    @app.post("/v2/garments/digitize", response_model=GarmentDigitalTwin)
    def post_garments_digitize(req: GarmentDigitizeRequest) -> GarmentDigitalTwin:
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
        job = store.enqueue_job(
            job_type="garment_digitize",
            engine="track1_qwen" if req.normalize_flatlay else "perception",
            payload={
                "garment_id": garment_id,
                "image_url": req.image_url,
                "slot": req.slot,
                "source": photo_type,
                "normalize_flatlay": req.normalize_flatlay,
            },
        )
        autoscaler.nudge()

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

        return GarmentDigitalTwin(
            garment_id=garment_id,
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
            job_id=str(job["id"]),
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
        cache_key = compute_outfit_cache_key(
            avatar_id=req.avatar_id,
            layers=cache_layers,
            styling=styling_dict,
            engine_version=cfg.engine_version,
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

        cache_key = str(outfit["cache_key"])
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
        avatar_uri = store.resolve_avatar_uri(avatar_id)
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
        in_flight = store.find_active_render_job(outfit_id)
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

    # 6) GET /v2/jobs/{job_id}
    @app.get("/v2/jobs/{job_id}", response_model=JobStatusResponse)
    def get_job_status(job_id: str) -> JobStatusResponse:
        job = store.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        return JobStatusResponse(
            job_id=str(job["id"]),
            job_type=str(job.get("job_type", "outfit_render")),
            status=str(job.get("status", "pending")),
            stage=str(job.get("stage", "queued")),
            engine=job.get("engine"),
            render_uri=job.get("render_uri"),
            inter_pass_qa=job.get("inter_pass_qa") or {},
            result=job.get("result") or {},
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
    def get_avatar_layers(avatar_id: str) -> AvatarLayersResponse:
        aid = avatar_id.strip()
        if not aid:
            raise HTTPException(status_code=400, detail="avatar_id is required")
        rows = store.list_layer_assets_for_avatar(aid)
        return AvatarLayersResponse(
            avatar_id=aid,
            avatar_hash=compute_avatar_hash(aid),
            layers=[AvatarLayerAsset(**row) for row in rows],
        )

    @app.post("/v2/avatar/{avatar_id}/layers/refresh", response_model=AvatarLayersResponse)
    def post_avatar_layers_refresh(avatar_id: str) -> AvatarLayersResponse:
        aid = avatar_id.strip()
        if not aid:
            raise HTTPException(status_code=400, detail="avatar_id is required")
        rows = store.list_layer_assets_for_avatar(aid)
        return AvatarLayersResponse(
            avatar_id=aid,
            avatar_hash=compute_avatar_hash(aid),
            layers=[AvatarLayerAsset(**row) for row in rows],
        )

    return app


app = create_app()
