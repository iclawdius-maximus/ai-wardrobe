"""Unit tests for v45 digital-twin per-garment RGBA layer assets & engine endpoints.

Covers:
  1. Cache key formula parity (`sha256(avatar_hash:garment_id:z_index) + '-layer'`) & isolation.
  2. RGBA layer extraction mask fidelity (inside/outside/soft-edge/empty-mask).
  3. DAG extraction after completed passes + strict idempotency on repeat garments.
  4. Failed & Track-1-escalated passes NEVER extract layer assets.
  5. End-to-end `Approach2Worker.process_job` uploading `jobs/<job_id>/layer_<z>_<slot>_<garment_id>.png`
     as RGBA PNGs and persisting `asset_kind='layer'` rows under `engine='track2_vton'`.
  6. Engine `GET /v2/avatar/{avatar_id}/layers` & `POST /v2/avatar/{avatar_id}/layers/refresh`
     filtering strictly by `avatar_hash` and `asset_kind='layer'`, sorted by `z_index`.
"""

from __future__ import annotations

import importlib
import io
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import numpy as np
from PIL import Image

from approach2_engine.cache_key import (
    compute_avatar_hash as engine_avatar_hash,
    compute_context_hash as engine_context_hash,
    compute_layer_asset_cache_key as engine_layer_key,
    compute_layer_context_cache_key as engine_layer_context_key,
)
from approach2_engine.config import EngineConfig
from approach2_engine.storage import Approach2Repository
from approach2_worker.config import WorkerConfig
from approach2_worker.inter_pass_qa import (
    IP1Result,
    IP2Result,
    IP3Result,
    IP4Result,
    IP5Result,
    InterPassQAReport,
    VerticalProportions,
)
from approach2_worker.perception import PerceptionSuite
from approach2_worker.supabase_client import Approach2SupabaseClient
from approach2_worker.track2_dag import (
    LAYER_ASSET_ENGINE,
    Track2OcclusionDAG,
    compute_avatar_hash,
    compute_context_hash,
    compute_garment_pass_seed,
    compute_layer_asset_cache_key,
    compute_layer_context_cache_key,
    compute_outfit_cache_key,
    compute_pass_prefix_cache_key,
    extract_context_layer_asset_rgba,
    extract_layer_asset_rgba,
)
from approach2_worker.vram_manager import VRAMResidencyManager
from approach2_worker.worker import Approach2Worker


def _make_avatar(h: int = 128, w: int = 96) -> np.ndarray:
    img = np.full((h, w, 3), (210, 200, 195), dtype=np.uint8)
    img[24:112, 24:72] = (160, 150, 145)
    return img


def _make_garment(color: tuple[int, int, int], h: int = 64, w: int = 64) -> np.ndarray:
    return np.full((h, w, 3), color, dtype=np.uint8)


def _three_layer_spec(
    *,
    bottom_id: str = "g_jeans_1",
    top_id: str = "g_tee_1",
    outer_id: str = "g_coat_1",
) -> List[Dict[str, Any]]:
    return [
        {"garment_id": bottom_id, "slot": "bottom", "z_index": 10, "size": "32x30"},
        {"garment_id": top_id, "slot": "inner_top", "z_index": 20, "size": "M"},
        {"garment_id": outer_id, "slot": "outerwear", "z_index": 30, "size": "L"},
    ]


class _InMemoryLayerStore:
    def __init__(self) -> None:
        self.rows: Dict[tuple[str, str], Dict[str, Any]] = {}
        self.images: Dict[str, np.ndarray] = {}
        self.writes: List[Dict[str, Any]] = []
        self.lookups: List[tuple[str, str]] = []

    def lookup(self, cache_key: str, engine: str) -> Optional[Dict[str, Any]]:
        self.lookups.append((cache_key, engine))
        return self.rows.get((cache_key, engine))

    def store(
        self,
        z_index: int,
        slot: str,
        garment_id: str,
        cache_key: str,
        engine: str,
        rgba: np.ndarray,
        meta: Dict[str, Any],
    ) -> str:
        variant = str(meta.get("variant") or "plain")
        if variant == "context":
            ctx_hash = str(meta.get("context_hash") or compute_context_hash(meta.get("rendered_over") or []))
            uri = f"mem://jobs/job_test/layer_{z_index}_{slot}_{garment_id}_ctx_{ctx_hash}.png"
            outfit_id = f"layer:{meta.get('avatar_hash')}:{garment_id}:ctx:{ctx_hash}"
        else:
            uri = f"mem://jobs/job_test/layer_{z_index}_{slot}_{garment_id}.png"
            outfit_id = f"layer:{meta.get('avatar_hash')}:{garment_id}"
        self.images[uri] = rgba.copy()
        row = {
            "cache_key": cache_key,
            "engine": engine,
            "outfit_id": outfit_id,
            "render_uri": uri,
            "inter_pass_qa": dict(meta),
        }
        self.rows[(cache_key, engine)] = row
        self.writes.append(row)
        return uri


def test_layer_asset_cache_key_parity_and_isolation() -> None:
    aid = "av_subj42_mode3a"
    assert compute_avatar_hash(aid) == engine_avatar_hash(aid)

    k_worker = compute_layer_asset_cache_key(aid, "g_tee_1", 20)
    k_engine = engine_layer_key(aid, "g_tee_1", 20)
    assert k_worker == k_engine
    assert k_worker.endswith("-layer")
    assert len(k_worker) == 64 + len("-layer")

    # Distinct across avatar_id, garment_id, and z_index
    k_other_avatar = compute_layer_asset_cache_key("av_other_mode3a", "g_tee_1", 20)
    k_other_garment = compute_layer_asset_cache_key(aid, "g_tee_2", 20)
    k_other_z = compute_layer_asset_cache_key(aid, "g_tee_1", 30)
    assert len({k_worker, k_other_avatar, k_other_garment, k_other_z}) == 4

    # Never collides with outfit or prefix keys
    styling = {"tuck_mode": "untucked", "outerwear_closure": "open", "sleeve_style": "full"}
    layer = [{"garment_id": "g_tee_1", "slot": "inner_top", "z_index": 20, "size": "M"}]
    assert k_worker != compute_outfit_cache_key(aid, layer, styling)
    assert k_worker != compute_pass_prefix_cache_key(aid, layer, styling)


def test_extract_layer_asset_rgba_mask_fidelity() -> None:
    h, w = 64, 48
    rgb = np.full((h, w, 3), (120, 180, 240), dtype=np.uint8)
    rgb[10:30, 12:36] = (45, 90, 200)

    mask = np.zeros((h, w), dtype=np.float32)
    mask[10:30, 12:36] = 1.0
    mask[30:32, 12:36] = 0.5  # soft feather edge

    rgba = extract_layer_asset_rgba(rgb, mask)
    assert rgba is not None
    assert rgba.shape == (h, w, 4)
    assert rgba.dtype == np.uint8

    # Hard foreground matches RGB pixel-for-pixel with alpha=255
    assert np.all(rgba[10:30, 12:36, :3] == np.array([45, 90, 200], dtype=np.uint8))
    assert np.all(rgba[10:30, 12:36, 3] == 255)

    # Soft edge retains proportional alpha (~128) and RGB
    assert np.all(rgba[30:32, 12:36, 3] == 128)
    assert np.all(rgba[30:32, 12:36, :3] == np.array([120, 180, 240], dtype=np.uint8))

    # Outside mask is strictly transparent with zeroed RGB (0, 0, 0, 0)
    assert np.all(rgba[:10, :, :] == 0)
    assert np.all(rgba[32:, :, :] == 0)
    assert np.all(rgba[:, :12, :] == 0)
    assert np.all(rgba[:, 36:, :] == 0)

    # Empty mask yields None
    assert extract_layer_asset_rgba(rgb, np.zeros((h, w), dtype=np.float32)) is None

    # Mismatched mask shape resizes cleanly
    small_mask = np.zeros((32, 24), dtype=np.float32)
    small_mask[8:16, 6:18] = 1.0
    rgba_resized = extract_layer_asset_rgba(rgb, small_mask)
    assert rgba_resized is not None
    assert rgba_resized.shape == (h, w, 4)
    assert np.any(rgba_resized[:, :, 3] > 200)


def test_dag_layer_asset_extraction_and_idempotency() -> None:
    avatar = _make_avatar()
    styling = {"tuck_mode": "untucked", "outerwear_closure": "open", "sleeve_style": "full"}
    layer_store = _InMemoryLayerStore()

    vram = VRAMResidencyManager(peak_limit_gb=21.5)
    perc = PerceptionSuite(vram, synthetic_mode=True)
    dag = Track2OcclusionDAG(vram, perc, backend="fashn15", synthetic_mode=True)

    # Run 1: cold 3-garment render -> extracts 3 plain + 3 context = 6 RGBA layer assets (v47)
    res1 = dag.render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id={
            "g_jeans_1": _make_garment((30, 60, 140)),
            "g_tee_1": _make_garment((230, 230, 235)),
            "g_coat_1": _make_garment((80, 95, 70)),
        },
        raw_layers=_three_layer_spec(),
        raw_styling=styling,
        width=96,
        height=128,
        allow_track1_escalation=False,
        avatar_id="av_j_mode3a",
        layer_asset_lookup=layer_store.lookup,
        layer_asset_store=layer_store.store,
        source_combo_key="combo_key_1",
    )

    assert len(layer_store.writes) == 6
    assert len(res1.layer_assets_written) == 6
    plain_writes = [w for w in layer_store.writes if w["inter_pass_qa"]["variant"] == "plain"]
    ctx_writes = [w for w in layer_store.writes if w["inter_pass_qa"]["variant"] == "context"]
    assert [w["inter_pass_qa"]["garment_id"] for w in plain_writes] == ["g_jeans_1", "g_tee_1", "g_coat_1"]
    assert [w["inter_pass_qa"]["garment_id"] for w in ctx_writes] == ["g_jeans_1", "g_tee_1", "g_coat_1"]
    assert [w["inter_pass_qa"]["rendered_over"] for w in ctx_writes] == [
        [],
        ["g_jeans_1"],
        ["g_jeans_1", "g_tee_1"],
    ]

    expected_hash = compute_avatar_hash("av_j_mode3a")
    for w in layer_store.writes:
        meta = w["inter_pass_qa"]
        assert w["engine"] == LAYER_ASSET_ENGINE
        assert w["cache_key"].endswith("-layer")
        assert meta["asset_kind"] == "layer"
        assert meta["avatar_hash"] == expected_hash
        assert meta["avatar_id"] == "av_j_mode3a"
        assert meta["source_combo_key"] == "combo_key_1"
        assert meta["created_at"]
        rgba = layer_store.images[w["render_uri"]]
        assert rgba.shape == (128, 96, 4)
        assert rgba.dtype == np.uint8
        assert np.any(rgba[:, :, 3] > 127)
        assert np.any(rgba[:, :, 3] == 0)

    # Run 2: swap only outerwear -> g_jeans_1 & g_tee_1 MUST be skipped (both plain & context idempotent);
    # only g_coat_2 (plain + context) written
    res2 = dag.render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id={
            "g_jeans_1": _make_garment((30, 60, 140)),
            "g_tee_1": _make_garment((230, 230, 235)),
            "g_coat_2": _make_garment((150, 45, 45)),
        },
        raw_layers=_three_layer_spec(outer_id="g_coat_2"),
        raw_styling=styling,
        width=96,
        height=128,
        allow_track1_escalation=False,
        avatar_id="av_j_mode3a",
        layer_asset_lookup=layer_store.lookup,
        layer_asset_store=layer_store.store,
        source_combo_key="combo_key_2",
    )

    assert len(layer_store.writes) == 8
    assert [(a["garment_id"], a["variant"]) for a in res2.layer_assets_written] == [
        ("g_coat_2", "plain"),
        ("g_coat_2", "context"),
    ]


def test_failed_and_escalated_passes_never_extract_layer_assets(monkeypatch) -> None:
    avatar = _make_avatar()
    styling = {"tuck_mode": "untucked", "outerwear_closure": "open", "sleeve_style": "full"}
    layer_store = _InMemoryLayerStore()

    bad_ip1 = IP1Result(arcface_cosine=0.12, keypoint_drift_pct=12.0, anatomy_ok=False, passed=False)
    bad_ip2 = IP2Result(psnr_db=20.0, l1_error=0.2, protected_pixel_count=100, passed=False)
    bad_ip3 = IP3Result(metric_boundary_err_pct=15.0, seam_halo_score=0.9, passed=False)
    zero_m = VerticalProportions(
        body_height_px=100.0,
        head_top_y=0.0,
        chin_y=0.0,
        shoulder_line_y=20.0,
        hip_y=55.0,
        head_height_px=0.0,
        head_height_ratio_pct=0.0,
        neck_visible_px=0.0,
        neck_visible_pct=0.0,
        shoulder_line_pct=0.0,
        leg_vs_torso_split_pct=0.0,
    )
    bad_ip4 = IP4Result(
        ref=zero_m,
        cand=zero_m,
        head_drift_pct=99.0,
        neck_drift_pct=99.0,
        shoulder_drift_pct=99.0,
        hip_split_drift_pct=99.0,
        max_drift_pct=99.0,
        passed=False,
    )
    bad_ip5 = IP5Result(
        jacket_hem_y=0.0,
        target_hem_y=0.0,
        hem_err_px=50.0,
        hem_ok=False,
        sleeve_end_y=0.0,
        wrist_y=0.0,
        sleeve_err_px=50.0,
        sleeve_ok=False,
        chest_w_px=0.0,
        max_chest_w_px=10.0,
        waist_w_px=0.0,
        max_waist_w_px=10.0,
        width_ok=False,
        pant_hem_y=0.0,
        ankle_y=0.0,
        pant_hem_err_px=50.0,
        pant_hem_ok=False,
        passed=False,
    )
    failed_report = InterPassQAReport(
        ip1=bad_ip1,
        ip2=bad_ip2,
        ip3=bad_ip3,
        ip4=bad_ip4,
        ip5=bad_ip5,
        passed=False,
        recommended_action="escalate_track1",
        warnings=["face missing"],
    )

    import approach2_worker.track2_dag as dag_mod

    monkeypatch.setattr(dag_mod, "evaluate_inter_pass_gates", lambda **_kw: failed_report)
    monkeypatch.setattr(dag_mod, "evaluate_ip4_vertical_proportions", lambda *_a, **_kw: bad_ip4)

    vram = VRAMResidencyManager(peak_limit_gb=21.5)
    perc = PerceptionSuite(vram, synthetic_mode=True)
    dag = Track2OcclusionDAG(vram, perc, backend="fashn15", synthetic_mode=True)

    # 1) Non-escalating failed pass -> zero layer assets extracted
    res_fail = dag.render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id={"g_jeans_1": _make_garment((30, 60, 140))},
        raw_layers=[{"garment_id": "g_jeans_1", "slot": "bottom", "z_index": 10, "size": "32x30"}],
        raw_styling=styling,
        width=96,
        height=128,
        allow_track1_escalation=False,
        avatar_id="av_j_mode3a",
        layer_asset_lookup=layer_store.lookup,
        layer_asset_store=layer_store.store,
    )
    assert res_fail.layer_assets_written == []
    assert layer_store.writes == []

    # 2) Track-1 escalated pass -> zero layer assets extracted
    res_esc = dag.render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id={"g_jeans_1": _make_garment((30, 60, 140))},
        raw_layers=[{"garment_id": "g_jeans_1", "slot": "bottom", "z_index": 10, "size": "32x30"}],
        raw_styling=styling,
        width=96,
        height=128,
        allow_track1_escalation=True,
        avatar_id="av_j_mode3a",
        layer_asset_lookup=layer_store.lookup,
        layer_asset_store=layer_store.store,
    )
    assert res_esc.escalated_to_track1 is True
    assert res_esc.layer_assets_written == []
    assert layer_store.writes == []


def test_worker_process_job_uploads_rgba_layer_pngs_idempotently(tmp_path: Path) -> None:
    avatar_path = tmp_path / "avatar.png"
    jeans_path = tmp_path / "jeans.png"
    tee_path = tmp_path / "tee.png"
    Image.fromarray(_make_avatar()).save(avatar_path, format="PNG")
    Image.fromarray(_make_garment((30, 60, 140))).save(jeans_path, format="PNG")
    Image.fromarray(_make_garment((230, 230, 235))).save(tee_path, format="PNG")

    stored_blobs: Dict[str, bytes] = {}
    cache_table: Dict[tuple[str, str], Dict[str, Any]] = {}
    uploaded_remote_paths: List[str] = []

    supa = MagicMock(spec=Approach2SupabaseClient)

    def _upload_file(local_path: Path, remote_path: str) -> str:
        uploaded_remote_paths.append(remote_path)
        url = f"https://cdn.test/storage/v1/object/public/approach2-artifacts/{remote_path}"
        stored_blobs[url] = local_path.read_bytes()
        return url

    def _download_bytes(url: str) -> bytes:
        return stored_blobs[url]

    def _upsert_cache(
        cache_key: str,
        outfit_id: str,
        engine: str,
        render_uri: str,
        inter_pass_qa: Dict[str, Any],
    ) -> None:
        cache_table[(cache_key, engine)] = {
            "cache_key": cache_key,
            "outfit_id": outfit_id,
            "engine": engine,
            "render_uri": render_uri,
            "inter_pass_qa": inter_pass_qa,
        }

    def _get_cache(cache_key: str, engine: Optional[str] = None) -> Optional[Dict[str, Any]]:
        if engine:
            return cache_table.get((cache_key, engine))
        for (ck, _), v in cache_table.items():
            if ck == cache_key:
                return v
        return None

    supa.upload_file.side_effect = _upload_file
    supa.download_bytes.side_effect = _download_bytes
    supa.upsert_render_cache.side_effect = _upsert_cache
    supa.get_render_cache.side_effect = _get_cache

    cfg = WorkerConfig(cache_dir=tmp_path, supabase_url="", supabase_service_key="", synthetic_mode=True)
    worker = Approach2Worker(cfg, supa=supa)

    job1 = {
        "id": "job-layer-1",
        "job_type": "outfit_render",
        "engine": "track2_vton",
        "payload": {
            "outfit_id": "out_1",
            "avatar_id": "av_j_mode3a",
            "avatar_uri": str(avatar_path),
            "cache_key": "combo_1",
            "engine": "track2_vton",
            "styling": {"tuck_mode": "untucked", "outerwear_closure": "open", "sleeve_style": "full"},
            "layers": [
                {"garment_id": "g_jeans_1", "slot": "bottom", "z_index": 10, "size": "32x30", "image_uri": str(jeans_path)},
                {"garment_id": "g_tee_1", "slot": "inner_top", "z_index": 20, "size": "M", "image_uri": str(tee_path)},
            ],
        },
    }
    out1 = worker.process_job(job1)
    assert out1["status"] == "complete"
    assert "jobs/job-layer-1/layer_10_bottom_g_jeans_1.png" in uploaded_remote_paths
    assert "jobs/job-layer-1/layer_20_inner_top_g_tee_1.png" in uploaded_remote_paths

    # Verify uploaded PNGs are genuine RGBA with transparent alpha outside the garment region
    jeans_url = "https://cdn.test/storage/v1/object/public/approach2-artifacts/jobs/job-layer-1/layer_10_bottom_g_jeans_1.png"
    jeans_pil = Image.open(io.BytesIO(stored_blobs[jeans_url]))
    assert jeans_pil.mode == "RGBA"
    jeans_arr = np.array(jeans_pil, dtype=np.uint8)
    assert np.any(jeans_arr[:, :, 3] > 200)
    assert np.any(jeans_arr[:, :, 3] == 0)

    # Verify cache row metadata
    jeans_key = compute_layer_asset_cache_key("av_j_mode3a", "g_jeans_1", 10)
    jeans_row = cache_table[(jeans_key, "track2_vton")]
    assert jeans_row["render_uri"] == jeans_url
    assert jeans_row["inter_pass_qa"]["asset_kind"] == "layer"
    assert jeans_row["inter_pass_qa"]["avatar_hash"] == compute_avatar_hash("av_j_mode3a")
    assert jeans_row["inter_pass_qa"]["garment_id"] == "g_jeans_1"
    assert jeans_row["inter_pass_qa"]["slot"] == "bottom"
    assert jeans_row["inter_pass_qa"]["z_index"] == 10

    # Verify result.layer_assets exposes both plain + context URIs & rendered_over for Mirror refresh (v47)
    av_hash = compute_avatar_hash("av_j_mode3a")
    jeans_ctx_hash = compute_context_hash([])
    tee_ctx_hash = compute_context_hash(["g_jeans_1"])
    jeans_ctx_url = f"https://cdn.test/storage/v1/object/public/approach2-artifacts/jobs/job-layer-1/layer_10_bottom_g_jeans_1_ctx_{jeans_ctx_hash}.png"
    tee_url = "https://cdn.test/storage/v1/object/public/approach2-artifacts/jobs/job-layer-1/layer_20_inner_top_g_tee_1.png"
    tee_ctx_url = f"https://cdn.test/storage/v1/object/public/approach2-artifacts/jobs/job-layer-1/layer_20_inner_top_g_tee_1_ctx_{tee_ctx_hash}.png"
    assert f"jobs/job-layer-1/layer_10_bottom_g_jeans_1_ctx_{jeans_ctx_hash}.png" in uploaded_remote_paths
    assert f"jobs/job-layer-1/layer_20_inner_top_g_tee_1_ctx_{tee_ctx_hash}.png" in uploaded_remote_paths

    jeans_ctx_key = compute_layer_context_cache_key(av_hash, "g_jeans_1", 10, [])
    tee_key = compute_layer_asset_cache_key("av_j_mode3a", "g_tee_1", 20)
    tee_ctx_key = compute_layer_context_cache_key(av_hash, "g_tee_1", 20, ["g_jeans_1"])
    assert cache_table[(tee_ctx_key, "track2_vton")]["inter_pass_qa"]["variant"] == "context"
    assert cache_table[(tee_ctx_key, "track2_vton")]["inter_pass_qa"]["rendered_over"] == ["g_jeans_1"]

    expected_layer_assets = [
        {
            "garment_id": "g_jeans_1",
            "slot": "bottom",
            "z_index": 10,
            "uri": jeans_url,
            "variant": "plain",
            "rendered_over": [],
            "cache_key": jeans_key,
        },
        {
            "garment_id": "g_jeans_1",
            "slot": "bottom",
            "z_index": 10,
            "uri": jeans_ctx_url,
            "variant": "context",
            "rendered_over": [],
            "cache_key": jeans_ctx_key,
        },
        {
            "garment_id": "g_tee_1",
            "slot": "inner_top",
            "z_index": 20,
            "uri": tee_url,
            "variant": "plain",
            "rendered_over": [],
            "cache_key": tee_key,
        },
        {
            "garment_id": "g_tee_1",
            "slot": "inner_top",
            "z_index": 20,
            "uri": tee_ctx_url,
            "variant": "context",
            "rendered_over": ["g_jeans_1"],
            "cache_key": tee_ctx_key,
        },
    ]
    assert out1["result"]["layer_assets"] == expected_layer_assets

    # Job 2 (force_rerender=True so passes run again) MUST NOT re-upload existing plain or context assets
    uploaded_remote_paths.clear()
    job2 = {
        **job1,
        "id": "job-layer-2",
        "payload": {**job1["payload"], "force_rerender": True},
    }
    out2 = worker.process_job(job2)
    assert out2["status"] == "complete"
    assert "jobs/job-layer-2/layer_10_bottom_g_jeans_1.png" not in uploaded_remote_paths
    assert "jobs/job-layer-2/layer_20_inner_top_g_tee_1.png" not in uploaded_remote_paths
    assert f"jobs/job-layer-2/layer_20_inner_top_g_tee_1_ctx_{tee_ctx_hash}.png" not in uploaded_remote_paths
    assert out2["result"]["layer_assets_written"] == []
    # Canonical existing plain + context URIs are still returned in result.layer_assets without overwriting
    assert out2["result"]["layer_assets"] == expected_layer_assets


def test_per_garment_pass_seed_determinism_across_combos() -> None:
    """v46: same garment_id always gets the exact same pass seed across combos & re-renders."""
    # 1) Pure helper determinism + bounded stable hash + retry offset
    s_tee_a = compute_garment_pass_seed(43, "g_tee_1", attempt=1)
    s_tee_b = compute_garment_pass_seed(43, "g_tee_1", attempt=1)
    assert s_tee_a == s_tee_b
    assert 43 <= s_tee_a < 43 + 100000

    # Retry attempt applies a fixed small offset (+1) distinct from attempt 1
    s_tee_retry = compute_garment_pass_seed(43, "g_tee_1", attempt=2)
    assert s_tee_retry == s_tee_a + 1

    # Distinct garments derive distinct seeds
    s_coat = compute_garment_pass_seed(43, "g_coat_1", attempt=1)
    s_jeans = compute_garment_pass_seed(43, "g_jeans_1", attempt=1)
    assert len({s_tee_a, s_coat, s_jeans}) == 3

    # 2) End-to-end DAG: [tee + coat] vs [jeans + tee + coat] pass identical seeds for tee & coat
    avatar = _make_avatar()
    styling = {"tuck_mode": "untucked", "outerwear_closure": "open", "sleeve_style": "full"}
    vram = VRAMResidencyManager(peak_limit_gb=21.5)
    perc = PerceptionSuite(vram, synthetic_mode=True)
    dag = Track2OcclusionDAG(vram, perc, backend="fashn15", synthetic_mode=True)

    recorded_seeds: List[tuple[str, int]] = []
    orig_infer = dag.adapter.infer_single_pass

    def _spy_infer(person_rgb, garment_rgb, mask_f, slot, *, seed=42, **kwargs):
        recorded_seeds.append((slot, seed))
        return orig_infer(person_rgb, garment_rgb, mask_f, slot, seed=seed, **kwargs)

    dag.adapter.infer_single_pass = _spy_infer  # type: ignore[method-assign]

    # Combo A: [tee (pass 1) + coat (pass 2)]
    res_a = dag.render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id={
            "g_tee_1": _make_garment((230, 230, 235)),
            "g_coat_1": _make_garment((80, 95, 70)),
        },
        raw_layers=[
            {"garment_id": "g_tee_1", "slot": "inner_top", "z_index": 20, "size": "M"},
            {"garment_id": "g_coat_1", "slot": "outerwear", "z_index": 30, "size": "L"},
        ],
        raw_styling=styling,
        seed=43,
        width=96,
        height=128,
        allow_track1_escalation=False,
    )
    seeds_a = dict(recorded_seeds)
    recorded_seeds.clear()

    # Combo B: [jeans (pass 1) + tee (pass 2) + coat (pass 3)]
    res_b = dag.render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id={
            "g_jeans_1": _make_garment((30, 60, 140)),
            "g_tee_1": _make_garment((230, 230, 235)),
            "g_coat_1": _make_garment((80, 95, 70)),
        },
        raw_layers=_three_layer_spec(),
        raw_styling=styling,
        seed=43,
        width=96,
        height=128,
        allow_track1_escalation=False,
    )
    seeds_b = dict(recorded_seeds)

    # Even though tee moved from pass 1 -> pass 2 and coat moved from pass 2 -> pass 3,
    # their FASHN seeds MUST be identical.
    assert seeds_a["inner_top"] == seeds_b["inner_top"] == s_tee_a
    assert seeds_a["outerwear"] == seeds_b["outerwear"] == s_coat
    assert seeds_b["bottom"] == s_jeans

    # Telemetry records the exact deterministic seeds too
    telem_a = {t["garment_id"]: t["seed"] for t in res_a.pass_telemetry}
    telem_b = {t["garment_id"]: t["seed"] for t in res_b.pass_telemetry}
    assert telem_a["g_tee_1"] == telem_b["g_tee_1"] == s_tee_a
    assert telem_a["g_coat_1"] == telem_b["g_coat_1"] == s_coat

    # Prefix cache keys remain keyed purely by layers + styling (unaffected by seed)
    prefix_key_1 = compute_pass_prefix_cache_key("av_j_mode3a", _three_layer_spec()[:2], styling)
    prefix_key_2 = compute_pass_prefix_cache_key("av_j_mode3a", _three_layer_spec()[:2], styling)
    assert prefix_key_1 == prefix_key_2


def test_engine_avatar_layers_endpoints_and_avatar_isolation(monkeypatch) -> None:
    try:
        import fastapi  # type: ignore  # noqa: F401
        has_fastapi = True
    except ImportError:
        has_fastapi = False

    if not has_fastapi:
        fake_fastapi = types.ModuleType("fastapi")
        fake_cors = types.ModuleType("fastapi.middleware.cors")

        class _HTTPException(Exception):
            def __init__(self, status_code: int, detail: str) -> None:
                super().__init__(detail)
                self.status_code = status_code
                self.detail = detail

        class _FastAPI:
            def __init__(self, **kwargs: Any) -> None:
                self.routes_map: Dict[tuple[str, str], Any] = {}
                self.state = types.SimpleNamespace()

            def add_middleware(self, *args: Any, **kwargs: Any) -> None:
                pass

            def get(self, path: str, **kwargs: Any):
                def _dec(fn):
                    self.routes_map[("GET", path)] = fn
                    return fn
                return _dec

            def post(self, path: str, **kwargs: Any):
                def _dec(fn):
                    self.routes_map[("POST", path)] = fn
                    return fn
                return _dec

        fake_fastapi.FastAPI = _FastAPI  # type: ignore[attr-defined]
        fake_fastapi.HTTPException = _HTTPException  # type: ignore[attr-defined]
        fake_cors.CORSMiddleware = object  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "fastapi", fake_fastapi)
        monkeypatch.setitem(sys.modules, "fastapi.middleware", types.ModuleType("fastapi.middleware"))
        monkeypatch.setitem(sys.modules, "fastapi.middleware.cors", fake_cors)

    app_mod = importlib.import_module("approach2_engine.app")
    importlib.reload(app_mod)

    repo = Approach2Repository()  # in-memory mode
    avatar_a = "av_userA_mode3a"
    avatar_b = "av_userB_mode3a"
    hash_a = engine_avatar_hash(avatar_a)
    hash_b = engine_avatar_hash(avatar_b)

    # Seed out-of-order layer assets for avatar A
    repo.save_cached_render(
        cache_key=engine_layer_key(avatar_a, "g_coat_1", 30),
        outfit_id=f"layer:{hash_a}:g_coat_1",
        engine="track2_vton",
        render_uri="https://cdn.test/layer_30_outerwear_g_coat_1.png",
        inter_pass_qa={
            "asset_kind": "layer",
            "avatar_hash": hash_a,
            "avatar_id": avatar_a,
            "garment_id": "g_coat_1",
            "slot": "outerwear",
            "z_index": 30,
            "source_combo_key": "combo_a",
        },
    )
    repo.save_cached_render(
        cache_key=engine_layer_key(avatar_a, "g_jeans_1", 10),
        outfit_id=f"layer:{hash_a}:g_jeans_1",
        engine="track2_vton",
        render_uri="https://cdn.test/layer_10_bottom_g_jeans_1.png",
        inter_pass_qa={
            "asset_kind": "layer",
            "avatar_hash": hash_a,
            "avatar_id": avatar_a,
            "garment_id": "g_jeans_1",
            "slot": "bottom",
            "z_index": 10,
            "source_combo_key": "combo_a",
        },
    )
    # Seed non-layer rows (full render + prefix) for avatar A -> must be excluded
    repo.save_cached_render(
        cache_key="full_combo_hash_not_layer",
        outfit_id="out_a",
        engine="track2_vton",
        render_uri="https://cdn.test/full_render.png",
        inter_pass_qa={"passed": True},
    )
    # Seed layer asset for DIFFERENT avatar B -> must NEVER leak to avatar A
    repo.save_cached_render(
        cache_key=engine_layer_key(avatar_b, "g_other_tee", 20),
        outfit_id=f"layer:{hash_b}:g_other_tee",
        engine="track2_vton",
        render_uri="https://cdn.test/layer_20_inner_top_g_other_tee.png",
        inter_pass_qa={
            "asset_kind": "layer",
            "avatar_hash": hash_b,
            "avatar_id": avatar_b,
            "garment_id": "g_other_tee",
            "slot": "inner_top",
            "z_index": 20,
        },
    )

    app = app_mod.create_app(repo=repo)
    if has_fastapi:
        get_layers_fn = next(
            r.endpoint for r in app.routes if getattr(r, "path", None) == "/v2/avatar/{avatar_id}/layers"
        )
        refresh_layers_fn = next(
            r.endpoint
            for r in app.routes
            if getattr(r, "path", None) == "/v2/avatar/{avatar_id}/layers/refresh"
        )
    else:
        get_layers_fn = app.routes_map[("GET", "/v2/avatar/{avatar_id}/layers")]
        refresh_layers_fn = app.routes_map[("POST", "/v2/avatar/{avatar_id}/layers/refresh")]

    res_a = get_layers_fn(avatar_a)
    assert res_a.avatar_id == avatar_a
    assert res_a.avatar_hash == hash_a
    assert [l.garment_id for l in res_a.layers] == ["g_jeans_1", "g_coat_1"]
    assert [l.z_index for l in res_a.layers] == [10, 30]
    assert res_a.layers[0].slot == "bottom"
    assert res_a.layers[0].uri == "https://cdn.test/layer_10_bottom_g_jeans_1.png"

    # Refresh endpoint returns identical z-sorted list
    refreshed = refresh_layers_fn(avatar_a)
    assert [l.model_dump() for l in refreshed.layers] == [l.model_dump() for l in res_a.layers]

    # Avatar B sees ONLY its own garment
    res_b = get_layers_fn(avatar_b)
    assert [l.garment_id for l in res_b.layers] == ["g_other_tee"]

    # Verify PostgREST query params when Supabase mode is active
    supa_repo = Approach2Repository(supabase_url="https://example.supabase.co", service_role_key="svc")
    mock_resp = MagicMock()
    mock_resp.json.return_value = []
    supa_repo.session = MagicMock()
    supa_repo.session.get.return_value = mock_resp
    supa_repo.list_layer_assets_for_avatar(avatar_a)
    _, kwargs = supa_repo.session.get.call_args
    assert kwargs["params"]["cache_key"] == "like.*-layer"
    assert kwargs["params"]["inter_pass_qa->>asset_kind"] == "eq.layer"
    assert kwargs["params"]["inter_pass_qa->>avatar_hash"] == f"eq.{hash_a}"


# ---------------------------------------------------------------------------
# v47 Context-Pair Draped Layer Asset Tests
# ---------------------------------------------------------------------------


def test_layer_context_cache_key_parity_and_isolation() -> None:
    """v47: compute_layer_context_cache_key matches byte-for-byte between worker and engine."""
    aid = "av_subj42_mode3a"
    av_hash = compute_avatar_hash(aid)
    assert av_hash == engine_avatar_hash(aid)

    # Order & duplicate invariance for context garment IDs
    assert compute_context_hash(["g_tee_1", "g_jeans_1"]) == compute_context_hash(
        ["g_jeans_1", "g_tee_1", "g_jeans_1"]
    )
    assert compute_context_hash(["g_tee_1", "g_jeans_1"]) == engine_context_hash(
        ["g_jeans_1", "g_tee_1"]
    )

    k_worker = compute_layer_context_cache_key(av_hash, "g_coat_1", 30, ["g_tee_1", "g_jeans_1"])
    k_engine = engine_layer_context_key(av_hash, "g_coat_1", 30, ["g_jeans_1", "g_tee_1"])
    assert k_worker == k_engine
    assert k_worker.endswith("-layer")
    assert len(k_worker) == 64 + len("-layer")

    # Empty context key still distinct from v45 plain key
    k_plain = compute_layer_asset_cache_key(aid, "g_coat_1", 30)
    k_empty_ctx = compute_layer_context_cache_key(av_hash, "g_coat_1", 30, [])
    assert k_empty_ctx == engine_layer_context_key(av_hash, "g_coat_1", 30, [])
    assert k_empty_ctx != k_plain
    assert k_worker != k_plain

    # Distinct across avatar_hash, garment_id, z_index, and underlying context set
    k_other_av = compute_layer_context_cache_key(
        compute_avatar_hash("av_other_mode3a"), "g_coat_1", 30, ["g_jeans_1", "g_tee_1"]
    )
    k_other_g = compute_layer_context_cache_key(av_hash, "g_coat_2", 30, ["g_jeans_1", "g_tee_1"])
    k_other_z = compute_layer_context_cache_key(av_hash, "g_coat_1", 25, ["g_jeans_1", "g_tee_1"])
    k_other_ctx = compute_layer_context_cache_key(av_hash, "g_coat_1", 30, ["g_jeans_1", "g_tee_2"])
    assert len({k_worker, k_empty_ctx, k_plain, k_other_av, k_other_g, k_other_z, k_other_ctx}) == 7


def test_extract_context_layer_asset_rgba_slot_mask_intersect_combo_render() -> None:
    """v47: context asset equals slot_mask ∩ final combo render pixels (not flat cutout)."""
    h, w = 64, 48
    # Simulate combo render with draped shadow gradient inside coat region + tee in center corridor
    combo_rgb = np.full((h, w, 3), (225, 225, 230), dtype=np.uint8)
    combo_rgb[12:44, 10:20] = (65, 80, 60)   # left coat lapel draped over tee
    combo_rgb[12:44, 28:38] = (55, 70, 50)   # right coat lapel with shadow
    combo_rgb[12:44, 20:28] = (240, 240, 245)  # inner tee exposed in open corridor

    coat_slot_mask = np.zeros((h, w), dtype=np.float32)
    coat_slot_mask[12:44, 10:20] = 1.0
    coat_slot_mask[12:44, 28:38] = 1.0
    coat_slot_mask[12:44, 20:21] = 0.5  # feathered lapel-to-tee edge

    ctx_rgba = extract_context_layer_asset_rgba(combo_rgb, coat_slot_mask)
    assert ctx_rgba is not None
    assert ctx_rgba.shape == (h, w, 4)

    # Coat lapels preserve exact combo-rendered draped RGB + alpha=255
    assert np.all(ctx_rgba[12:44, 10:20, :3] == np.array([65, 80, 60], dtype=np.uint8))
    assert np.all(ctx_rgba[12:44, 10:20, 3] == 255)
    assert np.all(ctx_rgba[12:44, 28:38, :3] == np.array([55, 70, 50], dtype=np.uint8))
    assert np.all(ctx_rgba[12:44, 28:38, 3] == 255)

    # Feathered edge keeps combo RGB & proportional alpha
    assert np.all(ctx_rgba[12:44, 20:21, 3] == 128)
    assert np.all(ctx_rgba[12:44, 20:21, :3] == np.array([240, 240, 245], dtype=np.uint8))

    # Open inner tee corridor & background are strictly transparent (0, 0, 0, 0)
    assert np.all(ctx_rgba[12:44, 21:28, :] == 0)
    assert np.all(ctx_rgba[:12, :, :] == 0)
    assert np.all(ctx_rgba[44:, :, :] == 0)

    # Empty mask returns None
    assert extract_context_layer_asset_rgba(combo_rgb, np.zeros((h, w), dtype=np.float32)) is None


def test_dag_context_variant_independent_idempotency_and_prefix_hit_rendered_over() -> None:
    """v47: swapping an inner layer skips existing plain coat while writing new context coat,
    and prefix-cached earlier layers still populate rendered_over for newly run outer passes."""
    avatar = _make_avatar()
    styling = {"tuck_mode": "untucked", "outerwear_closure": "open", "sleeve_style": "full"}
    layer_store = _InMemoryLayerStore()
    prefix_rows: Dict[tuple[str, str], Dict[str, Any]] = {}
    prefix_imgs: Dict[str, np.ndarray] = {}

    def _prefix_lookup(pkey: str, eng: str) -> Optional[Dict[str, Any]]:
        return prefix_rows.get((pkey, eng))

    def _prefix_load(uri: str) -> Optional[np.ndarray]:
        return prefix_imgs.get(uri)

    def _prefix_store(pass_idx: int, pkey: str, eng: str, rgb: np.ndarray, meta: Dict[str, Any]) -> None:
        uri = f"mem://prefix/{pkey[:10]}_p{pass_idx}.png"
        prefix_imgs[uri] = rgb.copy()
        prefix_rows[(pkey, eng)] = {"cache_key": pkey, "engine": eng, "render_uri": uri, "inter_pass_qa": dict(meta)}

    vram = VRAMResidencyManager(peak_limit_gb=21.5)
    perc = PerceptionSuite(vram, synthetic_mode=True)
    dag = Track2OcclusionDAG(vram, perc, backend="fashn15", synthetic_mode=True)

    # Run 1: [jeans_1, tee_1, coat_1]
    res1 = dag.render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id={
            "g_jeans_1": _make_garment((30, 60, 140)),
            "g_tee_1": _make_garment((230, 230, 235)),
            "g_coat_1": _make_garment((80, 95, 70)),
        },
        raw_layers=_three_layer_spec(),
        raw_styling=styling,
        width=96,
        height=128,
        allow_track1_escalation=False,
        avatar_id="av_j_mode3a",
        prefix_cache_lookup=_prefix_lookup,
        prefix_cache_load_image=_prefix_load,
        prefix_cache_store=_prefix_store,
        layer_asset_lookup=layer_store.lookup,
        layer_asset_store=layer_store.store,
        source_combo_key="combo_1",
    )
    assert len(res1.layer_assets_written) == 6

    # Run 2: swap inner shirt to tee_2, keep jeans_1 + coat_1
    # - jeans_1: plain & context([]) already exist -> both skipped
    # - tee_2: plain & context([g_jeans_1]) -> both written
    # - coat_1: plain ALREADY EXISTS -> skipped; context([g_jeans_1, g_tee_2]) -> WRITTEN!
    res2 = dag.render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id={
            "g_jeans_1": _make_garment((30, 60, 140)),
            "g_tee_2": _make_garment((40, 55, 110)),
            "g_coat_1": _make_garment((80, 95, 70)),
        },
        raw_layers=_three_layer_spec(top_id="g_tee_2"),
        raw_styling=styling,
        width=96,
        height=128,
        allow_track1_escalation=False,
        avatar_id="av_j_mode3a",
        layer_asset_lookup=layer_store.lookup,
        layer_asset_store=layer_store.store,
        source_combo_key="combo_2",
    )
    assert [(a["garment_id"], a["variant"], a["rendered_over"]) for a in res2.layer_assets_written] == [
        ("g_tee_2", "plain", []),
        ("g_tee_2", "context", ["g_jeans_1"]),
        ("g_coat_1", "context", ["g_jeans_1", "g_tee_2"]),
    ]

    # Run 3: swap ONLY coat to coat_2 over [jeans_1, tee_1] WITH prefix cache enabled ->
    # jeans_1 + tee_1 hit prefix cache (2 passes skipped), ONLY coat_2 runs,
    # and coat_2's context asset MUST still record rendered_over == ["g_jeans_1", "g_tee_1"]!
    res3 = dag.render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id={
            "g_jeans_1": _make_garment((30, 60, 140)),
            "g_tee_1": _make_garment((230, 230, 235)),
            "g_coat_2": _make_garment((140, 40, 40)),
        },
        raw_layers=_three_layer_spec(outer_id="g_coat_2"),
        raw_styling=styling,
        width=96,
        height=128,
        allow_track1_escalation=False,
        avatar_id="av_j_mode3a",
        prefix_cache_lookup=_prefix_lookup,
        prefix_cache_load_image=_prefix_load,
        prefix_cache_store=_prefix_store,
        layer_asset_lookup=layer_store.lookup,
        layer_asset_store=layer_store.store,
        source_combo_key="combo_3",
    )
    assert res3.prefix_cache_hit is True
    assert res3.prefix_passes_skipped == 2
    assert [(a["garment_id"], a["variant"], a["rendered_over"]) for a in res3.layer_assets_written] == [
        ("g_coat_2", "plain", []),
        ("g_coat_2", "context", ["g_jeans_1", "g_tee_1"]),
    ]


def test_engine_avatar_layers_returns_both_plain_and_context_variants(monkeypatch) -> None:
    """v47: GET /v2/avatar/{avatar_id}/layers returns plain + multiple context variants + rendered_over."""
    try:
        import fastapi  # type: ignore  # noqa: F401
        has_fastapi = True
    except ImportError:
        has_fastapi = False

    if not has_fastapi:
        fake_fastapi = types.ModuleType("fastapi")
        fake_cors = types.ModuleType("fastapi.middleware.cors")

        class _HTTPException(Exception):
            def __init__(self, status_code: int, detail: str) -> None:
                super().__init__(detail)
                self.status_code = status_code
                self.detail = detail

        class _FastAPI:
            def __init__(self, **kwargs: Any) -> None:
                self.routes_map: Dict[tuple[str, str], Any] = {}
                self.state = types.SimpleNamespace()

            def add_middleware(self, *args: Any, **kwargs: Any) -> None:
                pass

            def get(self, path: str, **kwargs: Any):
                def _dec(fn):
                    self.routes_map[("GET", path)] = fn
                    return fn
                return _dec

            def post(self, path: str, **kwargs: Any):
                def _dec(fn):
                    self.routes_map[("POST", path)] = fn
                    return fn
                return _dec

        fake_fastapi.FastAPI = _FastAPI  # type: ignore[attr-defined]
        fake_fastapi.HTTPException = _HTTPException  # type: ignore[attr-defined]
        fake_cors.CORSMiddleware = object  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "fastapi", fake_fastapi)
        monkeypatch.setitem(sys.modules, "fastapi.middleware", types.ModuleType("fastapi.middleware"))
        monkeypatch.setitem(sys.modules, "fastapi.middleware.cors", fake_cors)

    app_mod = importlib.import_module("approach2_engine.app")
    importlib.reload(app_mod)
    repo = Approach2Repository()
    avatar_a = "av_ctx_userA_mode3a"
    avatar_b = "av_ctx_userB_mode3a"
    hash_a = engine_avatar_hash(avatar_a)
    hash_b = engine_avatar_hash(avatar_b)

    # Legacy v45 plain row (no variant/rendered_over keys) -> defaults to variant='plain', rendered_over=[]
    repo.save_cached_render(
        cache_key=engine_layer_key(avatar_a, "g_jeans_1", 10),
        outfit_id=f"layer:{hash_a}:g_jeans_1",
        engine="track2_vton",
        render_uri="https://cdn.test/layer_10_bottom_g_jeans_1.png",
        inter_pass_qa={
            "asset_kind": "layer",
            "avatar_hash": hash_a,
            "avatar_id": avatar_a,
            "garment_id": "g_jeans_1",
            "slot": "bottom",
            "z_index": 10,
        },
    )
    # Coat plain + TWO distinct context variants for avatar A
    coat_plain_key = engine_layer_key(avatar_a, "g_coat_1", 30)
    coat_ctx1_key = engine_layer_context_key(hash_a, "g_coat_1", 30, ["g_jeans_1", "g_tee_1"])
    coat_ctx2_key = engine_layer_context_key(hash_a, "g_coat_1", 30, ["g_jeans_1", "g_tee_2"])
    repo.save_cached_render(
        cache_key=coat_plain_key,
        outfit_id=f"layer:{hash_a}:g_coat_1",
        engine="track2_vton",
        render_uri="https://cdn.test/layer_30_outerwear_g_coat_1.png",
        inter_pass_qa={
            "asset_kind": "layer",
            "variant": "plain",
            "avatar_hash": hash_a,
            "avatar_id": avatar_a,
            "garment_id": "g_coat_1",
            "slot": "outerwear",
            "z_index": 30,
            "rendered_over": [],
        },
    )
    repo.save_cached_render(
        cache_key=coat_ctx1_key,
        outfit_id=f"layer:{hash_a}:g_coat_1:ctx:1",
        engine="track2_vton",
        render_uri="https://cdn.test/layer_30_outerwear_g_coat_1_ctx_tee1.png",
        inter_pass_qa={
            "asset_kind": "layer",
            "variant": "context",
            "avatar_hash": hash_a,
            "avatar_id": avatar_a,
            "garment_id": "g_coat_1",
            "slot": "outerwear",
            "z_index": 30,
            "rendered_over": ["g_tee_1", "g_jeans_1"],  # unsorted input -> normalized sorted
        },
    )
    repo.save_cached_render(
        cache_key=coat_ctx2_key,
        outfit_id=f"layer:{hash_a}:g_coat_1:ctx:2",
        engine="track2_vton",
        render_uri="https://cdn.test/layer_30_outerwear_g_coat_1_ctx_tee2.png",
        inter_pass_qa={
            "asset_kind": "layer",
            "variant": "context",
            "avatar_hash": hash_a,
            "avatar_id": avatar_a,
            "garment_id": "g_coat_1",
            "slot": "outerwear",
            "z_index": 30,
            "rendered_over": ["g_jeans_1", "g_tee_2"],
        },
    )
    # Different avatar B context variant -> must never leak into avatar A
    repo.save_cached_render(
        cache_key=engine_layer_context_key(hash_b, "g_coat_1", 30, ["g_jeans_1", "g_tee_1"]),
        outfit_id=f"layer:{hash_b}:g_coat_1:ctx:1",
        engine="track2_vton",
        render_uri="https://cdn.test/avatarB_coat_ctx.png",
        inter_pass_qa={
            "asset_kind": "layer",
            "variant": "context",
            "avatar_hash": hash_b,
            "avatar_id": avatar_b,
            "garment_id": "g_coat_1",
            "slot": "outerwear",
            "z_index": 30,
            "rendered_over": ["g_jeans_1", "g_tee_1"],
        },
    )

    app = app_mod.create_app(repo=repo)
    if has_fastapi:
        get_layers_fn = next(
            r.endpoint for r in app.routes if getattr(r, "path", None) == "/v2/avatar/{avatar_id}/layers"
        )
    else:
        get_layers_fn = app.routes_map[("GET", "/v2/avatar/{avatar_id}/layers")]
    res_a = get_layers_fn(avatar_a)
    assert [(l.garment_id, l.variant, l.rendered_over, l.uri) for l in res_a.layers] == [
        ("g_jeans_1", "plain", [], "https://cdn.test/layer_10_bottom_g_jeans_1.png"),
        ("g_coat_1", "plain", [], "https://cdn.test/layer_30_outerwear_g_coat_1.png"),
        (
            "g_coat_1",
            "context",
            ["g_jeans_1", "g_tee_1"],
            "https://cdn.test/layer_30_outerwear_g_coat_1_ctx_tee1.png",
        ),
        (
            "g_coat_1",
            "context",
            ["g_jeans_1", "g_tee_2"],
            "https://cdn.test/layer_30_outerwear_g_coat_1_ctx_tee2.png",
        ),
    ]
    # Verify exact cache_key parity with worker helper
    assert res_a.layers[2].cache_key == compute_layer_context_cache_key(
        hash_a, "g_coat_1", 30, ["g_jeans_1", "g_tee_1"]
    )
    assert res_a.layers[3].cache_key == compute_layer_context_cache_key(
        hash_a, "g_coat_1", 30, ["g_jeans_1", "g_tee_2"]
    )

    res_b = get_layers_fn(avatar_b)
    assert [(l.garment_id, l.variant, l.rendered_over) for l in res_b.layers] == [
        ("g_coat_1", "context", ["g_jeans_1", "g_tee_1"])
    ]
