"""Unit tests for Track-2 pass-level incremental prefix caching (v44).

Covers dossier §4:
  - Prefix key computation invariance (input layer order irrelevant; exact subset identity;
    byte-for-byte parity with `approach2_engine.cache_key.compute_outfit_cache_key`).
  - Prefix hit skips cached passes (assert FASHN15 / adapter call count reduced), downloads
    intermediate image, re-runs perception to rebuild landmarks/masks, and carries exact
    `current_rgb` into the first changed pass.
  - Prefix miss (e.g. swapping z=10 bottom) renders all passes.
  - Payload garment_ids mismatch is rejected safely.
  - Failed passes (catastrophic QA failure or Track-1 escalation) are NEVER cached.
  - End-to-end `Approach2Worker.process_job` + `Approach2SupabaseClient.get_render_cache`
    uploads `jobs/<job_id>/pass_<n>_prefix.png` and reuses prefixes on subsequent swaps.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import numpy as np
from PIL import Image

from approach2_engine.cache_key import compute_outfit_cache_key as engine_compute_cache_key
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
    Track2OcclusionDAG,
    compute_outfit_cache_key,
    compute_pass_prefix_cache_key,
    is_pass_qa_cacheable,
)
from approach2_worker.vram_manager import VRAMResidencyManager
from approach2_worker.worker import Approach2Worker


def _make_avatar(h: int = 128, w: int = 96) -> np.ndarray:
    img = np.full((h, w, 3), (210, 200, 195), dtype=np.uint8)
    # Distinct torso / leg block so synthetic perception finds person silhouette cleanly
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


class _InMemoryPrefixCache:
    """Simulates `approach2_render_cache` + object storage for deterministic DAG tests."""

    def __init__(self) -> None:
        self.rows: Dict[tuple[str, str], Dict[str, Any]] = {}
        self.images: Dict[str, np.ndarray] = {}
        self.stores: List[Dict[str, Any]] = []
        self.lookups: List[tuple[str, str]] = []

    def lookup(self, cache_key: str, engine: str) -> Optional[Dict[str, Any]]:
        self.lookups.append((cache_key, engine))
        return self.rows.get((cache_key, engine))

    def load_image(self, uri: str) -> Optional[np.ndarray]:
        arr = self.images.get(uri)
        return arr.copy() if arr is not None else None

    def store(
        self,
        pass_index: int,
        cache_key: str,
        engine: str,
        rgb: np.ndarray,
        meta: Dict[str, Any],
    ) -> None:
        uri = f"mem://jobs/job_test/pass_{pass_index}_prefix.png"
        self.images[uri] = rgb.copy()
        row = {
            "cache_key": cache_key,
            "engine": engine,
            "outfit_id": f"out_test:pass_{pass_index}",
            "render_uri": uri,
            "inter_pass_qa": dict(meta),
        }
        self.rows[(cache_key, engine)] = row
        self.stores.append(row)


def _build_recording_dag(calls: List[Dict[str, Any]]) -> Track2OcclusionDAG:
    """Create a Track2OcclusionDAG with a mock adapter that stamps unique per-garment signatures."""
    vram = VRAMResidencyManager(peak_limit_gb=21.5)
    perc = PerceptionSuite(vram, synthetic_mode=True)
    dag = Track2OcclusionDAG(vram, perc, backend="fashn15", synthetic_mode=True)

    orig_infer = dag.adapter.infer_single_pass

    def _recording_infer(
        person_rgb: np.ndarray,
        garment_rgb: np.ndarray,
        mask_f: np.ndarray,
        slot: str,
        *,
        seed: int = 42,
        apply_box_mask: bool = False,
        garment_photo_type: str = "flat-lay",
        garment_image_kind: str = "cutout",
    ) -> np.ndarray:
        calls.append(
            {
                "slot": slot,
                "seed": seed,
                "person_rgb": person_rgb.copy(),
                "garment_color": tuple(int(c) for c in garment_rgb[0, 0]),
            }
        )
        out = orig_infer(
            person_rgb,
            garment_rgb,
            mask_f,
            slot,
            seed=seed,
            apply_box_mask=apply_box_mask,
            garment_photo_type=garment_photo_type,
            garment_image_kind=garment_image_kind,
        )
        return out

    dag.adapter.infer_single_pass = _recording_infer  # type: ignore[method-assign]
    return dag


def test_prefix_cache_key_order_invariance_and_subset_identity() -> None:
    avatar_id = "av_subj42_mode3a"
    styling = {"tuck_mode": "untucked", "outerwear_closure": "open", "sleeve_style": "full"}
    jeans = {"garment_id": "g_jeans_1", "slot": "bottom", "z_index": 10, "size": "32x30"}
    tee = {"garment_id": "g_tee_1", "slot": "inner_top", "z_index": 20, "size": "M"}
    coat = {"garment_id": "g_coat_1", "slot": "outerwear", "z_index": 30, "size": "L"}

    # 1) Input order invariance
    k_ab = compute_pass_prefix_cache_key(avatar_id, [jeans, tee], styling, engine_version="a2-v2.0")
    k_ba = compute_pass_prefix_cache_key(avatar_id, [tee, jeans], styling, engine_version="a2-v2.0")
    assert k_ab == k_ba

    # 2) Exact byte-for-byte parity with engine compute_outfit_cache_key(..., engine_version + '-pass')
    k_engine = engine_compute_cache_key(
        avatar_id, [jeans, tee], styling, engine_version="a2-v2.0-pass"
    )
    assert k_ab == k_engine
    assert compute_outfit_cache_key(avatar_id, [jeans, tee], styling, "a2-v2.0") == engine_compute_cache_key(
        avatar_id, [jeans, tee], styling, "a2-v2.0"
    )

    # 3) Prefix key does NOT collide with full-combo key
    k_full = compute_outfit_cache_key(avatar_id, [jeans, tee], styling, engine_version="a2-v2.0")
    assert k_ab != k_full

    # 4) Exact subset identity: different prefix lengths, garments, sizes, styling, or avatars differ
    k_1 = compute_pass_prefix_cache_key(avatar_id, [jeans], styling, engine_version="a2-v2.0")
    k_3 = compute_pass_prefix_cache_key(avatar_id, [jeans, tee, coat], styling, engine_version="a2-v2.0")
    k_diff_g = compute_pass_prefix_cache_key(
        avatar_id,
        [jeans, {**tee, "garment_id": "g_tee_2"}],
        styling,
        engine_version="a2-v2.0",
    )
    k_diff_size = compute_pass_prefix_cache_key(
        avatar_id,
        [jeans, {**tee, "size": "L"}],
        styling,
        engine_version="a2-v2.0",
    )
    k_diff_styling = compute_pass_prefix_cache_key(
        avatar_id,
        [jeans, tee],
        {**styling, "tuck_mode": "tucked"},
        engine_version="a2-v2.0",
    )
    k_diff_avatar = compute_pass_prefix_cache_key(
        "av_other_mode3a", [jeans, tee], styling, engine_version="a2-v2.0"
    )

    assert len({k_1, k_ab, k_3, k_diff_g, k_diff_size, k_diff_styling, k_diff_avatar}) == 7


def test_prefix_hit_skips_cached_passes_and_carries_cached_rgb(capsys) -> None:
    avatar = _make_avatar()
    styling = {"tuck_mode": "untucked", "outerwear_closure": "open", "sleeve_style": "full"}
    cache = _InMemoryPrefixCache()
    calls_run1: List[Dict[str, Any]] = []
    dag1 = _build_recording_dag(calls_run1)

    g_imgs_1 = {
        "g_jeans_1": _make_garment((30, 60, 140)),
        "g_tee_1": _make_garment((230, 230, 235)),
        "g_coat_1": _make_garment((80, 95, 70)),
    }
    res1 = dag1.render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id=g_imgs_1,
        raw_layers=_three_layer_spec(),
        raw_styling=styling,
        width=96,
        height=128,
        allow_track1_escalation=False,
        avatar_id="av_j_mode3a",
        engine_version="a2-v2.0",
        cache_engine="track2_vton",
        prefix_cache_lookup=cache.lookup,
        prefix_cache_load_image=cache.load_image,
        prefix_cache_store=cache.store,
    )

    # Cold run: 3 passes executed, 3 prefix rows cached
    assert res1.prefix_cache_hit is False
    assert res1.prefix_passes_skipped == 0
    assert [c["slot"] for c in calls_run1] == ["bottom", "inner_top", "outerwear"]
    assert len(cache.stores) == 3
    assert cache.stores[0]["inter_pass_qa"]["pass_prefix"] == ["g_jeans_1"]
    assert cache.stores[1]["inter_pass_qa"]["pass_prefix"] == ["g_jeans_1", "g_tee_1"]
    assert cache.stores[2]["inter_pass_qa"]["pass_prefix"] == ["g_jeans_1", "g_tee_1", "g_coat_1"]
    assert "z_order" in cache.stores[1]["inter_pass_qa"]

    # Stamp a recognizable non-locked marker onto the cached pass-2 image to prove
    # pass 3 literally receives the downloaded cached intermediate RGB (not avatar_rgb).
    pass2_uri = cache.stores[1]["render_uri"]
    cached_pass2_img = cache.images[pass2_uri].copy()
    cached_pass2_img[60:64, 44:48] = (12, 234, 56)
    cache.images[pass2_uri] = cached_pass2_img

    # Run 2: swap ONLY outerwear (g_coat_1 -> g_coat_2). Passes 1 & 2 MUST be skipped.
    calls_run2: List[Dict[str, Any]] = []
    dag2 = _build_recording_dag(calls_run2)
    perc_calls = 0
    orig_analyze = dag2.perception.analyze_person

    def _counting_analyze(rgb: np.ndarray):
        nonlocal perc_calls
        perc_calls += 1
        return orig_analyze(rgb)

    dag2.perception.analyze_person = _counting_analyze  # type: ignore[method-assign]

    g_imgs_2 = {
        "g_jeans_1": _make_garment((30, 60, 140)),
        "g_tee_1": _make_garment((230, 230, 235)),
        "g_coat_2": _make_garment((140, 45, 45)),
    }
    capsys.readouterr()
    res2 = dag2.render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id=g_imgs_2,
        raw_layers=_three_layer_spec(outer_id="g_coat_2"),
        raw_styling=styling,
        width=96,
        height=128,
        allow_track1_escalation=False,
        avatar_id="av_j_mode3a",
        engine_version="a2-v2.0",
        cache_engine="track2_vton",
        prefix_cache_lookup=cache.lookup,
        prefix_cache_load_image=cache.load_image,
        prefix_cache_store=cache.store,
    )
    out_log = capsys.readouterr().out

    assert res2.prefix_cache_hit is True
    assert res2.prefix_passes_skipped == 2
    assert "[track2] PREFIX CACHE HIT layers=2 (g_jeans_1,g_tee_1) — skipping 2 passes" in out_log
    # FASHN15 adapter called ONLY ONCE (pass 3 outerwear) instead of 3 times
    assert len(calls_run2) == 1
    assert calls_run2[0]["slot"] == "outerwear"
    assert calls_run2[0]["garment_color"] == (140, 45, 45)
    # Carried current_rgb into pass 3 is the EXACT cached pass-2 intermediate image
    assert np.array_equal(calls_run2[0]["person_rgb"], cached_pass2_img)
    # Perception ran on avatar + on loaded cached image + during pass 3
    assert perc_calls >= 4


def test_prefix_swap_shirt_skips_one_and_swap_bottom_misses_all() -> None:
    avatar = _make_avatar()
    styling = {"tuck_mode": "untucked", "outerwear_closure": "open", "sleeve_style": "full"}
    cache = _InMemoryPrefixCache()

    # Seed cache with [jeans_1, tee_1, coat_1]
    calls_seed: List[Dict[str, Any]] = []
    _build_recording_dag(calls_seed).render_outfit(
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
        prefix_cache_lookup=cache.lookup,
        prefix_cache_load_image=cache.load_image,
        prefix_cache_store=cache.store,
    )
    assert len(calls_seed) == 3

    # Swap shirt (z=20): hits pass-1 prefix [jeans_1], skips 1 pass, runs 2 passes (shirt + coat)
    calls_shirt: List[Dict[str, Any]] = []
    res_shirt = _build_recording_dag(calls_shirt).render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id={
            "g_jeans_1": _make_garment((30, 60, 140)),
            "g_tee_2": _make_garment((40, 130, 90)),
            "g_coat_1": _make_garment((80, 95, 70)),
        },
        raw_layers=_three_layer_spec(top_id="g_tee_2"),
        raw_styling=styling,
        width=96,
        height=128,
        allow_track1_escalation=False,
        avatar_id="av_j_mode3a",
        prefix_cache_lookup=cache.lookup,
        prefix_cache_load_image=cache.load_image,
        prefix_cache_store=cache.store,
    )
    assert res_shirt.prefix_cache_hit is True
    assert res_shirt.prefix_passes_skipped == 1
    assert [c["slot"] for c in calls_shirt] == ["inner_top", "outerwear"]

    # Swap bottom (z=10): z-order prefix {jeans_2} misses pass 1 -> renders ALL 3 passes
    calls_bottom: List[Dict[str, Any]] = []
    res_bottom = _build_recording_dag(calls_bottom).render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id={
            "g_jeans_2": _make_garment((90, 80, 65)),
            "g_tee_1": _make_garment((230, 230, 235)),
            "g_coat_1": _make_garment((80, 95, 70)),
        },
        raw_layers=_three_layer_spec(bottom_id="g_jeans_2"),
        raw_styling=styling,
        width=96,
        height=128,
        allow_track1_escalation=False,
        avatar_id="av_j_mode3a",
        prefix_cache_lookup=cache.lookup,
        prefix_cache_load_image=cache.load_image,
        prefix_cache_store=cache.store,
    )
    assert res_bottom.prefix_cache_hit is False
    assert res_bottom.prefix_passes_skipped == 0
    assert [c["slot"] for c in calls_bottom] == ["bottom", "inner_top", "outerwear"]


def test_prefix_cache_rejects_mismatched_payload_gids() -> None:
    avatar = _make_avatar()
    styling = {"tuck_mode": "untucked", "outerwear_closure": "open", "sleeve_style": "full"}
    cache = _InMemoryPrefixCache()

    layers = _three_layer_spec()[:2]  # [jeans_1, tee_1]
    pkey = compute_pass_prefix_cache_key("av_j_mode3a", layers[:1], styling, engine_version="a2-v2.0")
    cache.images["mem://poison.png"] = np.zeros((128, 96, 3), dtype=np.uint8)
    cache.rows[(pkey, "track2_vton")] = {
        "cache_key": pkey,
        "engine": "track2_vton",
        "outfit_id": "out_poison",
        "render_uri": "mem://poison.png",
        "inter_pass_qa": {"pass_prefix": ["g_WRONG_GARMENT"], "passed": True},
    }

    calls: List[Dict[str, Any]] = []
    res = _build_recording_dag(calls).render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id={
            "g_jeans_1": _make_garment((30, 60, 140)),
            "g_tee_1": _make_garment((230, 230, 235)),
        },
        raw_layers=layers,
        raw_styling=styling,
        width=96,
        height=128,
        allow_track1_escalation=False,
        avatar_id="av_j_mode3a",
        prefix_cache_lookup=cache.lookup,
        prefix_cache_load_image=cache.load_image,
        prefix_cache_store=cache.store,
    )
    assert res.prefix_cache_hit is False
    assert res.prefix_passes_skipped == 0
    assert [c["slot"] for c in calls] == ["bottom", "inner_top"]


def test_failed_pass_is_never_cached(monkeypatch) -> None:
    # 1) Direct policy check
    assert is_pass_qa_cacheable({"passed": True, "ip1_arcface": 0.91, "ip4_head_height_px": 140.0}) is True
    assert is_pass_qa_cacheable({"passed": False, "warnings": ["soft hem warning"], "ip1_arcface": 0.85, "ip4_head_height_px": 120.0}) is True
    assert is_pass_qa_cacheable({"passed": False, "warnings": []}) is False
    assert is_pass_qa_cacheable({"passed": False, "warnings": ["face lost"], "ip1_arcface": 0.2, "ip4_head_height_px": 0.0}) is False

    # 2) DAG integration: catastrophic QA failure must NOT call prefix_cache_store
    avatar = _make_avatar()
    styling = {"tuck_mode": "untucked", "outerwear_closure": "open", "sleeve_style": "full"}
    cache = _InMemoryPrefixCache()
    calls: List[Dict[str, Any]] = []
    dag = _build_recording_dag(calls)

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

    dag.render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id={"g_jeans_1": _make_garment((30, 60, 140))},
        raw_layers=[{"garment_id": "g_jeans_1", "slot": "bottom", "z_index": 10, "size": "32x30"}],
        raw_styling=styling,
        width=96,
        height=128,
        allow_track1_escalation=False,
        avatar_id="av_j_mode3a",
        prefix_cache_lookup=cache.lookup,
        prefix_cache_load_image=cache.load_image,
        prefix_cache_store=cache.store,
    )
    assert cache.stores == []


def test_supabase_client_get_render_cache_and_worker_prefix_roundtrip(tmp_path: Path) -> None:
    # 1) Verify Approach2SupabaseClient.get_render_cache REST query params
    supa_real = Approach2SupabaseClient(url="https://example.supabase.co", service_role_key="svc_key")
    mock_resp = MagicMock()
    mock_resp.json.return_value = [
        {"cache_key": "abc123", "engine": "track2_vton", "render_uri": "https://cdn/pass_1_prefix.png"}
    ]
    supa_real.session = MagicMock()
    supa_real.session.get.return_value = mock_resp

    row = supa_real.get_render_cache("abc123", engine="track2_vton")
    assert row is not None
    assert row["render_uri"] == "https://cdn/pass_1_prefix.png"
    _, call_kwargs = supa_real.session.get.call_args
    assert call_kwargs["params"]["cache_key"] == "eq.abc123"
    assert call_kwargs["params"]["engine"] == "eq.track2_vton"

    # 2) End-to-end Approach2Worker.process_job: Job 1 caches pass_1_prefix.png & pass_2_prefix.png;
    #    Job 2 (swapped outerwear) hits pass 2 prefix and uploads only pass_3_prefix.png + outfit_render.png.
    avatar_path = tmp_path / "avatar.png"
    Image.fromarray(_make_avatar()).save(avatar_path, format="PNG")
    jeans_path = tmp_path / "jeans.png"
    tee_path = tmp_path / "tee.png"
    coat1_path = tmp_path / "coat1.png"
    coat2_path = tmp_path / "coat2.png"
    Image.fromarray(_make_garment((30, 60, 140))).save(jeans_path, format="PNG")
    Image.fromarray(_make_garment((230, 230, 235))).save(tee_path, format="PNG")
    Image.fromarray(_make_garment((80, 95, 70))).save(coat1_path, format="PNG")
    Image.fromarray(_make_garment((150, 45, 45))).save(coat2_path, format="PNG")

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
        "id": "job-prefix-1",
        "job_type": "outfit_render",
        "engine": "track2_vton",
        "payload": {
            "outfit_id": "out_1",
            "avatar_id": "av_j_mode3a",
            "avatar_uri": str(avatar_path),
            "cache_key": "full_combo_key_1",
            "engine": "track2_vton",
            "engine_version": "a2-v2.0",
            "styling": {"tuck_mode": "untucked", "outerwear_closure": "open", "sleeve_style": "full"},
            "layers": [
                {"garment_id": "g_jeans_1", "slot": "bottom", "z_index": 10, "size": "32x30", "image_uri": str(jeans_path)},
                {"garment_id": "g_tee_1", "slot": "inner_top", "z_index": 20, "size": "M", "image_uri": str(tee_path)},
                {"garment_id": "g_coat_1", "slot": "outerwear", "z_index": 30, "size": "L", "image_uri": str(coat1_path)},
            ],
        },
    }
    out1 = worker.process_job(job1)
    assert out1["status"] == "complete"
    assert out1["result"]["prefix_cache_hit"] is False
    assert out1["result"]["prefix_passes_skipped"] == 0
    assert "jobs/job-prefix-1/pass_1_prefix.png" in uploaded_remote_paths
    assert "jobs/job-prefix-1/pass_2_prefix.png" in uploaded_remote_paths
    assert "jobs/job-prefix-1/pass_3_prefix.png" in uploaded_remote_paths

    uploaded_remote_paths.clear()
    job2 = {
        "id": "job-prefix-2",
        "job_type": "outfit_render",
        "engine": "track2_vton",
        "payload": {
            "outfit_id": "out_2",
            "avatar_id": "av_j_mode3a",
            "avatar_uri": str(avatar_path),
            "cache_key": "full_combo_key_2",
            "engine": "track2_vton",
            "engine_version": "a2-v2.0",
            "styling": {"tuck_mode": "untucked", "outerwear_closure": "open", "sleeve_style": "full"},
            "layers": [
                {"garment_id": "g_jeans_1", "slot": "bottom", "z_index": 10, "size": "32x30", "image_uri": str(jeans_path)},
                {"garment_id": "g_tee_1", "slot": "inner_top", "z_index": 20, "size": "M", "image_uri": str(tee_path)},
                {"garment_id": "g_coat_2", "slot": "outerwear", "z_index": 30, "size": "L", "image_uri": str(coat2_path)},
            ],
        },
    }
    out2 = worker.process_job(job2)
    assert out2["status"] == "complete"
    assert out2["result"]["prefix_cache_hit"] is True
    assert out2["result"]["prefix_passes_skipped"] == 2
    # Passes 1 & 2 were skipped -> only pass 3 prefix + final render uploaded
    assert "jobs/job-prefix-2/pass_1_prefix.png" not in uploaded_remote_paths
    assert "jobs/job-prefix-2/pass_2_prefix.png" not in uploaded_remote_paths
    assert "jobs/job-prefix-2/pass_3_prefix.png" in uploaded_remote_paths
    assert "jobs/job-prefix-2/outfit_render.png" in uploaded_remote_paths
