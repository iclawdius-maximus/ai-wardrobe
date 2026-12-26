"""Unit tests for Cloudflare R2 object storage integration across engine & worker."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from approach2_engine.autoscaler import _spawn_runpod_worker
from approach2_engine.config import EngineConfig
from approach2_engine.storage import Approach2Repository
from approach2_engine.storage_gc import PROTECTED_PREFIXES, StorageGC
from approach2_worker.r2_client import R2Client, extract_r2_key, is_r2_managed_key
from approach2_worker.supabase_client import Approach2SupabaseClient


def _make_r2() -> R2Client:
    return R2Client(
        account_id="acct123456",
        access_key_id="AKIA_TEST_KEY",
        secret_access_key="SECRET_TEST_KEY_0000",
        bucket="ai-wardrobe",
    )


def test_extract_r2_key_and_managed_prefixes() -> None:
    assert is_r2_managed_key("hair_plates/auth_u1/buzz@black.png")
    assert is_r2_managed_key("plates/auth_u1/head.png")
    assert is_r2_managed_key("captures/auth_u1/front.jpg")
    assert is_r2_managed_key("jobs/j1/out.png")
    assert is_r2_managed_key("renders/r1.png")
    assert not is_r2_managed_key("worker/a2_worker_bundle_v106.zip")
    assert not is_r2_managed_key("runpod-logs/20261226.log")

    assert extract_r2_key("r2://ai-wardrobe/hair_plates/auth_u1/buzz@black.png") == (
        "hair_plates/auth_u1/buzz@black.png"
    )
    assert extract_r2_key(
        "https://acct123456.r2.cloudflarestorage.com/ai-wardrobe/hair_plates/auth_u1/buzz%40black.png?X-Amz-Signature=abc"
    ) == "hair_plates/auth_u1/buzz@black.png"
    assert extract_r2_key(
        "https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/captures/auth_u1/a.jpg"
    ) == "captures/auth_u1/a.jpg"
    # worker/ bundles must NOT be rewritten to R2
    assert (
        extract_r2_key(
            "https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/worker/a2_worker_bundle_v106.zip"
        )
        is None
    )


def test_r2_client_presign_and_roundtrip_mock() -> None:
    r2 = _make_r2()
    assert r2.is_configured
    url = r2.presign_get("hair_plates/auth_u1/buzz@black.png", expires_in=900)
    assert url.startswith(
        "https://acct123456.r2.cloudflarestorage.com/ai-wardrobe/hair_plates/auth_u1/buzz%40black.png?"
    )
    assert "X-Amz-Algorithm=AWS4-HMAC-SHA256" in url
    assert "X-Amz-Expires=900" in url
    assert "X-Amz-Signature=" in url

    mock_put_resp = MagicMock()
    mock_put_resp.raise_for_status = MagicMock()
    mock_get_resp = MagicMock()
    mock_get_resp.raise_for_status = MagicMock()
    mock_get_resp.content = b"PNGDATA"

    r2.session = MagicMock()
    r2.session.put.return_value = mock_put_resp
    r2.session.get.return_value = mock_get_resp

    uri = r2.put_bytes("captures/auth_u1/test.png", b"PNGDATA", content_type="image/png")
    assert uri == "r2://ai-wardrobe/captures/auth_u1/test.png"
    assert r2.get_bytes("captures/auth_u1/test.png") == b"PNGDATA"


def test_worker_supabase_client_routes_user_artifacts_to_r2(tmp_path: Path) -> None:
    r2 = _make_r2()
    r2.put_file = MagicMock(return_value="r2://ai-wardrobe/jobs/j1/out.png")
    r2.get_bytes = MagicMock(return_value=b"R2_BYTES")
    r2.delete_object = MagicMock(return_value=True)

    client = Approach2SupabaseClient(
        url="https://tmcfiscdluwwpkcaeyky.supabase.co",
        service_role_key="dummy-sr-key",
        r2_client=r2,
    )

    sample = tmp_path / "out.png"
    sample.write_bytes(b"PNG")
    out_uri = client.upload_file(sample, "jobs/j1/out.png")
    assert out_uri == "r2://ai-wardrobe/jobs/j1/out.png"
    r2.put_file.assert_called_once_with(sample, "jobs/j1/out.png")

    assert client.download_bytes("r2://ai-wardrobe/captures/auth_u1/front.jpg") == b"R2_BYTES"
    r2.get_bytes.assert_called_with("captures/auth_u1/front.jpg")

    # Migrated legacy Supabase URL also reads through R2 first
    assert (
        client.download_bytes(
            "https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/captures/auth_u1/front.jpg"
        )
        == b"R2_BYTES"
    )

    deleted = client.delete_object_from_public_url("r2://ai-wardrobe/captures/auth_u1/front.jpg")
    assert deleted == "captures/auth_u1/front.jpg"
    r2.delete_object.assert_called_once_with("captures/auth_u1/front.jpg")


def test_engine_repo_and_storage_gc_r2_awareness() -> None:
    r2 = _make_r2()
    r2.head_object = MagicMock(side_effect=lambda k: {"key": k, "size": 123} if "live" in k else None)

    repo = Approach2Repository(r2_client=r2)
    assert repo.r2_connected is True

    gc = StorageGC("https://tmcfiscdluwwpkcaeyky.supabase.co", "dummy-key", r2_client=r2)
    assert "worker/" in PROTECTED_PREFIXES
    assert "hair_plates/" in PROTECTED_PREFIXES
    assert "plates/" in PROTECTED_PREFIXES

    assert gc._uri_dead("r2://ai-wardrobe/jobs/j1/live.png") is False
    assert gc._uri_dead("r2://ai-wardrobe/jobs/j1/missing.png") is True


def test_autoscaler_forwards_r2_env_vars_to_runpod(tmp_path: Path) -> None:
    bs = tmp_path / "bootstrap.sh"
    bs.write_text(
        '#!/bin/bash\nBUNDLE_URL="${BUNDLE_URL:-https://example.com/worker/a2_worker_bundle_v106.zip}"\n',
        encoding="utf-8",
    )
    cfg = EngineConfig(
        supabase_url="https://tmcfiscdluwwpkcaeyky.supabase.co",
        supabase_service_key="dummy-sr",
        gemini_api_key="",
        vlm_provider="local_qwen25vl",
        runpod_api_key="dummy-rp",
        worker_bundle_url="https://example.com/worker/a2_worker_bundle_v106.zip",
        r2_account_id="acct123456",
        r2_access_key_id="AKIA_TEST",
        r2_secret_access_key="SECRET_TEST",
        r2_bucket="ai-wardrobe",
    )

    captured = {}

    def fake_gql(_api_key, _query, variables=None):
        captured["env"] = variables["input"]["env"]
        return {"data": {"podFindAndDeployOnDemand": {"id": "pod-1", "name": "a2-auto-test", "desiredStatus": "RUNNING"}}}

    with patch("approach2_engine.autoscaler._runpod_gql", side_effect=fake_gql):
        _spawn_runpod_worker(cfg, "NVIDIA GeForce RTX 4090", run_id="test1", bootstrap_path=bs)

    env_map = {item["key"]: item["value"] for item in captured["env"]}
    assert env_map["R2_ACCOUNT_ID"] == "acct123456"
    assert env_map["R2_ACCESS_KEY_ID"] == "AKIA_TEST"
    assert env_map["R2_SECRET_ACCESS_KEY"] == "SECRET_TEST"
    assert env_map["R2_BUCKET"] == "ai-wardrobe"
