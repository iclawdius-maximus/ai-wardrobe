"""Dependency-light Supabase PostgREST & Storage client for `approach2_jobs` (V2 §5B).

Mirrors `spike/worker.py`'s SupabaseRestClient pattern: atomic pending->running
claiming, stale-job recovery, live stage/inter-pass QA telemetry updates, and
public artifact uploads to the `approach2-artifacts` bucket.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import quote

import requests

from .config import DEFAULT_STORAGE_BUCKET

CONTENT_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".json": "application/json",
}


class Approach2SupabaseClient:
    """Supabase PostgREST + Storage client for Approach 2 Colab L4 worker."""

    def __init__(
        self,
        url: str,
        service_role_key: str,
        bucket: str = DEFAULT_STORAGE_BUCKET,
        timeout: int = 60,
    ) -> None:
        self.url = url.rstrip("/")
        self.api_key = service_role_key
        self.bucket = bucket
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "apikey": self.api_key,
                "Authorization": f"Bearer {self.api_key}",
            }
        )

    def _rest(self, table: str) -> str:
        return f"{self.url}/rest/v1/{table.lstrip('/')}"

    def recover_stale_running_jobs(self, stale_minutes: int) -> int:
        if stale_minutes <= 0:
            return 0
        cutoff = (datetime.now(timezone.utc) - timedelta(minutes=stale_minutes)).isoformat()
        resp = self.session.patch(
            self._rest("approach2_jobs"),
            params={"status": "eq.running", "updated_at": f"lt.{cutoff}"},
            headers={"Content-Type": "application/json", "Prefer": "return=representation"},
            json={
                "status": "pending",
                "stage": "requeued_after_restart",
                "error": None,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        rows = resp.json()
        return len(rows) if isinstance(rows, list) else 0

    def fetch_next_pending_job(self) -> Optional[Dict[str, Any]]:
        resp = self.session.get(
            self._rest("approach2_jobs"),
            params={
                "select": "*",
                "status": "eq.pending",
                "order": "created_at.asc",
                "limit": "1",
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        rows = resp.json()
        if isinstance(rows, list) and rows:
            return rows[0]
        return None

    def claim_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        resp = self.session.patch(
            self._rest("approach2_jobs"),
            params={"id": f"eq.{job_id}", "status": "eq.pending"},
            headers={"Content-Type": "application/json", "Prefer": "return=representation"},
            json={
                "status": "running",
                "stage": "claimed_by_colab_l4",
                "error": None,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        rows = resp.json()
        if isinstance(rows, list) and rows:
            return rows[0]
        return None

    def update_job(self, job_id: str, payload: Dict[str, Any]) -> None:
        resp = self.session.patch(
            self._rest("approach2_jobs"),
            params={"id": f"eq.{job_id}"},
            headers={"Content-Type": "application/json", "Prefer": "return=minimal"},
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()

    def upsert_render_cache(
        self,
        cache_key: str,
        outfit_id: str,
        engine: str,
        render_uri: str,
        inter_pass_qa: Dict[str, Any],
    ) -> None:
        resp = self.session.post(
            self._rest("approach2_render_cache"),
            headers={
                "Content-Type": "application/json",
                "Prefer": "resolution=merge-duplicates,return=minimal",
            },
            json={
                "cache_key": cache_key,
                "outfit_id": outfit_id,
                "engine": engine,
                "render_uri": render_uri,
                "inter_pass_qa": inter_pass_qa,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()

    def upload_file(self, local_path: Path, remote_path: str) -> str:
        ext = local_path.suffix.lower()
        content_type = CONTENT_TYPES.get(ext, "application/octet-stream")
        encoded = quote(remote_path.lstrip("/"), safe="/")
        upload_url = f"{self.url}/storage/v1/object/{self.bucket}/{encoded}"
        with local_path.open("rb") as fh:
            resp = self.session.post(
                upload_url,
                headers={
                    "Content-Type": content_type,
                    "x-upsert": "true",
                },
                data=fh.read(),
                timeout=self.timeout,
            )
        resp.raise_for_status()
        return f"{self.url}/storage/v1/object/public/{self.bucket}/{encoded}"

    def download_bytes(self, url: str) -> bytes:
        resp = self.session.get(url, timeout=self.timeout)
        resp.raise_for_status()
        return resp.content
