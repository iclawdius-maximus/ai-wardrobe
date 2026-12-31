"""Dependency-light Supabase PostgREST & Storage client for `approach2_jobs` (V2 §5B).

Mirrors `spike/worker.py`'s SupabaseRestClient pattern: atomic pending->running
claiming, stale-job recovery, live stage/inter-pass QA telemetry updates, and
public artifact uploads to the `approach2-artifacts` bucket.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

import requests

from .config import DEFAULT_R2_BUCKET, DEFAULT_STORAGE_BUCKET
from .r2_client import R2Client, extract_r2_key, is_r2_managed_key

CONTENT_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".json": "application/json",
}


def subject_id_from_avatar_id(avatar_id: str) -> Optional[str]:
    """Extract subject_id from canonical avatar_id format `av_<subject_id>_<mode>`."""
    parts = (avatar_id or "").strip().split("_")
    if len(parts) >= 3 and parts[0] == "av":
        return "_".join(parts[1:-1])
    return None


def _extract_avatar_job_uri(job: Dict[str, Any]) -> Optional[str]:
    """Extract the produced avatar image URI from a completed `avatar` job row."""
    res = job.get("result")
    res_dict = res if isinstance(res, dict) else {}
    for candidate in (
        job.get("render_uri"),
        res_dict.get("avatar_twin_uri"),
        res_dict.get("preview_uri"),
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return None


class Approach2SupabaseClient:
    """Supabase PostgREST + Storage client for Approach 2 Colab L4 worker."""

    def __init__(
        self,
        url: str,
        service_role_key: str,
        bucket: str = DEFAULT_STORAGE_BUCKET,
        timeout: int = 60,
        r2_client: Optional[R2Client] = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.api_key = service_role_key
        self.bucket = bucket
        self.timeout = timeout
        self.r2: R2Client = r2_client if r2_client is not None else R2Client.from_env(timeout=timeout)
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
        """Fetch next claimable pending job, prioritizing interactive jobs over background fan-out.

        Only claims jobs in claimable stages (`queued`, `requeued_after_restart`) so
        fan-out jobs throttled at `stage='waiting_slot'` remain queued behind the
        per-subject concurrency cap and never block interactive work.
        """
        claimable = "in.(queued,requeued_after_restart)"
        # 1. Interactive jobs first (never blocked by background pose fan-out)
        resp = self.session.get(
            self._rest("approach2_jobs"),
            params={
                "select": "*",
                "status": "eq.pending",
                "stage": claimable,
                "job_type": "not.in.(avatar_pose,garment_pose_render)",
                "order": "created_at.asc",
                "limit": "1",
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        rows = resp.json()
        if isinstance(rows, list) and rows:
            return rows[0]

        # 2. Fall back to claimable background fan-out jobs
        resp_fanout = self.session.get(
            self._rest("approach2_jobs"),
            params={
                "select": "*",
                "status": "eq.pending",
                "stage": claimable,
                "order": "created_at.asc",
                "limit": "1",
            },
            timeout=self.timeout,
        )
        resp_fanout.raise_for_status()
        rows_fanout = resp_fanout.json()
        if isinstance(rows_fanout, list) and rows_fanout:
            return rows_fanout[0]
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

    def get_render_cache(
        self,
        cache_key: str,
        engine: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Fetch a single `approach2_render_cache` row by `cache_key` (and optional `engine`)."""
        if not cache_key:
            return None
        params: Dict[str, str] = {"cache_key": f"eq.{cache_key}", "limit": "1"}
        if engine and engine != "auto":
            params["engine"] = f"eq.{engine}"
        rows = self._select_rows("approach2_render_cache", params)
        return rows[0] if rows else None

    def list_layer_assets(
        self,
        avatar_hash: str,
        *,
        variant: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """List persisted per-garment layer asset rows (plain + context) for `avatar_hash`."""
        av_hash = str(avatar_hash or "").strip()
        if not av_hash:
            return []
        params: Dict[str, str] = {
            "cache_key": "like.*-layer",
            "inter_pass_qa->>asset_kind": "eq.layer",
            "inter_pass_qa->>avatar_hash": f"eq.{av_hash}",
            "order": "updated_at.desc",
        }
        if variant in ("plain", "context"):
            params["inter_pass_qa->>variant"] = f"eq.{variant}"
        return self._select_rows("approach2_render_cache", params)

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
        clean_key = remote_path.lstrip("/")
        if self.r2.is_configured and is_r2_managed_key(clean_key):
            return self.r2.put_file(local_path, clean_key)

        ext = local_path.suffix.lower()
        content_type = CONTENT_TYPES.get(ext, "application/octet-stream")
        encoded = quote(clean_key, safe="/")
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
        # The approach2-artifacts bucket is PRIVATE (2026-12-30: public GET returns
        # 400 NoSuchBucket). Return an authenticated path — readable by any caller
        # holding the service key (`download_bytes` step 3) instead of a dead
        # public URL that anonymous GETs can never fetch.
        return f"{self.url}/storage/v1/object/authenticated/{self.bucket}/{encoded}"

    def delete_object_from_public_url(self, public_url: str) -> Optional[str]:
        """Delete a storage object given its R2 canonical URI or legacy public URL (v101).

        Returns the deleted object key, or None when the URL is not a managed
        object URI of this bucket (e.g. external URI — nothing deleted).
        Best-effort contract: a missing object (404) counts as deleted.
        """
        if not isinstance(public_url, str):
            return None
        if self.r2.is_configured:
            r2_key = extract_r2_key(public_url, include_legacy_supabase=False)
            if r2_key:
                self.r2.delete_object(r2_key)
                return r2_key
        marker = f"/storage/v1/object/public/{self.bucket}/"
        idx = public_url.find(marker)
        if idx < 0:
            return None
        tail = public_url[idx + len(marker):].split("?")[0]
        if not tail:
            return None
        if self.r2.is_configured and is_r2_managed_key(tail):
            self.r2.delete_object(tail)
        path = quote(tail, safe="/")
        resp = self.session.delete(
            f"{self.url}/storage/v1/object/{self.bucket}/{path}",
            timeout=self.timeout,
        )
        if resp.status_code in (200, 404):
            return tail
        resp.raise_for_status()
        return tail

    def update_subject_avatar_preview(self, subject_or_avatar_id: str, preview_uri: str) -> None:
        """Re-point subject.avatar_preview_uri at a still-live URL (v101).

        Used after the raw capture is deleted so the subject row (fallback
        surface for avatar previews and app-side \"existing photo\") never
        references a 404ing object. Accepts subject_id or avatar_id
        (`av_<subject_id>_<mode>`); no-op when neither parses.
        """
        if not subject_or_avatar_id or not preview_uri:
            return
        sid = str(subject_or_avatar_id).strip()
        if sid.startswith("av_"):
            sid = subject_id_from_avatar_id(sid) or ""
            if not sid:
                return
        url = f"{self._rest('approach2_subjects')}?subject_id=eq.{quote(sid, safe='')}"
        resp = self.session.patch(
            url,
            json={
                "avatar_preview_uri": preview_uri,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()

    def download_bytes(self, url: str) -> bytes:
        # 1. R2 canonical URI or R2 HTTPS URL -> always fetch directly via SigV4
        direct_r2_key = extract_r2_key(url, include_legacy_supabase=False)
        if direct_r2_key is not None:
            if not self.r2.is_configured:
                raise RuntimeError(f"Cannot fetch R2 URI {url!r}: R2 credentials not configured")
            return self.r2.get_bytes(direct_r2_key)

        # 2. Migrated legacy Supabase artifact URL -> prefer R2 first, fallback to Supabase
        if self.r2.is_configured:
            migrated_key = extract_r2_key(url, include_legacy_supabase=True)
            if migrated_key is not None:
                try:
                    return self.r2.get_bytes(migrated_key)
                except requests.HTTPError as exc:
                    if exc.response is None or exc.response.status_code != 404:
                        raise
                    # Not in R2 yet -> fall back to authenticated Supabase fetch below

        # 3. Direct HTTP fetch (authenticated Supabase / external URLs / presigned URLs)
        #    Note: for non-Supabase presigned URLs, avoid leaking Supabase auth headers.
        if self.url and url.startswith(self.url):
            resp = self.session.get(url, timeout=self.timeout)
        else:
            resp = requests.get(url, timeout=self.timeout)
        resp.raise_for_status()
        return resp.content

    def _select_rows(self, table: str, params: Dict[str, str]) -> List[Dict[str, Any]]:
        resp = self.session.get(
            self._rest(table),
            params={"select": "*", **params},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        rows = resp.json()
        return rows if isinstance(rows, list) else []

    def get_subject(self, subject_id: str) -> Optional[Dict[str, Any]]:
        if not subject_id:
            return None
        rows = self._select_rows(
            "approach2_subjects",
            {"subject_id": f"eq.{subject_id}", "limit": "1"},
        )
        return rows[0] if rows else None

    def get_subject_by_avatar_id(self, avatar_id: str) -> Optional[Dict[str, Any]]:
        if not avatar_id:
            return None
        rows = self._select_rows(
            "approach2_subjects",
            {"avatar_id": f"eq.{avatar_id}", "order": "updated_at.desc", "limit": "1"},
        )
        return rows[0] if rows else None

    def find_latest_complete_avatar_uri(
        self,
        avatar_id: str,
        subject_id: Optional[str] = None,
    ) -> Optional[str]:
        """Return artifact URL from the latest completed `avatar` job for this avatar/subject."""
        queries: List[Dict[str, str]] = []
        if avatar_id:
            queries.append(
                {
                    "job_type": "eq.avatar",
                    "status": "eq.complete",
                    "payload->>avatar_id": f"eq.{avatar_id}",
                    "order": "created_at.desc",
                    "limit": "5",
                }
            )
        if subject_id:
            queries.append(
                {
                    "job_type": "eq.avatar",
                    "status": "eq.complete",
                    "payload->>subject_id": f"eq.{subject_id}",
                    "order": "created_at.desc",
                    "limit": "5",
                }
            )
        for params in queries:
            rows = self._select_rows("approach2_jobs", params)
            for row in rows:
                uri = _extract_avatar_job_uri(row)
                if uri:
                    return uri
        return None

    def resolve_avatar_uri(
        self,
        avatar_id: str,
        subject_id: Optional[str] = None,
    ) -> Optional[str]:
        """Resolve avatar image URI via Supabase.

        Preferred order:
          1. Stored `subject.avatar_twin_uri`
          2. Latest completed `avatar` job artifact URL (`payload->>avatar_id`, else `payload->>subject_id`)
          3. Fallback `subject.avatar_preview_uri`
        """
        aid = (avatar_id or "").strip()
        sid = (subject_id or "").strip() or subject_id_from_avatar_id(aid)

        subject: Optional[Dict[str, Any]] = None
        if aid:
            try:
                subject = self.get_subject_by_avatar_id(aid)
            except Exception:
                subject = None
        if subject is not None and not sid:
            sid = str(subject.get("subject_id") or "").strip() or None
        if subject is None and sid:
            try:
                subject = self.get_subject(sid)
            except Exception:
                subject = None

        if subject:
            twin_uri = str(subject.get("avatar_twin_uri") or "").strip()
            if twin_uri:
                return twin_uri

        if aid or sid:
            try:
                job_uri = self.find_latest_complete_avatar_uri(avatar_id=aid, subject_id=sid)
                if job_uri:
                    return job_uri
            except Exception:
                pass

        if subject:
            preview_uri = str(subject.get("avatar_preview_uri") or "").strip()
            if preview_uri:
                return preview_uri

        return None
