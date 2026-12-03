"""Supabase Persistence Repository for Approach 2 Engine Server (V2 §5A).

Manages 5 dedicated Approach 2 tables (zero mutations to production or spike tables):
  - `approach2_subjects`
  - `approach2_garments`
  - `approach2_outfits`
  - `approach2_jobs`
  - `approach2_render_cache`

Falls back cleanly to an in-memory store when `SUPABASE_URL` / `SUPABASE_SERVICE_ROLE_KEY`
are unset so local dev and pytest runs work without external credentials.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import requests


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Approach2Repository:
    """Supabase PostgREST persistence with transparent in-memory fallback."""

    def __init__(self, supabase_url: str = "", service_role_key: str = "", timeout: int = 30) -> None:
        self.url = supabase_url.rstrip("/")
        self.api_key = service_role_key
        self.timeout = timeout
        self.use_supabase = bool(self.url and self.api_key)

        self.session: Optional[requests.Session] = None
        if self.use_supabase:
            self.session = requests.Session()
            self.session.headers.update(
                {
                    "apikey": self.api_key,
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                }
            )

        # In-memory fallback tables for local testing without Supabase creds
        self._subjects: Dict[str, Dict[str, Any]] = {}
        self._garments: Dict[str, Dict[str, Any]] = {}
        self._outfits: Dict[str, Dict[str, Any]] = {}
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._render_cache: Dict[str, Dict[str, Any]] = {}

    def _rest(self, table: str) -> str:
        return f"{self.url}/rest/v1/{table}"

    def _upsert(self, table: str, row: Dict[str, Any]) -> Dict[str, Any]:
        assert self.session is not None
        resp = self.session.post(
            self._rest(table),
            headers={"Prefer": "resolution=merge-duplicates,return=representation"},
            json=row,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return data[0] if isinstance(data, list) and data else row

    def _select_one(self, table: str, params: Dict[str, str]) -> Optional[Dict[str, Any]]:
        assert self.session is not None
        q = {**params, "select": "*", "limit": "1"}
        resp = self.session.get(self._rest(table), params=q, timeout=self.timeout)
        resp.raise_for_status()
        rows = resp.json()
        return rows[0] if isinstance(rows, list) and rows else None

    def _select_many(self, table: str, params: Dict[str, str]) -> List[Dict[str, Any]]:
        assert self.session is not None
        q = {**params, "select": "*"}
        resp = self.session.get(self._rest(table), params=q, timeout=self.timeout)
        resp.raise_for_status()
        rows = resp.json()
        return rows if isinstance(rows, list) else []

    # --- Subjects ---
    def save_subject(self, subject_id: str, record: Dict[str, Any]) -> Dict[str, Any]:
        row = {"subject_id": subject_id, **record, "updated_at": _utc_now()}
        if self.use_supabase:
            return self._upsert("approach2_subjects", row)
        self._subjects[subject_id] = row
        return row

    def get_subject(self, subject_id: str) -> Optional[Dict[str, Any]]:
        if self.use_supabase:
            return self._select_one("approach2_subjects", {"subject_id": f"eq.{subject_id}"})
        return self._subjects.get(subject_id)

    # --- Garments ---
    def save_garment(self, garment_id: str, record: Dict[str, Any]) -> Dict[str, Any]:
        row = {"garment_id": garment_id, **record, "updated_at": _utc_now()}
        if self.use_supabase:
            return self._upsert("approach2_garments", row)
        self._garments[garment_id] = row
        return row

    def get_garment(self, garment_id: str) -> Optional[Dict[str, Any]]:
        if self.use_supabase:
            return self._select_one("approach2_garments", {"garment_id": f"eq.{garment_id}"})
        return self._garments.get(garment_id)

    # --- Outfits ---
    def save_outfit(self, outfit_id: str, record: Dict[str, Any]) -> Dict[str, Any]:
        row = {"outfit_id": outfit_id, **record, "updated_at": _utc_now()}
        if self.use_supabase:
            return self._upsert("approach2_outfits", row)
        self._outfits[outfit_id] = row
        return row

    def get_outfit(self, outfit_id: str) -> Optional[Dict[str, Any]]:
        if self.use_supabase:
            return self._select_one("approach2_outfits", {"outfit_id": f"eq.{outfit_id}"})
        return self._outfits.get(outfit_id)

    # --- Render Cache ---
    def get_cached_render(self, cache_key: str, engine: Optional[str] = None) -> Optional[Dict[str, Any]]:
        if self.use_supabase:
            params = {"cache_key": f"eq.{cache_key}"}
            if engine and engine != "auto":
                params["engine"] = f"eq.{engine}"
            return self._select_one("approach2_render_cache", params)
        for entry in self._render_cache.values():
            if entry["cache_key"] == cache_key and (
                not engine or engine == "auto" or entry["engine"] == engine
            ):
                return entry
        return None

    def list_cached_renders_for_outfit(self, outfit_id: str) -> List[Dict[str, Any]]:
        if self.use_supabase:
            return self._select_many("approach2_render_cache", {"outfit_id": f"eq.{outfit_id}"})
        return [r for r in self._render_cache.values() if r.get("outfit_id") == outfit_id]

    def save_cached_render(
        self,
        cache_key: str,
        outfit_id: str,
        engine: str,
        render_uri: str,
        inter_pass_qa: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        row = {
            "cache_key": cache_key,
            "outfit_id": outfit_id,
            "engine": engine,
            "render_uri": render_uri,
            "inter_pass_qa": inter_pass_qa or {},
            "updated_at": _utc_now(),
        }
        if self.use_supabase:
            return self._upsert("approach2_render_cache", row)
        self._render_cache[f"{cache_key}:{engine}"] = row
        return row

    # --- Jobs (`approach2_jobs`) ---
    def enqueue_job(
        self,
        job_type: str,
        payload: Dict[str, Any],
        *,
        engine: Optional[str] = None,
        outfit_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        job_id = str(uuid.uuid4())
        row = {
            "id": job_id,
            "job_type": job_type,
            "status": "pending",
            "stage": "queued",
            "engine": engine,
            "outfit_id": outfit_id,
            "payload": payload,
            "render_uri": None,
            "inter_pass_qa": {},
            "result": {},
            "error": None,
            "created_at": _utc_now(),
            "updated_at": _utc_now(),
        }
        if self.use_supabase:
            return self._upsert("approach2_jobs", row)
        self._jobs[job_id] = row
        return row

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        if self.use_supabase:
            return self._select_one("approach2_jobs", {"id": f"eq.{job_id}"})
        return self._jobs.get(job_id)

    def list_pending_queued_jobs(self) -> List[Dict[str, Any]]:
        """List jobs waiting to be claimed (`status='pending' AND stage='queued'`)."""
        if self.use_supabase:
            return self._select_many(
                "approach2_jobs",
                {
                    "status": "eq.pending",
                    "stage": "eq.queued",
                    "order": "created_at.asc",
                    "limit": "25",
                },
            )
        return [
            j
            for j in self._jobs.values()
            if j.get("status") == "pending" and j.get("stage") == "queued"
        ]

    def list_active_jobs(self) -> List[Dict[str, Any]]:
        """List all pending or currently running jobs globally."""
        if self.use_supabase:
            return self._select_many(
                "approach2_jobs",
                {
                    "status": "in.(pending,running)",
                    "order": "created_at.asc",
                    "limit": "50",
                },
            )
        return [
            j
            for j in self._jobs.values()
            if j.get("status") in ("pending", "running")
        ]
