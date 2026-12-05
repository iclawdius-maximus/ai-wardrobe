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

from .cache_key import compute_avatar_hash, normalize_rendered_over


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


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

    def get_subject_by_avatar_id(self, avatar_id: str) -> Optional[Dict[str, Any]]:
        if not avatar_id:
            return None
        if self.use_supabase:
            return self._select_one(
                "approach2_subjects",
                {"avatar_id": f"eq.{avatar_id}", "order": "updated_at.desc"},
            )
        matches = [s for s in self._subjects.values() if s.get("avatar_id") == avatar_id]
        if not matches:
            return None
        matches.sort(key=lambda s: str(s.get("updated_at") or ""), reverse=True)
        return matches[0]

    def find_latest_complete_avatar_uri(
        self,
        avatar_id: str,
        subject_id: Optional[str] = None,
    ) -> Optional[str]:
        """Return artifact URL from the latest completed `avatar` job for this avatar/subject."""
        if self.use_supabase:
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
                rows = self._select_many("approach2_jobs", params)
                for row in rows:
                    uri = _extract_avatar_job_uri(row)
                    if uri:
                        return uri
            return None

        complete_jobs = sorted(
            (
                j
                for j in self._jobs.values()
                if j.get("job_type") == "avatar" and j.get("status") == "complete"
            ),
            key=lambda j: str(j.get("created_at") or ""),
            reverse=True,
        )
        if avatar_id:
            for job in complete_jobs:
                if (job.get("payload") or {}).get("avatar_id") == avatar_id:
                    uri = _extract_avatar_job_uri(job)
                    if uri:
                        return uri
        if subject_id:
            for job in complete_jobs:
                if (job.get("payload") or {}).get("subject_id") == subject_id:
                    uri = _extract_avatar_job_uri(job)
                    if uri:
                        return uri
        return None

    def resolve_avatar_uri(self, avatar_id: str) -> Optional[str]:
        """Resolve `avatar_id` -> canonical avatar image URI.

        Preferred order:
          1. Stored `subject.avatar_twin_uri`
          2. Latest completed `avatar` job artifact URL (`payload->>avatar_id`, else `payload->>subject_id`)
          3. Fallback `subject.avatar_preview_uri` (front capture photo)
        """
        aid = (avatar_id or "").strip()
        if not aid:
            return None

        subject = self.get_subject_by_avatar_id(aid)
        subject_id = str((subject or {}).get("subject_id") or "").strip() or subject_id_from_avatar_id(aid)
        if subject is None and subject_id:
            subject = self.get_subject(subject_id)

        if subject:
            twin_uri = str(subject.get("avatar_twin_uri") or "").strip()
            if twin_uri:
                return twin_uri

        job_uri = self.find_latest_complete_avatar_uri(avatar_id=aid, subject_id=subject_id)
        if job_uri:
            return job_uri

        if subject:
            preview_uri = str(subject.get("avatar_preview_uri") or "").strip()
            if preview_uri:
                return preview_uri

        return None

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

    def list_layer_assets_for_avatar(self, avatar_id: str) -> List[Dict[str, Any]]:
        """List per-garment RGBA layer assets strictly scoped to `avatar_id`'s avatar_hash."""
        aid = (avatar_id or "").strip()
        if not aid:
            return []
        avatar_hash = compute_avatar_hash(aid)

        if self.use_supabase:
            rows = self._select_many(
                "approach2_render_cache",
                {
                    "cache_key": "like.*-layer",
                    "inter_pass_qa->>asset_kind": "eq.layer",
                    "inter_pass_qa->>avatar_hash": f"eq.{avatar_hash}",
                    "order": "updated_at.desc",
                },
            )
        else:
            rows = sorted(
                self._render_cache.values(),
                key=lambda r: str(r.get("updated_at") or ""),
                reverse=True,
            )

        by_variant: Dict[tuple[str, str, tuple[str, ...]], Dict[str, Any]] = {}
        for row in rows:
            ck = str(row.get("cache_key") or "")
            if not ck.endswith("-layer"):
                continue
            meta_raw = row.get("inter_pass_qa")
            meta = meta_raw if isinstance(meta_raw, dict) else {}
            if not meta and isinstance(row.get("payload"), dict):
                meta = row["payload"]
            if meta.get("asset_kind") != "layer":
                continue
            row_hash = str(meta.get("avatar_hash") or "").strip()
            if not row_hash and meta.get("avatar_id"):
                row_hash = compute_avatar_hash(str(meta["avatar_id"]))
            if row_hash != avatar_hash:
                continue
            gid = str(meta.get("garment_id") or "").strip()
            uri = str(row.get("render_uri") or "").strip()
            if not gid or not uri:
                continue
            raw_variant = str(meta.get("variant") or "").strip().lower()
            variant = "context" if raw_variant == "context" else "plain"
            raw_rendered_over = meta.get("rendered_over")
            rendered_over = (
                normalize_rendered_over(raw_rendered_over)
                if variant == "context" and isinstance(raw_rendered_over, (list, tuple, set))
                else []
            )
            dedup_key = (gid, variant, tuple(rendered_over))
            if dedup_key in by_variant:
                continue
            try:
                z_idx = int(meta.get("z_index", 20))
            except (TypeError, ValueError):
                z_idx = 20
            by_variant[dedup_key] = {
                "garment_id": gid,
                "slot": str(meta.get("slot") or ""),
                "z_index": z_idx,
                "uri": uri,
                "variant": variant,
                "rendered_over": rendered_over,
                "cache_key": ck,
                "avatar_hash": avatar_hash,
                "source_combo_key": meta.get("source_combo_key"),
                "created_at": meta.get("created_at") or row.get("created_at"),
            }

        layers = list(by_variant.values())
        layers.sort(
            key=lambda item: (
                int(item["z_index"]),
                str(item["garment_id"]),
                0 if item["variant"] == "plain" else 1,
                len(item["rendered_over"]),
                tuple(item["rendered_over"]),
            )
        )
        return layers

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

    def find_active_render_job(self, outfit_id: str) -> Optional[Dict[str, Any]]:
        """Newest pending/running `outfit_render` job for outfit_id (dedup guard).

        J 2026-12-04 incident: repeated Mirror probes for the same combo enqueued
        5 identical GPU jobs because nothing deduped in-flight renders. Any new
        render request for an outfit that already has a live job must adopt it.
        """
        if self.use_supabase:
            return self._select_one(
                "approach2_jobs",
                {
                    "outfit_id": f"eq.{outfit_id}",
                    "job_type": "eq.outfit_render",
                    "status": "in.(pending,running)",
                    "order": "created_at.desc",
                },
            )
        active = [
            j
            for j in self._jobs.values()
            if j.get("outfit_id") == outfit_id
            and j.get("job_type") == "outfit_render"
            and j.get("status") in ("pending", "running")
        ]
        if not active:
            return None
        return max(active, key=lambda j: str(j.get("created_at") or ""))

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
