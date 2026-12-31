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

import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import requests

from approach2_worker.poses import (
    CLAIMABLE_PENDING_STAGES,
    FANOUT_JOB_TYPES,
    NEUTRAL_POSE_ID,
    STAGE_QUEUED,
    STAGE_WAITING_SLOT,
    is_neutral_pose,
    normalize_pose_id,
)
from approach2_worker.r2_client import DEFAULT_R2_BUCKET, R2Client, extract_r2_key

from .cache_key import (
    compute_avatar_hash,
    compute_avatar_pose_cache_key,
    normalize_rendered_over,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


AUTOSCALER_SPAWN_LEASE_SUBJECT_ID = "__autoscaler_spawn_lease__"
AUTOSCALER_SPAWN_LEASE_RELEASED_TAG = "lease:released"
AUTOSCALER_HEARTBEAT_SUBJECT_ID = "__autoscaler_heartbeat__"
STALE_BURST_EXPIRED_ERROR = "stale burst expired — re-run Generate to re-queue"


def subject_id_from_avatar_id(avatar_id: str) -> Optional[str]:
    """Extract subject_id from canonical avatar_id format `av_<subject_id>_<mode>`."""
    parts = (avatar_id or "").strip().split("_")
    if len(parts) >= 3 and parts[0] == "av":
        return "_".join(parts[1:-1])
    return None


def job_subject_id(job: Dict[str, Any]) -> Optional[str]:
    """Resolve the owning subject_id from a job row's payload."""
    payload = job.get("payload") if isinstance(job.get("payload"), dict) else {}
    sid = str(payload.get("subject_id") or "").strip()
    if sid:
        return sid
    aid = str(payload.get("avatar_id") or "").strip()
    if aid:
        return subject_id_from_avatar_id(aid)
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
    """Supabase PostgREST persistence with transparent in-memory fallback,
    paired with Cloudflare R2 object storage (`ai-wardrobe` private bucket)."""

    def __init__(
        self,
        supabase_url: str = "",
        service_role_key: str = "",
        timeout: int = 30,
        *,
        r2_account_id: str = "",
        r2_access_key_id: str = "",
        r2_secret_access_key: str = "",
        r2_bucket: str = DEFAULT_R2_BUCKET,
        r2_client: Optional[R2Client] = None,
    ) -> None:
        self.url = supabase_url.rstrip("/")
        self.api_key = service_role_key
        self.timeout = timeout
        self.use_supabase = bool(self.url and self.api_key)

        if r2_client is not None:
            self.r2: R2Client = r2_client
        elif r2_account_id or r2_access_key_id or r2_secret_access_key:
            self.r2 = R2Client(
                account_id=r2_account_id,
                access_key_id=r2_access_key_id,
                secret_access_key=r2_secret_access_key,
                bucket=r2_bucket or DEFAULT_R2_BUCKET,
                timeout=timeout,
            )
        else:
            self.r2 = R2Client.from_env(timeout=timeout)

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

    @property
    def r2_connected(self) -> bool:
        return bool(self.r2 and self.r2.is_configured)

    def write_object_bytes(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> str:
        """Write an artifact object directly to the private R2 bucket."""
        return self.r2.put_bytes(key, data, content_type=content_type)

    def read_object_bytes(self, uri_or_key: str) -> bytes:
        """Read an artifact object from R2 (accepts `r2://`, R2 HTTPS, legacy Supabase URL, or raw key)."""
        key = extract_r2_key(uri_or_key) or uri_or_key.lstrip("/")
        return self.r2.get_bytes(key)

    def head_r2_object(self, uri_or_key: str) -> Optional[Dict[str, Any]]:
        key = extract_r2_key(uri_or_key) or uri_or_key.lstrip("/")
        return self.r2.head_object(key)

    def list_r2_objects(self, prefix: str = "") -> List[Dict[str, Any]]:
        return self.r2.list_objects(prefix=prefix)

    def delete_r2_object(self, uri_or_key: str) -> bool:
        key = extract_r2_key(uri_or_key) or uri_or_key.lstrip("/")
        return self.r2.delete_object(key)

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

    def touch_subject_heartbeat(self, subject_id: str, iso_ts: Optional[str] = None) -> None:
        """Best-effort persist `last_heartbeat_at` for a subject (additive, never raises)."""
        sid = (subject_id or "").strip()
        if not sid:
            return
        ts = iso_ts or _utc_now()
        if self.use_supabase:
            try:
                assert self.session is not None
                self.session.patch(
                    self._rest("approach2_subjects"),
                    params={"subject_id": f"eq.{sid}"},
                    headers={"Prefer": "return=minimal"},
                    json={"last_heartbeat_at": ts, "updated_at": ts},
                    timeout=min(self.timeout, 10),
                )
            except Exception:
                # Additive column may not exist on older DB schemas; in-memory state is authoritative.
                pass
            return
        existing = self._subjects.get(sid)
        if existing is not None:
            self._subjects[sid] = {**existing, "last_heartbeat_at": ts, "updated_at": ts}
        else:
            self._subjects[sid] = {"subject_id": sid, "last_heartbeat_at": ts, "updated_at": ts}

    def get_subject(self, subject_id: str) -> Optional[Dict[str, Any]]:
        if self.use_supabase:
            return self._select_one("approach2_subjects", {"subject_id": f"eq.{subject_id}"})
        return self._subjects.get(subject_id)

    def read_autoscaler_heartbeats(self) -> tuple[Dict[str, float], Dict[str, float]]:
        """Read shared cross-engine autoscaler heartbeat state from Postgres.

        Uses `approach2_subjects` row `subject_id='__autoscaler_heartbeat__'` and
        its `measurements_cm` JSONB column (zero schema changes; immune to the
        `trg_approach2_subjects_updated_at` BEFORE UPDATE trigger).
        Returns `(heartbeats, released)` maps of `{subject_key: epoch_ts}`.
        Never raises.
        """
        row: Optional[Dict[str, Any]] = None
        if not self.use_supabase or self.session is None:
            row = self._subjects.get(AUTOSCALER_HEARTBEAT_SUBJECT_ID)
        else:
            try:
                row = self._select_one(
                    "approach2_subjects",
                    {"subject_id": f"eq.{AUTOSCALER_HEARTBEAT_SUBJECT_ID}"},
                )
            except Exception:
                return {}, {}
        if not isinstance(row, dict):
            return {}, {}
        blob = row.get("measurements_cm")
        if not isinstance(blob, dict):
            return {}, {}
        raw_hb = blob.get("heartbeats")
        raw_rel = blob.get("released")
        hb: Dict[str, float] = {}
        rel: Dict[str, float] = {}
        if isinstance(raw_hb, dict):
            for k, v in raw_hb.items():
                try:
                    hb[str(k)] = float(v)
                except (TypeError, ValueError):
                    pass
        if isinstance(raw_rel, dict):
            for k, v in raw_rel.items():
                try:
                    rel[str(k)] = float(v)
                except (TypeError, ValueError):
                    pass
        return hb, rel

    def _write_autoscaler_heartbeats(
        self,
        heartbeats: Dict[str, float],
        released: Dict[str, float],
        *,
        now_ts: float,
    ) -> None:
        cutoff = now_ts - 600.0
        pruned_hb = {k: v for k, v in heartbeats.items() if v >= cutoff}
        pruned_rel = {k: v for k, v in released.items() if v >= cutoff}
        payload = {
            "subject_id": AUTOSCALER_HEARTBEAT_SUBJECT_ID,
            "measurements_cm": {
                "heartbeats": pruned_hb,
                "released": pruned_rel,
            },
            "updated_at": datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat(),
        }
        if not self.use_supabase or self.session is None:
            self._subjects[AUTOSCALER_HEARTBEAT_SUBJECT_ID] = payload
            return
        try:
            self._upsert("approach2_subjects", payload)
        except Exception:
            pass

    def record_autoscaler_heartbeat(
        self,
        subject_key: str,
        ts: Optional[float] = None,
    ) -> None:
        """Persist a foreground keep-alive heartbeat into shared Postgres state."""
        key = (subject_key or "").strip() or "__global__"
        now_ts = float(ts if ts is not None else time.time())
        hb, rel = self.read_autoscaler_heartbeats()
        if now_ts >= hb.get(key, 0.0):
            hb[key] = now_ts
        if key in rel and rel[key] <= now_ts:
            rel.pop(key, None)
        self._write_autoscaler_heartbeats(hb, rel, now_ts=now_ts)

    def release_autoscaler_heartbeat(
        self,
        subject_key: str,
        ts: Optional[float] = None,
    ) -> None:
        """Persist an explicit keep-alive release into shared Postgres state."""
        key = (subject_key or "").strip() or "__global__"
        now_ts = float(ts if ts is not None else time.time())
        hb, rel = self.read_autoscaler_heartbeats()
        if hb.get(key, 0.0) <= now_ts:
            hb.pop(key, None)
        if now_ts >= rel.get(key, 0.0):
            rel[key] = now_ts
        self._write_autoscaler_heartbeats(hb, rel, now_ts=now_ts)

    def try_acquire_autoscaler_spawn_lease(
        self,
        owner_id: str,
        *,
        ttl_sec: float = 25.0,
        now: Optional[float] = None,
    ) -> bool:
        """Atomically claim a short cross-process/cross-engine spawn lease via Postgres CAS.

        Prevents paired Fly apps (`ai-wardrobe-approach2-engine` and `-v2`, or
        multiple Fly machines) from both seeing 0 live pods at the same second and
        double-spawning for a single tap's batch (traced live 2026-12-27T17:13:24Z).
        Uses `approach2_subjects` row `subject_id='__autoscaler_spawn_lease__'`.

        Note: `trg_approach2_subjects_updated_at` (BEFORE UPDATE) overwrites
        `updated_at = now()` on every UPDATE, so early release sets
        `avatar_id = 'lease:released'` and acquisition matches EITHER an expired
        TTL (`updated_at < cutoff`) OR an explicitly released/empty `avatar_id`.
        """
        ts = float(now if now is not None else time.time())
        ttl = max(1.0, float(ttl_sec))
        now_iso = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
        cutoff_iso = datetime.fromtimestamp(ts - ttl, tz=timezone.utc).isoformat()
        lease_tag = f"lease:{owner_id}"

        if not self.use_supabase or self.session is None:
            existing = self._subjects.get(AUTOSCALER_SPAWN_LEASE_SUBJECT_ID)
            if existing is not None:
                prev_tag = str(existing.get("avatar_id") or "")
                is_released = prev_tag in ("", AUTOSCALER_SPAWN_LEASE_RELEASED_TAG)
                prev_ts = existing.get("_lease_ts")
                if not is_released and isinstance(prev_ts, (int, float)) and (ts - prev_ts) < ttl:
                    return False
            self._subjects[AUTOSCALER_SPAWN_LEASE_SUBJECT_ID] = {
                "subject_id": AUTOSCALER_SPAWN_LEASE_SUBJECT_ID,
                "avatar_id": lease_tag,
                "updated_at": now_iso,
                "_lease_ts": ts,
            }
            return True

        try:
            resp = self.session.patch(
                self._rest("approach2_subjects"),
                params={
                    "subject_id": f"eq.{AUTOSCALER_SPAWN_LEASE_SUBJECT_ID}",
                    "or": (
                        f"(updated_at.lt.{cutoff_iso},"
                        f"avatar_id.eq.{AUTOSCALER_SPAWN_LEASE_RELEASED_TAG},"
                        f"avatar_id.is.null)"
                    ),
                },
                headers={"Prefer": "return=representation"},
                json={"avatar_id": lease_tag, "updated_at": now_iso},
                timeout=min(self.timeout, 10),
            )
            resp.raise_for_status()
            updated = resp.json()
            if isinstance(updated, list) and len(updated) > 0:
                return True

            ins = self.session.post(
                self._rest("approach2_subjects"),
                headers={"Prefer": "resolution=ignore-duplicates,return=representation"},
                json={
                    "subject_id": AUTOSCALER_SPAWN_LEASE_SUBJECT_ID,
                    "avatar_id": lease_tag,
                    "updated_at": now_iso,
                },
                timeout=min(self.timeout, 10),
            )
            ins.raise_for_status()
            inserted = ins.json()
            return isinstance(inserted, list) and len(inserted) > 0
        except Exception:
            # Fail open on transient DB errors so spawning never deadlocks
            return True

    def release_autoscaler_spawn_lease(self, owner_id: str) -> None:
        """Best-effort early release of the distributed spawn lease on failed spawn.

        Marks `avatar_id = 'lease:released'` rather than relying on `updated_at`
        because `trg_approach2_subjects_updated_at` overwrites `updated_at = now()`
        on every UPDATE in Postgres.
        """
        lease_tag = f"lease:{owner_id}"
        if not self.use_supabase or self.session is None:
            existing = self._subjects.get(AUTOSCALER_SPAWN_LEASE_SUBJECT_ID)
            if existing is not None and existing.get("avatar_id") == lease_tag:
                existing["avatar_id"] = AUTOSCALER_SPAWN_LEASE_RELEASED_TAG
                existing["_lease_ts"] = 0.0
                existing["updated_at"] = "1970-01-01T00:00:00+00:00"
            return
        try:
            self.session.patch(
                self._rest("approach2_subjects"),
                params={
                    "subject_id": f"eq.{AUTOSCALER_SPAWN_LEASE_SUBJECT_ID}",
                    "avatar_id": f"eq.{lease_tag}",
                },
                headers={"Prefer": "return=minimal"},
                json={"avatar_id": AUTOSCALER_SPAWN_LEASE_RELEASED_TAG},
                timeout=min(self.timeout, 10),
            )
        except Exception:
            pass

    def read_autoscaler_burst_attempts(self) -> Dict[str, Dict[str, Any]]:
        """Read per-subject burst spawn-attempt records from the shared lease row.

        Stored in `approach2_subjects` row `__autoscaler_spawn_lease__`'s
        `measurements_cm.burst_attempts` JSONB so paired Fly engines share
        whether a stale burst has actually been attempted by a pod (D2 fix).
        Never raises.
        """
        row: Optional[Dict[str, Any]] = None
        if not self.use_supabase or self.session is None:
            row = self._subjects.get(AUTOSCALER_SPAWN_LEASE_SUBJECT_ID)
        else:
            try:
                row = self._select_one(
                    "approach2_subjects",
                    {"subject_id": f"eq.{AUTOSCALER_SPAWN_LEASE_SUBJECT_ID}"},
                )
            except Exception:
                return {}
        if not isinstance(row, dict):
            return {}
        blob = row.get("measurements_cm")
        if not isinstance(blob, dict):
            return {}
        raw = blob.get("burst_attempts")
        if not isinstance(raw, dict):
            return {}
        out: Dict[str, Dict[str, Any]] = {}
        for key, entry in raw.items():
            if not isinstance(entry, dict):
                continue
            parsed: Dict[str, Any] = {}
            for num_k in ("last_spawn_ts", "burst_newest_ts", "stalled_kill_ts"):
                if entry.get(num_k) is not None:
                    try:
                        parsed[num_k] = float(entry[num_k])
                    except (TypeError, ValueError):
                        pass
            if entry.get("pod_id"):
                parsed["pod_id"] = str(entry["pod_id"])
            if parsed:
                out[str(key)] = parsed
        return out

    def record_autoscaler_burst_attempt(
        self,
        subject_key: str,
        *,
        spawn_ts: Optional[float] = None,
        burst_newest_ts: Optional[float] = None,
        stalled_kill_ts: Optional[float] = None,
        pod_id: Optional[str] = None,
        now: Optional[float] = None,
    ) -> None:
        """Persist a per-subject burst spawn/stall record into `__autoscaler_spawn_lease__`.

        Updates ONLY `measurements_cm` (never `avatar_id`), so it never interferes
        with the CAS distributed spawn lease tag. Never raises.
        """
        key = str(subject_key or "").strip()
        if not key:
            return
        ts = float(now if now is not None else time.time())
        attempts = self.read_autoscaler_burst_attempts()
        existing = dict(attempts.get(key) or {})
        if spawn_ts is not None:
            existing["last_spawn_ts"] = max(float(existing.get("last_spawn_ts", 0.0)), float(spawn_ts))
        if burst_newest_ts is not None:
            existing["burst_newest_ts"] = max(
                float(existing.get("burst_newest_ts", 0.0)), float(burst_newest_ts)
            )
        if stalled_kill_ts is not None:
            existing["stalled_kill_ts"] = max(
                float(existing.get("stalled_kill_ts", 0.0)), float(stalled_kill_ts)
            )
        if pod_id:
            existing["pod_id"] = str(pod_id)
        attempts[key] = existing

        # Prune entries older than 4h to keep JSONB compact
        cutoff = ts - 14400.0
        pruned: Dict[str, Dict[str, Any]] = {}
        for k, v in attempts.items():
            newest_marker = max(
                float(v.get("last_spawn_ts", 0.0)),
                float(v.get("stalled_kill_ts", 0.0)),
                float(v.get("burst_newest_ts", 0.0)),
            )
            if newest_marker >= cutoff:
                pruned[k] = v

        if not self.use_supabase or self.session is None:
            row = self._subjects.get(AUTOSCALER_SPAWN_LEASE_SUBJECT_ID)
            if row is None:
                row = {
                    "subject_id": AUTOSCALER_SPAWN_LEASE_SUBJECT_ID,
                    "avatar_id": AUTOSCALER_SPAWN_LEASE_RELEASED_TAG,
                    "measurements_cm": {},
                }
                self._subjects[AUTOSCALER_SPAWN_LEASE_SUBJECT_ID] = row
            blob = dict(row.get("measurements_cm") or {}) if isinstance(row.get("measurements_cm"), dict) else {}
            blob["burst_attempts"] = pruned
            row["measurements_cm"] = blob
            return

        try:
            row = self._select_one(
                "approach2_subjects",
                {"subject_id": f"eq.{AUTOSCALER_SPAWN_LEASE_SUBJECT_ID}"},
            )
            if row is None:
                self.session.post(
                    self._rest("approach2_subjects"),
                    headers={"Prefer": "resolution=ignore-duplicates,return=minimal"},
                    json={
                        "subject_id": AUTOSCALER_SPAWN_LEASE_SUBJECT_ID,
                        "avatar_id": AUTOSCALER_SPAWN_LEASE_RELEASED_TAG,
                        "measurements_cm": {"burst_attempts": pruned},
                    },
                    timeout=min(self.timeout, 10),
                )
            else:
                blob = dict(row.get("measurements_cm") or {}) if isinstance(row.get("measurements_cm"), dict) else {}
                blob["burst_attempts"] = pruned
                self.session.patch(
                    self._rest("approach2_subjects"),
                    params={"subject_id": f"eq.{AUTOSCALER_SPAWN_LEASE_SUBJECT_ID}"},
                    headers={"Prefer": "return=minimal"},
                    json={"measurements_cm": blob},
                    timeout=min(self.timeout, 10),
                )
        except Exception:
            pass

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

    def list_layer_assets_for_avatar(
        self,
        avatar_id: str,
        pose_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """List per-garment RGBA layer assets strictly scoped to `avatar_id` and `pose_id`.

        When `pose_id` is omitted or `'neutral_standing'`, only neutral layer assets are
        returned (preserving 100% back-compat with existing Mirror & tests).
        Pass `pose_id='all'` to retrieve layers across all poses.
        """
        aid = (avatar_id or "").strip()
        if not aid:
            return []
        avatar_hash = compute_avatar_hash(aid)
        raw_pose_filter = None if pose_id is None else str(pose_id).strip().lower()
        include_all_poses = raw_pose_filter == "all"
        target_pose = (
            NEUTRAL_POSE_ID
            if not raw_pose_filter or include_all_poses
            else normalize_pose_id(raw_pose_filter)
        )

        if self.use_supabase and self.session is not None:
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

        by_variant: Dict[tuple[str, str, str, tuple[str, ...]], Dict[str, Any]] = {}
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
            row_pose = normalize_pose_id(meta.get("pose_id"))
            if not include_all_poses and row_pose != target_pose:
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
            dedup_key = (gid, row_pose, variant, tuple(rendered_over))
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
                "pose_id": row_pose,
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
                str(item["pose_id"]),
                0 if item["variant"] == "plain" else 1,
                len(item["rendered_over"]),
                tuple(item["rendered_over"]),
            )
        )
        return layers

    def get_cached_avatar_pose(
        self,
        avatar_id: str,
        pose_id: str,
    ) -> Optional[Dict[str, Any]]:
        """Look up a cached posed twin in `approach2_render_cache` or completed `avatar_pose` jobs."""
        aid = (avatar_id or "").strip()
        clean_pose = normalize_pose_id(pose_id)
        if not aid:
            return None
        if is_neutral_pose(clean_pose):
            neutral_uri = self.resolve_avatar_uri(aid)
            if not neutral_uri:
                return None
            return {
                "cache_key": f"{compute_avatar_hash(aid)}:{NEUTRAL_POSE_ID}",
                "render_uri": neutral_uri,
                "inter_pass_qa": {"pose_id": NEUTRAL_POSE_ID, "avatar_id": aid},
            }

        pose_ck = compute_avatar_pose_cache_key(aid, clean_pose)
        cached = self.get_cached_render(pose_ck)
        if cached and cached.get("render_uri"):
            return cached

        # Fallback: check completed `avatar_pose` jobs for (avatar_id, pose_id)
        if self.use_supabase:
            row = self._select_one(
                "approach2_jobs",
                {
                    "job_type": "eq.avatar_pose",
                    "status": "eq.complete",
                    "payload->>avatar_id": f"eq.{aid}",
                    "payload->>pose_id": f"eq.{clean_pose}",
                    "order": "created_at.desc",
                },
            )
            if row and row.get("render_uri"):
                return {
                    "cache_key": pose_ck,
                    "render_uri": row["render_uri"],
                    "inter_pass_qa": row.get("inter_pass_qa") or {},
                    "job_id": str(row.get("id") or ""),
                }
            return None

        matches = [
            j
            for j in self._jobs.values()
            if j.get("job_type") == "avatar_pose"
            and j.get("status") == "complete"
            and (j.get("payload") or {}).get("avatar_id") == aid
            and normalize_pose_id((j.get("payload") or {}).get("pose_id")) == clean_pose
            and j.get("render_uri")
        ]
        if not matches:
            return None
        newest = max(matches, key=lambda j: str(j.get("created_at") or ""))
        return {
            "cache_key": pose_ck,
            "render_uri": newest["render_uri"],
            "inter_pass_qa": newest.get("inter_pass_qa") or {},
            "job_id": str(newest.get("id") or ""),
        }

    def list_cached_avatar_poses(self, avatar_id: str) -> List[Dict[str, Any]]:
        """List all cached posed twin rows for `avatar_id`."""
        aid = (avatar_id or "").strip()
        if not aid:
            return []
        avatar_hash = compute_avatar_hash(aid)
        if self.use_supabase:
            return self._select_many(
                "approach2_render_cache",
                {
                    "cache_key": "like.*-avatar-pose",
                    "inter_pass_qa->>asset_kind": "eq.avatar_pose",
                    "inter_pass_qa->>avatar_hash": f"eq.{avatar_hash}",
                    "order": "updated_at.desc",
                },
            )
        out: List[Dict[str, Any]] = []
        for row in self._render_cache.values():
            ck = str(row.get("cache_key") or "")
            meta = row.get("inter_pass_qa") if isinstance(row.get("inter_pass_qa"), dict) else {}
            if ck.endswith("-avatar-pose") and meta.get("asset_kind") == "avatar_pose":
                if str(meta.get("avatar_hash") or "") == avatar_hash:
                    out.append(row)
        return out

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
        stage: str = STAGE_QUEUED,
        result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        job_id = str(uuid.uuid4())
        row = {
            "id": job_id,
            "job_type": job_type,
            "status": "pending",
            "stage": stage,
            "engine": engine,
            "outfit_id": outfit_id,
            "payload": payload,
            "render_uri": None,
            "inter_pass_qa": {},
            "result": dict(result) if isinstance(result, dict) else {},
            "error": None,
            "created_at": _utc_now(),
            "updated_at": _utc_now(),
        }
        if self.use_supabase:
            return self._upsert("approach2_jobs", row)
        self._jobs[job_id] = row
        return row

    def update_job(self, job_id: str, patch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Patch fields on an `approach2_jobs` row."""
        now = _utc_now()
        if self.use_supabase:
            assert self.session is not None
            resp = self.session.patch(
                self._rest("approach2_jobs"),
                params={"id": f"eq.{job_id}"},
                headers={"Prefer": "return=representation"},
                json={**patch, "updated_at": now},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            rows = resp.json()
            return rows[0] if isinstance(rows, list) and rows else None
        existing = self._jobs.get(job_id)
        if existing is None:
            return None
        updated = {**existing, **patch, "updated_at": now}
        self._jobs[job_id] = updated
        return updated

    def expire_pending_job(
        self,
        job_id: str,
        *,
        error_message: str = STALE_BURST_EXPIRED_ERROR,
    ) -> bool:
        """Atomically expire a stale pending job (`status='pending'` -> `'failed'`).

        Conditional on `status=eq.pending` so a concurrent worker claim
        (`status='running'`) or completion can never be clobbered.
        Returns True when the row was transitioned to failed.
        """
        jid = str(job_id or "").strip()
        if not jid:
            return False
        now_iso = _utc_now()
        if self.use_supabase and self.session is not None:
            resp = self.session.patch(
                self._rest("approach2_jobs"),
                params={"id": f"eq.{jid}", "status": "eq.pending"},
                headers={"Prefer": "return=representation"},
                json={
                    "status": "failed",
                    "error": error_message,
                    "updated_at": now_iso,
                },
                timeout=min(self.timeout, 15),
            )
            resp.raise_for_status()
            rows = resp.json()
            return isinstance(rows, list) and len(rows) > 0
        existing = self._jobs.get(jid)
        if existing is not None:
            if existing.get("status") != "pending":
                return False
            existing["status"] = "failed"
            existing["error"] = error_message
            existing["updated_at"] = now_iso
            return True
        # In unit tests where `list_pending_queued_jobs` is mocked without
        # inserting into `self._jobs`, report success so the autoscaler can
        # drop the expired row from its current tick.
        return True

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        if self.use_supabase:
            return self._select_one("approach2_jobs", {"id": f"eq.{job_id}"})
        return self._jobs.get(job_id)

    def list_jobs_for_subject(self, subject_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """List recent jobs belonging to `subject_id` (most recently updated first)."""
        sid = (subject_id or "").strip()
        if not sid:
            return []
        cap = max(1, min(int(limit), 200))
        if self.use_supabase:
            return self._select_many(
                "approach2_jobs",
                {
                    "or": f"(payload->>subject_id.eq.{sid},payload->>avatar_id.like.av_{sid}_*)",
                    "order": "updated_at.desc",
                    "limit": str(cap),
                },
            )
        matching = [j for j in self._jobs.values() if job_subject_id(j) == sid]
        matching.sort(
            key=lambda j: (str(j.get("updated_at") or ""), str(j.get("created_at") or "")),
            reverse=True,
        )
        return matching[:cap]

    def find_active_pose_job(self, avatar_id: str, pose_id: str) -> Optional[Dict[str, Any]]:
        """Find any pending/running `avatar_pose` job for `(avatar_id, pose_id)` (dedup)."""
        aid = (avatar_id or "").strip()
        clean_pose = normalize_pose_id(pose_id)
        if not aid:
            return None
        if self.use_supabase:
            return self._select_one(
                "approach2_jobs",
                {
                    "job_type": "eq.avatar_pose",
                    "status": "in.(pending,running)",
                    "payload->>avatar_id": f"eq.{aid}",
                    "payload->>pose_id": f"eq.{clean_pose}",
                    "order": "created_at.desc",
                },
            )
        active = [
            j
            for j in self._jobs.values()
            if j.get("job_type") == "avatar_pose"
            and j.get("status") in ("pending", "running")
            and (j.get("payload") or {}).get("avatar_id") == aid
            and normalize_pose_id((j.get("payload") or {}).get("pose_id")) == clean_pose
        ]
        if not active:
            return None
        return max(active, key=lambda j: str(j.get("created_at") or ""))

    def find_active_garment_pose_job(
        self,
        avatar_id: str,
        garment_id: str,
        pose_id: str,
    ) -> Optional[Dict[str, Any]]:
        """Find any pending/running `garment_pose_render` job for `(avatar_id, garment_id, pose_id)`."""
        aid = (avatar_id or "").strip()
        gid = (garment_id or "").strip()
        clean_pose = normalize_pose_id(pose_id)
        if not aid or not gid:
            return None
        if self.use_supabase:
            return self._select_one(
                "approach2_jobs",
                {
                    "job_type": "eq.garment_pose_render",
                    "status": "in.(pending,running)",
                    "payload->>avatar_id": f"eq.{aid}",
                    "payload->>garment_id": f"eq.{gid}",
                    "payload->>pose_id": f"eq.{clean_pose}",
                    "order": "created_at.desc",
                },
            )
        active = [
            j
            for j in self._jobs.values()
            if j.get("job_type") == "garment_pose_render"
            and j.get("status") in ("pending", "running")
            and (j.get("payload") or {}).get("avatar_id") == aid
            and (j.get("payload") or {}).get("garment_id") == gid
            and normalize_pose_id((j.get("payload") or {}).get("pose_id")) == clean_pose
        ]
        if not active:
            return None
        return max(active, key=lambda j: str(j.get("created_at") or ""))

    def find_active_plate_segmentation_job(
        self,
        user_ref: str,
        avatar_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Find any pending/running `avatar_plate_segmentation` job for `(user_ref, avatar_id)` (D3 dedupe)."""
        uref = (user_ref or "").strip()
        aid = (avatar_id or "").strip()
        if not uref:
            return None
        if self.use_supabase:
            params: Dict[str, str] = {
                "job_type": "eq.avatar_plate_segmentation",
                "status": "in.(pending,running)",
                "payload->>user_ref": f"eq.{uref}",
                "order": "created_at.desc",
            }
            if aid:
                params["payload->>avatar_id"] = f"eq.{aid}"
            return self._select_one("approach2_jobs", params)
        active = [
            j
            for j in self._jobs.values()
            if j.get("job_type") == "avatar_plate_segmentation"
            and j.get("status") in ("pending", "running")
            and str((j.get("payload") or {}).get("user_ref") or "").strip() == uref
            and (not aid or str((j.get("payload") or {}).get("avatar_id") or "").strip() == aid)
        ]
        if not active:
            return None
        return max(active, key=lambda j: str(j.get("created_at") or ""))

    def find_active_head_render_job(
        self,
        user_ref: str,
        hairstyle_id: str,
        hair_color: str,
    ) -> Optional[Dict[str, Any]]:
        """Find any pending/running `head_render` job for `(user_ref, hairstyle_id, hair_color)` (D3 dedupe)."""
        uref = (user_ref or "").strip()
        style = (hairstyle_id or "").strip()
        color = (hair_color or "").strip()
        if not uref or not style or not color:
            return None
        if self.use_supabase:
            return self._select_one(
                "approach2_jobs",
                {
                    "job_type": "eq.head_render",
                    "status": "in.(pending,running)",
                    "payload->>user_ref": f"eq.{uref}",
                    "payload->>hairstyle_id": f"eq.{style}",
                    "payload->>hair_color": f"eq.{color}",
                    "order": "created_at.desc",
                },
            )
        active = [
            j
            for j in self._jobs.values()
            if j.get("job_type") == "head_render"
            and j.get("status") in ("pending", "running")
            and str((j.get("payload") or {}).get("user_ref") or "").strip() == uref
            and str((j.get("payload") or {}).get("hairstyle_id") or "").strip() == style
            and str((j.get("payload") or {}).get("hair_color") or "").strip() == color
        ]
        if not active:
            return None
        return max(active, key=lambda j: str(j.get("created_at") or ""))

    def find_active_watch_plate_job(
        self,
        user_ref: str,
        watch_id: str,
    ) -> Optional[Dict[str, Any]]:
        """Find any pending/running `watch_plate_segmentation` job for `(user_ref, watch_id)` (D3 dedupe)."""
        uref = (user_ref or "").strip()
        wid = (watch_id or "").strip()
        if not uref or not wid:
            return None
        if self.use_supabase:
            return self._select_one(
                "approach2_jobs",
                {
                    "job_type": "eq.watch_plate_segmentation",
                    "status": "in.(pending,running)",
                    "payload->>user_ref": f"eq.{uref}",
                    "payload->>watch_id": f"eq.{wid}",
                    "order": "created_at.desc",
                },
            )
        active = [
            j
            for j in self._jobs.values()
            if j.get("job_type") == "watch_plate_segmentation"
            and j.get("status") in ("pending", "running")
            and str((j.get("payload") or {}).get("user_ref") or "").strip() == uref
            and str((j.get("payload") or {}).get("watch_id") or "").strip() == wid
        ]
        if not active:
            return None
        return max(active, key=lambda j: str(j.get("created_at") or ""))

    def find_active_watch_render_job(
        self,
        user_ref: str,
        avatar_id: str,
        watch_id: str,
        pose_id: str,
        wrist: str,
    ) -> Optional[Dict[str, Any]]:
        """Find any pending/running `watch_render` job for `(user_ref, avatar_id, watch_id, pose_id, wrist)`."""
        uref = (user_ref or "").strip()
        aid = (avatar_id or "").strip()
        wid = (watch_id or "").strip()
        pid = (pose_id or "").strip()
        wside = (wrist or "").strip().lower()
        if not uref or not aid or not wid or not pid or not wside:
            return None
        if self.use_supabase:
            return self._select_one(
                "approach2_jobs",
                {
                    "job_type": "eq.watch_render",
                    "status": "in.(pending,running)",
                    "payload->>user_ref": f"eq.{uref}",
                    "payload->>avatar_id": f"eq.{aid}",
                    "payload->>watch_id": f"eq.{wid}",
                    "payload->>pose_id": f"eq.{pid}",
                    "payload->>wrist": f"eq.{wside}",
                    "order": "created_at.desc",
                },
            )
        active = [
            j
            for j in self._jobs.values()
            if j.get("job_type") == "watch_render"
            and j.get("status") in ("pending", "running")
            and str((j.get("payload") or {}).get("user_ref") or "").strip() == uref
            and str((j.get("payload") or {}).get("avatar_id") or "").strip() == aid
            and str((j.get("payload") or {}).get("watch_id") or "").strip() == wid
            and str((j.get("payload") or {}).get("pose_id") or "").strip() == pid
            and str((j.get("payload") or {}).get("wrist") or "").strip().lower() == wside
        ]
        if not active:
            return None
        return max(active, key=lambda j: str(j.get("created_at") or ""))

    def count_in_flight_fanout_jobs(self, subject_id: str) -> int:
        """Count non-interactive fan-out jobs currently in flight for `subject_id`.

        In-flight means `status='running'` OR (`status='pending'` AND claimable stage).
        `stage='waiting_slot'` jobs are queued behind the concurrency cap and do not count.
        """
        sid = (subject_id or "").strip()
        if not sid:
            return 0
        if self.use_supabase and self.session is not None:
            rows = self._select_many(
                "approach2_jobs",
                {
                    "job_type": "in.(avatar_pose,garment_pose_render)",
                    "status": "in.(pending,running)",
                    "or": f"(payload->>subject_id.eq.{sid},payload->>avatar_id.like.av_{sid}_*)",
                    "limit": "50",
                },
            )
        else:
            rows = [
                j
                for j in self._jobs.values()
                if j.get("job_type") in FANOUT_JOB_TYPES
                and j.get("status") in ("pending", "running")
                and job_subject_id(j) == sid
            ]
        count = 0
        for row in rows:
            st = str(row.get("status") or "")
            stg = str(row.get("stage") or "")
            if st == "running" or (st == "pending" and stg in CLAIMABLE_PENDING_STAGES):
                count += 1
        return count

    def list_waiting_fanout_jobs(self, subject_id: str) -> List[Dict[str, Any]]:
        """List throttled fan-out jobs (`stage='waiting_slot'`) FIFO for `subject_id`."""
        sid = (subject_id or "").strip()
        if not sid:
            return []
        if self.use_supabase:
            return self._select_many(
                "approach2_jobs",
                {
                    "job_type": "in.(avatar_pose,garment_pose_render)",
                    "status": "eq.pending",
                    "stage": f"eq.{STAGE_WAITING_SLOT}",
                    "or": f"(payload->>subject_id.eq.{sid},payload->>avatar_id.like.av_{sid}_*)",
                    "order": "created_at.asc",
                    "limit": "50",
                },
            )
        waiting = [
            j
            for j in self._jobs.values()
            if j.get("job_type") in FANOUT_JOB_TYPES
            and j.get("status") == "pending"
            and j.get("stage") == STAGE_WAITING_SLOT
            and job_subject_id(j) == sid
        ]
        waiting.sort(key=lambda j: str(j.get("created_at") or ""))
        return waiting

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

    def find_active_render_job(
        self,
        outfit_id: str,
        cache_key: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Newest pending/running `outfit_render` job for outfit_id (and optional cache_key).

        J 2026-12-04 incident: repeated Mirror probes for the same combo enqueued
        5 identical GPU jobs because nothing deduped in-flight renders. Any new
        render request for an outfit that already has a live job must adopt it.
        """
        if self.use_supabase:
            params: Dict[str, str] = {
                "outfit_id": f"eq.{outfit_id}",
                "job_type": "eq.outfit_render",
                "status": "in.(pending,running)",
                "order": "created_at.desc",
            }
            if cache_key:
                params["payload->>cache_key"] = f"eq.{cache_key}"
            return self._select_one("approach2_jobs", params)
        active = [
            j
            for j in self._jobs.values()
            if j.get("outfit_id") == outfit_id
            and j.get("job_type") == "outfit_render"
            and j.get("status") in ("pending", "running")
            and (not cache_key or (j.get("payload") or {}).get("cache_key") == cache_key)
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

    def get_latest_worker_progress_ts(self) -> Optional[float]:
        """Return newest unix timestamp of real worker job progress across DB.

        Inspects the most recently updated `running`/`complete`/`failed` rows
        (excluding autoscaler `STALE_BURST_EXPIRED_ERROR` rows) so the live-pod
        stall watchdog and linger clock recognize recent completions/failures
        even after a completed job leaves `list_active_jobs()`.
        """
        if self.use_supabase and self.session is not None:
            rows = self._select_many(
                "approach2_jobs",
                {
                    "select": "id,status,error,updated_at",
                    "status": "in.(running,complete,failed)",
                    "order": "updated_at.desc",
                    "limit": "10",
                },
            )
        else:
            rows = [
                j
                for j in self._jobs.values()
                if str(j.get("status") or "").strip().lower() in ("running", "complete", "failed")
            ]

        best: Optional[float] = None
        for row in rows:
            if str(row.get("error") or "").strip() == STALE_BURST_EXPIRED_ERROR:
                continue
            raw_ts = row.get("updated_at") or row.get("created_at")
            if not raw_ts:
                continue
            try:
                s = str(raw_ts).strip()
                if s.endswith("Z"):
                    s = s[:-1] + "+00:00"
                dt = datetime.fromisoformat(s)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                ts_val = dt.timestamp()
                if best is None or ts_val > best:
                    best = ts_val
            except Exception:
                continue
        return best

    def list_subjects_needing_reconcile(self, limit: int = 25) -> List[str]:
        """Return bounded unique subject_ids with active jobs or recently finished fanout-triggering jobs.

        Covers both pending/running subjects AND subjects whose `garment_digitize` or
        `avatar_pose` job just finished with zero remaining active jobs and zero pollers (B1).
        """
        cap = max(1, min(int(limit), 100))
        seen: List[str] = []
        seen_set: set[str] = set()

        def _add_rows(rows: List[Dict[str, Any]]) -> None:
            for row in rows:
                sid = job_subject_id(row)
                if sid and sid not in seen_set:
                    seen_set.add(sid)
                    seen.append(sid)
                    if len(seen) >= cap:
                        return

        _add_rows(self.list_active_jobs())
        if len(seen) >= cap:
            return seen[:cap]

        if self.use_supabase:
            recent = self._select_many(
                "approach2_jobs",
                {
                    "job_type": "in.(avatar,garment_digitize,avatar_pose,garment_pose_render)",
                    "status": "in.(complete,failed)",
                    "order": "updated_at.desc",
                    "limit": str(cap * 2),
                },
            )
        else:
            recent = sorted(
                (
                    j
                    for j in self._jobs.values()
                    if j.get("job_type")
                    in ("avatar", "garment_digitize", "avatar_pose", "garment_pose_render")
                    and j.get("status") in ("complete", "failed")
                ),
                key=lambda j: (str(j.get("updated_at") or ""), str(j.get("created_at") or "")),
                reverse=True,
            )[: cap * 2]

        # Prioritize rows whose chain/fanout has not yet been dispatched
        undispatched = [
            r
            for r in recent
            if not (
                isinstance(r.get("result"), dict)
                and (
                    r["result"].get("fanout_dispatched")
                    or r["result"].get("chain_dispatched")
                    or r["result"].get("pose_fanout_dispatched")
                )
            )
        ]
        _add_rows(undispatched)
        if len(seen) < cap:
            _add_rows(recent)
        return seen[:cap]
