#!/usr/bin/env python3
"""Weekly storage GC sweep (J directive 2026-12-23, weekly cadence).

Runs inside the engine (Fly machine) — NO local scheduler on the iMac
(architecture rule 2026-11-25). One sweep, four rules:

  1. pod-log retention      — runpod-logs/ older than POD_LOG_RETENTION_DAYS,
                              always keeping the newest POD_LOG_KEEP_NEWEST
                              (KNOWN_BUGS evidence window)
  2. job-dir GC             — jobs/<job_id>/ with no DB row, or
                              failed/cancelled rows older than
                              TERMINAL_JOB_RETENTION_DAYS
  3. render-cache hygiene   — rows whose render_uri 404s (dangling), or
                              unused > RENDER_CACHE_TTL_DAYS
  4. generic orphan sweep   — storage objects in any bucket that no DB row
                              references and older than ORPHAN_GRACE_SEC

Safety properties (all enforced):
  - Reference-aware keep-set harvested from every readable DB table before any
    delete — the same logic proven in the 2026-12-23 manual purge
    (959 objects, 0 false-deletes).
  - PROTECTED_PREFIXES (worker bundles) never touched by rule 4; bundle
    version purges stay a manual, explicit action.
  - ORPHAN_GRACE_SEC: brand-new objects can never be swept (the DB-reference
    harvest can lag an in-flight job by seconds).
  - MAX_DELETES_PER_SWEEP runaway cap; every rule isolated (one failure never
    blocks the rest); dry_run mode computes the full delete set without
    touching anything.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import quote

from approach2_worker.r2_client import DEFAULT_R2_BUCKET, R2Client, extract_r2_key

STORAGE_URL_RE = re.compile(
    r"storage/v1/object/(?:public|sign|authenticated)/([a-z0-9-]+)/([^\s\"'\)\}]+)"
)
R2_URI_RE = re.compile(
    r"(?:r2://|https://[a-z0-9-]+\.r2\.cloudflarestorage\.com/)([a-z0-9-]+)/([^\s\"'\)\}?]+)",
    re.IGNORECASE,
)

# Never swept by the generic orphan rule (rule 4).
# `hair_plates/`, `plates/`, and `watch_assets/` are path-probed by uid and may not have DB marker rows.
PROTECTED_PREFIXES = ("worker/", "hair_plates/", "plates/", "watch_assets/")


def _is_protected_orphan_path(path: str) -> bool:
    clean = (path or "").lstrip("/")
    if any(clean.startswith(pref) for pref in PROTECTED_PREFIXES):
        return True
    # Auth-scoped headshot crops (`captures/auth_<uid>/hair_headshot_*.jpg`) and
    # watch raw captures (`captures/auth_<uid>/watch_raw_*.jpg`) are referenced
    # in client caches and must not be orphan-swept out from under active users.
    if clean.startswith("captures/auth_") and (
        "/hair_headshot_" in clean or "/watch_raw_" in clean
    ):
        return True
    return False

# KNOWN_BUGS evidence window: the newest N pod logs are always kept.
POD_LOG_KEEP_NEWEST = 24


@dataclass
class GCReport:
    started_at: str
    dry_run: bool
    rules: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    total_candidates: int = 0
    total_deleted: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "started_at": self.started_at,
            "dry_run": self.dry_run,
            "total_candidates": self.total_candidates,
            "total_deleted": self.total_deleted,
            "rules": self.rules,
            "errors": self.errors,
        }


def _parse_ts(iso: str) -> Optional[datetime]:
    if not iso:
        return None
    try:
        return datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
    except ValueError:
        return None


def _public_url_dead(url: str) -> bool:
    """True ONLY on a definitive 404. Network errors are treated as alive
    (a transient hiccup must never cause a delete)."""
    try:
        r = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "a2-storage-gc"})
        with urllib.request.urlopen(r, timeout=15) as resp:
            return resp.status >= 400
    except urllib.error.HTTPError as e:
        return e.code == 404
    except Exception:
        return False


class StorageGC:
    def __init__(
        self,
        supabase_url: str,
        service_role_key: str,
        *,
        pod_log_retention_days: int = 7,
        terminal_job_retention_days: int = 14,
        terminal_job_retention_sec: int = 1800,
        orphan_grace_sec: int = 48 * 3600,
        render_cache_ttl_days: int = 30,
        max_deletes_per_sweep: int = 2000,
        dry_run: bool = False,
        r2_client: Optional[R2Client] = None,
    ) -> None:
        self.base = supabase_url.rstrip("/")
        self.key = service_role_key
        self.pod_log_retention_days = pod_log_retention_days
        self.terminal_job_retention_days = terminal_job_retention_days
        self.terminal_job_retention_sec = terminal_job_retention_sec
        self.orphan_grace_sec = orphan_grace_sec
        self.render_cache_ttl_days = render_cache_ttl_days
        self.max_deletes_per_sweep = max_deletes_per_sweep
        self.dry_run = dry_run
        self._auth = {"apikey": self.key, "Authorization": f"Bearer {self.key}"}
        self.r2: R2Client = r2_client if r2_client is not None else R2Client.from_env()

    # ---------------- low-level helpers ----------------

    def _rest_get(self, path: str) -> List[Dict[str, Any]]:
        r = urllib.request.Request(f"{self.base}/rest/v1/{path}", headers=self._auth)
        return json.load(urllib.request.urlopen(r, timeout=60))

    def _rest_delete(self, table: str, filt: str) -> None:
        r = urllib.request.Request(
            f"{self.base}/rest/v1/{table}?{filt}", headers=self._auth, method="DELETE"
        )
        urllib.request.urlopen(r, timeout=60)

    def _list_bucket(self, bucket: str, prefix: str = "", dirs: bool = False) -> List[Dict[str, Any]]:
        """Recursive listing. dirs=False → objects [{path,size,updated}]; dirs=True → top folders."""
        out: List[Dict[str, Any]] = []

        def _walk(p: str) -> None:
            body = json.dumps({"prefix": p, "limit": 1000}).encode()
            r = urllib.request.Request(
                f"{self.base}/storage/v1/object/list/{bucket}",
                data=body,
                method="POST",
                headers={**self._auth, "Content-Type": "application/json"},
            )
            rows = json.load(urllib.request.urlopen(r, timeout=60))
            if not isinstance(rows, list):
                return
            for o in rows:
                name = o.get("name", "")
                if name.endswith("/"):
                    name = name[:-1]
                if o.get("id") is None:
                    if dirs and p == prefix:
                        out.append({"path": p + name + "/", "size": 0, "updated": o.get("updated_at", "")})
                    _walk(p + name + "/")
                else:
                    out.append(
                        {
                            "path": p + name,
                            "size": (o.get("metadata") or {}).get("size") or 0,
                            "updated": o.get("updated_at", ""),
                        }
                    )

        _walk(prefix)
        return out

    def _list_r2(self, prefix: str = "", dirs: bool = False) -> List[Dict[str, Any]]:
        """List objects (or top-level subdirs under `prefix`) in private R2 bucket."""
        if not self.r2.is_configured:
            return []
        objs = self.r2.list_objects(prefix=prefix)
        if not dirs:
            return objs
        seen: Dict[str, Dict[str, Any]] = {}
        clean_prefix = prefix.lstrip("/")
        for o in objs:
            tail = o["path"][len(clean_prefix):] if o["path"].startswith(clean_prefix) else o["path"]
            if "/" in tail:
                top = clean_prefix + tail.split("/", 1)[0] + "/"
                if top not in seen:
                    seen[top] = {"path": top, "size": 0, "updated": o.get("updated", "")}
        return list(seen.values())

    def _delete_object(self, bucket: str, path: str) -> Optional[str]:
        """Single-object DELETE (routes R2 bucket to R2 S3 API, Supabase buckets to Storage API)."""
        if self.r2.is_configured and bucket == self.r2.bucket:
            try:
                self.r2.delete_object(path)
                return None
            except Exception as e:  # noqa: BLE001
                return f"R2 EXC: {e}"
        url = f"{self.base}/storage/v1/object/{bucket}/{quote(path)}"
        r = urllib.request.Request(url, headers=self._auth, method="DELETE")
        try:
            urllib.request.urlopen(r, timeout=30)
            return None
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")[:120]
            low = body.lower()
            if "not found" in low or "nosuchkey" in low:
                return None  # already gone — counts as success
            return f"HTTP {e.code}: {body}"
        except Exception as e:  # noqa: BLE001
            return f"EXC: {e}"

    def _uri_dead(self, uri: str) -> bool:
        """Check whether an R2 or HTTP render URI is definitively missing (404)."""
        if not uri:
            return False
        r2_key = extract_r2_key(uri, include_legacy_supabase=False)
        if r2_key is not None:
            if not self.r2.is_configured:
                return False  # never delete when we cannot verify
            try:
                return self.r2.head_object(r2_key) is None
            except Exception:
                return False
        if uri.startswith("http"):
            # If this is a migrated Supabase artifact URL and R2 holds it, it is alive
            if self.r2.is_configured:
                migrated_key = extract_r2_key(uri, include_legacy_supabase=True)
                if migrated_key is not None:
                    try:
                        if self.r2.head_object(migrated_key) is not None:
                            return False
                    except Exception:
                        return False
            return _public_url_dead(uri)
        return False

    # ---------------- reference harvesting ----------------

    def _harvest_db_refs(self) -> Set[Tuple[str, str]]:
        """Every (bucket, path) referenced by any readable DB table."""
        refs: Set[Tuple[str, str]] = set()

        def harvest(obj: Any) -> None:
            if isinstance(obj, str):
                for m in STORAGE_URL_RE.finditer(obj):
                    key = m.group(2).split("?")[0]
                    refs.add((m.group(1), key))
                    if m.group(1) == "approach2-artifacts":
                        refs.add((self.r2.bucket or DEFAULT_R2_BUCKET, key))
                for m in R2_URI_RE.finditer(obj):
                    key = m.group(2).split("?")[0]
                    refs.add((m.group(1), key))
                    refs.add(("approach2-artifacts", key))
            elif isinstance(obj, dict):
                for v in obj.values():
                    harvest(v)
            elif isinstance(obj, list):
                for v in obj:
                    harvest(v)

        for table in (
            "approach2_jobs",
            "approach2_subjects",
            "approach2_garments",
            "approach2_render_cache",
            "approach2_outfits",
            "outfits",
            "garments",
            "spike_jobs",
        ):
            try:
                rows = self._rest_get(f"{table}?select=*&limit=5000")
            except Exception:  # noqa: BLE001 — missing table; refs from the rest still hold
                continue
            for row in rows:
                harvest(row)
        return refs

    # ---------------- deletion executors ----------------

    def _budget_left(self, report: GCReport, deleted: int) -> bool:
        if deleted >= self.max_deletes_per_sweep and not report.dry_run:
            if "max_deletes_per_sweep reached — sweep truncated" not in report.errors:
                report.errors.append("max_deletes_per_sweep reached — sweep truncated")
            return False
        return True

    def _execute(
        self, report: GCReport, targets: List[Dict[str, Any]], bucket: str
    ) -> Tuple[int, int]:
        deleted = 0
        for o in targets:
            if not self._budget_left(report, deleted):
                break
            if report.dry_run:
                deleted += 1
                continue
            err = self._delete_object(bucket, o["path"])
            if err:
                report.errors.append(f"{bucket}/{o['path']}: {err}")
            else:
                deleted += 1
        return deleted, len(targets)

    def _execute_buckets(self, report: GCReport, targets: List[Tuple[str, str]]) -> Tuple[int, int]:
        deleted = 0
        for bucket, path in targets:
            if not self._budget_left(report, deleted):
                break
            if report.dry_run:
                deleted += 1
                continue
            err = self._delete_object(bucket, path)
            if err:
                report.errors.append(f"{bucket}/{path}: {err}")
            else:
                deleted += 1
        return deleted, len(targets)

    # ---------------- rules ----------------

    def _rule_pod_logs(self, report: GCReport) -> None:
        objs = self._list_bucket("approach2-artifacts", "runpod-logs/")
        objs.sort(key=lambda o: o["updated"] or "")
        cutoff = datetime.now(timezone.utc) - timedelta(days=self.pod_log_retention_days)
        keep_newest = {o["path"] for o in objs[-POD_LOG_KEEP_NEWEST:]}
        targets = []
        for o in objs:
            ts = _parse_ts(o["updated"])
            if o["path"] in keep_newest or ts is None:
                continue
            if ts < cutoff:
                targets.append(o)
        deleted, candidates = self._execute(report, targets, "approach2-artifacts")
        report.rules["pod_logs"] = {
            "total": len(objs),
            "candidates": candidates,
            "deleted": deleted,
        }

    def _rule_job_dirs(self, report: GCReport, refs: Set[Tuple[str, str]]) -> None:
        dirs = self._list_bucket("approach2-artifacts", "jobs/", dirs=True)
        rows = self._rest_get("approach2_jobs?select=id,status,created_at,updated_at&limit=5000")
        by_id = {str(r["id"]): r for r in rows}
        now = datetime.now(timezone.utc)
        grace = timedelta(days=self.terminal_job_retention_days)
        doomed: Set[str] = set()
        for d in dirs:
            jid = d["path"].rstrip("/").split("/", 1)[-1]
            row = by_id.get(jid)
            if row is None:
                doomed.add(d["path"])  # no DB row (or row manually removed) -> orphan dir
                continue
            status = str(row.get("status") or "")
            updated = _parse_ts(str(row.get("updated_at") or row.get("created_at") or ""))
            if status in ("failed", "cancelled") and updated is not None and now - updated > grace:
                doomed.add(d["path"])
        objs = self._list_bucket("approach2-artifacts", "jobs/")
        # SAFETY: never delete an object still referenced anywhere in the DB
        # (a failed job's row carries render_uri/failed_render_uri; render_cache
        # rows may point into this dir).
        preds = tuple(doomed)
        targets = [
            o
            for o in objs
            if any(o["path"].startswith(pfx) for pfx in preds)
            and ("approach2-artifacts", o["path"]) not in refs
        ]
        kept_refs = sum(
            1
            for o in objs
            if any(o["path"].startswith(pfx) for pfx in preds)
            and ("approach2-artifacts", o["path"]) in refs
        )
        deleted, candidates = self._execute(report, targets, "approach2-artifacts")
        report.rules["job_dirs"] = {
            "doomed_dirs": len(doomed),
            "candidates": candidates,
            "deleted": deleted,
            "kept_still_referenced": kept_refs,
        }

    def _rule_terminal_jobs(self, report: GCReport) -> None:
        """J directive 2026-12-24: a completed/failed job should not live in the DB.
        Terminal job rows are purged after a short grace (terminal_job_retention_sec,
        default 30 min) — long enough for fan-out chains to advance and the app's
        queue screen to observe the final status, then the row is deleted. Asset
        caches (approach2_render_cache) are untouched — assets outlive job rows.
        """
        rows = self._rest_get(
            "approach2_jobs?select=id,status,updated_at&limit=5000"
        )
        now = datetime.now(timezone.utc)
        grace = timedelta(seconds=self.terminal_job_retention_sec)
        doomed: List[str] = []
        for r in rows:
            status = str(r.get("status") or "").strip().lower()
            if status not in ("complete", "failed", "cancelled"):
                continue
            updated = _parse_ts(str(r.get("updated_at") or ""))
            if updated is not None and now - updated > grace:
                doomed.append(str(r["id"]))
        deleted = 0
        for jid in doomed:
            if not self._budget_left(report, deleted):
                break
            if report.dry_run:
                deleted += 1
                continue
            try:
                self._rest_delete("approach2_jobs", f"id=eq.{quote(jid, safe='')}")
                deleted += 1
            except Exception as e:  # noqa: BLE001
                report.errors.append(f"terminal_job {jid[:12]}: {e}")
        report.rules["terminal_jobs"] = {
            "rows": len(rows),
            "candidates": len(doomed),
            "deleted": deleted,
        }

    def _rule_render_cache(self, report: GCReport) -> None:
        rows = self._rest_get(
            "approach2_render_cache?select=cache_key,engine,render_uri,updated_at&limit=5000"
        )
        now = datetime.now(timezone.utc)
        ttl = timedelta(days=self.render_cache_ttl_days)
        drop: List[Tuple[str, str]] = []
        for r in rows:
            uri = str(r.get("render_uri") or "")
            updated = _parse_ts(str(r.get("updated_at") or ""))
            if updated is not None and now - updated > ttl:
                drop.append((str(r["cache_key"]), str(r["engine"])))
            elif self._uri_dead(uri):
                drop.append((str(r["cache_key"]), str(r["engine"])))
        deleted = 0
        for cache_key, engine in drop:
            if not self._budget_left(report, deleted):
                break
            if report.dry_run:
                deleted += 1
                continue
            try:
                filt = f"cache_key=eq.{quote(cache_key, safe='')}&engine=eq.{quote(engine, safe='')}"
                self._rest_delete("approach2_render_cache", filt)
                deleted += 1
            except Exception as e:  # noqa: BLE001
                report.errors.append(f"render_cache {cache_key[:12]}: {e}")
        report.rules["render_cache"] = {
            "rows": len(rows),
            "candidates": len(drop),
            "deleted": deleted,
        }

    def _rule_orphans(self, report: GCReport, refs: Set[Tuple[str, str]]) -> None:
        now_ts = time.time()
        targets: List[Tuple[str, str]] = []
        kept = 0
        buckets_to_scan = ["approach2-artifacts", "garments", "body-scans", "spike-artifacts"]
        if self.r2.is_configured and self.r2.bucket not in buckets_to_scan:
            buckets_to_scan.append(self.r2.bucket)
        for bucket in buckets_to_scan:
            objs = self._list_r2() if (self.r2.is_configured and bucket == self.r2.bucket) else self._list_bucket(bucket)
            for o in objs:
                if (bucket, o["path"]) in refs:
                    kept += 1
                    continue
                if _is_protected_orphan_path(o["path"]):
                    kept += 1
                    continue
                ts = _parse_ts(o["updated"])
                if ts is not None and (now_ts - ts.timestamp()) < self.orphan_grace_sec:
                    kept += 1  # in-flight/new object — grace window
                    continue
                targets.append((bucket, o["path"]))
        deleted, candidates = self._execute_buckets(report, targets)
        report.rules["orphans"] = {
            "candidates": candidates,
            "deleted": deleted,
            "kept_ref_or_protected_or_grace": kept,
        }

    def _rule_expired_anon_storage(self, report: GCReport, refs: Set[Tuple[str, str]]) -> None:
        """Auth Gate v1: drain anon_storage_purge_queue populated by pg_cron
        purge_expired_anonymous_data (7-day anonymous retention). Deletes via
        Storage API so Supabase storage.protect_delete() is respected."""
        try:
            pending = self._rest_get(
                "anon_storage_purge_queue?select=id,bucket_id,object_prefix&purged_at=is.null&limit=500"
            )
        except Exception:  # noqa: BLE001 — table absent on older schemas
            return
        targets: List[Tuple[str, str]] = []
        done_ids: List[int] = []
        for row in pending:
            bucket = str(row.get("bucket_id") or "approach2-artifacts")
            prefix = str(row.get("object_prefix") or "").strip()
            if not prefix or "/auth_" in prefix:
                continue  # safety: never sweep auth-scoped paths
            for obj in self._list_bucket(bucket, prefix):
                if (bucket, obj["path"]) in refs:
                    continue
                targets.append((bucket, obj["path"]))
            if row.get("id") is not None:
                done_ids.append(int(row["id"]))
        deleted, candidates = self._execute_buckets(report, targets)
        if not report.dry_run and done_ids:
            now_iso = datetime.now(timezone.utc).isoformat()
            for qid in done_ids:
                try:
                    req = urllib.request.Request(
                        f"{self.base}/rest/v1/anon_storage_purge_queue?id=eq.{qid}",
                        data=json.dumps({"purged_at": now_iso}).encode(),
                        headers={**self._auth, "Content-Type": "application/json", "Prefer": "return=minimal"},
                        method="PATCH",
                    )
                    urllib.request.urlopen(req, timeout=30)
                except Exception as e:  # noqa: BLE001
                    report.errors.append(f"anon_purge_queue {qid}: {e}")
        report.rules["expired_anon_storage"] = {
            "queued_prefixes": len(pending),
            "candidates": candidates,
            "deleted": deleted,
        }

    # ---------------- entry point ----------------

    def sweep(self, dry_run: Optional[bool] = None) -> Dict[str, Any]:
        report = GCReport(
            started_at=datetime.now(timezone.utc).isoformat(),
            dry_run=self.dry_run if dry_run is None else dry_run,
        )
        refs = self._harvest_db_refs()  # harvested ONCE; shared by rules 2 and 4
        for rule in (
            self._rule_pod_logs,
            lambda rep: self._rule_job_dirs(rep, refs),
            self._rule_render_cache,
            lambda rep: self._rule_expired_anon_storage(rep, refs),
            lambda rep: self._rule_orphans(rep, refs),
            self._rule_terminal_jobs,
        ):
            try:
                rule(report)
            except Exception as e:  # noqa: BLE001 — one failed rule never blocks the rest
                report.errors.append(f"{rule.__name__} failed: {e}")
        report.total_candidates = sum(
            r.get("candidates", r.get("doomed_dirs", 0)) for r in report.rules.values()
        )
        report.total_deleted = sum(r.get("deleted", 0) for r in report.rules.values())
        print(
            f"[storage-gc] sweep done dry_run={report.dry_run} "
            f"candidates={report.total_candidates} deleted={report.total_deleted} "
            f"errors={len(report.errors)}",
            flush=True,
        )
        return report.as_dict()
