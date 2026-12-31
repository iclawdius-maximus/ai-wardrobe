"""Zero-extra-dependency Cloudflare R2 S3 client (AWS SigV4 over requests).

Shared by both `approach2_engine` (Fly server + GC) and `approach2_worker`
(RunPod GPU worker). Uses only Python stdlib + `requests` so neither the CPU
engine image nor the GPU worker bootstrap needs boto3.

Credentials are read strictly from environment variables at runtime:
  - R2_ACCOUNT_ID
  - R2_ACCESS_KEY_ID
  - R2_SECRET_ACCESS_KEY
  - R2_BUCKET (default: "ai-wardrobe")
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote, unquote

import requests

DEFAULT_R2_BUCKET = "ai-wardrobe"

# User/pipeline image prefixes migrated to R2. `worker/` bundles stay on Supabase.
R2_MANAGED_PREFIXES = (
    "hair_plates/",
    "watch_assets/",
    "plates/",
    "captures/",
    "jobs/",
    "renders/",
    "garments/",
    "outfits/",
)

CONTENT_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".json": "application/json",
    ".txt": "text/plain",
    ".log": "text/plain",
}

_R2_SCHEME_RE = re.compile(r"^r2://([a-z0-9-]+)/(.+?)(?:\?.*)?$", re.IGNORECASE)
_R2_HTTPS_RE = re.compile(
    r"^https://[a-z0-9-]+\.r2\.cloudflarestorage\.com/([a-z0-9-]+)/(.+?)(?:\?.*)?$",
    re.IGNORECASE,
)
_SUPA_ARTIFACT_RE = re.compile(
    r"/storage/v1/object/(?:public|sign|authenticated)/approach2-artifacts/(.+?)(?:\?.*)?$"
)


def _strip_quotes(val: str) -> str:
    s = (val or "").strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        return s[1:-1].strip()
    return s


def _hmac_sha256(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _rfc3986_quote(value: str, safe: str = "") -> str:
    return quote(value, safe=safe)


def is_r2_managed_key(key: str) -> bool:
    clean = (key or "").lstrip("/")
    return any(clean.startswith(p) for p in R2_MANAGED_PREFIXES)


def extract_r2_key(uri: str, *, include_legacy_supabase: bool = True) -> Optional[str]:
    """Extract the object key from an `r2://`, R2 HTTPS, or legacy Supabase artifact URI."""
    if not isinstance(uri, str):
        return None
    trimmed = uri.strip()
    if not trimmed:
        return None

    for rx in (_R2_SCHEME_RE, _R2_HTTPS_RE):
        m = rx.match(trimmed)
        if m:
            return unquote(m.group(2)).lstrip("/")

    if include_legacy_supabase:
        m = _SUPA_ARTIFACT_RE.search(trimmed)
        if m:
            key = unquote(m.group(1)).lstrip("/")
            if is_r2_managed_key(key):
                return key
    return None


class R2Client:
    """Minimal SigV4 Cloudflare R2 object-storage client."""

    def __init__(
        self,
        account_id: str = "",
        access_key_id: str = "",
        secret_access_key: str = "",
        bucket: str = DEFAULT_R2_BUCKET,
        timeout: int = 60,
    ) -> None:
        self.account_id = _strip_quotes(account_id)
        self.access_key_id = _strip_quotes(access_key_id)
        self.secret_access_key = _strip_quotes(secret_access_key)
        self.bucket = _strip_quotes(bucket) or DEFAULT_R2_BUCKET
        self.timeout = timeout
        self.region = "auto"
        self.service = "s3"
        self.session = requests.Session()

    @classmethod
    def from_env(cls, *, timeout: int = 60) -> "R2Client":
        return cls(
            account_id=os.environ.get("R2_ACCOUNT_ID", ""),
            access_key_id=os.environ.get("R2_ACCESS_KEY_ID", ""),
            secret_access_key=os.environ.get("R2_SECRET_ACCESS_KEY", ""),
            bucket=os.environ.get("R2_BUCKET", DEFAULT_R2_BUCKET),
            timeout=timeout,
        )

    @property
    def is_configured(self) -> bool:
        return bool(self.account_id and self.access_key_id and self.secret_access_key and self.bucket)

    @property
    def host(self) -> str:
        return f"{self.account_id}.r2.cloudflarestorage.com"

    def canonical_uri(self, key: str) -> str:
        clean = key.lstrip("/")
        return f"r2://{self.bucket}/{clean}"

    def _signing_key(self, date_stamp: str) -> bytes:
        k_date = _hmac_sha256(f"AWS4{self.secret_access_key}".encode("utf-8"), date_stamp)
        k_region = _hmac_sha256(k_date, self.region)
        k_service = _hmac_sha256(k_region, self.service)
        return _hmac_sha256(k_service, "aws4_request")

    def _signed_headers(
        self,
        method: str,
        canonical_uri: str,
        query_params: Optional[List[Tuple[str, str]]] = None,
        payload: bytes = b"",
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> Tuple[str, Dict[str, str]]:
        now = datetime.now(timezone.utc)
        amz_date = now.strftime("%Y%m%dT%H%M%SZ")
        date_stamp = now.strftime("%Y%m%d")
        payload_hash = _sha256_hex(payload)

        q_pairs = sorted(query_params or [], key=lambda kv: (kv[0], kv[1]))
        canonical_qs = "&".join(
            f"{_rfc3986_quote(k)}={_rfc3986_quote(v)}" for k, v in q_pairs
        )

        headers_lower: Dict[str, str] = {
            "host": self.host,
            "x-amz-content-sha256": payload_hash,
            "x-amz-date": amz_date,
        }
        send_headers: Dict[str, str] = {
            "x-amz-content-sha256": payload_hash,
            "x-amz-date": amz_date,
        }
        if extra_headers:
            for k, v in extra_headers.items():
                lk = k.lower().strip()
                headers_lower[lk] = str(v).strip()
                send_headers[k] = str(v).strip()

        sorted_header_keys = sorted(headers_lower.keys())
        canonical_headers = "".join(f"{k}:{headers_lower[k]}\n" for k in sorted_header_keys)
        signed_headers = ";".join(sorted_header_keys)

        canonical_request = "\n".join(
            [
                method.upper(),
                canonical_uri,
                canonical_qs,
                canonical_headers,
                signed_headers,
                payload_hash,
            ]
        )

        credential_scope = f"{date_stamp}/{self.region}/{self.service}/aws4_request"
        string_to_sign = "\n".join(
            [
                "AWS4-HMAC-SHA256",
                amz_date,
                credential_scope,
                _sha256_hex(canonical_request.encode("utf-8")),
            ]
        )

        signature = hmac.new(
            self._signing_key(date_stamp),
            string_to_sign.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

        send_headers["Authorization"] = (
            f"AWS4-HMAC-SHA256 Credential={self.access_key_id}/{credential_scope}, "
            f"SignedHeaders={signed_headers}, Signature={signature}"
        )

        url = f"https://{self.host}{canonical_uri}"
        if canonical_qs:
            url = f"{url}?{canonical_qs}"
        return url, send_headers

    def _object_uri(self, key: str) -> str:
        clean = key.lstrip("/")
        encoded_key = "/".join(_rfc3986_quote(seg) for seg in clean.split("/"))
        return f"/{_rfc3986_quote(self.bucket)}/{encoded_key}"

    def put_bytes(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> str:
        if not self.is_configured:
            raise RuntimeError("R2Client is not configured (missing R2_* environment variables)")
        uri = self._object_uri(key)
        url, headers = self._signed_headers(
            "PUT",
            uri,
            payload=data,
            extra_headers={"Content-Type": content_type},
        )
        resp = self.session.put(url, headers=headers, data=data, timeout=self.timeout)
        resp.raise_for_status()
        return self.canonical_uri(key)

    def put_file(self, local_path: Path, key: str) -> str:
        ext = local_path.suffix.lower()
        content_type = CONTENT_TYPES.get(ext, "application/octet-stream")
        return self.put_bytes(key, local_path.read_bytes(), content_type=content_type)

    def get_bytes(self, key: str) -> bytes:
        if not self.is_configured:
            raise RuntimeError("R2Client is not configured (missing R2_* environment variables)")
        uri = self._object_uri(key)
        url, headers = self._signed_headers("GET", uri)
        resp = self.session.get(url, headers=headers, timeout=self.timeout)
        resp.raise_for_status()
        return resp.content

    def head_object(self, key: str) -> Optional[Dict[str, Any]]:
        if not self.is_configured:
            return None
        uri = self._object_uri(key)
        url, headers = self._signed_headers("HEAD", uri)
        resp = self.session.head(url, headers=headers, timeout=self.timeout)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return {
            "key": key.lstrip("/"),
            "size": int(resp.headers.get("Content-Length") or 0),
            "etag": (resp.headers.get("ETag") or "").strip('"'),
            "content_type": resp.headers.get("Content-Type", ""),
            "last_modified": resp.headers.get("Last-Modified", ""),
        }

    def delete_object(self, key: str) -> bool:
        if not self.is_configured:
            return False
        uri = self._object_uri(key)
        url, headers = self._signed_headers("DELETE", uri)
        resp = self.session.delete(url, headers=headers, timeout=self.timeout)
        if resp.status_code in (200, 204, 404):
            return True
        resp.raise_for_status()
        return True

    def list_objects(self, prefix: str = "", max_keys: int = 1000) -> List[Dict[str, Any]]:
        if not self.is_configured:
            return []
        out: List[Dict[str, Any]] = []
        continuation: Optional[str] = None
        bucket_uri = f"/{_rfc3986_quote(self.bucket)}"
        while True:
            q: List[Tuple[str, str]] = [
                ("list-type", "2"),
                ("max-keys", str(max(1, min(1000, max_keys)))),
            ]
            if prefix:
                q.append(("prefix", prefix.lstrip("/")))
            if continuation:
                q.append(("continuation-token", continuation))
            url, headers = self._signed_headers("GET", bucket_uri, query_params=q)
            resp = self.session.get(url, headers=headers, timeout=self.timeout)
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
            # Strip XML namespace if present
            ns = ""
            if root.tag.startswith("{"):
                ns = root.tag.split("}", 1)[0] + "}"
            for item in root.findall(f"{ns}Contents"):
                k_el = item.find(f"{ns}Key")
                sz_el = item.find(f"{ns}Size")
                lm_el = item.find(f"{ns}LastModified")
                et_el = item.find(f"{ns}ETag")
                if k_el is not None and k_el.text:
                    out.append(
                        {
                            "path": k_el.text,
                            "size": int(sz_el.text) if sz_el is not None and sz_el.text else 0,
                            "updated": lm_el.text if lm_el is not None and lm_el.text else "",
                            "etag": (et_el.text or "").strip('"') if et_el is not None else "",
                        }
                    )
            trunc = root.find(f"{ns}IsTruncated")
            next_tok = root.find(f"{ns}NextContinuationToken")
            if trunc is not None and (trunc.text or "").lower() == "true" and next_tok is not None and next_tok.text:
                continuation = next_tok.text
            else:
                break
        return out

    def presign_get(self, key: str, expires_in: int = 900) -> str:
        if not self.is_configured:
            raise RuntimeError("R2Client is not configured")
        now = datetime.now(timezone.utc)
        amz_date = now.strftime("%Y%m%dT%H%M%SZ")
        date_stamp = now.strftime("%Y%m%d")
        ttl = max(60, min(3600, int(expires_in)))
        canonical_uri = self._object_uri(key)
        credential_scope = f"{date_stamp}/{self.region}/{self.service}/aws4_request"
        q_pairs = sorted(
            [
                ("X-Amz-Algorithm", "AWS4-HMAC-SHA256"),
                ("X-Amz-Credential", f"{self.access_key_id}/{credential_scope}"),
                ("X-Amz-Date", amz_date),
                ("X-Amz-Expires", str(ttl)),
                ("X-Amz-SignedHeaders", "host"),
            ],
            key=lambda kv: kv[0],
        )
        canonical_qs = "&".join(f"{_rfc3986_quote(k)}={_rfc3986_quote(v)}" for k, v in q_pairs)
        canonical_request = "\n".join(
            [
                "GET",
                canonical_uri,
                canonical_qs,
                f"host:{self.host}\n",
                "host",
                "UNSIGNED-PAYLOAD",
            ]
        )
        string_to_sign = "\n".join(
            [
                "AWS4-HMAC-SHA256",
                amz_date,
                credential_scope,
                _sha256_hex(canonical_request.encode("utf-8")),
            ]
        )
        sig = hmac.new(
            self._signing_key(date_stamp),
            string_to_sign.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return f"https://{self.host}{canonical_uri}?{canonical_qs}&X-Amz-Signature={sig}"
