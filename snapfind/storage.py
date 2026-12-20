"""Optional S3-compatible storage (Backblaze B2, Cloudflare R2, ...) so data outlives the server.

Free hosts erase the local disk on every restart. With the STORAGE_* variables set, photos are
copied to a private bucket and the SQLite index is snapshotted there; without them nothing changes.
"""
import datetime
import hashlib
import hmac
import logging
import os
import shutil
import sqlite3
import tempfile
import threading
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

log = logging.getLogger("storage")


def signature_headers(method, url, payload_hash, key_id, secret, region, now):
    """AWS Signature Version 4 for a request without a query string."""
    parts = urlsplit(url)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    headers = {"host": parts.netloc, "x-amz-content-sha256": payload_hash, "x-amz-date": stamp}
    signed = ";".join(headers)
    canonical = "\n".join([method, parts.path, "",
                           "".join(f"{name}:{value}\n" for name, value in headers.items()), signed, payload_hash])
    scope = f"{stamp[:8]}/{region}/s3/aws4_request"
    text = "\n".join(["AWS4-HMAC-SHA256", stamp, scope, hashlib.sha256(canonical.encode()).hexdigest()])
    key = ("AWS4" + secret).encode()
    for item in scope.split("/"):
        key = hmac.new(key, item.encode(), hashlib.sha256).digest()
    digest = hmac.new(key, text.encode(), hashlib.sha256).hexdigest()
    headers["Authorization"] = f"AWS4-HMAC-SHA256 Credential={key_id}/{scope}, SignedHeaders={signed}, Signature={digest}"
    return headers


def key_hint(key_id, secret):
    """Describe the shape of the two keys for the log, without revealing any part of them."""
    notes = []
    for name, value, length, prefix in (("STORAGE_KEY_ID", key_id, 25, "00"), ("STORAGE_SECRET", secret, 31, "K00")):
        starts = "starts" if value.startswith(prefix) else "does NOT start"
        clean = value.isascii() and value.replace("/", "").replace("+", "").isalnum()
        notes.append(f"{name}: {len(value)} characters (Backblaze: {length}), {starts} with {prefix}"
                     + ("" if clean else ", contains spaces or symbols"))
    return "; ".join(notes)


class Storage:
    def __init__(self, environ=os.environ):
        values = [environ.get("STORAGE_" + name, "").strip() for name in ("ENDPOINT", "BUCKET", "KEY_ID", "SECRET")]
        if any(values) and not all(values):
            raise RuntimeError("Set all of STORAGE_ENDPOINT, STORAGE_BUCKET, STORAGE_KEY_ID and STORAGE_SECRET.")
        self.enabled = all(values)
        endpoint, self.bucket, self.key_id, self.secret = values
        if endpoint and "://" not in endpoint:
            endpoint = "https://" + endpoint
        self.endpoint = endpoint.rstrip("/")
        host = urlsplit(self.endpoint).hostname or ""
        # Backblaze endpoints look like s3.<region>.backblazeb2.com.
        guessed = host.split(".")[1] if host.endswith(".backblazeb2.com") else "auto"
        self.region = environ.get("STORAGE_REGION") or guessed
        self.dirty = False
        self._lock = threading.Lock()

    def _request(self, method, name, data=None, payload_hash=None, length=None):
        url = f"{self.endpoint}/{quote(self.bucket)}/{quote(name)}"
        headers = signature_headers(method, url, payload_hash or hashlib.sha256(b"").hexdigest(),
                                    self.key_id, self.secret, self.region,
                                    datetime.datetime.now(datetime.timezone.utc))
        if length is not None:
            headers["Content-Length"] = str(length)
            headers["Content-Type"] = "application/octet-stream"
        for attempt in range(3):
            try:
                if data is not None:
                    data.seek(0)
                return urlopen(Request(url, data=data, headers=headers, method=method), timeout=60)
            except HTTPError as error:
                if error.code < 500 or attempt == 2:
                    if error.code != 404:
                        # The provider's reply names the cause (wrong key ID, wrong secret, no access).
                        log.error("Storage %s %s failed: HTTP %s %s", method, name, error.code,
                                  error.read(500).decode("utf-8", "replace"))
                        if error.code in (400, 401, 403) and self.region != "auto":
                            log.error("Storage key check: %s", key_hint(self.key_id, self.secret))
                    raise
            except OSError:
                if attempt == 2:
                    raise
            time.sleep(attempt + 1)

    def put(self, name, path):
        if not self.enabled:
            return
        with open(path, "rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
            self._request("PUT", name, stream, digest.hexdigest(), stream.tell()).close()

    def fetch(self, name, path):
        """Download into path. Returns False only when the object does not exist."""
        if not self.enabled:
            return False
        try:
            response = self._request("GET", name)
        except HTTPError as error:
            if error.code == 404:
                return False
            raise
        handle, partial = tempfile.mkstemp(dir=Path(path).parent, suffix=".part")
        try:
            with response, os.fdopen(handle, "wb") as output:
                shutil.copyfileobj(response, output)
            os.replace(partial, path)
        finally:
            Path(partial).unlink(missing_ok=True)
        return True

    def delete(self, name):
        if not self.enabled:
            return
        try:
            self._request("DELETE", name).close()
        except OSError:
            log.warning("Could not delete %s from storage", name, exc_info=True)

    def flush(self, database):
        """Upload a consistent copy of the database if it changed."""
        if not self.enabled:
            return
        with self._lock:
            if not self.dirty:
                return
            self.dirty = False
            try:
                with tempfile.TemporaryDirectory() as folder:
                    copy = Path(folder) / "index.db"
                    source, target = sqlite3.connect(database, timeout=30), sqlite3.connect(copy)
                    try:
                        source.backup(target)
                    finally:
                        target.close()
                        source.close()
                    self.put("index.db", copy)
            except Exception:
                self.dirty = True
                raise

    def flush_forever(self, database, seconds=5):
        def run():
            while True:
                time.sleep(seconds)
                try:
                    self.flush(database)
                except Exception:
                    log.exception("Database backup failed; will retry")

        threading.Thread(target=run, daemon=True).start()
