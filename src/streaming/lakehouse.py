"""HDFS WebHDFS & Local Lakehouse helpers for Bronze / Silver / Gold CCTV data lake."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.streaming.schemas import HDFS_WEBHDFS_URL, LOCAL_LAKE_DIR


def bronze_partition_path(base_uri: str, dt_str: str) -> str:
    return f"{base_uri.rstrip('/')}/bronze/incidents/dt={dt_str}"


def silver_reports_path(base_uri: str, dt_str: str) -> str:
    return f"{base_uri.rstrip('/')}/silver/reports/dt={dt_str}/reports.jsonl"


def gold_daily_stats_path(base_uri: str, dt_str: str) -> str:
    return f"{base_uri.rstrip('/')}/gold/daily_stats/dt={dt_str}"


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        return None


class WebHDFSClient:
    """Minimal zero-dependency WebHDFS HTTP client (handles NameNode 307 redirect -> DataNode PUT)."""

    def __init__(self, base_url: str, user: str = "root", timeout: float = 15.0) -> None:
        self.base_url = str(base_url).rstrip("/")
        self.user = str(user)
        self.timeout = float(timeout)

    def _url(self, hdfs_path: str, op: str, extra: Optional[Dict[str, str]] = None) -> str:
        clean = "/" + hdfs_path.lstrip("/")
        params = {"op": op, "user.name": self.user}
        if extra:
            params.update(extra)
        return f"{self.base_url}/webhdfs/v1{clean}?{urllib.parse.urlencode(params)}"

    def mkdirs(self, hdfs_path: str) -> bool:
        req = urllib.request.Request(self._url(hdfs_path, "MKDIRS"), method="PUT")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return getattr(resp, "status", 200) in (200, 201)

    def write_bytes(self, hdfs_path: str, data: bytes, overwrite: bool = True) -> bool:
        parent = "/" + str(Path(hdfs_path).parent).replace("\\", "/").lstrip("/")
        if parent and parent != "/":
            self.mkdirs(parent)

        opener = urllib.request.build_opener(_NoRedirectHandler)
        init_url = self._url(hdfs_path, "CREATE", {"overwrite": "true" if overwrite else "false"})
        req = urllib.request.Request(init_url, method="PUT")
        try:
            with opener.open(req, timeout=self.timeout) as resp:
                return getattr(resp, "status", 200) in (200, 201)
        except urllib.error.HTTPError as exc:
            if exc.code not in (307, 302):
                raise
            location = exc.headers.get("Location")
            if not location:
                raise RuntimeError("WebHDFS CREATE redirect missing Location header")
            put_req = urllib.request.Request(
                location,
                data=data,
                headers={"Content-Type": "application/octet-stream"},
                method="PUT",
            )
            with urllib.request.urlopen(put_req, timeout=self.timeout) as put_resp:
                return getattr(put_resp, "status", 201) in (200, 201)


def export_silver_reports_jsonl(
    reports: List[Dict[str, Any]],
    dt_str: str,
    local_lake_dir: Optional[Path] = None,
    webhdfs_url: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Export completed reports to Silver JSONL (local mirror always written; pushed to HDFS via WebHDFS
    when `webhdfs_url` is configured).
    """
    lake_root = Path(local_lake_dir) if local_lake_dir else LOCAL_LAKE_DIR
    out_file = lake_root / "silver" / "reports" / f"dt={dt_str}" / "reports.jsonl"
    out_file.parent.mkdir(parents=True, exist_ok=True)

    lines = [json.dumps(r, ensure_ascii=False, default=str) for r in reports]
    payload = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    out_file.write_bytes(payload)

    hdfs_target = f"/datalake/silver/reports/dt={dt_str}/reports.jsonl"
    hdfs_url = webhdfs_url if webhdfs_url is not None else HDFS_WEBHDFS_URL
    hdfs_ok = False
    hdfs_error = ""
    if hdfs_url:
        try:
            client = WebHDFSClient(hdfs_url)
            hdfs_ok = client.write_bytes(hdfs_target, payload, overwrite=True)
        except Exception as exc:
            hdfs_error = f"{type(exc).__name__}: {exc}"

    return {
        "dt": dt_str,
        "count": len(reports),
        "bytes": len(payload),
        "local_path": str(out_file),
        "hdfs_path": hdfs_target if hdfs_url else "",
        "hdfs_uploaded": hdfs_ok,
        "hdfs_error": hdfs_error,
    }
