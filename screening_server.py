#!/usr/bin/env python3
"""Standalone HTTP server for SIPORA document screening.

Run:
    python screening_server.py --host 0.0.0.0 --port 8000

Endpoints:
    GET  /health
    POST /screen_document
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
SCREENING_SCRIPT = ROOT / "document_screening_web_sync.py"
MAX_BODY_BYTES = int(os.getenv("SIPORA_SCREENING_MAX_BODY_BYTES", str(16 * 1024 * 1024)))
SCREENING_TIMEOUT = int(os.getenv("SIPORA_SCREENING_TIMEOUT", "180"))


def _json_response(handler: BaseHTTPRequestHandler, status: int, payload: dict[str, Any]) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
    handler.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _error(message: str, status: int = HTTPStatus.BAD_REQUEST, **extra: Any) -> tuple[int, dict[str, Any]]:
    return status, {"success": False, "message": message, **extra}


def _read_json(handler: BaseHTTPRequestHandler) -> tuple[dict[str, Any] | None, tuple[int, dict[str, Any]] | None]:
    content_length = int(handler.headers.get("Content-Length") or "0")
    if content_length <= 0:
        return None, _error("Body JSON wajib diisi.")
    if content_length > MAX_BODY_BYTES:
        return None, _error("Payload terlalu besar.", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)

    raw = handler.rfile.read(content_length)
    try:
        decoded = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        return None, _error(f"JSON tidak valid: {exc}")

    if not isinstance(decoded, dict):
        return None, _error("Body JSON harus berupa object.")
    return decoded, None


def _normalize_screening_payload(raw: dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw.get("screening"), dict):
        screening = dict(raw["screening"])
    else:
        screening = dict(raw)

    score = float(screening.get("score") or 0)
    score = max(0.0, min(100.0, score))
    screening["score"] = round(score, 2)
    screening["passed"] = bool(screening.get("passed")) and score >= 100
    screening.setdefault("engine", "standalone-python")
    screening.setdefault("summary", screening.get("message", "Screening selesai."))
    screening.setdefault("message", screening.get("summary", "Screening selesai."))
    screening.setdefault("checks", [])
    screening.setdefault("recommendations", [])
    return screening


def screen_document(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    file_name = str(payload.get("original_file_name") or payload.get("file_name") or "").strip()
    file_b64 = str(payload.get("file_bytes_base64") or "").strip()
    doc_type = str(payload.get("tipe_dokumen") or payload.get("type") or "").strip()

    if not file_name or not file_b64:
        return _error("original_file_name dan file_bytes_base64 wajib diisi.", HTTPStatus.UNPROCESSABLE_ENTITY)
    if not file_name.lower().endswith(".pdf"):
        return _error("Screening server hanya menerima file PDF.", HTTPStatus.UNPROCESSABLE_ENTITY)

    try:
        file_bytes = base64.b64decode(file_b64, validate=True)
    except Exception:
        return _error("Base64 file tidak valid.", HTTPStatus.UNPROCESSABLE_ENTITY)

    if not file_bytes.startswith(b"%PDF"):
        return _error("File yang dikirim bukan PDF valid.", HTTPStatus.UNPROCESSABLE_ENTITY)

    if not SCREENING_SCRIPT.is_file():
        return _error("document_screening_web_sync.py tidak ditemukan.", HTTPStatus.INTERNAL_SERVER_ERROR)

    started_at = time.time()
    with tempfile.NamedTemporaryFile(prefix="sipora_screen_", suffix=".pdf", delete=False) as temp_file:
        temp_file.write(file_bytes)
        temp_path = Path(temp_file.name)

    try:
        command = [
            sys.executable,
            str(SCREENING_SCRIPT),
            "--input",
            str(temp_path),
            "--type",
            doc_type,
        ]
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=SCREENING_TIMEOUT,
            check=False,
        )
        if result.returncode != 0:
            return _error(
                "Engine screening gagal dijalankan.",
                HTTPStatus.INTERNAL_SERVER_ERROR,
                stderr=result.stderr[-2000:],
                stdout=result.stdout[-2000:],
            )

        raw = json.loads(result.stdout.strip())
        if not isinstance(raw, dict):
            return _error("Output engine screening tidak valid.", HTTPStatus.INTERNAL_SERVER_ERROR)

        screening = _normalize_screening_payload(raw)
        screening["engine"] = screening.get("engine") or "standalone-python"
        screening["server_elapsed_ms"] = int((time.time() - started_at) * 1000)
        return HTTPStatus.OK, {
            "success": True,
            "message": "OK",
            "screening": screening,
        }
    except subprocess.TimeoutExpired:
        return _error("Screening timeout.", HTTPStatus.REQUEST_TIMEOUT)
    except Exception as exc:
        return _error(f"Screening gagal: {exc}", HTTPStatus.INTERNAL_SERVER_ERROR)
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except Exception:
            pass


class ScreeningHandler(BaseHTTPRequestHandler):
    server_version = "SiporaScreeningHTTP/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write("[%s] %s\n" % (self.log_date_time_string(), fmt % args))

    def do_OPTIONS(self) -> None:
        _json_response(self, HTTPStatus.OK, {"success": True, "message": "OK"})

    def do_GET(self) -> None:
        if self.path.rstrip("/") in {"", "/"}:
            _json_response(self, HTTPStatus.OK, {"success": True, "message": "SIPORA screening server aktif."})
            return
        if self.path.startswith("/health"):
            _json_response(
                self,
                HTTPStatus.OK,
                {
                    "success": True,
                    "message": "OK",
                    "script_available": SCREENING_SCRIPT.is_file(),
                    "python": sys.version.split()[0],
                    "timeout_seconds": SCREENING_TIMEOUT,
                },
            )
            return
        _json_response(self, HTTPStatus.NOT_FOUND, {"success": False, "message": "Endpoint tidak ditemukan."})

    def do_POST(self) -> None:
        if not self.path.startswith("/screen_document"):
            _json_response(self, HTTPStatus.NOT_FOUND, {"success": False, "message": "Endpoint tidak ditemukan."})
            return

        payload, error = _read_json(self)
        if error is not None:
            status, body = error
            _json_response(self, status, body)
            return

        status, body = screen_document(payload or {})
        _json_response(self, status, body)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SIPORA standalone screening server.")
    parser.add_argument("--host", default=os.getenv("SIPORA_SCREENING_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("SIPORA_SCREENING_PORT", "8000")))
    args = parser.parse_args()

    httpd = ThreadingHTTPServer((args.host, args.port), ScreeningHandler)
    print(f"SIPORA screening server running at http://{args.host}:{args.port}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
