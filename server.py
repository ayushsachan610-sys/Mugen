"""
Mugen: Nightfall Archive — Web Server & Shared API Handler
--------------------------------------------------------
Serves the static frontend (locally) and exposes the JSON API backed by:
- nlp_engine.py   (CSV parser/validator + TF-IDF & keyword retriever)
- chat_service.py (Three-mode conversational orchestration + social handling)
- llm_service.py  (Server-side LLM integration)
- web_search.py   (Server-side live web search)

Uses only Python's standard library so no external packages are needed.
"""

from __future__ import annotations

import json
import mimetypes
import os
import threading
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from chat_service import process_chat_message, sanitize_history
from llm_service import get_llm_status
from nlp_engine import (
    CSVValidationError,
    NightfallRetriever,
    load_csv_file,
    parse_csv_knowledge,
)
from web_search import get_web_search_status, search_web

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = BASE_DIR / "data" / "anime_club_faq.csv"
DEFAULT_STATIC_DIR = BASE_DIR / "public"
MAX_UPLOAD_BYTES = 1_000_000
MAX_SESSIONS = 100


def load_local_env(env_path: Optional[Path] = None) -> None:
    """Load simple KEY=VALUE pairs from a local .env file without overwriting os.environ."""
    target = env_path or (BASE_DIR / ".env")
    if not target.is_file():
        return
    try:
        for raw_line in target.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError:
        pass


class ArchiveStore:
    """Thread-safe knowledge store holding the default CSV and per-session uploads."""

    def __init__(self, data_path: Path = DEFAULT_DATA_PATH) -> None:
        self.data_path = data_path
        self._lock = threading.Lock()
        self.default_filename = data_path.name
        self._default_mtime = data_path.stat().st_mtime
        self.default_retriever = NightfallRetriever(load_csv_file(data_path))
        self._sessions: OrderedDict[str, Tuple[str, NightfallRetriever]] = OrderedDict()

    def _reload_default_if_changed(self) -> None:
        try:
            current_mtime = self.data_path.stat().st_mtime
        except OSError:
            return
        if current_mtime != self._default_mtime:
            try:
                self.default_retriever = NightfallRetriever(load_csv_file(self.data_path))
                self._default_mtime = current_mtime
            except (CSVValidationError, OSError):
                # Keep previous valid retriever if the file is mid-edit
                pass

    def get_active(self, session_id: Optional[str]) -> Tuple[str, str, NightfallRetriever]:
        """Return (source_mode, filename, retriever) for the given session."""
        with self._lock:
            if session_id and session_id in self._sessions:
                self._sessions.move_to_end(session_id)
                filename, retriever = self._sessions[session_id]
                return "custom", filename, retriever
            self._reload_default_if_changed()
            return "default", self.default_filename, self.default_retriever

    def set_session_csv(
        self, session_id: str, filename: str, csv_text: str
    ) -> Tuple[str, NightfallRetriever]:
        """Validate and store a custom CSV for the active browser session."""
        entries = parse_csv_knowledge(csv_text)
        retriever = NightfallRetriever(entries)
        clean_name = Path(filename or "uploaded_guide.csv").name
        with self._lock:
            self._sessions[session_id] = (clean_name, retriever)
            self._sessions.move_to_end(session_id)
            while len(self._sessions) > MAX_SESSIONS:
                self._sessions.popitem(last=False)
        return clean_name, retriever

    def reset_session(self, session_id: Optional[str]) -> Tuple[str, NightfallRetriever]:
        """Remove any session override so the default sample CSV is active again."""
        with self._lock:
            if session_id and session_id in self._sessions:
                del self._sessions[session_id]
            return self.default_filename, self.default_retriever


def _capabilities_payload() -> Dict[str, Any]:
    return {
        "llm": get_llm_status(),
        "web_search": get_web_search_status(),
    }


def make_handler(store: ArchiveStore, static_dir: Path, data_path: Path):
    """Build a request handler class bound to the provided store and directories."""

    class NightfallHandler(BaseHTTPRequestHandler):
        server_version = "MugenNightfallArchive/2.0"

        def log_message(self, format: str, *args: Any) -> None:
            print(f"[Mugen] {self.address_string()} - {format % args}")

        def _session_id(self) -> str:
            raw = self.headers.get("X-Archive-Session", "").strip()
            return raw[:64] if raw else "default-session"

        def _send_json(self, status: HTTPStatus, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> Dict[str, Any]:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise ValueError("Invalid Content-Length header.") from exc

            if length <= 0:
                raise ValueError("Request body is empty.")
            if length > MAX_UPLOAD_BYTES + 32_768:
                raise ValueError("Payload exceeds the 1 MB limit.")

            raw_bytes = self.rfile.read(length)
            try:
                data = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("Request body must be valid UTF-8 JSON.") from exc

            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object.")
            return data

        def _serve_file(self, file_path: Path, *, download_name: Optional[str] = None) -> None:
            if not file_path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "File not found."})
                return

            content = file_path.read_bytes()
            mime_type, _ = mimetypes.guess_type(str(file_path))
            if not mime_type:
                mime_type = "application/octet-stream"
            if mime_type.startswith("text/") or mime_type in {
                "application/javascript",
                "application/json",
            }:
                mime_type = f"{mime_type}; charset=utf-8"

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime_type)
            self.send_header("Content-Length", str(len(content)))
            if download_name:
                self.send_header(
                    "Content-Disposition", f'attachment; filename="{download_name}"'
                )
            self.end_headers()
            self.wfile.write(content)

        def _resolved_path(self) -> str:
            parsed = urlparse(self.path)
            path = parsed.path
            if path in {"/api/index", "/api/index.py"}:
                qs = parse_qs(parsed.query)
                raw = (qs.get("__path") or [""])[0]
                return "/" + raw.lstrip("/")
            return path

        def do_GET(self) -> None:
            path = self._resolved_path()

            if path == "/api/health":
                mode, filename, retriever = store.get_active(self._session_id())
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "source_mode": mode,
                        "filename": filename,
                        "total_entries": len(retriever.entries),
                        "capabilities": _capabilities_payload(),
                    },
                )
                return

            if path == "/api/knowledge":
                mode, filename, retriever = store.get_active(self._session_id())
                summary = retriever.summary()
                summary["source_mode"] = mode
                summary["filename"] = filename
                summary["capabilities"] = _capabilities_payload()
                self._send_json(HTTPStatus.OK, summary)
                return

            if path == "/data/anime_club_faq.csv":
                self._serve_file(data_path, download_name="anime_club_faq.csv")
                return

            if path in {"/", "/index.html"}:
                self._serve_file(static_dir / "index.html")
                return

            rel = path.lstrip("/")
            candidate = (static_dir / rel).resolve()
            static_root = static_dir.resolve()
            if static_root not in candidate.parents:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden path."})
                return

            self._serve_file(candidate)

        def do_POST(self) -> None:
            path = self._resolved_path()

            if path == "/api/ask":
                try:
                    body = self._read_json_body()
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return

                session_id = self._session_id()
                question = str(body.get("question", ""))
                history = sanitize_history(body.get("history"))

                # Support stateless serverless cold-starts by allowing client resync of custom CSV
                custom_csv = body.get("custom_csv")
                mode, filename, retriever = store.get_active(session_id)
                if (
                    mode != "custom"
                    and isinstance(custom_csv, dict)
                    and isinstance(custom_csv.get("csv_text"), str)
                ):
                    csv_text = custom_csv["csv_text"]
                    if len(csv_text.encode("utf-8")) <= MAX_UPLOAD_BYTES:
                        try:
                            filename, retriever = store.set_session_csv(
                                session_id,
                                str(custom_csv.get("filename", "custom_guide.csv")),
                                csv_text,
                            )
                            mode = "custom"
                        except CSVValidationError as exc:
                            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                            return

                result = process_chat_message(question, retriever, history=history)
                result["source_mode"] = mode
                result["filename"] = filename
                result["capabilities"] = _capabilities_payload()
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/search":
                try:
                    body = self._read_json_body()
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                query = str(body.get("query", "")).strip()
                if not query:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST, {"error": "Missing search query."}
                    )
                    return
                self._send_json(HTTPStatus.OK, search_web(query))
                return

            if path == "/api/upload-csv":
                try:
                    body = self._read_json_body()
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return

                csv_text = body.get("csv_text")
                filename = str(body.get("filename", "custom_guide.csv"))
                if not isinstance(csv_text, str):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "Missing csv_text content in upload request."},
                    )
                    return

                if len(csv_text.encode("utf-8")) > MAX_UPLOAD_BYTES:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "CSV file is too large (limit: 1 MB)."},
                    )
                    return

                try:
                    clean_name, retriever = store.set_session_csv(
                        self._session_id(), filename, csv_text
                    )
                except CSVValidationError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return

                summary = retriever.summary()
                summary["source_mode"] = "custom"
                summary["filename"] = clean_name
                summary["capabilities"] = _capabilities_payload()
                self._send_json(HTTPStatus.OK, summary)
                return

            if path == "/api/reset-csv":
                filename, retriever = store.reset_session(self._session_id())
                summary = retriever.summary()
                summary["source_mode"] = "default"
                summary["filename"] = filename
                summary["capabilities"] = _capabilities_payload()
                self._send_json(HTTPStatus.OK, summary)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found."})

    return NightfallHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    data_path: Path = DEFAULT_DATA_PATH,
    static_dir: Path = DEFAULT_STATIC_DIR,
) -> ThreadingHTTPServer:
    """Create and configure the ThreadingHTTPServer instance."""
    load_local_env()
    store = ArchiveStore(data_path=data_path)
    handler = make_handler(store=store, static_dir=static_dir, data_path=data_path)
    return ThreadingHTTPServer((host, port), handler)


def main() -> None:
    load_local_env()
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    server = create_server(host=host, port=port)
    caps = _capabilities_payload()
    print(f"Mugen · Nightfall Archive running at http://{host}:{port}")
    print(f"Loaded CSV knowledge source: {DEFAULT_DATA_PATH}")
    print(
        f"Capabilities -> LLM: {caps['llm']['provider'] or 'not configured'} | "
        f"Web Search: {caps['web_search']['provider'] or 'not configured'}"
    )
    print("Press Ctrl+C to stop the server.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Mugen server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
