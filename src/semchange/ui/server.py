"""Stdlib HTTP server for the workbench (no framework, no CDN, offline-capable)."""

from __future__ import annotations

import json
import mimetypes
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from semchange.ui.service import Workbench

STATIC = Path(__file__).resolve().parent / "static"
MAX_REQUEST_BYTES = 64 * 1024
Response = tuple[int, str, bytes]


def _json(status: int, payload: Any) -> Response:
    return (
        status,
        "application/json; charset=utf-8",
        json.dumps(payload, ensure_ascii=False).encode(),
    )


def static_asset(path: str) -> Response:
    """Serve a file from the static folder, refusing paths outside it."""
    rel = "index.html" if path in ("", "/") else path.lstrip("/")
    target = (STATIC / rel).resolve()
    if not target.is_relative_to(STATIC.resolve()) or not target.is_file():
        return _json(HTTPStatus.NOT_FOUND, {"error": "Asset not found"})
    mime = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
    if mime.startswith("text/") or mime in ("application/javascript", "application/json"):
        mime += "; charset=utf-8"
    return HTTPStatus.OK, mime, target.read_bytes()


def dispatch_get(wb: Workbench, raw_path: str) -> Response:
    """Route a GET request to a JSON endpoint or a static asset."""
    url = urlparse(raw_path)
    q = {k: v[0] for k, v in parse_qs(url.query).items()}
    if not url.path.startswith("/api/"):
        return static_asset(url.path)
    try:
        routes = {
            "/api/health": wb.health,
            "/api/overview": wb.overview,
            "/api/ablations": wb.ablations,
            "/api/exemplary": wb.exemplary,
            "/api/words": wb.words,
            "/api/definitions": wb.definitions,
        }
        if url.path in routes:
            return _json(HTTPStatus.OK, routes[url.path]())
        if url.path == "/api/senses":
            return _json(HTTPStatus.OK, wb.senses(q.get("word", "")))
        if url.path == "/api/usages":
            return _json(
                HTTPStatus.OK,
                wb.usages(
                    word=q.get("word", "all"),
                    period=q.get("period", "all"),
                    outcome=q.get("outcome", "all"),
                    query=q.get("q", ""),
                    offset=int(q.get("offset", 0)),
                    limit=int(q.get("limit", 25)),
                ),
            )
        return _json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {url.path}"})
    except ValueError as exc:
        return _json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
    except FileNotFoundError as exc:
        return _json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
    except Exception as exc:  # defensive server boundary
        return _json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Server error: {exc}"})


def dispatch_post(wb: Workbench, raw_path: str, body: bytes) -> Response:
    """Route a POST request with size and JSON validation."""
    path = urlparse(raw_path).path
    try:
        if len(body) > MAX_REQUEST_BYTES:
            return _json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Payload exceeds 64 KB"})
        try:
            data = json.loads(body.decode("utf-8")) if body else None
        except (UnicodeDecodeError, json.JSONDecodeError):
            return _json(HTTPStatus.BAD_REQUEST, {"error": "Malformed JSON payload"})
        if not isinstance(data, dict):
            return _json(HTTPStatus.BAD_REQUEST, {"error": "JSON payload must be an object"})
        if path == "/api/predict":
            return _json(
                HTTPStatus.OK,
                wb.predict(
                    str(data.get("word", "")),
                    data.get("text", ""),
                    data.get("start"),
                    data.get("end"),
                ),
            )
        return _json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
    except ValueError as exc:
        return _json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
    except FileNotFoundError as exc:
        return _json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": f"Live model unavailable: {exc}"})
    except Exception as exc:  # defensive server boundary
        return _json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Server error: {exc}"})


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], wb: Workbench):
        """Bind the HTTP server to an address and a workbench service."""
        super().__init__(address, _Handler)
        self.workbench = wb


class _Handler(BaseHTTPRequestHandler):
    server: _Server

    def log_message(self, format: str, *args: Any) -> None:
        """Silence per-request logging."""
        return

    def _send(self, response: Response) -> None:
        status, ctype, body = response
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        """Handle an HTTP GET."""
        self._send(dispatch_get(self.server.workbench, self.path))

    def do_POST(self) -> None:
        """Handle an HTTP POST (reads at most the allowed number of bytes)."""
        length = min(int(self.headers.get("Content-Length") or 0), MAX_REQUEST_BYTES + 1)
        self._send(dispatch_post(self.server.workbench, self.path, self.rfile.read(length)))


def create_server(
    host: str = "127.0.0.1", port: int = 8765, wb: Workbench | None = None
) -> _Server:
    """Create (but do not start) the workbench HTTP server."""
    return _Server((host, port), wb or Workbench())


def serve(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = False) -> None:
    """Run the workbench until interrupted; optionally open a browser."""
    server = create_server(host, port)
    url = f"http://{host}:{server.server_address[1]}/"
    print(f"Workbench at {url} (Ctrl+C to stop)", flush=True)

    def _prewarm() -> None:
        try:
            server.workbench.warm_live_model()
        except Exception:
            pass

    threading.Thread(target=_prewarm, daemon=True).start()
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
