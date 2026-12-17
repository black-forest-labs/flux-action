"""Serve a built FLUX 3 Action static site locally with HTTP Range support for MP4 playback.

Standard library only (Python 3.9+).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


class RangeRequestHandler(SimpleHTTPRequestHandler):
    """Static file handler adding HTTP byte-range support for HTML5 video seeking."""

    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".mp4": "video/mp4",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".json": "application/json; charset=utf-8",
        ".js": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".html": "text/html; charset=utf-8",
        ".md": "text/markdown; charset=utf-8",
        ".glb": "model/gltf-binary",
        ".gz": "application/gzip",
        ".woff2": "font/woff2",
        ".mjs": "application/javascript; charset=utf-8",
        ".wasm": "application/wasm",
    }

    def send_head(self):  # type: ignore[override]
        path = self.translate_path(self.path)
        if os.path.isdir(path):
            return super().send_head()
        if not os.path.isfile(path):
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return None

        range_header = self.headers.get("Range")
        ctype = self.guess_type(path)
        try:
            f = open(path, "rb")
        except OSError:
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return None

        try:
            fs = os.fstat(f.fileno())
            file_len = fs.st_size
            if not range_header:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(file_len))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Last-Modified", self.date_time_string(fs.st_mtime))
                self.end_headers()
                self._range_remaining: int | None = None
                return f

            match = RANGE_RE.match(range_header.strip())
            if not match:
                f.close()
                self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, "Invalid Range header")
                return None

            start_s, end_s = match.groups()
            if start_s == "" and end_s == "":
                f.close()
                self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, "Empty Range header")
                return None

            if start_s == "":
                suffix = int(end_s)
                start = max(0, file_len - suffix)
                end = file_len - 1
            else:
                start = int(start_s)
                end = int(end_s) if end_s != "" else file_len - 1
                if end >= file_len:
                    end = file_len - 1

            if start >= file_len or start > end:
                f.close()
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{file_len}")
                self.end_headers()
                return None

            length = end - start + 1
            f.seek(start)
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_len}")
            self.send_header("Content-Length", str(length))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Last-Modified", self.date_time_string(fs.st_mtime))
            self.end_headers()
            self._range_remaining = length
            return f
        except Exception:
            f.close()
            raise

    def copyfile(self, source: Any, outputfile: Any) -> None:
        remaining = getattr(self, "_range_remaining", None)
        if remaining is None:
            super().copyfile(source, outputfile)
            return
        bufsize = 64 * 1024
        while remaining > 0:
            chunk = source.read(min(bufsize, remaining))
            if not chunk:
                break
            outputfile.write(chunk)
            remaining -= len(chunk)


def make_server(directory: Path, host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    resolved = directory.resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Site directory does not exist: {resolved}")

    def handler_factory(*args: Any, **kwargs: Any) -> RangeRequestHandler:
        return RangeRequestHandler(*args, directory=str(resolved), **kwargs)

    return ThreadingHTTPServer((host, port), handler_factory)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve a built FLUX 3 Action static site locally.")
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path(__file__).resolve().parent / "dist",
        help="Built site directory to serve.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host interface (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8080, help="Port number (default: 8080).")
    args = parser.parse_args(argv)

    try:
        server = make_server(args.dir, host=args.host, port=args.port)
    except OSError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    bound_host, bound_port = server.server_address[:2]
    print(f"Serving {args.dir.resolve()} at http://{bound_host}:{bound_port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
