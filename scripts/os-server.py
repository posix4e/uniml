#!/usr/bin/env python3
"""Untrusted HTTP relay and static file server for uniml's Confidential LLM OS.

    scripts/os-server.py [--bind 127.0.0.1] [--port 8080] [--guest 127.0.0.1:5035]

Serves docs/ (defaulting / to docs/os.html) and forwards ONLY raw 'k', 'e', and 'o'
TCP frames to the running gpu-boot guest on 127.0.0.1:5035. Firmware loading,
weight upload, and cleartext endpoints ('i', 'p', 'a', 'f', 'b', 'g', 's', 'c', 'w',
't', 'q') are never exposed or forwarded by this relay.

The browser verifies every key, prompt, reply, Intel TDX quote, and NVIDIA H100
P-384 SPDM attestation locally; this process is untrusted.
"""
import argparse
import json
import os
import signal
import socket
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS_DIR = os.path.realpath(os.path.join(ROOT, "docs"))
ALLOWED_FRAMES = frozenset({b"k", b"e", b"o"})

MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".txt": "text/plain; charset=utf-8",
}


class GuestRelay:
    """Serializes single-frame 'k'/'e'/'o' exchanges with the guest TCP port."""

    def __init__(self, host, port, timeout=180):
        self.host = host
        self.port = port
        self.timeout = timeout
        self._lock = threading.Lock()

    def exchange_frame(self, kind, body):
        if kind not in ALLOWED_FRAMES:
            raise ValueError(f"forbidden frame kind: {kind!r}")
        if kind == b"k":
            if len(body) != 32:
                raise ValueError("key challenge must be 32 bytes")
        else:
            if not 48 <= len(body) <= 65536:
                raise ValueError("sealed frame body must be 48..65536 bytes")
        frame = kind + struct.pack(">I", len(body)) + body
        with self._lock:
            with socket.create_connection((self.host, self.port), timeout=self.timeout) as sock:
                sock.settimeout(self.timeout)
                sock.sendall(frame)
                sock.shutdown(socket.SHUT_WR)
                chunks = []
                while True:
                    chunk = sock.recv(65536)
                    if not chunk:
                        break
                    chunks.append(chunk)
        return b"".join(chunks).decode("utf-8", "replace")


def make_handler(relay, docs_dir=DOCS_DIR, quiet=False):
    real_docs = os.path.realpath(docs_dir)

    class Handler(BaseHTTPRequestHandler):
        server_version = "uniml-os-relay"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            if not quiet:
                sys.stderr.write("%s %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

        def _send(self, status, content_type, body, cors=False):
            if status >= 400:
                self.close_connection = True
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if status >= 400:
                self.send_header("Connection", "close")
            if cors:
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status, obj, cors=True):
            self._send(status, "application/json; charset=utf-8", json.dumps(obj).encode("utf-8"), cors=cors)

        def _serve_file(self, rel_path):
            candidate = os.path.realpath(os.path.join(real_docs, rel_path.lstrip("/")))
            if candidate != real_docs and not candidate.startswith(real_docs + os.sep):
                return self._json(403, {"error": "forbidden"}, cors=False)
            if not os.path.isfile(candidate):
                return self._json(404, {"error": "not found"}, cors=False)
            _, ext = os.path.splitext(candidate)
            mime = MIME_TYPES.get(ext.lower(), "application/octet-stream")
            with open(candidate, "rb") as f:
                self._send(200, mime, f.read())

        def do_OPTIONS(self):
            self._send(204, "text/plain; charset=utf-8", b"", cors=True)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/os"):
                return self._serve_file("os.html")
            if path == "/api/info":
                return self._json(200, {
                    "guest": f"{relay.host}:{relay.port}",
                    "allowed_frames": ["k", "e", "o"],
                    "untrusted_relay": True,
                })
            if path.startswith("/api/"):
                return self._json(404, {"error": "not found"})
            return self._serve_file(path)

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self._json(400, {"error": "invalid Content-Length"})

            if path == "/api/key":
                if not 0 < length <= 512:
                    return self._json(400, {"error": "expected small JSON challenge"})
                try:
                    raw = self.rfile.read(length)
                    data = json.loads(raw.decode("utf-8"))
                    challenge = bytes.fromhex(str(data["challenge"]).strip())
                    if len(challenge) != 32:
                        raise ValueError("challenge must be 32 bytes")
                except (ValueError, KeyError, TypeError, UnicodeDecodeError) as exc:
                    return self._json(400, {"error": str(exc)})
                try:
                    resp = relay.exchange_frame(b"k", challenge)
                    return self._json(200, {"raw": resp})
                except (OSError, ValueError) as exc:
                    return self._json(502, {"error": str(exc)})

            if path in ("/api/e", "/api/o"):
                kind = path[-1:].encode("ascii")
                if not 48 <= length <= 65536:
                    return self._json(400, {"error": "sealed frame must be 48..65536 bytes"})
                body = self.rfile.read(length)
                if len(body) != length:
                    return self._json(400, {"error": "truncated request body"})
                try:
                    resp = relay.exchange_frame(kind, body)
                    return self._json(200, {"raw": resp})
                except (OSError, ValueError) as exc:
                    return self._json(502, {"error": str(exc)})

            if path.startswith("/api/"):
                return self._json(403, {"error": "only 'k', 'e', and 'o' frames are allowed"})
            return self._json(404, {"error": "not found"})

    return Handler


def parse_host_port(spec, default_host="127.0.0.1", default_port=5035):
    if ":" not in spec:
        return default_host, int(spec)
    host, _, port_s = spec.rpartition(":")
    return (host or default_host), int(port_s)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bind", default=os.environ.get("UNIML_HTTP_BIND", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("UNIML_HTTP_PORT", "8080")))
    p.add_argument("--guest", default=os.environ.get("UNIML_GUEST", "127.0.0.1:5035"))
    p.add_argument("--timeout", type=int, default=int(os.environ.get("UNIML_TIMEOUT", "180")))
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()

    guest_host, guest_port = parse_host_port(args.guest)
    relay = GuestRelay(guest_host, guest_port, timeout=args.timeout)
    server = ThreadingHTTPServer((args.bind, args.port), make_handler(relay, quiet=args.quiet))
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    print(f"uniml os-server: serving {DOCS_DIR} at http://{args.bind}:{args.port}/ -> guest {guest_host}:{guest_port} ('k','e','o' only)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
