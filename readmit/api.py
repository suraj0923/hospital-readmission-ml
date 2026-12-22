"""Small local HTTP API (standard library). Loopback only; no authentication or TLS."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import scoring

MAX_BYTES = 1_000_000


def make_handler(bundle):
    class Handler(BaseHTTPRequestHandler):
        timeout = 10

        def reply(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != "/health":
                return self.reply(404, dict(error="Not found"))
            self.reply(200, dict(status="ok", model=bundle["name"],
                                 version=bundle["version"], threshold=bundle["threshold"]))

        def do_POST(self):
            if self.path != "/score":
                return self.reply(404, dict(error="Not found"))
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= MAX_BYTES:
                    raise ValueError("Body is empty or too large")
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError("Send an object with an encounters list")
                results = scoring.score(bundle, body.get("encounters"),
                                        explain=body.get("explain") is True)
            except (ValueError, RecursionError) as error:
                return self.reply(400, dict(error=str(error)[:200]))
            self.reply(200, dict(results=results, warning="Research demo. Not for patient care."))

        def log_message(self, fmt, *args):  # never log request bodies
            pass

    return Handler


def serve(bundle, port=8092, host="127.0.0.1"):
    ThreadingHTTPServer((host, port), make_handler(bundle)).serve_forever()
