"""A read-only web page of how training runs are going, live.

    python -m e2e_control.dashboard [--port 8797]

It serves the numbers in runs/*/log.jsonl and nothing else, to this machine
only; `tailscale serve` can share it with a tailnet.
"""

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import RUNS

PAGE = Path(__file__).with_name("dashboard.html")
LIVE = 90  # s since the last report for a run to count as going


def runs(folder):
    """The runs that have reported, latest first."""
    logs = {path.parent.name: path.stat().st_mtime for path in folder.glob("*/log.jsonl") if path.stat().st_size}
    return [{"name": name, "age": round(time.time() - at), "live": time.time() - at < LIVE}
            for name, at in sorted(logs.items(), key=lambda item: -item[1])]


def reports(folder, name, after):
    """A run's reports from number `after` on. A line still being written is left for the next time."""
    lines = (folder / name / "log.jsonl").read_text().splitlines(keepends=True)[after:]
    return [json.loads(line) for line in lines if line.endswith("\n")]


class Handler(BaseHTTPRequestHandler):
    folder = RUNS

    def do_GET(self):
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        if url.path == "/":
            return self._send(200, "text/html; charset=utf-8", PAGE.read_bytes())
        if url.path == "/runs":
            return self._send(200, "application/json", json.dumps(runs(self.folder)).encode())
        if url.path == "/log":
            name, after = query.get("run", [""])[0], query.get("after", ["0"])[0]
            # Only a name off the list, so that no path can be asked for.
            if after.isdecimal() and name in [run["name"] for run in runs(self.folder)]:
                return self._send(200, "application/json", json.dumps(reports(self.folder, name, int(after))).encode())
        self._send(404, "text/plain", b"not found")

    def _send(self, status, kind, body):
        self.send_response(status)
        for name, value in (("Content-Type", kind), ("Content-Length", len(body)), ("Cache-Control", "no-store"),
                            ("X-Content-Type-Options", "nosniff"), ("Referrer-Policy", "no-referrer"),
                            ("Content-Security-Policy", "default-src 'none'; connect-src 'self'; img-src data:; "
                             "style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'")):
            self.send_header(name, str(value))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(prog="python -m e2e_control.dashboard")
    parser.add_argument("--port", type=int, default=8797)
    port = parser.parse_args().port
    print(f"http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
