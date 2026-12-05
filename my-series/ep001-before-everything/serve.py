#!/usr/bin/env python3
"""Static server with HTTP Range support (video seeking) for the EP001 folder."""
import http.server
import os
import re
import shutil

ROOT = os.path.dirname(os.path.abspath(__file__))


class Limited:
    def __init__(self, f, remaining):
        self.f = f
        self.remaining = remaining

    def read(self, n=-1):
        if self.remaining <= 0:
            return b""
        if n is None or n < 0:
            n = self.remaining
        n = min(n, self.remaining)
        data = self.f.read(n)
        self.remaining -= len(data)
        return data

    def close(self):
        self.f.close()


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=ROOT, **k)

    def end_headers(self):
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        dl = getattr(self, "_dl", None)
        if dl:
            # /download/<file> forces an attachment (browser saves to disk
            # instead of navigating away or silently doing nothing)
            if dl == "ep001_final.mp4":
                dl = "AROX-EP001-Before-Everything.mp4"
            self.send_header(
                "Content-Disposition", f'attachment; filename="{dl}"'
            )
        super().end_headers()

    def log_message(self, fmt, *args):
        pass  # quiet

    def send_head(self):
        # /download/<file> -> serve the file with an attachment header
        # (end_headers adds Content-Disposition; filename cleaned there)
        self._dl = None
        req = self.path.split("?", 1)[0]
        if req.startswith("/download/"):
            name = re.sub(r"[^\w.\-]+", "_", req[len("/download/"):])
            self._dl = name
            self.path = "/" + name
        rng = self.headers.get("Range")
        path = self.translate_path(self.path)
        if not rng or not os.path.isfile(path):
            return super().send_head()
        m = re.match(r"bytes=(\d*)-(\d*)", rng)
        if not m:
            return super().send_head()
        size = os.path.getsize(path)
        start_s, end_s = m.group(1), m.group(2)
        if start_s == "" and end_s == "":
            return super().send_head()
        if start_s == "":                      # suffix: bytes=-N
            start = max(0, size - int(end_s))
            end = size - 1
        else:
            start = int(start_s)
            end = int(end_s) if end_s else size - 1
        end = min(end, size - 1)
        if start > end or start >= size:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.end_headers()
            return None
        f = open(path, "rb")
        f.seek(start)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        return Limited(f, end - start + 1)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    http.server.ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
