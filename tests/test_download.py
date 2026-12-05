import http.server
import os
import threading
import zipfile

import pytest

from qbc.data.download import extract, http_download


class RangeHandler(http.server.BaseHTTPRequestHandler):
    data = os.urandom(300_000)
    fail_once = {"done": False}

    def log_message(self, *a):
        pass

    def do_GET(self):
        d = self.data
        start = 0
        if "Range" in self.headers:
            start = int(self.headers["Range"].split("=")[1].split("-")[0])
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(d) - 1}/{len(d)}")
        else:
            self.send_response(200)
        body = d[start:]
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if not self.fail_once["done"]:
            self.fail_once["done"] = True
            self.wfile.write(body[: len(body) // 3])  # drop the connection mid-transfer
            return
        self.wfile.write(body)


def test_http_resume_and_no_overwrite(tmp_path):
    srv = http.server.HTTPServer(("127.0.0.1", 0), RangeHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    url = f"http://127.0.0.1:{srv.server_port}/f.bin"
    os.environ["NO_PROXY"] = "127.0.0.1"
    dest = tmp_path / "f.bin"
    http_download(url, dest, retries=4)
    assert dest.read_bytes() == RangeHandler.data
    before = dest.stat().st_mtime_ns
    http_download(url, dest)  # exists -> skipped, untouched
    assert dest.stat().st_mtime_ns == before
    srv.shutdown()


def test_extract_resumes_and_refuses_conflicts(tmp_path):
    z = tmp_path / "a.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("d/x.txt", "hello")
        f.writestr("d/y.txt", "world")
    out = tmp_path / "out"
    (out / "d").mkdir(parents=True)
    (out / "d" / "x.txt").write_text("hello")  # already extracted earlier
    extract(z, out)
    assert (out / "d" / "y.txt").read_text() == "world"
    z2 = tmp_path / "b.zip"
    with zipfile.ZipFile(z2, "w") as f:
        f.writestr("d/x.txt", "different content")
    with pytest.raises(FileExistsError):
        extract(z2, out)
    assert (out / "d" / "x.txt").read_text() == "hello"
