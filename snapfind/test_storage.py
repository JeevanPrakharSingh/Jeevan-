"""Upload, wipe the disk, restart, and check that everything comes back from storage."""
import io
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

OBJECTS = {}
BROKEN = threading.Event()


class Bucket(BaseHTTPRequestHandler):
    def reply(self, code, body=b""):
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_PUT(self):
        data = self.rfile.read(int(self.headers["Content-Length"]))
        if BROKEN.is_set():
            return self.reply(403)
        OBJECTS[self.path] = data
        self.reply(200)

    def do_GET(self):
        if BROKEN.is_set():
            return self.reply(403)
        self.reply(200, OBJECTS[self.path]) if self.path in OBJECTS else self.reply(404)

    def do_DELETE(self):
        OBJECTS.pop(self.path, None)
        self.reply(204)

    def log_message(self, *args):
        pass


# Each step runs in a fresh interpreter with a fresh, empty disk, like a restarted server.
STEPS = {
    "upload": """
import io, json
from PIL import Image
from app import app
photo = io.BytesIO(); Image.new("RGB", (900, 600), "green").save(photo, "JPEG")
c = app.test_client(); c.post("/login", json={"password": "local-test-only"})
eid = c.post("/events", json={"name": "Kept"}).json["id"]
assert c.post(f"/events/{eid}/photos", data={"photo": (io.BytesIO(photo.getvalue()), "a.jpg")}).status_code == 200
import app as module; module.backup_now()
""",
    "restart": """
from app import app, db, stored_file
c = app.test_client(); c.post("/login", json={"password": "local-test-only"})
listing = c.get("/events").json
assert listing["permanent"] and listing["events"][0]["total"] == 1, listing
with db() as conn:
    pid = conn.execute("SELECT id FROM photos").fetchone()["id"]
with app.test_request_context():
    assert stored_file(pid).is_file() and stored_file(pid + ".thumb").is_file()
assert c.delete("/events/" + listing["events"][0]["id"]).status_code == 200
""",
    "empty": """
from app import app
c = app.test_client(); c.post("/login", json={"password": "local-test-only"})
assert c.get("/events").json["events"] == []
""",
}


def test_storage():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Bucket)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    settings = dict(os.environ, ADMIN_PASSWORD="local-test-only", STORAGE_BUCKET="b", STORAGE_KEY_ID="k",
                    STORAGE_SECRET="s", STORAGE_ENDPOINT=f"http://127.0.0.1:{server.server_port}")

    def run(step):
        with tempfile.TemporaryDirectory() as disk:
            return subprocess.run([sys.executable, "-c", STEPS[step]], env=dict(settings, SNAPFIND_DATA=disk),
                                  cwd=os.path.dirname(os.path.abspath(__file__)),
                                  capture_output=True, text=True, timeout=120)

    for step in ("upload", "restart", "empty"):
        result = run(step)
        assert result.returncode == 0, result.stderr[-2000:]
    assert list(OBJECTS) == ["/b/index.db"], list(OBJECTS)
    saved = OBJECTS["/b/index.db"]
    BROKEN.set()
    assert run("empty").returncode != 0, "startup must fail when storage cannot be read"
    assert OBJECTS["/b/index.db"] == saved
    server.shutdown()
    print("Storage regression passed: data survives a wiped disk", flush=True)


if __name__ == "__main__":
    test_storage()
