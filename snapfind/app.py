import csv
import hashlib
import io
import os
import re
import secrets
import signal
import sqlite3
import tempfile
import threading
import time
import zipfile
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

import cv2
import numpy as np
import segno
from flask import Flask, abort, jsonify, render_template, request, send_file, session
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from werkzeug.exceptions import HTTPException
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.utils import secure_filename

from liveness import (FRAME_COUNT, LIVENESS_ERROR, MAX_FRAME_BYTES,
                      MODEL as LIVENESS_MODEL, blink_states, confirmed_blink)
from storage import Storage

BASE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SNAPFIND_DATA", BASE / "data")).resolve()
DATA.mkdir(parents=True, exist_ok=True)
store = Storage()
# After a restart on a host without a disk, bring the index back before serving anyone.
# A storage error stops startup, so an empty database can never overwrite the saved one.
if not (DATA / "index.db").exists():
    store.fetch("index.db", DATA / "index.db")
MODELS = [BASE / "models" / name for name in (
    "face_detection_yunet_2023mar.onnx", "face_recognition_sface_2021dec.onnx",
)]
LIMIT = 50 * 1024 * 1024
PHOTO_FORMATS = {
    "JPEG": ("image/jpeg", (".jpg", ".jpeg", ".jfif")),
    "MPO": ("image/jpeg", (".jpg", ".jpeg")),
    "PNG": ("image/png", (".png",)),
    "WEBP": ("image/webp", (".webp",)),
    "HEIF": ("image/heif", (".heic", ".heif")),
    "AVIF": ("image/avif", (".avif",)),
    "TIFF": ("image/tiff", (".tif", ".tiff")),
    "BMP": ("image/bmp", (".bmp",)),
    "GIF": ("image/gif", (".gif",)),
}
register_heif_opener(thumbnails=False)
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
app.config.update(MAX_CONTENT_LENGTH=LIMIT + 1024 * 1024, SESSION_COOKIE_SAMESITE="Lax",
                  SESSION_COOKIE_SECURE=os.environ.get("SNAPFIND_HTTPS") == "1")
# Behind a hosting proxy every visitor otherwise shares one IP, and therefore one rate limit.
if os.environ.get("SNAPFIND_HTTPS") == "1":
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)
# SFace cosine similarity. OpenCV's published same-person threshold is 0.363.
MATCH_SCORE = 0.40
MAYBE_SCORE = 0.33
ANCHOR_SCORE = 0.52
ANCHOR_LINK = 0.55
# Formats other than JPEG must be decoded at full size; larger ones can exhaust a 512 MB server.
MAX_DECODE_PIXELS = 30_000_000
ALBUM_SIZE = 2000
DETECT_SIZE = 800
THUMB_SIZE = 840
engine = None
engine_lock = threading.Lock()
upload_lock = threading.Lock()
cv2.setNumThreads(1)


@contextmanager
def db():
    conn = sqlite3.connect(DATA / "index.db", timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
        if conn.total_changes:
            store.dirty = True
    finally:
        conn.close()


with db() as conn:
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS events(id TEXT PRIMARY KEY,name TEXT);
        CREATE TABLE IF NOT EXISTS photos(id TEXT PRIMARY KEY,event TEXT,name TEXT);
        CREATE TABLE IF NOT EXISTS faces(photo TEXT,embedding BLOB);
        CREATE TABLE IF NOT EXISTS tickets(token TEXT PRIMARY KEY,event TEXT,expires INTEGER);
        CREATE TABLE IF NOT EXISTS grants(token TEXT,photo TEXT);
        CREATE TABLE IF NOT EXISTS uploads(event TEXT,digest TEXT,photo TEXT,PRIMARY KEY(event,digest));
        CREATE TABLE IF NOT EXISTS challenges(id TEXT PRIMARY KEY,event TEXT,guest TEXT,direction INTEGER,expires INTEGER);
        CREATE TABLE IF NOT EXISTS attempts(bucket TEXT PRIMARY KEY,count INTEGER,expires INTEGER);
        CREATE TABLE IF NOT EXISTS activity(event TEXT,kind TEXT,visitor TEXT,photos INTEGER,mobile INTEGER,at INTEGER);
        CREATE INDEX IF NOT EXISTS activity_at ON activity(at);
        CREATE TABLE IF NOT EXISTS guests(event TEXT,visitor TEXT,name TEXT,phone TEXT,at INTEGER,
                                          PRIMARY KEY(event,visitor));
        CREATE INDEX IF NOT EXISTS photo_event ON photos(event);
        CREATE INDEX IF NOT EXISTS face_photo ON faces(photo);
        CREATE INDEX IF NOT EXISTS grant_token ON grants(token);
    """)


def backup_now():
    try:
        store.flush(DATA / "index.db")
    except Exception:
        app.logger.exception("Database backup failed; will retry")


def stored_file(name):
    """Local path of a photo or thumbnail, fetched from storage if the disk was wiped."""
    path = DATA / name
    if not path.is_file():
        try:
            store.fetch(name, path)
        except OSError:
            app.logger.exception("Could not fetch %s", name)
            abort(503, "Photo storage is busy. Try again shortly.")
    return path


def remove_photo(pid):
    for name in (pid, pid + ".thumb"):
        (DATA / name).unlink(missing_ok=True)
        store.delete(name)


if store.enabled:
    store.flush_forever(DATA / "index.db")

    def shut_down(*_):
        backup_now()
        raise SystemExit(0)

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, shut_down)


def limited(bucket, maximum, seconds):
    now = int(time.time())
    with db() as conn:
        conn.execute("DELETE FROM attempts WHERE expires <= ?", (now,))
        row = conn.execute(
            "INSERT INTO attempts VALUES (?,1,?) ON CONFLICT(bucket) DO UPDATE SET count=count+1 RETURNING count",
            (bucket, now + seconds),
        ).fetchone()
    return row["count"] > maximum


@app.errorhandler(HTTPException)
def http_error(error):
    return jsonify(error=error.description), error.code


@app.after_request
def private_response(response):
    public = request.path.startswith(("/static/", "/models/")) and response.status_code in (200, 206, 304)
    response.headers.update({
        "Cache-Control": "public, max-age=86400" if public else "private, no-store",
        "Referrer-Policy": "no-referrer",
        "Permissions-Policy": "camera=(self), microphone=()",
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
    })
    return response


def extract(stream):
    with Image.open(stream) as original:
        if original.format not in ("JPEG", "PNG", "WEBP"):
            raise ValueError("Unsupported camera frame")
        return index_image(original)


def index_image(original, album=False):
    global engine
    limit = ALBUM_SIZE if album else 1024
    scale = min(1.0, limit / max(original.size))
    original.draft("RGB", tuple(max(1, round(dimension * scale)) for dimension in original.size))
    original.thumbnail((limit, limit))
    ImageOps.exif_transpose(original, in_place=True)
    pixels = cv2.cvtColor(np.asarray(original.convert("RGB")), cv2.COLOR_RGB2BGR)
    with engine_lock:
        if engine is None:
            detector = cv2.FaceDetectorYN.create(str(MODELS[0]), "", (320, 320), 0.7, 0.3, 5000)
            recognizer = cv2.FaceRecognizerSF.create(str(MODELS[1]), "")
            engine = detector, recognizer
        detector, recognizer = engine
        result = []
        for face in detect_faces(detector, pixels, album):
            if min(face[2:4]) < 20:
                continue
            vector = recognizer.feature(recognizer.alignCrop(pixels, face)).flatten().astype("float32")
            vector /= max(float(np.linalg.norm(vector)), 1e-8)
            result.append((vector, float(face[2] * face[3])))
        return result


def detect_window(detector, window):
    height, width = window.shape[:2]
    # YuNet expects dimensions divisible by 32.
    padded = cv2.copyMakeBorder(window, 0, -height % 32, 0, -width % 32, cv2.BORDER_CONSTANT)
    detector.setInputSize((padded.shape[1], padded.shape[0]))
    _, detected = detector.detect(padded)
    if detected is None:
        return []
    return [face for face in detected
            if 0 <= face[0] + face[2] / 2 < width and 0 <= face[1] + face[3] / 2 < height]


def detect_faces(detector, pixels, album):
    """Detect on a downscaled overview (large faces) plus overlapping full-resolution tiles (small faces)."""
    height, width = pixels.shape[:2]
    scale = min(1.0, DETECT_SIZE / max(width, height))
    overview = cv2.resize(pixels, None, fx=scale, fy=scale) if scale < 1 else pixels
    faces = detect_window(detector, overview)
    for face in faces:
        face[:14] /= scale
    if not album or scale == 1:
        return faces

    def starts(length):
        if length <= DETECT_SIZE:
            return [0]
        count = -(-(length - DETECT_SIZE) // (DETECT_SIZE - 200)) + 1
        return [round(i * (length - DETECT_SIZE) / (count - 1)) for i in range(count)]

    for y in starts(height):
        for x in starts(width):
            for face in detect_window(detector, pixels[y:y + DETECT_SIZE, x:x + DETECT_SIZE]):
                face[0] += x
                face[1] += y
                face[4:14:2] += x
                face[5:14:2] += y
                faces.append(face)
    if not faces:
        return []
    keep = cv2.dnn.NMSBoxes([list(map(float, face[:4])) for face in faces],
                            [float(face[-1]) for face in faces], 0.0, 0.35)
    return [faces[index] for index in np.asarray(keep).flatten()]


def match_faces(selfies, faces):
    """Return {photo: sure} for (photo, vector) pairs resembling any selfie vector.

    Clear matches also act as extra references, which recovers side angles, glasses
    and different lighting that a single front-camera selfie cannot.
    """
    if not faces:
        return {}
    photos = [photo for photo, _ in faces]
    matrix = np.stack([vector for _, vector in faces])
    scores = (matrix @ np.stack(selfies).T).max(axis=1)
    anchors = [i for i in np.argsort(-scores)[:12] if scores[i] >= ANCHOR_SCORE]
    linked = (matrix @ matrix[anchors].T).max(axis=1) if anchors else np.zeros(len(faces))
    found = {}
    for photo, score, link in zip(photos, scores, linked):
        sure = bool(score >= MATCH_SCORE or (link >= ANCHOR_LINK and score >= 0.28))
        if sure or score >= MAYBE_SCORE:
            found[photo] = found.get(photo, False) or sure
    return found


def make_thumbnail(path):
    output = path.with_name(path.name + ".thumb")
    with Image.open(path) as image:
        image.draft("RGB", (THUMB_SIZE, THUMB_SIZE))
        image.thumbnail((THUMB_SIZE, THUMB_SIZE))
        ImageOps.exif_transpose(image, in_place=True)
        image.convert("RGB").save(output, "JPEG", quality=82)
    return output


def ready():
    if not all(path.is_file() for path in MODELS):
        abort(503, "Face models are missing. Run python setup_models.py on the server.")


def admin(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("admin"):
            abort(403, "Sign in as organizer first.")
        return view(*args, **kwargs)
    return wrapped


@app.get("/")
def home():
    return render_template("index.html", event=request.args.get("event", ""), admin=session.get("admin", False))


@app.post("/login")
def login():
    password = os.environ.get("ADMIN_PASSWORD")
    supplied = (request.get_json(silent=True) or {}).get("password")
    if not password:
        abort(503, "Set ADMIN_PASSWORD on the server to enable organizer sign-in.")
    if limited("login:" + (request.remote_addr or ""), 10, 300):
        abort(429, "Too many sign-in attempts. Try again in five minutes.")
    if not isinstance(supplied, str) or not secrets.compare_digest(password.encode(), supplied.encode()):
        abort(403, "Incorrect organizer password.")
    session["admin"] = True
    return jsonify(ok=True)


@app.post("/logout")
def logout():
    session.pop("admin", None)
    return jsonify(ok=True)


@app.delete("/events/<eid>")
@admin
def delete_event(eid):
    event_details(eid)
    with db() as conn:
        ids = [row["id"] for row in conn.execute("SELECT id FROM photos WHERE event=?", (eid,))]
        conn.execute("DELETE FROM faces WHERE photo IN (SELECT id FROM photos WHERE event=?)", (eid,))
        conn.execute("DELETE FROM grants WHERE photo IN (SELECT id FROM photos WHERE event=?)", (eid,))
        for table in ("photos", "uploads", "tickets", "challenges", "activity", "guests"):
            conn.execute(f"DELETE FROM {table} WHERE event=?", (eid,))
        conn.execute("DELETE FROM events WHERE id=?", (eid,))
    backup_now()
    for pid in ids:
        remove_photo(pid)
    return jsonify(ok=True)


@app.get("/events/<eid>/qr.svg")
@admin
def qr(eid):
    event_details(eid)
    output = io.BytesIO()
    segno.make(request.url_root + "?event=" + eid, error="m").save(output, kind="svg", scale=8, border=3)
    output.seek(0)
    return send_file(output, mimetype="image/svg+xml", as_attachment=request.args.get("download") == "1",
                     download_name="guest-qr.svg")


@app.get("/models/face_landmarker.task")
def landmarker_model():
    if not LIVENESS_MODEL.is_file():
        abort(503, "Liveness model is missing. Run python setup_models.py on the server.")
    return send_file(LIVENESS_MODEL, mimetype="application/octet-stream")


@app.get("/events")
@admin
def list_events():
    with db() as conn:
        rows = conn.execute("""SELECT e.id,e.name,COUNT(p.id) AS total FROM events e
                               LEFT JOIN photos p ON p.event=e.id GROUP BY e.id ORDER BY e.rowid DESC""")
        return jsonify(events=[dict(row) for row in rows], permanent=store.enabled)


@app.post("/events")
@admin
def create_event():
    value = (request.get_json(silent=True) or {}).get("name")
    name = value.strip()[:120] if isinstance(value, str) else ""
    if not name:
        abort(400, "Enter an event name.")
    eid = secrets.token_urlsafe(18)
    with db() as conn:
        conn.execute("INSERT INTO events VALUES (?,?)", (eid, name))
    backup_now()
    return jsonify(id=eid)


TZ_OFFSET = 19800  # India Standard Time, used for daily totals
KINDS = ("visit", "scan", "download", "zip")


def visitor_id():
    """A random per-browser ID; only its hash is stored."""
    guest = session.setdefault("guest", secrets.token_urlsafe(24))
    return hashlib.sha256(guest.encode()).hexdigest()[:12]


def guest_details(eid):
    with db() as conn:
        return conn.execute("SELECT name,phone FROM guests WHERE event=? AND visitor=?",
                            (eid, visitor_id())).fetchone()


def clean_phone(value):
    """Ten-digit Indian mobile numbers, or an international number written with its + code."""
    digits = re.sub(r"[\s().-]", "", value)
    local = re.fullmatch(r"(?:\+91|91|0)?([6-9]\d{9})", digits)
    if local:
        return local[1]
    return digits if re.fullmatch(r"\+(?!91)\d{8,15}", digits) else None


def record(eid, kind, photos=0):
    """Usage counts for the organizer. Selfies and IP addresses are never stored."""
    if session.get("admin"):
        return
    visitor = visitor_id()
    mobile = any(word in request.user_agent.string for word in ("Mobi", "Android", "iPhone", "iPad"))
    with db() as conn:
        conn.execute("INSERT INTO activity VALUES (?,?,?,?,?,?)",
                     (eid, kind, visitor, photos, int(mobile), int(time.time())))


def summarise(rows):
    result = {kind: 0 for kind in KINDS}
    people = {kind: set() for kind in KINDS}
    downloaded, saved = 0, set()
    for row in rows:
        result[row["kind"]] += 1
        people[row["kind"]].add(row["visitor"])
        if row["kind"] in ("download", "zip"):
            downloaded += row["photos"]
            saved.add(row["visitor"])
    return dict(visits=result["visit"], visitors=len(people["visit"]), scans=result["scan"],
                guests_scanned=len(people["scan"]), downloads=result["download"] + result["zip"],
                guests_downloaded=len(saved), photos_downloaded=downloaded)


def activity_rows(eid, days):
    since = (int(time.time()) + TZ_OFFSET) // 86400 * 86400 - (days - 1) * 86400 - TZ_OFFSET
    query = """SELECT a.*,e.name,g.name AS guest,g.phone FROM activity a JOIN events e ON e.id=a.event
               LEFT JOIN guests g ON g.event=a.event AND g.visitor=a.visitor WHERE a.at>=?"""
    args = [since]
    if eid:
        query += " AND a.event=?"
        args.append(eid)
    with db() as conn:
        return conn.execute(query + " ORDER BY a.at DESC, a.rowid DESC", args).fetchall(), since


def guest_list(rows):
    """One entry per registered guest, newest first (rows arrive newest first)."""
    guests = {}
    for row in rows:
        if not row["guest"]:
            continue
        item = guests.setdefault((row["event"], row["visitor"]), dict(
            name=row["guest"], phone=row["phone"], event=row["name"], last=row["at"],
            found=0, downloaded=0, actions=[]))
        if row["kind"] == "scan":
            item["found"] = max(item["found"], row["photos"])
        elif row["kind"] in ("download", "zip"):
            item["downloaded"] += row["photos"]
        if len(item["actions"]) < 20:
            item["actions"].append(dict(kind=row["kind"], photos=row["photos"], at=row["at"]))
    return list(guests.values())[:500]


def report_filters():
    days = request.args.get("days", default=14, type=int)
    return request.args.get("event", ""), min(max(days, 1), 90)


@app.get("/analytics")
@admin
def analytics():
    eid, days = report_filters()
    rows, since = activity_rows(eid, days)
    daily = [[] for _ in range(days)]
    events = {}
    for row in rows:
        index = (row["at"] - since) // 86400
        if 0 <= index < days:
            daily[index].append(row)
        events.setdefault((row["event"], row["name"]), []).append(row)
    return jsonify(
        totals=summarise(rows),
        mobile=len({row["visitor"] for row in rows if row["mobile"]}),
        people=len({row["visitor"] for row in rows}),
        daily=[dict(date=time.strftime("%d %b", time.gmtime(since + TZ_OFFSET + i * 86400)), **summarise(day))
               for i, day in enumerate(daily)],
        events=sorted((dict(name=name, **summarise(items)) for (_, name), items in events.items()),
                      key=lambda item: -item["visitors"]),
        guests=guest_list(rows),
        recent=[dict(event=row["name"], kind=row["kind"], visitor=row["visitor"][:6], guest=row["guest"], photos=row["photos"],
                     mobile=bool(row["mobile"]), at=row["at"]) for row in rows[:40]],
    )


@app.get("/analytics.csv")
@admin
def analytics_csv():
    eid, days = report_filters()
    rows, _ = activity_rows(eid, days)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Time (IST)", "Event", "Action", "Name", "Mobile", "Guest ID", "Photos", "Device"])

    def safe(value):  # keep spreadsheets from running typed text as a formula
        value = value or ""
        return "'" + value if value.startswith(("=", "+", "-", "@")) else value

    for row in rows:
        writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(row["at"] + TZ_OFFSET)), safe(row["name"]),
                         row["kind"], safe(row["guest"]), safe(row["phone"]), row["visitor"], row["photos"],
                         "Mobile" if row["mobile"] else "Computer"])
    data = io.BytesIO(output.getvalue().encode("utf-8-sig"))
    return send_file(data, mimetype="text/csv", as_attachment=True, download_name="CaptureView-activity.csv")


def event_details(eid):
    with db() as conn:
        row = conn.execute("""SELECT e.name,COUNT(p.id) AS total FROM events e
                              LEFT JOIN photos p ON p.event=e.id WHERE e.id=? GROUP BY e.id""",
                           (eid,)).fetchone()
    if row is None:
        abort(404, "Event link could not be found.")
    return row


@app.get("/events/<eid>")
def event(eid):
    row = event_details(eid)
    record(eid, "visit")
    details = guest_details(eid)
    return jsonify(name=row["name"], ready=row["total"] > 0, guest=details["name"] if details else None)


@app.post("/events/<eid>/guest")
def register_guest(eid):
    event_details(eid)
    body = request.get_json(silent=True) or {}
    name, phone = body.get("name"), body.get("phone")
    name = " ".join(name.split()) if isinstance(name, str) else ""
    phone = clean_phone(phone) if isinstance(phone, str) else None
    if not 2 <= len(name) <= 60:
        abort(400, "Enter your name.")
    if not phone:
        abort(400, "Enter a valid 10-digit mobile number.")
    if body.get("consent") is not True:
        abort(400, "Tick the consent box first.")
    if limited("register:" + (request.remote_addr or ""), 300, 300):
        abort(429, "Too many sign-ups from this network. Try again in a few minutes.")
    previous = guest_details(eid)
    if previous and previous["phone"] != phone:
        # Someone else is using this phone or computer: keep their history separate.
        session.pop("guest", None)
        session.pop("verified_result", None)
        record(eid, "visit")
    if not session.get("admin"):
        with db() as conn:
            conn.execute("INSERT OR REPLACE INTO guests VALUES (?,?,?,?,?)",
                         (eid, visitor_id(), name, phone, int(time.time())))
    return jsonify(guest=name)


@app.post("/events/<eid>/photos")
@admin
def upload(eid):
    ready()
    event_details(eid)
    photo = request.files.get("photo")
    if not photo:
        abort(400, "Choose a photo.")
    digest = hashlib.sha256()
    size = 0
    for chunk in iter(lambda: photo.stream.read(1024 * 1024), b""):
        size += len(chunk)
        if size > LIMIT:
            abort(413, "Each photo must be 50 MiB or smaller. Keep “Optimise large photos” on.")
        digest.update(chunk)
    fingerprint = digest.hexdigest()
    photo.stream.seek(0)
    with db() as conn:
        if conn.execute("SELECT 1 FROM uploads WHERE event=? AND digest=?", (eid, fingerprint)).fetchone():
            return jsonify(duplicate=True)
    pid = secrets.token_hex(16)
    name = (secure_filename(photo.filename) or "photo.jpg")[-180:]
    path = DATA / pid
    try:
        with upload_lock, Image.open(photo.stream) as original:
            if original.format not in PHOTO_FORMATS:
                abort(415, f"{original.format} images are unsupported. Use JPG, MPO, PNG, WebP, HEIC, AVIF, TIFF, BMP or GIF.")
            if original.format not in ("JPEG", "MPO") and original.width * original.height > MAX_DECODE_PIXELS:
                abort(413, "This photo is too large to open here. Export it as JPG, or upload it from Safari on a Mac or iPhone.")
            _, extensions = PHOTO_FORMATS[original.format]
            suffix = Path(name).suffix.lower()
            if suffix not in extensions:
                name = (Path(name).stem or "photo") + extensions[0]
            is_mpo = original.format == "MPO"
            if is_mpo:
                original.seek(0)
                width, height = original.size
                divisor = next((n for n in (1, 2, 4, 8) if max(width, height) <= 2048 * n), 8)
                if divisor > 1:
                    original.draft("RGB", (max(1, width // divisor), max(1, height // divisor)))
                original.thumbnail((2048, 2048))
                ImageOps.exif_transpose(original, in_place=True)
                # Only distribute the primary image. Other MPO frames are not face-indexed.
                original.save(path, "JPEG", quality=95)
            else:
                vectors = index_image(original, album=True)
        if is_mpo:
            with Image.open(path) as primary:
                vectors = index_image(primary, album=True)
        else:
            photo.stream.seek(0)
            photo.save(path)
        thumbnail = make_thumbnail(path)
        try:
            store.put(pid, path)
            store.put(pid + ".thumb", thumbnail)
        except OSError:
            app.logger.exception("Photo could not be copied to storage")
            remove_photo(pid)
            abort(503, "Photo storage is unavailable. The upload will be retried.")
        with db() as conn:
            inserted = conn.execute("INSERT OR IGNORE INTO uploads VALUES (?,?,?)", (eid, fingerprint, pid))
            if not inserted.rowcount:
                remove_photo(pid)
                return jsonify(duplicate=True)
            conn.execute("INSERT INTO photos VALUES (?,?,?)", (pid, eid, name))
            conn.executemany("INSERT INTO faces VALUES (?,?)", [(pid, v.tobytes()) for v, _ in vectors])
    except (OSError, ValueError, Image.DecompressionBombError):
        path.unlink(missing_ok=True)
        (DATA / (pid + ".thumb")).unlink(missing_ok=True)
        app.logger.exception("Photo could not be read or saved")
        abort(422, "This image could not be opened or saved. Try exporting it as a new JPG.")
    except cv2.error:
        path.unlink(missing_ok=True)
        (DATA / (pid + ".thumb")).unlink(missing_ok=True)
        app.logger.exception("Face indexing failed")
        abort(503, "The face indexer could not process this photo. Try again shortly.")
    except Exception:
        path.unlink(missing_ok=True)
        (DATA / (pid + ".thumb")).unlink(missing_ok=True)
        raise
    return jsonify(faces=len(vectors))


@app.post("/events/<eid>/challenge")
def challenge(eid):
    ready()
    if not LIVENESS_MODEL.is_file():
        abort(503, "Liveness model is missing. Run python setup_models.py on the server.")
    session.pop("verified_result", None)
    total = event_details(eid)["total"]
    if not session.get("admin") and not guest_details(eid):
        abort(403, "Enter your name and mobile number first.")
    if not total:
        abort(409, "The organizer hasn't uploaded photos yet.")
    # Guests at one venue often share a Wi-Fi address.
    if limited("camera:" + (request.remote_addr or ""), 300, 300):
        abort(429, "Too many camera attempts. Try again in a few minutes.")
    with db() as conn:
        indexed = conn.execute(
            "SELECT 1 FROM photos JOIN faces ON faces.photo=photos.id WHERE photos.event=? LIMIT 1", (eid,)
        ).fetchone()
    if not indexed:
        abort(409, "Photos were uploaded, but none contain an indexed face. Ask the organizer to upload clear portraits.")
    guest = session.setdefault("guest", secrets.token_urlsafe(24))
    ticket = secrets.token_urlsafe(24)

    now = int(time.time())
    with db() as conn:
        conn.execute("DELETE FROM challenges WHERE expires<=? OR guest=?", (now, guest))
        conn.execute("INSERT INTO challenges VALUES (?,?,?,?,?)", (ticket, eid, guest, 0, now + 120))
    return jsonify(challenge=ticket)


@app.post("/events/<eid>/search")
def search(eid):
    if request.content_length is None or request.content_length > 6 * 1024 * 1024:
        abort(413, "The camera capture is too large.")
    ready()
    if request.form.get("consent") != "yes":
        abort(400, "Confirm consent before searching.")
    ticket = request.form.get("challenge")
    guest = session.get("guest")
    with db() as conn:
        active = conn.execute(
            "SELECT 1 FROM challenges WHERE id=? AND event=? AND guest=? AND expires>?",
            (ticket, eid, guest, int(time.time())),
        ).fetchone()
    if not active:
        abort(400, "Camera session expired. Start the camera again.")
    if limited("blink:" + ticket, 20, 120):
        abort(429, "No blink was verified. Restart the camera and try again.")
    burst = request.files.getlist("blink")
    if len(burst) != FRAME_COUNT or not LIVENESS_MODEL.is_file():
        abort(422, LIVENESS_ERROR)
    frames = [item.stream.read(MAX_FRAME_BYTES + 1) for item in burst]
    if any(not frame or len(frame) > MAX_FRAME_BYTES for frame in frames):
        abort(422, LIVENESS_ERROR)
    try:
        indices = confirmed_blink(blink_states(frames))
        if indices is None:
            return jsonify(waiting=True)
        samples = [extract(io.BytesIO(frames[index])) for index in indices]
        # Ignore people in the background: only one face may be prominent.
        samples = [sorted(sample, key=lambda face: -face[1]) for sample in samples]
        if any(not sample or (len(sample) > 1 and sample[1][1] > 0.35 * sample[0][1]) for sample in samples):
            return jsonify(waiting=True)
        before, closed, after = [sample[0][0] for sample in samples]
        if min(np.dot(before, closed), np.dot(closed, after)) < 0.45 or np.dot(before, after) < 0.58:
            return jsonify(waiting=True)
    except (OSError, ValueError, RuntimeError, cv2.error, Image.DecompressionBombError):
        app.logger.exception("Liveness frames could not be verified")
        abort(422, LIVENESS_ERROR)
    now = int(time.time())
    with db() as conn:
        used = conn.execute(
            "DELETE FROM challenges WHERE id=? AND event=? AND guest=? AND expires>? RETURNING id",
            (ticket, eid, guest, now),
        ).fetchone()
    if not used:
        abort(400, "Camera session expired. Start the camera again.")
    token = secrets.token_urlsafe(32)
    with db() as conn:
        rows = conn.execute("""SELECT p.id,p.name,f.embedding FROM photos p
                               JOIN faces f ON p.id=f.photo WHERE p.event=? ORDER BY p.rowid""", (eid,)).fetchall()
    names = {row["id"]: row["name"] for row in rows}
    found = match_faces([before, after], [(row["id"], np.frombuffer(row["embedding"], dtype="float32"))
                                          for row in rows])
    with db() as conn:
        conn.execute("DELETE FROM grants WHERE token IN (SELECT token FROM tickets WHERE expires<=?)", (now,))
        conn.execute("DELETE FROM tickets WHERE expires<=?", (now,))
        conn.execute("INSERT INTO tickets VALUES (?,?,?)", (token, eid, now + 3600))
        conn.executemany("INSERT INTO grants VALUES (?,?)", [(token, pid) for pid in found])
    session["verified_result"] = token
    record(eid, "scan", len(found))
    return jsonify(token=token, photos=[dict(id=pid, name=names[pid], sure=sure) for pid, sure in found.items()])


def result_rows(token, pid=None):
    if not secrets.compare_digest(session.get("verified_result", ""), token):
        abort(404, "Results expired or belong to another browser session.")
    query = """SELECT p.id,p.name,p.event FROM grants g JOIN photos p ON p.id=g.photo
               JOIN tickets t ON t.token=g.token WHERE g.token=? AND t.expires>?"""
    args = (token, int(time.time()))
    if pid is not None:
        query += " AND p.id=?"
        args += (pid,)
    with db() as conn:
        return conn.execute(query, args).fetchall()


@app.get("/result/<token>/<pid>")
def photo(token, pid):
    rows = result_rows(token, pid)
    if not rows:
        abort(404)
    if request.args.get("download") != "1":
        thumb = stored_file(pid + ".thumb")
        if not thumb.is_file():
            thumb = make_thumbnail(stored_file(pid))
        return send_file(thumb, mimetype="image/jpeg")
    path = stored_file(pid)
    with Image.open(path) as image:
        mimetype = PHOTO_FORMATS[image.format][0]
    record(rows[0]["event"], "download", 1)
    return send_file(path, download_name=rows[0]["name"], mimetype=mimetype, as_attachment=True)


@app.post("/result/<token>/zip")
def archive(token):
    selected = set(request.form.getlist("ids"))
    rows = [row for row in result_rows(token) if row["id"] in selected]
    if not rows:
        abort(404, "Select at least one photo.")
    temp = tempfile.TemporaryFile(dir=DATA)
    try:
        with zipfile.ZipFile(temp, "w", allowZip64=True) as output:
            for row in rows:
                output.write(stored_file(row["id"]), row["id"] + "_" + row["name"])
        temp.seek(0)
        record(rows[0]["event"], "zip", len(rows))
        return send_file(temp, download_name="CaptureView-photos.zip", as_attachment=True, mimetype="application/zip")
    except Exception:
        temp.close()
        raise


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
