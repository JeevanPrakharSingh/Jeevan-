import io
import os
import tempfile

from PIL import Image


def test_mpo_upload():
    with tempfile.TemporaryDirectory() as data:
        os.environ.update(SNAPFIND_DATA=data, ADMIN_PASSWORD="local-test-only")
        from app import DATA, app, db

        primary = Image.new("RGB", (6000, 4000), "red")
        extra = Image.new("RGB", (320, 220), "blue")
        fixture = io.BytesIO()
        primary.save(fixture, format="MPO", save_all=True, append_images=[extra])
        del primary, extra
        raw = fixture.getvalue()
        with Image.open(io.BytesIO(raw)) as original:
            assert original.format == "MPO" and original.n_frames == 2

        with app.test_client() as organizer:
            assert organizer.post("/login", json={"password": "local-test-only"}).status_code == 200
            event_id = organizer.post("/events", json={"name": "MPO upload test"}).json["id"]
            route = f"/events/{event_id}/photos"
            result = organizer.post(route, data={"photo": (io.BytesIO(raw), "DSC_5558.JPG")})
            assert result.status_code == 200, result.json
            assert organizer.get(f"/events/{event_id}").json["ready"]
            duplicate = organizer.post(route, data={"photo": (io.BytesIO(raw), "DSC_5558.JPG")})
            assert duplicate.json["duplicate"]

        with db() as connection:
            photo = connection.execute("SELECT id,name FROM photos").fetchone()
            assert photo["name"] == "DSC_5558.JPG"
        with Image.open(DATA / photo["id"]) as saved:
            assert saved.size == (6000, 4000)
        assert (DATA / photo["id"]).read_bytes() == raw, "the stored photo must be the uploaded file, unchanged"
        test_analytics()
        print("MPO regression passed: camera .JPG indexed, original file kept, duplicate skipped", flush=True)


def test_blink_model():
    from PIL import Image as Picture
    from liveness import MODEL, blink_states

    if not MODEL.is_file():
        return
    frame = io.BytesIO()
    Picture.new("RGB", (480, 600), "gray").save(frame, "JPEG")
    assert list(blink_states([frame.getvalue()] * 3)) == ["missing"] * 3
    print("Blink model regression passed", flush=True)


def test_matching():
    import numpy as np
    from app import match_faces

    def unit(*values):
        vector = np.zeros(4, dtype="float32")
        vector[:len(values)] = values
        return vector / np.linalg.norm(vector)

    selfie = unit(1)
    anchor = unit(0.6, 0.8)          # clear match
    side = unit(0.3, 0.9, 0.3)       # weak against the selfie, close to the clear match
    border = unit(0.35, 0, 0.94)     # only a possible match
    stranger = unit(0.1, 0, 0, 1)
    found = match_faces([selfie], [("a", anchor), ("b", side), ("c", border), ("d", stranger), ("a", stranger)])
    assert found == {"a": True, "b": True, "c": False}, found
    assert match_faces([selfie], []) == {}
    print("Matching regression passed", flush=True)


def test_analytics():
    from app import app

    organizer, guest = app.test_client(), app.test_client()
    assert organizer.post("/login", json={"password": "local-test-only"}).status_code == 200
    event_id = organizer.post("/events", json={"name": "=Stats"}).json["id"]
    assert guest.get(f"/events/{event_id}").status_code == 200
    assert guest.get(f"/events/{event_id}").status_code == 200
    organizer.get(f"/events/{event_id}")  # the organizer's own visits are not counted
    register = f"/events/{event_id}/guest"
    assert guest.post(register, json={"name": "=Asha", "phone": "12345", "consent": True}).status_code == 400
    assert guest.post(register, json={"name": "=Asha", "phone": "9876543210"}).status_code == 400
    assert guest.post(register, json={"name": "=Asha", "phone": "+91 98765-43210", "consent": True}).status_code == 200
    assert guest.get(f"/events/{event_id}").json["guest"] == "=Asha"
    report = organizer.get(f"/analytics?event={event_id}&days=7").json
    assert [(g["name"], g["phone"]) for g in report["guests"]] == [("=Asha", "9876543210")], report["guests"]
    assert report["totals"]["visits"] == 3 and report["totals"]["visitors"] == 1, report
    assert len(report["daily"]) == 7 and report["daily"][-1]["visitors"] == 1
    sheet = organizer.get("/analytics.csv").get_data(as_text=True)
    assert "'=Stats" in sheet and "'=Asha" in sheet and "9876543210" in sheet
    # A second person on the same device gets a separate record.
    assert guest.post(register, json={"name": "Ravi", "phone": "9123456780", "consent": True}).status_code == 200
    names = {g["name"] for g in organizer.get(f"/analytics?event={event_id}").json["guests"]}
    assert names == {"=Asha", "Ravi"}, names
    assert guest.get("/analytics").status_code == 403
    print("Analytics regression passed", flush=True)


if __name__ == "__main__":
    test_mpo_upload()
    test_matching()
    test_blink_model()
