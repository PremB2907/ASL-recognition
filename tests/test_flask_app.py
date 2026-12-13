import base64
import cv2
import numpy as np
from app import app


def test_flask_status_and_session_isolation():
    client = app.test_client()
    r = client.get("/status")
    assert r.status_code == 200
    data = r.get_json()
    assert data["status"] == "online"
    assert data["recognition_mode"] == "static_24"

    # Invalid / missing frame returns 400
    r_bad = client.post("/process_frame", json={})
    assert r_bad.status_code == 400

    # Valid blank frame for two separate sessions
    blank = np.full((120, 160, 3), 200, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", blank)
    assert ok
    b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    r1 = client.post("/process_frame", json={"frame": b64, "session_id": "sess_1"})
    r2 = client.post("/process_frame", json={"frame": b64, "session_id": "sess_2"})
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r1.get_json()["session_id"] == "sess_1"
    assert r2.get_json()["session_id"] == "sess_2"

