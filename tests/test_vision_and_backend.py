"""Tests for Mode B Real Clash Vision Pipeline and FastAPI REST API."""

import cv2
from fastapi.testclient import TestClient
import numpy as np

from backend.main import app
from vision.detector import ClashVisionPipeline


def _make_synthetic_clash_frame() -> np.ndarray:
    """Create a synthetic portrait game screenshot with green turf, river, red/blue HP bars, and purple elixir bar."""
    img = np.zeros((640, 360, 3), dtype=np.uint8)
    # Green turf arena
    img[30:510, 20:340] = (55, 130, 60)
    # Blue river band
    img[255:285, 20:340] = (180, 100, 30)
    # Friendly blue HP bar & Enemy red HP bar
    cv2.rectangle(img, (80, 350), (130, 360), (245, 160, 40), -1)
    cv2.rectangle(img, (210, 150), (260, 160), (40, 40, 240), -1)
    # Purple elixir bar near bottom
    cv2.rectangle(img, (65, 525), (220, 548), (200, 50, 190), -1)
    return img


def test_vision_pipeline_reports_uncertainty_and_overlay():
    pipe = ClashVisionPipeline(checkpoint_path=None)
    assert pipe.AUTO_INPUT_ENABLED is False
    frame = _make_synthetic_clash_frame()
    res = pipe.analyze_frame(frame)

    assert res["recommendation"]["auto_input_enabled"] is False
    assert res["vision"]["arena"]["w"] > 100
    assert res["vision"]["elixir"]["value"] >= 0.0
    assert len(res["uncertainty"]["uncertain_fields"]) > 0
    assert len(res["overlay_png_base64"]) > 100


def test_fastapi_endpoints():
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_cards = client.get("/api/cards")
    assert r_cards.status_code == 200
    assert len(r_cards.json()["cards"]) == 8

    r_start = client.post("/api/battle/start", json={"mode": "baseline", "strategy": "balanced", "seed": 55})
    assert r_start.status_code == 200
    data = r_start.json()
    assert data["active"] is True
    assert "unlocked_pockets" in data

    assert client.post("/api/battle/pause").json()["paused"] is True
    assert client.post("/api/battle/resume").json()["paused"] is False
    assert client.post("/api/battle/speed", json={"speed": 1.5}).json()["speed"] == 1.5

    r_hist = client.get("/api/history")
    assert r_hist.status_code == 200
    r_ana = client.get("/api/analytics")
    assert r_ana.status_code == 200

    r_stop = client.post("/api/battle/stop")
    assert r_stop.status_code == 200

    # Test vision upload endpoint
    frame = _make_synthetic_clash_frame()
    ok, buf = cv2.imencode(".png", frame)
    assert ok
    r_vis = client.post(
        "/api/vision/analyze-upload",
        files={"file": ("frame.png", buf.tobytes(), "image/png")},
    )
    assert r_vis.status_code == 200
    assert r_vis.json()["recommendation"]["auto_input_enabled"] is False
