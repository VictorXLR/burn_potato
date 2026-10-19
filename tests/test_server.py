import json
import time

import pytest
import torch
from fastapi.testclient import TestClient

from potato.hub import Hub
from potato.imaging import encode_png, to_rgb
from potato.server import create_app


@pytest.fixture()
def client(tmp_path):
    app = create_app(torch.device("cpu"), results_dir=tmp_path)
    with TestClient(app) as c:
        yield c


def wait_for(fn, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = fn()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("condition not met in time")


def test_info_lists_experiments(client):
    info = client.get("/api/info").json()
    names = {e["name"] for e in info["experiments"]}
    assert {"burn", "mandelbrot", "evolve_cooperation", "potato_score"} <= names
    assert info["device"]["type"] == "cpu"
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_run_lifecycle(client):
    run = client.post("/api/runs", json={"experiment": "life", "params": {"size": 32}}).json()
    rid = run["id"]
    wait_for(lambda: client.get("/api/runs").json()[0]["status"] == "running")
    assert client.patch(f"/api/runs/{rid}/params", json={"rule": "B36/S23"}).status_code == 200
    assert client.patch(f"/api/runs/{rid}/params", json={"size": 99}).status_code == 400
    assert client.post(f"/api/runs/{rid}/events", json={"type": "click", "x": 0.5, "y": 0.5}).json()["ok"]
    client.post(f"/api/runs/{rid}/stop")
    wait_for(lambda: client.get("/api/runs").json()[0]["status"] == "stopped")
    assert client.delete(f"/api/runs/{rid}").status_code == 200
    assert client.get("/api/runs").json() == []


def test_bad_requests(client):
    assert client.post("/api/runs", json={"experiment": "nope"}).status_code == 404
    assert client.post("/api/runs", json={"experiment": "life", "params": {"bogus": 1}}).status_code == 400
    assert client.post("/api/runs/missing/stop").status_code == 404


def test_websocket_streams_and_focus_filters_images(client):
    rid = client.post("/api/runs", json={"experiment": "life", "params": {"size": 32}}).json()["id"]
    with client.websocket_connect("/ws") as ws:
        hello = json.loads(ws.receive_text())
        assert hello["t"] == "hello" and hello["info"]["experiments"]
        assert json.loads(ws.receive_text())["t"] == "snapshot"
        kinds = set()
        for _ in range(40):
            msg = json.loads(ws.receive_text())
            if msg["t"] == "batch":
                kinds |= {(i["run"], i["kind"]) for i in msg["items"]}
            if (rid, "series") in kinds:
                break
        assert (rid, "image") not in kinds, "images must only stream to viewers focused on the run"
        ws.send_text(json.dumps({"t": "focus", "runs": [rid]}))
        for _ in range(60):
            msg = json.loads(ws.receive_text())
            if msg["t"] == "batch" and any(i["kind"] == "image" and i["run"] == rid for i in msg["items"]):
                break
        else:
            pytest.fail("focused viewer never received an image")
    client.post(f"/api/runs/{rid}/stop")


def test_ingest_from_external_process(client):
    body = {"run": "trainer", "title": "My training script", "events": [
        {"kind": "series", "key": "loss", "values": {"train": 0.5}, "step": 1},
        {"kind": "stats", "key": "info", "values": {"epoch": 1}},
        {"kind": "log", "text": "hello"},
    ]}
    assert client.post("/api/ingest", json=body).json()["run"] == "trainer"
    runs = client.get("/api/runs").json()
    assert runs[0]["status"] == "external" and runs[0]["title"] == "My training script"
    bad = client.post("/api/ingest", json={"run": "x", "events": [{"kind": "nonsense"}]})
    assert bad.status_code == 400


def test_benchmark_result_is_saved(client):
    client.post("/api/runs", json={"experiment": "bandwidth", "params": {"sizes_mb": "1"}})
    results = wait_for(lambda: client.get("/api/results").json(), timeout=60)
    assert results[0]["experiment"] == "bandwidth" and "gbps" in results[0]["result"]


def test_hub_coalesces_frames_and_keeps_series():
    hub = Hub()
    for i in range(5):
        hub.publish("r", "image", "frame", src=f"img{i}")
        hub.publish("r", "series", "s", points=[[i, {"v": i}]], title="s")
    items = {i["kind"]: i for i in hub.drain()}
    assert items["image"]["src"] == "img4"
    assert [p[0] for p in items["series"]["points"]] == [0, 1, 2, 3, 4]
    assert hub.drain() == []
    snap = {i["kind"]: i for i in hub.snapshot()}
    assert len(snap["series"]["points"]) == 5


def test_png_encoder_roundtrip_header():
    rgb = to_rgb(torch.rand(40, 60), cmap="viridis", max_side=30)
    assert rgb.shape == (20, 30, 3)
    png = encode_png(rgb)
    assert png.startswith(b"\x89PNG") and png.endswith(b"IEND\xaeB`\x82")
