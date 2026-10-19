"""FastAPI dashboard server: REST for commands, one WebSocket per viewer for streaming.

Scaling choices:
  * a single broadcaster drains the hub ~30x/s and serializes each item once;
  * heavy items (images) only go to viewers focused on that run;
  * each viewer has a small bounded queue: a slow viewer is resynced from the snapshot
    instead of slowing everyone else down or growing memory without bound.
"""

import asyncio
import contextlib
import json
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from potato import __version__, registry
from potato.device import device_info
from potato.hub import Hub
from potato.metrics import SYSTEM_RUN, MetricsSampler
from potato.runner import Runner, list_results

WEB_DIR = Path(__file__).parent / "web"
HEAVY_KINDS = {"image"}


class Viewer:
    def __init__(self, ws):
        self.ws = ws
        self.focus = set()
        self.queue = asyncio.Queue(maxsize=6)
        self.dropped = 0

    def wants(self, item):
        return item["kind"] not in HEAVY_KINDS or item["run"] in self.focus or item["run"] == SYSTEM_RUN

    def offer(self, text, resync):
        if self.queue.full():
            # Falling behind: throw away the backlog and send one consistent snapshot instead.
            while not self.queue.empty():
                self.queue.get_nowait()
            self.dropped += 1
            text = resync(self)
        self.queue.put_nowait(text)


def _batch(items, kind="batch"):
    return '{"t":"%s","items":[' % kind + ",".join(items) + "]}"


def create_app(device, results_dir="results", fps=30, max_concurrent=8, max_fps=24, max_side=720):
    registry.discover()
    hub = Hub()
    runner = Runner(hub, device, results_dir=results_dir, max_concurrent=max_concurrent,
                    max_fps=max_fps, max_side=max_side)
    sampler = MetricsSampler(hub, device)
    viewers = set()
    info = {
        "version": __version__,
        "device": device_info(device),
        "experiments": [],
        "load_errors": registry.LOAD_ERRORS,
    }

    def experiments_json():
        return [e.to_json() for e in sorted(registry.REGISTRY.values(), key=lambda e: (e.category, e.title))]

    def snapshot_text(viewer):
        items = [json.dumps(i, separators=(",", ":")) for i in hub.snapshot() if viewer.wants(i)]
        return _batch(items, "snapshot")

    async def broadcaster():
        runs_seen = -1
        while True:
            await asyncio.sleep(1.0 / fps)
            if not viewers:
                hub.drain()
                continue
            items = hub.drain()
            if runs_seen != hub.runs_version:
                runs_seen = hub.runs_version
                runs_text = json.dumps({"t": "runs", "runs": runner.list()}, separators=(",", ":"))
                for viewer in list(viewers):
                    viewer.offer(runs_text, snapshot_text)
            if not items:
                continue
            encoded = [(item, json.dumps(item, separators=(",", ":"))) for item in items]
            for viewer in list(viewers):
                chosen = [text for item, text in encoded if viewer.wants(item)]
                if chosen:
                    viewer.offer(_batch(chosen), snapshot_text)

    @contextlib.asynccontextmanager
    async def lifespan(app):
        sampler.start()
        task = asyncio.create_task(broadcaster())
        yield
        task.cancel()
        sampler.stop()
        runner.stop_all()

    app = FastAPI(title="GPU Potato", version=__version__, lifespan=lifespan)
    app.state.runner = runner
    app.state.hub = hub
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/")
    def index():
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/api/info")
    def get_info():
        return {**info, "experiments": experiments_json(), "telemetry": sampler.latest}

    @app.post("/api/reload")
    def reload_plugins():
        """Re-scan plugin directories so new experiment files show up without a restart."""
        registry.LOAD_ERRORS.clear()
        for directory in registry._plugin_dirs():
            for path in sorted(directory.glob("*.py")):
                if not path.name.startswith("_"):
                    registry._load_file(path)
        return {"experiments": experiments_json(), "load_errors": registry.LOAD_ERRORS}

    @app.get("/api/runs")
    def get_runs():
        return runner.list()

    @app.post("/api/runs")
    def start_run(body: dict):
        try:
            run = runner.start(body.get("experiment", ""), body.get("params") or {})
        except KeyError as exc:
            raise HTTPException(404, str(exc))
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(400, str(exc))
        return run.to_json()

    def _run_or_404(run_id):
        try:
            return runner.get(run_id)
        except KeyError:
            raise HTTPException(404, f"no run {run_id}")

    @app.post("/api/runs/{run_id}/stop")
    def stop_run(run_id: str):
        _run_or_404(run_id)
        return runner.stop(run_id).to_json()

    @app.delete("/api/runs/{run_id}")
    def delete_run(run_id: str):
        _run_or_404(run_id)
        runner.remove(run_id)
        return {"ok": True}

    @app.patch("/api/runs/{run_id}/params")
    def patch_params(run_id: str, body: dict):
        _run_or_404(run_id)
        try:
            return runner.update_params(run_id, body).to_json()
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/runs/{run_id}/events")
    def post_event(run_id: str, body: dict):
        _run_or_404(run_id)
        runner.send_event(run_id, body)
        return {"ok": True}

    @app.get("/api/results")
    def get_results(limit: int = 200):
        return list_results(results_dir, limit)

    @app.post("/api/ingest")
    def ingest(body: dict):
        """Stream from any process or language. Body:
        {"run": "my-script", "title": "...", "events": [
            {"kind": "series", "key": "loss", "values": {"train": 0.3}, "step": 12},
            {"kind": "stats", "key": "info", "values": {...}},
            {"kind": "bars", "key": "b", "labels": [...], "series": {"name": [...]}},
            {"kind": "log", "text": "hello"}]}"""
        run_id = str(body.get("run") or "external")
        run = runner.external(run_id, body.get("title"))
        for ev in body.get("events", []):
            kind = ev.get("kind")
            key = str(ev.get("key", kind))
            if kind == "series":
                step = ev.get("step", time.time())
                hub.publish(run.id, "series", key, points=[[step, ev.get("values", {})]], title=ev.get("title", key))
            elif kind == "stats":
                hub.publish(run.id, "stats", key, values=ev.get("values", {}), title=ev.get("title", key))
            elif kind == "bars":
                hub.publish(run.id, "bars", key, labels=ev.get("labels", []), series=ev.get("series", {}),
                            title=ev.get("title", key), unit=ev.get("unit"))
            elif kind == "image" and str(ev.get("src", "")).startswith("data:image/"):
                hub.publish(run.id, "image", key, src=ev["src"], title=ev.get("title", key),
                            caption=ev.get("caption"), interactive=None)
            elif kind == "log":
                hub.log(run.id, str(ev.get("text", "")), ev.get("level", "info"))
            else:
                raise HTTPException(400, f"unsupported event kind {kind!r}")
        return {"ok": True, "run": run.id}

    @app.websocket("/ws")
    async def websocket(ws: WebSocket):
        await ws.accept()
        viewer = Viewer(ws)
        viewers.add(viewer)
        hub.touch_runs()

        async def sender():
            while True:
                await ws.send_text(await viewer.queue.get())

        async def receiver():
            while True:
                msg = json.loads(await ws.receive_text())
                if msg.get("t") == "focus":
                    new = set(msg.get("runs", [])) - viewer.focus
                    viewer.focus = set(msg.get("runs", []))
                    if new:
                        items = [json.dumps(i, separators=(",", ":")) for i in hub.snapshot(new)
                                 if i["kind"] in HEAVY_KINDS]
                        if items:
                            viewer.offer(_batch(items), snapshot_text)

        try:
            await ws.send_text(json.dumps({"t": "hello", "info": {**info, "experiments": experiments_json()},
                                           "runs": runner.list()}))
            await ws.send_text(snapshot_text(viewer))
            done, pending = await asyncio.wait([asyncio.create_task(sender()), asyncio.create_task(receiver())],
                                               return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            for task in done:
                task.exception()  # a disconnect is the normal way out; mark it retrieved
        except (WebSocketDisconnect, RuntimeError, ValueError):
            pass
        finally:
            viewers.discard(viewer)

    return app


def serve(device, host="127.0.0.1", port=8050, results_dir="results", open_browser=False, **kwargs):
    import uvicorn

    app = create_app(device, results_dir=results_dir, **kwargs)
    url = f"http://{'localhost' if host in ('0.0.0.0', '127.0.0.1') else host}:{port}"
    print(f"🥔 GPU Potato dashboard on {url}  (device: {device_info(device)['name']})")
    if open_browser:
        import threading
        import webbrowser

        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    uvicorn.run(app, host=host, port=port, log_level="warning", ws_max_size=16 * 2**20)
