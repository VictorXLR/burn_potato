"""Runs experiments in background threads and hands them a RunContext."""

import json
import os
import queue
import threading
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path

import torch

from potato import imaging, registry
from potato.device import device_info, synchronize


class StopRun(Exception):
    """Raised by ctx.check() to unwind an experiment that was asked to stop."""


class RunContext:
    """Everything an experiment needs: device, live params, outputs and interaction events."""

    def __init__(self, run, device, hub, max_fps=24, max_side=720):
        self._run = run
        self._hub = hub
        self.device = device
        self.params = run.params
        self.max_fps = max_fps
        self.max_side = max_side
        self._last_frame = {}
        self._last_every = {}
        self._series_step = {}
        self._seen_versions = {}

    # -- lifecycle -------------------------------------------------------
    @property
    def stopped(self):
        return self._run.stop_event.is_set()

    def check(self):
        if self.stopped:
            raise StopRun()

    def sleep(self, seconds):
        """Interruptible sleep; returns True if the run was stopped meanwhile."""
        return self._run.stop_event.wait(seconds)

    def sync(self):
        synchronize(self.device)

    def every(self, seconds, tag="default"):
        """True at most once per `seconds` for a given tag: cheap rate limiting."""
        now = time.perf_counter()
        if now - self._last_every.get(tag, 0.0) >= seconds:
            self._last_every[tag] = now
            return True
        return False

    # -- interaction -----------------------------------------------------
    def events(self):
        """Drain pointer/keyboard events sent from the dashboard (clicks, wheel, drags)."""
        out = []
        while True:
            try:
                out.append(self._run.events.get_nowait())
            except queue.Empty:
                return out

    def changed(self, *names):
        """True if any of the named params changed since the last call with the same names."""
        versions = tuple(self._run.param_versions.get(n, 0) for n in names)
        previous = self._seen_versions.get(names)
        self._seen_versions[names] = versions
        return previous is not None and previous != versions

    def set_param(self, name, value):
        """Update a param from inside the experiment (e.g. after a click-zoom) and tell viewers."""
        self._run.set_params({name: value}, origin="experiment")
        self._hub.touch_runs()

    # -- outputs ---------------------------------------------------------
    def log(self, text, level="info"):
        self._hub.log(self._run.id, str(text), level)

    def series(self, key, values, step=None, title=None, unit=None):
        """Append one point per named value to a line chart."""
        if step is None:
            step = self._series_step.get(key, 0) + 1
        self._series_step[key] = step
        clean = {k: float(v) for k, v in values.items()}
        self._hub.publish(self._run.id, "series", key, points=[[step, clean]], title=title or key, unit=unit)

    def image(self, key, data, cmap="magma", vmin=None, vmax=None, title=None, caption=None,
              interactive=None, fps=None, max_side=None, force=False):
        """Publish a frame (HxW scalar field or HxWx3 RGB). Frames beyond the fps budget are skipped
        before any GPU->CPU copy, so call this every step without worrying about cost.
        `data` may also be a zero-arg callable that is only evaluated when a frame is due.
        Returns True if a frame was published."""
        now = time.perf_counter()
        budget = 1.0 / (fps or self.max_fps)
        if not force and now - self._last_frame.get(key, 0.0) < budget:
            return False
        self._last_frame[key] = now
        if callable(data):
            data = data()
        rgb = imaging.to_rgb(data, cmap=cmap, vmin=vmin, vmax=vmax, max_side=max_side or self.max_side)
        self._hub.publish(
            self._run.id, "image", key,
            src=imaging.png_data_url(rgb), w=int(rgb.shape[1]), h=int(rgb.shape[0]),
            title=title or key, caption=caption, interactive=interactive,
        )
        return True

    def bars(self, key, labels, values, title=None, unit=None):
        """Bar chart. `values` is a list (one series) or {series_name: list} for grouped bars."""
        if not isinstance(values, dict):
            values = {title or key: values}
        series = {k: [float(x) if x is not None else None for x in v] for k, v in values.items()}
        self._hub.publish(self._run.id, "bars", key, labels=[str(x) for x in labels], series=series,
                          title=title or key, unit=unit)

    def stats(self, key, values, title=None):
        self._hub.publish(self._run.id, "stats", key, values=_jsonable(values), title=title or key)

    def progress(self, fraction, label=None):
        self._run.progress = max(0.0, min(1.0, float(fraction)))
        self._hub.publish(self._run.id, "progress", "progress", value=self._run.progress, label=label)

    def result(self, data):
        """Record a summary that is saved to the results directory when the run ends."""
        self._run.result.update(_jsonable(data))


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        return obj.item() if obj.numel() == 1 else obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    return obj


class Run:
    def __init__(self, experiment, params, run_id=None, external=False):
        self.id = run_id or uuid.uuid4().hex[:8]
        self.experiment = experiment
        self.params = params
        self.param_versions = {}
        self.status = "external" if external else "queued"
        self.created = time.time()
        self.started = None
        self.ended = None
        self.error = None
        self.progress = None
        self.result = {}
        self.result_file = None
        self.stop_event = threading.Event()
        self.events = queue.Queue(maxsize=256)
        self.thread = None
        self._lock = threading.Lock()

    def set_params(self, changes, origin="user"):
        with self._lock:
            for name, value in changes.items():
                if self.params.get(name) != value:
                    self.params[name] = value
                    self.param_versions[name] = self.param_versions.get(name, 0) + 1

    def to_json(self):
        exp = self.experiment
        return {
            "id": self.id,
            "experiment": exp.name if exp else None,
            "title": exp.title if exp else self.id,
            "status": self.status,
            "params": self.params,
            "created": self.created,
            "started": self.started,
            "ended": self.ended,
            "error": self.error,
            "progress": self.progress,
            "result": self.result,
            "result_file": self.result_file,
        }


class Runner:
    def __init__(self, hub, device, results_dir="results", max_concurrent=8, keep_finished=24,
                 max_fps=24, max_side=720):
        self.hub = hub
        self.device = device
        self.results_dir = Path(results_dir)
        self.max_concurrent = max_concurrent
        self.keep_finished = keep_finished
        self.max_fps = max_fps
        self.max_side = max_side
        self._runs = {}
        self._lock = threading.Lock()

    # -- queries ---------------------------------------------------------
    def get(self, run_id):
        run = self._runs.get(run_id)
        if run is None:
            raise KeyError(run_id)
        return run

    def list(self):
        with self._lock:
            return [r.to_json() for r in sorted(self._runs.values(), key=lambda r: r.created)]

    def active(self):
        return [r for r in self._runs.values() if r.status in ("queued", "running")]

    # -- commands --------------------------------------------------------
    def start(self, name, overrides=None):
        exp = registry.get(name)
        params = exp.resolve_params(overrides)
        if len(self.active()) >= self.max_concurrent:
            raise RuntimeError(f"already running {self.max_concurrent} experiments; stop one first")
        run = Run(exp, params)
        with self._lock:
            self._runs[run.id] = run
            self._prune()
        run.thread = threading.Thread(target=self._execute, args=(run,), name=f"run-{name}-{run.id}", daemon=True)
        run.thread.start()
        self.hub.touch_runs()
        return run

    def external(self, run_id, title=None):
        """Register (or fetch) a run fed by an outside process through the ingest API."""
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                exp = registry.Experiment(run_id, None, title or run_id, "Streamed from an external process",
                                          "External", source="ingest")
                run = self._runs[run_id] = Run(exp, {}, run_id=run_id, external=True)
                run.started = time.time()
                self._prune()
                self.hub.touch_runs()
        return run

    def stop(self, run_id):
        run = self.get(run_id)
        run.stop_event.set()
        if run.status == "external":
            run.status = "finished"
            run.ended = time.time()
        self.hub.touch_runs()
        return run

    def remove(self, run_id):
        run = self.get(run_id)
        run.stop_event.set()
        with self._lock:
            self._runs.pop(run_id, None)
        self.hub.forget(run_id)
        self.hub.touch_runs()

    def update_params(self, run_id, changes):
        run = self.get(run_id)
        specs = {p.name: p for p in run.experiment.params}
        clean = {}
        for name, value in changes.items():
            spec = specs.get(name)
            if spec is None:
                raise ValueError(f"unknown parameter {name!r}")
            if not spec.live and run.status == "running":
                raise ValueError(f"{name!r} can't be changed while running; relaunch instead")
            clean[name] = spec.coerce(value)
        run.set_params(clean)
        self.hub.touch_runs()
        return run

    def send_event(self, run_id, event):
        run = self.get(run_id)
        try:
            run.events.put_nowait(event)
        except queue.Full:
            pass  # the experiment is busy; dropping input beats unbounded latency

    def stop_all(self, timeout=5.0):
        for run in list(self._runs.values()):
            run.stop_event.set()
        deadline = time.time() + timeout
        for run in list(self._runs.values()):
            if run.thread is not None:
                run.thread.join(max(0.0, deadline - time.time()))

    # -- internals -------------------------------------------------------
    def _prune(self):
        finished = [r for r in self._runs.values() if r.status not in ("queued", "running", "external")]
        finished.sort(key=lambda r: r.created)
        for run in finished[: max(0, len(finished) - self.keep_finished)]:
            self._runs.pop(run.id, None)
            self.hub.forget(run.id)

    def _execute(self, run):
        ctx = RunContext(run, self.device, self.hub, max_fps=self.max_fps, max_side=self.max_side)
        run.status = "running"
        run.started = time.time()
        self.hub.touch_runs()
        ctx.log(f"▶ {run.experiment.title} on {self.device} with {run.params}")
        try:
            run.experiment.fn(ctx)
            run.status = "stopped" if run.stop_event.is_set() else "finished"
        except StopRun:
            run.status = "stopped"
        except Exception as exc:
            run.status = "error"
            run.error = f"{type(exc).__name__}: {exc}"
            ctx.log(traceback.format_exc(), level="error")
        finally:
            run.ended = time.time()
            if run.result:
                self._save_result(run)
            ctx.log(f"■ {run.status} after {run.ended - run.started:.1f}s")
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            self.hub.touch_runs()

    def _save_result(self, run):
        try:
            self.results_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.fromtimestamp(run.started).strftime("%Y%m%d_%H%M%S")
            path = self.results_dir / f"{stamp}_{run.experiment.name}_{run.id}.json"
            record = {
                "experiment": run.experiment.name,
                "title": run.experiment.title,
                "run_id": run.id,
                "status": run.status,
                "started": run.started,
                "duration_s": round(run.ended - run.started, 3),
                "params": run.params,
                "device": device_info(self.device),
                "host": os.uname().nodename if hasattr(os, "uname") else None,
                "result": run.result,
            }
            path.write_text(json.dumps(record, indent=2))
            run.result_file = path.name
        except Exception as exc:
            self.hub.log(run.id, f"could not save result: {exc}", level="warn")


def list_results(results_dir="results", limit=200):
    directory = Path(results_dir)
    if not directory.is_dir():
        return []
    records = []
    for path in sorted(directory.glob("*.json"), reverse=True)[:limit]:
        try:
            record = json.loads(path.read_text())
            record["file"] = path.name
            records.append(record)
        except (OSError, ValueError):
            continue
    return records
