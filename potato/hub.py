"""Thread-safe publish/subscribe hub between experiment threads and viewers.

Experiments publish as fast as they like; viewers drain at their own pace.
Images, bars, stats and progress are *latest-wins* (intermediate frames are
coalesced away), while series points and log lines accumulate. The hub also keeps
a bounded snapshot per run so a viewer that connects late, or falls behind and
gets resynced, sees the full picture.
"""

import threading
import time
from collections import deque

ACCUMULATING = ("series", "log")


class Hub:
    def __init__(self, series_history=1500, log_history=400, max_pending_points=600):
        self._lock = threading.Lock()
        self._pending = {}
        self._snapshot = {}
        self._series_history = series_history
        self._log_history = log_history
        self._max_pending_points = max_pending_points
        self._runs_version = 0
        self._forgotten = set()

    def publish(self, run, kind, key, **data):
        slot = (run, kind, key)
        with self._lock:
            if run in self._forgotten:
                return  # a removed run still winding down
            snap = self._snapshot.setdefault(run, {})
            if kind in ACCUMULATING:
                field = "points" if kind == "series" else "lines"
                entries = data.pop(field)
                pending = self._pending.get(slot)
                if pending is None:
                    pending = self._pending[slot] = {"run": run, "kind": kind, "key": key, field: []}
                pending.update(data)
                pending[field].extend(entries)
                if len(pending[field]) > self._max_pending_points:
                    # A viewer can't use thousands of points per frame: thin, keeping the newest.
                    if kind == "series":
                        pending[field] = pending[field][::2]
                    else:
                        pending[field] = pending[field][-self._max_pending_points:]
                held = snap.get((kind, key))
                if held is None:
                    limit = self._series_history if kind == "series" else self._log_history
                    held = snap[(kind, key)] = {"run": run, "kind": kind, "key": key, field: deque(maxlen=limit)}
                held.update(data)
                held[field].extend(entries)
            else:
                item = {"run": run, "kind": kind, "key": key, **data}
                self._pending[slot] = item
                snap[(kind, key)] = item

    def log(self, run, text, level="info"):
        self.publish(run, "log", "log", lines=[[round(time.time(), 3), level, text]])

    def drain(self):
        """Pop everything published since the last drain."""
        with self._lock:
            items = list(self._pending.values())
            self._pending = {}
        return items

    def snapshot(self, runs=None):
        with self._lock:
            out = []
            for run, slots in self._snapshot.items():
                if runs is not None and run not in runs:
                    continue
                for item in slots.values():
                    item = dict(item)
                    for field in ("points", "lines"):
                        if field in item:
                            item[field] = list(item[field])
                    out.append(item)
            return out

    def forget(self, run):
        with self._lock:
            self._forgotten.add(run)
            self._snapshot.pop(run, None)
            for slot in [s for s in self._pending if s[0] == run]:
                del self._pending[slot]

    def touch_runs(self):
        with self._lock:
            self._runs_version += 1

    @property
    def runs_version(self):
        return self._runs_version
