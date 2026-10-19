"""Background hardware telemetry: GPU temperature/util/power/memory and CPU load.

Uses NVML (pip install nvidia-ml-py) when present, falls back to nvidia-smi, then to
whatever torch and the OS expose. Every source is optional.
"""

import os
import shutil
import subprocess
import threading
import time

import torch

SYSTEM_RUN = "system"

try:
    import pynvml
except ImportError:  # pragma: no cover - optional dependency
    pynvml = None

try:
    import psutil
except ImportError:  # pragma: no cover - optional dependency
    psutil = None


class _Nvml:
    def __init__(self, index):
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(index)

    def read(self):
        h, out = self.handle, {}
        for name, fn in (
            ("gpu_temp_c", lambda: pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)),
            ("gpu_util", lambda: pynvml.nvmlDeviceGetUtilizationRates(h).gpu),
            ("gpu_power_w", lambda: pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0),
            ("gpu_clock_mhz", lambda: pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)),
            ("gpu_fan", lambda: pynvml.nvmlDeviceGetFanSpeed(h)),
        ):
            try:
                out[name] = float(fn())
            except Exception:
                pass
        try:
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            out["gpu_mem_gb"] = mem.used / 1e9
        except Exception:
            pass
        return out


class _NvidiaSmi:
    FIELDS = ("temperature.gpu", "utilization.gpu", "power.draw", "clocks.sm", "memory.used")
    KEYS = ("gpu_temp_c", "gpu_util", "gpu_power_w", "gpu_clock_mhz", "gpu_mem_gb")

    def __init__(self, index):
        self.cmd = ["nvidia-smi", f"--id={index}", f"--query-gpu={','.join(self.FIELDS)}",
                    "--format=csv,noheader,nounits"]

    def read(self):
        line = subprocess.run(self.cmd, capture_output=True, text=True, timeout=3).stdout.strip()
        out = {}
        for key, raw in zip(self.KEYS, line.split(",")):
            try:
                out[key] = float(raw)
            except ValueError:
                continue
        if "gpu_mem_gb" in out:
            out["gpu_mem_gb"] /= 1024.0
        return out


def _gpu_source(device):
    if device.type != "cuda":
        return None
    index = device.index or 0
    if pynvml is not None:
        try:
            return _Nvml(index)
        except Exception:
            pass
    if shutil.which("nvidia-smi"):
        return _NvidiaSmi(index)
    return None


def sample_cpu():
    out = {}
    if psutil is not None:
        out["cpu_util"] = psutil.cpu_percent(interval=None)
        out["ram_gb"] = psutil.virtual_memory().used / 1e9
    elif hasattr(os, "getloadavg"):
        out["cpu_load"] = os.getloadavg()[0]
    return out


class MetricsSampler(threading.Thread):
    def __init__(self, hub, device, interval=1.0):
        super().__init__(name="metrics", daemon=True)
        self.hub = hub
        self.device = device
        self.interval = interval
        self.latest = {}
        self._stop = threading.Event()
        self._source = _gpu_source(device)

    def stop(self):
        self._stop.set()

    def sample(self):
        values = sample_cpu()
        if self._source is not None:
            try:
                values.update(self._source.read())
            except Exception:
                self._source = None
        if self.device.type == "cuda":
            values["torch_alloc_gb"] = torch.cuda.memory_allocated(self.device) / 1e9
        elif self.device.type == "mps":
            try:
                values["torch_alloc_gb"] = torch.mps.current_allocated_memory() / 1e9
            except Exception:
                pass
        return values

    def run(self):
        t0 = time.time()
        while not self._stop.is_set():
            values = self.sample()
            if values:
                self.latest = values
                self.hub.publish(SYSTEM_RUN, "series", "telemetry",
                                 points=[[round(time.time() - t0, 1), values]], title="Telemetry")
            self._stop.wait(self.interval)
