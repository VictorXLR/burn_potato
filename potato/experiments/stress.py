import time

import torch

from potato.experiments.common import DTYPE_NAMES, pick_dtype
from potato.registry import Choice, Int, experiment


@experiment(
    "burn",
    title="Burn the Potato",
    category="Stress",
    tags=["heat", "matmul", "classic"],
    params=[
        Choice("mode", "matmul", ["matmul", "memory", "mixed"], live=True,
               help="matmul heats the ALUs, memory hammers VRAM bandwidth, mixed alternates"),
        Int("size", 4096, 256, 16384, step=256, help="Matrix side length (matmul mode)"),
        Choice("dtype", "fp32", DTYPE_NAMES, help="Lower precision usually means tensor cores and more heat"),
        Int("memory_mb", 512, 16, 16384, step=16, help="Buffer size for memory mode"),
        Int("duty", 100, 5, 100, step=5, live=True,
            help="Percent of time spent working; dial down to hold a temperature"),
    ],
)
def burn(ctx):
    """The original potato warmer, upgraded: sustained load with a live duty-cycle knob,
    live throughput readout and three load profiles. Watch the telemetry sidebar climb."""
    p = ctx.params
    dtype = pick_dtype(ctx, p["dtype"])
    n = p["size"]
    a = torch.randn(n, n, device=ctx.device, dtype=dtype)
    b = torch.randn(n, n, device=ctx.device, dtype=dtype)
    buf = None  # allocated on first use, since mode can switch live
    ctx.log(f"burning {n}x{n} {p['dtype']} matmuls")

    t0 = time.perf_counter()
    batch = {"matmul": 1, "memory": 1}
    total = {"flops": 0.0, "bytes": 0.0, "busy": 0.0}
    peak = {"TFLOPS": 0.0, "GB/s": 0.0}
    phase = 0
    while not ctx.stopped:
        mode = p["mode"]
        if mode == "mixed":
            mode = ("matmul", "memory")[phase % 2]
            phase += 1
        if mode == "memory" and buf is None:
            buf = torch.empty(p["memory_mb"] * 2**20 // 4, device=ctx.device).uniform_()
            ctx.log(f"allocated a {p['memory_mb']} MB buffer for memory mode")
        reps = batch[mode]
        start = time.perf_counter()
        for _ in range(reps):
            if mode == "matmul":
                torch.matmul(a, b)
            else:
                buf.mul_(0.999).add_(0.001)
        ctx.sync()
        busy = max(time.perf_counter() - start, 1e-9)
        # Size the next burst to ~0.2s: responsive to stop/duty changes, negligible launch overhead.
        batch[mode] = max(1, min(4096, int(reps * 0.2 / busy)))
        total["busy"] += busy

        if mode == "matmul":
            work = 2.0 * n**3 * reps
            total["flops"] += work
            point = {"TFLOPS": work / busy / 1e12}
        else:
            work = 2.0 * buf.numel() * buf.element_size() * reps  # read + write
            total["bytes"] += work
            point = {"GB/s": work / busy / 1e9}
        for k, v in point.items():
            peak[k] = max(peak[k], v)
        ctx.series(f"{mode} throughput", point, step=round(time.perf_counter() - t0, 2))

        if ctx.every(1.0):
            elapsed = time.perf_counter() - t0
            ctx.stats("burn", {
                "elapsed": f"{elapsed:.0f} s",
                "busy": f"{100 * total['busy'] / elapsed:.0f} %",
                "peak TFLOPS": round(peak["TFLOPS"], 3),
                "peak GB/s": round(peak["GB/s"], 1),
                "total PFLOP": round(total["flops"] / 1e15, 4),
                "total TB moved": round(total["bytes"] / 1e12, 4),
            }, title="Burn stats")
        duty = p["duty"]
        if duty < 100 and ctx.sleep(busy * (100 - duty) / duty):
            break
    ctx.result({"peak_tflops": peak["TFLOPS"], "peak_gbps": peak["GB/s"],
                "seconds": time.perf_counter() - t0, "dtype": p["dtype"], "size": n})
