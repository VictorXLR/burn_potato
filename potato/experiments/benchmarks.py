import math
import time

import torch
import torch.nn as nn

from potato.device import device_name, supported_dtypes
from potato.experiments.common import parse_list, timed
from potato.registry import Bool, Choice, Int, Text, experiment


def _dtypes(ctx, spec):
    available = supported_dtypes(ctx.device)
    if spec.strip().lower() in ("all", "auto", ""):
        return available
    picked = {n: available[n] for n in parse_list(spec, str) if n in available}
    return picked or {"fp32": torch.float32}


def matmul_tflops(ctx, n, dtype, iters):
    a = torch.randn(n, n, device=ctx.device, dtype=dtype)
    b = torch.randn(n, n, device=ctx.device, dtype=dtype)
    seconds = timed(ctx, lambda: torch.matmul(a, b), iters)
    return 2.0 * n**3 / seconds / 1e12


@experiment(
    "matmul_bench",
    title="Matmul Benchmark",
    category="Benchmarks",
    tags=["tflops", "precision"],
    params=[
        Text("sizes", "512,1024,2048,4096", suggestions=["256,512,1024", "1024,2048,4096,8192"],
             help="Comma-separated square matrix sizes"),
        Text("dtypes", "all", suggestions=["all", "fp32", "fp16,bf16"],
             help="'all' = every precision this device supports"),
        Int("iters", 10, 1, 200, help="Timed iterations per point"),
    ],
)
def matmul_bench(ctx):
    """Sweep matrix sizes and precisions and chart the achieved TFLOPS.
    Low-precision rows show how much your tensor cores are worth."""
    sizes = parse_list(ctx.params["sizes"])
    dtypes = _dtypes(ctx, ctx.params["dtypes"])
    table = {name: [None] * len(sizes) for name in dtypes}
    total = len(sizes) * len(dtypes)
    done = 0
    for name, dtype in dtypes.items():
        for i, n in enumerate(sizes):
            ctx.check()
            try:
                table[name][i] = round(matmul_tflops(ctx, n, dtype, ctx.params["iters"]), 4)
                ctx.log(f"{name} {n}x{n}: {table[name][i]:.3f} TFLOPS")
            except RuntimeError as exc:  # usually out of memory
                ctx.log(f"{name} {n}x{n} failed: {exc}", level="warn")
            done += 1
            ctx.progress(done / total, f"{name} @ {n}")
            ctx.bars("tflops", sizes, table, title="TFLOPS by matrix size", unit="TFLOPS")
    best = max(((v, n, s) for n, row in table.items() for v, s in zip(row, sizes) if v), default=None)
    if best:
        ctx.stats("summary", {"best TFLOPS": best[0], "precision": best[1], "size": best[2]}, title="Best")
    ctx.result({"tflops": {n: dict(zip(map(str, sizes), row)) for n, row in table.items()},
                "best_tflops": best[0] if best else None})


def bandwidth_tests(ctx, nbytes):
    """Return {test: GB/s} for a buffer of nbytes."""
    numel = nbytes // 4
    src = torch.empty(numel, device=ctx.device).uniform_()
    dst = torch.empty_like(src)
    iters = max(3, min(50, int(2e10 / max(nbytes, 1))))
    results = {
        "device copy": 2 * nbytes / timed(ctx, lambda: dst.copy_(src), iters) / 1e9,
        "fill": nbytes / timed(ctx, lambda: dst.fill_(1.0), iters) / 1e9,
        "reduce": nbytes / timed(ctx, lambda: src.sum(), iters) / 1e9,
    }
    if ctx.device.type == "cuda":
        host = torch.empty(numel, pin_memory=True)
        results["host→device"] = nbytes / timed(ctx, lambda: dst.copy_(host, non_blocking=True), iters) / 1e9
        results["device→host"] = nbytes / timed(ctx, lambda: host.copy_(dst, non_blocking=True), iters) / 1e9
    return results


@experiment(
    "bandwidth",
    title="Memory Bandwidth",
    category="Benchmarks",
    tags=["memory", "pcie"],
    params=[Text("sizes_mb", "1,16,128,512", suggestions=["1,16,128,512", "64,256,1024,4096"],
                 help="Buffer sizes in MB")],
)
def bandwidth(ctx):
    """Copy, fill, reduce and (on CUDA) PCIe transfer bandwidth across buffer sizes.
    Small buffers live in cache, big ones show the real memory bus."""
    sizes = parse_list(ctx.params["sizes_mb"])
    table = {}
    for i, mb in enumerate(sizes):
        ctx.check()
        try:
            for test, gbps in bandwidth_tests(ctx, mb * 2**20).items():
                table.setdefault(test, [None] * len(sizes))[i] = round(gbps, 2)
        except RuntimeError as exc:
            ctx.log(f"{mb} MB failed: {exc}", level="warn")
        ctx.progress((i + 1) / len(sizes), f"{mb} MB")
        ctx.bars("bandwidth", [f"{mb} MB" for mb in sizes], table, title="Bandwidth", unit="GB/s")
    ctx.result({"gbps": {t: dict(zip(map(str, sizes), row)) for t, row in table.items()}})


def make_cnn(width=32, depth=6, classes=10):
    layers, channels = [], 3
    for i in range(depth):
        out = width * 2 ** min(i // 2, 3)
        layers += [nn.Conv2d(channels, out, 3, padding=1, bias=False), nn.BatchNorm2d(out), nn.ReLU(inplace=True)]
        if i % 2 == 1:
            layers.append(nn.MaxPool2d(2))
        channels = out
    layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(channels, classes)]
    return nn.Sequential(*layers)


def cnn_throughput(ctx, model, batch, size, iters, training, amp):
    x = torch.randn(batch, 3, size, size, device=ctx.device)
    y = torch.randint(0, 10, (batch,), device=ctx.device)
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9) if training else None
    autocast = torch.autocast(ctx.device.type, enabled=amp and ctx.device.type in ("cuda", "cpu"),
                              dtype=torch.float16 if ctx.device.type == "cuda" else torch.bfloat16)
    model.train(training)

    def step():
        if training:
            opt.zero_grad(set_to_none=True)
            with autocast:
                loss = nn.functional.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
        else:
            with torch.no_grad(), autocast:
                model(x)

    seconds = timed(ctx, step, iters, warmup=3)
    return batch / seconds, seconds * 1000


@experiment(
    "cnn_bench",
    title="CNN Throughput",
    category="Benchmarks",
    tags=["deep learning", "conv"],
    params=[
        Choice("mode", "inference", ["inference", "training"]),
        Text("batch_sizes", "8,32,128", suggestions=["1,8,32,128", "64,256,512"]),
        Int("image_size", 64, 16, 512, step=16),
        Int("width", 32, 8, 256, step=8, help="Channels in the first conv layer"),
        Int("depth", 6, 2, 16, help="Number of conv blocks"),
        Bool("amp", False, help="Mixed precision autocast"),
        Int("iters", 20, 1, 500),
    ],
)
def cnn_bench(ctx):
    """A configurable VGG-style CNN; measures images/second across batch sizes in
    inference or full training (forward + backward + SGD) mode."""
    p = ctx.params
    model = make_cnn(p["width"], p["depth"]).to(ctx.device)
    if ctx.device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    params_m = sum(t.numel() for t in model.parameters()) / 1e6
    ctx.log(f"model: {params_m:.2f}M parameters, {p['depth']} conv blocks")
    sizes = parse_list(p["batch_sizes"])
    ips, latency = [None] * len(sizes), [None] * len(sizes)
    for i, batch in enumerate(sizes):
        ctx.check()
        try:
            ips[i], latency[i] = cnn_throughput(ctx, model, batch, p["image_size"], p["iters"],
                                                p["mode"] == "training", p["amp"])
            ctx.log(f"batch {batch}: {ips[i]:.0f} img/s, {latency[i]:.2f} ms/step")
        except RuntimeError as exc:
            ctx.log(f"batch {batch} failed: {exc}", level="warn")
        ctx.progress((i + 1) / len(sizes), f"batch {batch}")
        ctx.bars("throughput", sizes, {"img/s": ips}, title=f"{p['mode'].title()} throughput", unit="img/s")
        ctx.bars("latency", sizes, {"ms/step": latency}, title="Latency per step", unit="ms")
    ctx.result({"images_per_s": dict(zip(map(str, sizes), ips)), "ms_per_step": dict(zip(map(str, sizes), latency)),
                "params_millions": params_m})


# Rough reference values for a score of 1000 (a mid-range desktop GPU). Not calibrated:
# the score is for comparing your own runs and machines, not for publishing.
SCORE_REFERENCE = {
    "fp32 TFLOPS": 10.0,
    "low-precision TFLOPS": 40.0,
    "copy GB/s": 300.0,
    "CNN img/s": 20000.0,
    "fractal Gpix-iter/s": 50.0,
}


@experiment(
    "potato_score",
    title="Potato Score",
    category="Benchmarks",
    tags=["suite", "leaderboard"],
    params=[Choice("length", "quick", ["quick", "full"], help="full uses bigger problems for steadier numbers")],
)
def potato_score(ctx):
    """One number to rule them all: a mini suite (matmul, bandwidth, CNN, fractal) folded into a
    geometric-mean score. Results are saved, so the Results tab becomes your personal leaderboard."""
    from potato.experiments.fractals import escape_time, view_grid

    full = ctx.params["length"] == "full"
    n = 4096 if full else 2048
    metrics = {}
    steps = ["fp32 TFLOPS", "low-precision TFLOPS", "copy GB/s", "CNN img/s", "fractal Gpix-iter/s"]

    def publish(done):
        ctx.progress(done / len(steps), steps[min(done, len(steps) - 1)])
        ratios = [metrics.get(k, 0) / SCORE_REFERENCE[k] for k in steps]
        ctx.bars("components", steps, {"× reference": [round(r, 3) if k in metrics else None
                                                       for r, k in zip(ratios, steps)]},
                 title="Score components (1.0 = reference)")

    metrics["fp32 TFLOPS"] = matmul_tflops(ctx, n, torch.float32, 10)
    publish(1)
    ctx.check()
    low = {k: v for k, v in supported_dtypes(ctx.device).items() if k != "fp32"}
    metrics["low-precision TFLOPS"] = max((matmul_tflops(ctx, n, d, 10) for d in low.values()),
                                          default=metrics["fp32 TFLOPS"])
    publish(2)
    ctx.check()
    metrics["copy GB/s"] = bandwidth_tests(ctx, (512 if full else 128) * 2**20)["device copy"]
    publish(3)
    ctx.check()
    model = make_cnn().to(ctx.device)
    metrics["CNN img/s"], _ = cnn_throughput(ctx, model, 128 if full else 32, 64, 10, False, False)
    publish(4)
    ctx.check()
    side, iters = (1024, 512) if full else (512, 256)
    cx, cy = view_grid(ctx.device, side, side, -0.5, 0.0, 1.0, torch.float32)
    seconds = timed(ctx, lambda: escape_time(cx, cy, iters, early_exit=False), 3, warmup=1)
    metrics["fractal Gpix-iter/s"] = side * side * iters / seconds / 1e9
    publish(5)

    ratios = [max(metrics[k], 1e-9) / SCORE_REFERENCE[k] for k in steps]
    score = 1000 * math.exp(sum(math.log(r) for r in ratios) / len(ratios))
    ctx.stats("score", {"Potato Score": round(score), "device": device_name(ctx.device),
                        **{k: round(v, 3) for k, v in metrics.items()}}, title="🥔 Potato Score")
    ctx.log(f"Potato Score: {score:.0f}")
    ctx.result({"score": round(score, 1), "metrics": metrics, "length": ctx.params["length"],
                "timestamp": time.time()})
