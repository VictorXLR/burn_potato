"""Helpers shared by the built-in experiments (no experiments are registered here)."""

import time

import torch
import torch.nn.functional as F

from potato.device import supported_dtypes

DTYPE_NAMES = ["fp32", "fp16", "bf16"]


def pick_dtype(ctx, name):
    """Map a dtype name to a torch dtype, falling back to fp32 where unsupported."""
    available = supported_dtypes(ctx.device)
    if name not in available:
        ctx.log(f"{name} isn't supported on {ctx.device.type}; using fp32", level="warn")
        return torch.float32
    return available[name]


def parse_list(text, cast=int):
    return [cast(x) for x in str(text).replace(";", ",").split(",") if x.strip()]


def timed(ctx, fn, iters, warmup=2):
    """Mean wall time of fn() over iters calls, with device syncs around the timed region."""
    for _ in range(warmup):
        fn()
    ctx.sync()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    ctx.sync()
    return (time.perf_counter() - start) / iters


def neighbours(grid, kernel):
    """3x3 convolution with toroidal wrap-around; grid is HxW float."""
    padded = F.pad(grid[None, None], (1, 1, 1, 1), mode="circular")
    return F.conv2d(padded, kernel[None, None])[0, 0]


def to_pixel(event, width, height):
    """Dashboard pointer events carry normalized x/y in [0,1]; convert to integer pixels."""
    x = min(width - 1, max(0, int(event.get("x", 0.5) * width)))
    y = min(height - 1, max(0, int(event.get("y", 0.5) * height)))
    return x, y
