"""Example plugin: copy this file, rename the experiment, and make it yours.

Any *.py file in ./plugins (or a directory listed in $POTATO_PLUGINS) is loaded at startup;
use "Reload plugins" in the dashboard to pick up edits without restarting the server.
"""

import math
import time

import torch

from potato.registry import Bool, Choice, Float, Int, experiment


@experiment(
    "plasma",
    title="Plasma (example plugin)",
    category="Plugins",
    tags=["example", "template"],
    params=[
        Int("size", 512, 64, 2048, step=64, help="Not live: read once at start"),
        Float("speed", 1.0, 0.0, 5.0, step=0.1, live=True, help="Live: read every frame"),
        Float("scale", 8.0, 1.0, 40.0, step=0.5, live=True),
        Choice("cmap", "plasma", ["plasma", "viridis", "magma", "turbo", "cosmic"], live=True),
        Bool("ripples", True, live=True),
    ],
)
def plasma(ctx):
    """Classic demoscene plasma built from summed sine waves. Click the image to drop a ripple
    source. Read the source in plugins/plasma.py: it shows every part of the experiment API."""
    size = ctx.params["size"]
    y, x = torch.meshgrid(torch.linspace(0, 1, size, device=ctx.device),
                          torch.linspace(0, 1, size, device=ctx.device), indexing="ij")
    sources = [(0.5, 0.5)]
    start = time.perf_counter()
    frames = 0
    while not ctx.stopped:                      # ctx.stopped flips when the user presses Stop
        p = ctx.params                          # live params can change between iterations
        for ev in ctx.events():                 # clicks/drags/wheel from the dashboard image
            if ev["type"] == "click":
                sources = (sources + [(ev["x"], ev["y"])])[-6:]
        t = (time.perf_counter() - start) * p["speed"]
        k = p["scale"]
        field = torch.sin(x * k + t) + torch.sin(y * k * 0.7 - t * 1.3) + torch.sin((x + y) * k * 0.5 + t * 0.7)
        if p["ripples"]:
            for sx, sy in sources:
                field += torch.sin(((x - sx) ** 2 + (y - sy) ** 2).sqrt() * k * 3 - t * 3)
        frames += 1
        # Images are rate-limited for you; pass a tensor (or a lambda) every iteration.
        ctx.image("plasma", field, cmap=p["cmap"], title="Plasma", interactive="pick",
                  caption=f"{len(sources)} ripple source(s) · t={t:.1f}")
        if ctx.every(0.5):                      # cheap rate limiter for charts and stats
            fps = frames / (time.perf_counter() - start)
            ctx.series("speed", {"frames/s": fps}, title="Render rate")
            ctx.stats("info", {"frames": frames, "phase": round(math.fmod(t, 2 * math.pi), 2)}, title="Info")
        ctx.sleep(1 / 60)                       # interruptible sleep; returns True once stopped
    ctx.result({"frames": frames})              # saved to ./results when the run ends
