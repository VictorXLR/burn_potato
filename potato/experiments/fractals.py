import math
import random
import time

import torch

from potato.imaging import COLORMAPS, colormap_lut
from potato.registry import Bool, Choice, Float, Int, experiment

FORMULAS = ["mandelbrot", "burning_ship", "tricorn", "multibrot3"]
CYCLIC = {"cosmic", "ember", "ocean"}


def view_grid(device, width, height, center_x, center_y, zoom, dtype):
    """Complex-plane sample grid (real, imag) of shape HxW; zoom=1 spans 3.0 units horizontally."""
    span_x = 3.0 / zoom
    span_y = span_x * height / width
    xs = torch.linspace(center_x - span_x / 2, center_x + span_x / 2, width, device=device, dtype=dtype)
    ys = torch.linspace(center_y + span_y / 2, center_y - span_y / 2, height, device=device, dtype=dtype)
    cy, cx = torch.meshgrid(ys, xs, indexing="ij")
    return cx, cy


def escape_time(cx, cy, max_iter, formula="mandelbrot", julia_c=None, early_exit=True):
    """Smooth (fractional) escape-iteration count per pixel; 0 for points that never escape."""
    if julia_c is None:
        zr, zi = torch.zeros_like(cx), torch.zeros_like(cy)
        cr, ci = cx, cy
    else:
        zr, zi = cx.clone(), cy.clone()
        cr = torch.full_like(cx, julia_c[0])
        ci = torch.full_like(cy, julia_c[1])
    power = 3.0 if formula == "multibrot3" else 2.0
    smooth = torch.zeros_like(cx)
    alive = torch.ones_like(cx, dtype=torch.bool)
    log_power = math.log(power)
    for i in range(max_iter):
        if formula == "burning_ship":
            zr, zi = zr.abs(), zi.abs()
        elif formula == "tricorn":
            zi = -zi
        if formula == "multibrot3":
            zr2, zi2 = zr * zr, zi * zi
            nzr, nzi = zr * (zr2 - 3 * zi2) + cr, zi * (3 * zr2 - zi2) + ci
        else:
            nzr, nzi = zr * zr - zi * zi + cr, 2 * zr * zi + ci
        zr = torch.where(alive, nzr, zr)
        zi = torch.where(alive, nzi, zi)
        mag2 = zr * zr + zi * zi
        escaped = alive & (mag2 > 256.0)
        # Continuous colouring: i + 1 - log_p(log|z| / log 2) removes the banding.
        nu = (i + 1) - torch.log(0.5 * torch.log(mag2.clamp_min(1.0001)) / math.log(2.0)) / log_power
        smooth = torch.where(escaped, nu.clamp_min(1e-3), smooth)  # >0 marks 'escaped'
        alive = alive & ~escaped
        if early_exit and i % 16 == 15 and not alive.any():
            break
    return smooth


def shade(smooth, cmap, max_iter):
    """Colour escape counts as RGB in [0,1]; cyclic palettes band, others use a log ramp.
    Points inside the set stay black."""
    if cmap in CYCLIC:
        value = (smooth.sqrt() / 4.0) % 1.0
    else:
        value = torch.log1p(smooth) / math.log1p(max_iter)
    lut = colormap_lut(cmap, smooth.device)
    rgb = lut[(value.float() * 255).long().clamp(0, 255)].float() / 255.0
    return rgb * (smooth > 0)[..., None]


def _precision(ctx, name):
    if name == "fp64" and ctx.device.type == "mps":
        return torch.float32
    return torch.float64 if name == "fp64" else torch.float32


def _view_events(ctx, events, state, width, height):
    """Click = zoom in at point, right/shift click = zoom out, wheel = zoom around cursor."""
    touched = False
    for ev in events:
        span_x = 3.0 / state["zoom"]
        span_y = span_x * height / width
        px = state["center_x"] + (ev.get("x", 0.5) - 0.5) * span_x
        py = state["center_y"] - (ev.get("y", 0.5) - 0.5) * span_y
        if ev.get("type") == "click":
            factor = 0.5 if ev.get("button") == 2 or ev.get("shift") else 2.0
            state["center_x"], state["center_y"] = px, py
            state["zoom"] *= factor
            touched = True
        elif ev.get("type") == "wheel":
            factor = 1.25 if ev.get("delta", 0) < 0 else 0.8
            # Keep the point under the cursor fixed while zooming.
            state["center_x"] = px + (state["center_x"] - px) / factor
            state["center_y"] = py + (state["center_y"] - py) / factor
            state["zoom"] *= factor
            touched = True
    return touched


@experiment(
    "mandelbrot",
    title="Fractal Explorer",
    category="Fractals & Art",
    tags=["interactive", "zoom", "classic"],
    params=[
        Choice("formula", "mandelbrot", FORMULAS, live=True),
        Bool("auto_zoom", True, live=True, help="Dive continuously; any click takes over"),
        Float("zoom_speed", 1.03, 1.0, 1.2, step=0.005, live=True),
        Float("center_x", -0.743643887037151, -3, 3, live=True),
        Float("center_y", 0.131825904205330, -3, 3, live=True),
        Float("zoom", 1.0, 0.1, 1e14, live=True, log=True),
        Int("max_iter", 256, 16, 8000, step=16, live=True),
        Bool("auto_iter", True, live=True, help="Raise iterations as you zoom deeper"),
        Int("width", 640, 128, 2048, step=32, live=True),
        Choice("cmap", "cosmic", COLORMAPS, live=True),
        Choice("precision", "fp32", ["fp32", "fp64"], live=True,
               help="fp64 lets you zoom ~1e13x (switches automatically past 1e4)"),
    ],
)
def mandelbrot(ctx):
    """GPU escape-time fractals you can fly through. Click to zoom in, right-click or shift-click
    to zoom out, scroll to zoom around the cursor. Four formulas, smooth colouring, deep fp64 zoom."""
    p = ctx.params
    state = {k: p[k] for k in ("center_x", "center_y", "zoom")}
    dirty, warned = True, False
    while not ctx.stopped:
        width = p["width"]
        height = int(width * 0.75) // 2 * 2
        if _view_events(ctx, ctx.events(), state, width, height):
            ctx.set_param("auto_zoom", False)
            for k in state:
                ctx.set_param(k, state[k])
            dirty = True
        if ctx.changed("center_x", "center_y", "zoom"):
            state.update({k: p[k] for k in state})
            dirty = True
        if ctx.changed("formula", "max_iter", "auto_iter", "width", "cmap", "precision"):
            dirty = True
        if p["auto_zoom"]:
            state["zoom"] *= p["zoom_speed"]
            if state["zoom"] > 1e13:
                state["zoom"] = 1.0
            dirty = True
            if ctx.every(1.0, "sync-params"):
                ctx.set_param("zoom", state["zoom"])
        if not dirty:
            ctx.sleep(0.03)
            continue
        dirty = False

        dtype = _precision(ctx, p["precision"])
        if state["zoom"] > 1e4 and dtype == torch.float32 and ctx.device.type != "mps":
            dtype = torch.float64
            if not warned:
                ctx.log("zoom beyond 1e4: switching to fp64 to keep the detail")
                warned = True
        iters = p["max_iter"]
        if p["auto_iter"]:
            iters = int(iters * (1 + 0.35 * math.log2(max(state["zoom"], 1.0))))
        start = time.perf_counter()
        cx, cy = view_grid(ctx.device, width, height, state["center_x"], state["center_y"], state["zoom"], dtype)
        smooth = escape_time(cx, cy, iters, p["formula"])
        ctx.sync()
        ms = (time.perf_counter() - start) * 1000
        ctx.image("fractal", lambda: shade(smooth, p["cmap"], iters),
                  title=p["formula"].replace("_", " ").title(), interactive="zoom",
                  caption=f"x={state['center_x']:.12g}  y={state['center_y']:.12g}  zoom={state['zoom']:.3g}  "
                          f"iter={iters}  {ms:.0f} ms", force=not p["auto_zoom"])
        if ctx.every(0.5):
            ctx.series("render", {"ms/frame": ms}, title="Frame time")


@experiment(
    "julia",
    title="Julia Morph",
    category="Fractals & Art",
    tags=["interactive", "animation"],
    params=[
        Bool("animate", True, live=True, help="Orbit c around a circle of radius 0.7885"),
        Float("speed", 0.01, 0.0, 0.2, step=0.001, live=True),
        Float("c_real", -0.8, -2, 2, step=0.001, live=True),
        Float("c_imag", 0.156, -2, 2, step=0.001, live=True),
        Float("zoom", 1.0, 0.2, 1e6, live=True, log=True),
        Int("max_iter", 200, 16, 4000, step=16, live=True),
        Int("width", 640, 128, 2048, step=32, live=True),
        Choice("cmap", "ember", COLORMAPS, live=True),
    ],
)
def julia(ctx):
    """Julia sets morphing as the parameter c orbits the complex plane. Click anywhere to
    set c from that point and freeze the animation; scroll to zoom."""
    p = ctx.params
    theta = math.atan2(p["c_imag"], p["c_real"])
    last = time.perf_counter()
    while not ctx.stopped:
        now = time.perf_counter()
        dt, last = now - last, now
        width = p["width"]
        height = int(width * 0.75) // 2 * 2
        for ev in ctx.events():
            if ev.get("type") == "click":
                span_x = 3.0 / p["zoom"]
                ctx.set_param("c_real", round((ev["x"] - 0.5) * span_x, 5))
                ctx.set_param("c_imag", round(-(ev["y"] - 0.5) * span_x * height / width, 5))
                ctx.set_param("animate", False)
            elif ev.get("type") == "wheel":
                ctx.set_param("zoom", p["zoom"] * (1.25 if ev.get("delta", 0) < 0 else 0.8))
        if p["animate"]:
            theta += p["speed"] * dt * 30  # speed is radians per frame at 30 fps
            p["c_real"], p["c_imag"] = 0.7885 * math.cos(theta), 0.7885 * math.sin(theta)
        elif ctx.changed("c_real", "c_imag"):
            theta = math.atan2(p["c_imag"], p["c_real"])
        cx, cy = view_grid(ctx.device, width, height, 0.0, 0.0, p["zoom"], torch.float32)
        smooth = escape_time(cx, cy, p["max_iter"], julia_c=(p["c_real"], p["c_imag"]))
        shown = ctx.image("julia", lambda: shade(smooth, p["cmap"], p["max_iter"]),
                          title="Julia set", interactive="pick",
                          caption=f"c = {p['c_real']:+.4f} {p['c_imag']:+.4f}i")
        if not p["animate"] and not shown:
            ctx.sleep(0.02)


ATTRACTOR_PRESETS = {
    "clifford: nebula": ("clifford", -1.4, 1.6, 1.0, 0.7),
    "clifford: silk": ("clifford", 1.7, 1.7, 0.6, 1.2),
    "clifford: shell": ("clifford", -1.8, -2.0, -0.5, -0.9),
    "clifford: wings": ("clifford", 1.5, -1.8, 1.6, 0.9),
    "dejong: smoke": ("dejong", -2.0, -2.0, -1.2, 2.0),
    "dejong: lace": ("dejong", 1.4, -2.3, 2.4, -2.1),
    "dejong: ghost": ("dejong", -2.7, -0.09, -0.86, -2.2),
}


@experiment(
    "attractor",
    title="Strange Attractors",
    category="Fractals & Art",
    tags=["interactive", "particles", "generative"],
    params=[
        Choice("preset", "clifford: nebula", list(ATTRACTOR_PRESETS) + ["custom"], live=True),
        Choice("kind", "clifford", ["clifford", "dejong"], live=True),
        Float("a", -1.4, -3, 3, step=0.01, live=True),
        Float("b", 1.6, -3, 3, step=0.01, live=True),
        Float("c", 1.0, -3, 3, step=0.01, live=True),
        Float("d", 0.7, -3, 3, step=0.01, live=True),
        Int("particles", 1_000_000, 10_000, 50_000_000, step=10_000),
        Int("steps_per_frame", 8, 1, 200, live=True),
        Float("persistence", 0.98, 0.5, 1.0, step=0.005, live=True, help="How slowly the glow fades"),
        Int("size", 640, 128, 2048, step=32),
        Choice("cmap", "inferno", COLORMAPS, live=True),
        Bool("drift", False, live=True, help="Slowly wander the parameters for endless variations"),
    ],
)
def attractor(ctx):
    """Millions of particles iterating Clifford / De Jong maps, splatted into a glowing density
    field. Click the image to roll random parameters; enable drift for a never-ending show."""
    p = ctx.params
    size = p["size"]
    n = p["particles"]
    x = torch.rand(n, device=ctx.device) * 4 - 2
    y = torch.rand(n, device=ctx.device) * 4 - 2
    density = torch.zeros(size * size, device=ctx.device)
    t = 0.0
    first = True
    while not ctx.stopped:
        if (ctx.changed("preset") or first) and p["preset"] in ATTRACTOR_PRESETS:
            kind, a, b, c, d = ATTRACTOR_PRESETS[p["preset"]]
            for k, v in zip("kabcd", (kind, a, b, c, d)):
                ctx.set_param("kind" if k == "k" else k, v)
            density.zero_()
        first = False
        for ev in ctx.events():
            if ev.get("type") == "click":
                ctx.set_param("preset", "custom")
                for k in "abcd":
                    ctx.set_param(k, round(random.uniform(-2.5, 2.5), 2))
                density.zero_()
        if p["drift"]:
            t += 0.002
            for i, k in enumerate("abcd"):
                p[k] += 0.0015 * math.sin(t * (1.3 + i * 0.7) + i)
        a, b, c, d = (p[k] for k in "abcd")
        for _ in range(p["steps_per_frame"]):
            if p["kind"] == "clifford":
                x, y = torch.sin(a * y) + c * torch.cos(a * x), torch.sin(b * x) + d * torch.cos(b * y)
            else:
                x, y = torch.sin(a * y) - torch.cos(b * x), torch.sin(c * x) - torch.cos(d * y)
        if p["kind"] == "clifford":
            rx, ry = 1 + abs(c), 1 + abs(d)
        else:
            rx = ry = 2.0
        r = max(rx, ry) * 1.05
        px = ((x / r + 1) * 0.5 * (size - 1)).long().clamp(0, size - 1)
        py = ((1 - (y / r + 1) * 0.5) * (size - 1)).long().clamp(0, size - 1)
        density.mul_(p["persistence"]).add_(torch.bincount(py * size + px, minlength=size * size).float())

        def frame():
            img = torch.log1p(density.view(size, size))
            return img / img.max().clamp_min(1e-6)

        ctx.image("attractor", frame, cmap=p["cmap"], vmin=0, vmax=1, title=p["kind"].title(),
                  interactive="pick", caption=f"a={a:.3f} b={b:.3f} c={c:.3f} d={d:.3f}")
