import math
import re
import time

import torch
import torch.nn.functional as F

from potato.experiments.common import neighbours, to_pixel
from potato.imaging import COLORMAPS
from potato.registry import Choice, Float, Int, Text, experiment

LIFE_RULES = ["B3/S23", "B36/S23", "B3678/S34678", "B2/S", "B3/S12345", "B3/S45678", "B35678/S5678", "B1/S1"]


def parse_rule(rule):
    """'B3/S23' -> (birth counts, survival counts) as sets of ints."""
    match = re.fullmatch(r"\s*B(\d*)\s*/\s*S(\d*)\s*", rule.upper())
    if not match:
        raise ValueError(f"rule {rule!r} is not in B…/S… notation, e.g. B3/S23")
    return {int(c) for c in match.group(1)}, {int(c) for c in match.group(2)}


def _rule_luts(rule, device):
    born, survive = parse_rule(rule)
    b = torch.tensor([1.0 if i in born else 0.0 for i in range(9)], device=device)
    s = torch.tensor([1.0 if i in survive else 0.0 for i in range(9)], device=device)
    return b, s


@experiment(
    "life",
    title="Life-like Automata",
    category="Simulations",
    tags=["cellular automata", "interactive", "paint"],
    params=[
        Text("rule", "B3/S23", suggestions=LIFE_RULES, live=True,
             help="Birth/Survival neighbour counts. Conway B3/S23, HighLife B36/S23, Day & Night B3678/S34678…"),
        Int("size", 512, 32, 4096, step=32),
        Float("density", 0.3, 0.0, 1.0, step=0.01, help="Initial live-cell share"),
        Int("steps_per_frame", 1, 1, 500, live=True, help="Raise it to make the GPU sweat"),
        Float("trail", 0.85, 0.0, 0.99, step=0.01, live=True, help="Afterglow of recently dead cells"),
        Choice("cmap", "inferno", COLORMAPS, live=True),
    ],
)
def life(ctx):
    """Any Life-like cellular automaton in B/S notation, on a wrap-around grid with glowing trails.
    Click or drag on the board to spray new cells. Edit the rule live and watch the world change."""
    p = ctx.params
    size = p["size"]
    dev = ctx.device
    grid = (torch.rand(size, size, device=dev) < p["density"]).float()
    glow = grid.clone()
    kernel = torch.ones(3, 3, device=dev)
    kernel[1, 1] = 0
    born, survive = _rule_luts(p["rule"], dev)
    gen = 0
    t0, gen0 = time.perf_counter(), 0
    while not ctx.stopped:
        if ctx.changed("rule"):
            try:
                born, survive = _rule_luts(p["rule"], dev)
                ctx.log(f"rule → {p['rule']}")
            except ValueError as exc:
                ctx.log(str(exc), level="warn")
        for ev in ctx.events():
            if ev.get("type") in ("click", "drag"):
                x, y = to_pixel(ev, size, size)
                r = max(3, size // 40)
                ys, xs = slice(max(0, y - r), y + r), slice(max(0, x - r), x + r)
                grid[ys, xs] = torch.maximum(grid[ys, xs], (torch.rand_like(grid[ys, xs]) < 0.5).float())
        for _ in range(p["steps_per_frame"]):
            n = neighbours(grid, kernel).long()
            grid = torch.where(grid > 0, survive[n], born[n])
            glow = torch.maximum(glow * p["trail"], grid)
        gen += p["steps_per_frame"]
        ctx.image("board", glow, cmap=p["cmap"], vmin=0, vmax=1, title=p["rule"], interactive="paint",
                  caption=f"generation {gen}")
        if ctx.every(0.5):
            now = time.perf_counter()
            rate = (gen - gen0) / (now - t0)
            t0, gen0 = now, gen
            population = grid.mean().item()
            ctx.series("population", {"alive": population}, step=gen, title="Live cells (share)")
            ctx.stats("state", {"generation": gen, "alive": f"{population:.2%}", "generations/s": round(rate, 1),
                                "cell updates/s": f"{rate * size * size / 1e6:.1f} M"}, title="State")
        if p["steps_per_frame"] == 1:
            ctx.sleep(0.015)


GRAY_SCOTT = {
    "coral": (0.0545, 0.062),
    "mitosis": (0.0367, 0.0649),
    "maze": (0.029, 0.057),
    "solitons": (0.030, 0.062),
    "worms": (0.078, 0.061),
    "holes": (0.039, 0.058),
    "waves": (0.014, 0.045),
}


@experiment(
    "reaction_diffusion",
    title="Reaction–Diffusion",
    category="Simulations",
    tags=["turing patterns", "interactive", "paint"],
    params=[
        Choice("preset", "coral", list(GRAY_SCOTT) + ["custom"], live=True),
        Float("feed", 0.0545, 0.0, 0.1, step=0.0005, live=True),
        Float("kill", 0.062, 0.0, 0.1, step=0.0005, live=True),
        Int("size", 384, 64, 2048, step=32),
        Int("steps_per_frame", 24, 1, 400, live=True),
        Choice("cmap", "viridis", COLORMAPS, live=True),
    ],
)
def reaction_diffusion(ctx):
    """Gray–Scott chemistry growing Turing patterns: coral, mitosis, mazes, solitons. Paint fresh
    chemical with the mouse, or slide feed/kill live to morph one pattern into another."""
    p = ctx.params
    size = p["size"]
    dev = ctx.device
    u = torch.ones(size, size, device=dev)
    v = torch.zeros(size, size, device=dev)
    for _ in range(12):
        x, y = torch.randint(8, size - 8, (2,)).tolist()
        v[y - 4: y + 4, x - 4: x + 4] = 1.0
    u -= v * 0.5
    lap = torch.tensor([[0.05, 0.2, 0.05], [0.2, -1.0, 0.2], [0.05, 0.2, 0.05]], device=dev)
    step = 0
    first = True
    while not ctx.stopped:
        if (ctx.changed("preset") or first) and p["preset"] in GRAY_SCOTT:
            feed, kill = GRAY_SCOTT[p["preset"]]
            ctx.set_param("feed", feed)
            ctx.set_param("kill", kill)
        first = False
        for ev in ctx.events():
            if ev.get("type") in ("click", "drag"):
                x, y = to_pixel(ev, size, size)
                r = max(3, size // 50)
                v[max(0, y - r): y + r, max(0, x - r): x + r] = 1.0
        f, k = p["feed"], p["kill"]
        for _ in range(p["steps_per_frame"]):
            uvv = u * v * v
            u = u + (neighbours(u, lap) - uvv + f * (1 - u))
            v = v + (0.5 * neighbours(v, lap) + uvv - (f + k) * v)
        step += p["steps_per_frame"]
        ctx.image("field", v, cmap=p["cmap"], vmin=0, vmax=0.5, title=f"Gray–Scott ({p['preset']})",
                  interactive="paint", caption=f"feed={f:.4f} kill={k:.4f} · step {step}")
        if ctx.every(0.5):
            ctx.series("chemistry", {"mean V": v.mean().item()}, step=step, title="Chemical V")


def _galaxy(n, dev, center, velocity, radius, mass, spin=1.0):
    """A disk of n-1 stars on circular orbits around a central bulge holding 30% of the mass."""
    r = radius * torch.rand(n, device=dev).sqrt().clamp_min(0.05)
    theta = torch.rand(n, device=dev) * 2 * math.pi
    pos = torch.stack([r * theta.cos(), r * theta.sin(), torch.randn(n, device=dev) * 0.02 * radius], 1)
    # Uniform-density disk: enclosed mass grows as r².
    enclosed = mass * (0.3 + 0.7 * (r / radius) ** 2)
    speed = (enclosed / r).sqrt()
    vel = torch.stack([-theta.sin() * speed * spin, theta.cos() * speed * spin, torch.zeros_like(r)], 1)
    pos[0], vel[0] = 0.0, 0.0
    masses = torch.full((n,), 0.7 * mass / max(n - 1, 1), device=dev)
    masses[0] = 0.3 * mass
    return pos + torch.tensor(center, device=dev), vel + torch.tensor(velocity, device=dev), masses


def gravity(pos, mass, softening, chunk):
    """Direct O(N²) accelerations, chunked so memory stays at chunk x N."""
    acc = torch.empty_like(pos)
    for i in range(0, pos.shape[0], chunk):
        d = pos[None, :, :] - pos[i: i + chunk, None, :]
        inv = (d.square().sum(-1) + softening**2).rsqrt() ** 3
        acc[i: i + chunk] = (d * (inv * mass[None, :])[..., None]).sum(1)
    return acc


@experiment(
    "nbody",
    title="Galaxy Collider",
    category="Simulations",
    tags=["physics", "gpu heavy", "n-body"],
    params=[
        Int("bodies", 4096, 256, 65536, step=256, help="Cost grows as bodies²"),
        Choice("scene", "collision", ["collision", "galaxy", "cloud"]),
        Float("dt", 0.004, 0.0005, 0.05, step=0.0005, live=True),
        Float("softening", 0.03, 0.001, 0.5, step=0.001, live=True),
        Int("steps_per_frame", 2, 1, 50, live=True),
        Float("camera_speed", 0.2, 0.0, 2.0, step=0.05, live=True, help="Orbit speed of the camera"),
        Int("size", 640, 128, 2048, step=32),
        Choice("cmap", "inferno", COLORMAPS, live=True),
    ],
)
def nbody(ctx):
    """Direct-summation gravity for thousands of stars: two spiral galaxies collide, sling tidal
    tails and merge. Every step computes all N² interactions, so this one really burns."""
    p = ctx.params
    n, dev, size = p["bodies"], ctx.device, p["size"]
    if p["scene"] == "collision":
        a = _galaxy(n // 2, dev, (-1.0, -0.35, 0.0), (0.12, 0.06, 0.0), 0.8, 0.6)
        b = _galaxy(n - n // 2, dev, (1.0, 0.35, 0.0), (-0.12, -0.06, 0.0), 0.6, 0.4, spin=-1.0)
        pos, vel, mass = (torch.cat(pair) for pair in zip(a, b))
    elif p["scene"] == "galaxy":
        pos, vel, mass = _galaxy(n, dev, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.2, 1.0)
    else:
        pos = torch.randn(n, 3, device=dev) * 0.8
        vel = torch.linalg.cross(pos, torch.tensor([[0.0, 0.0, 0.3]], device=dev).expand_as(pos), dim=1)
        mass = torch.full((n,), 1.0 / n, device=dev)
    chunk = max(1, min(n, 2**24 // n))
    g = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=dev)
    blur = torch.outer(g, g) / 256.0
    acc = gravity(pos, mass, p["softening"], chunk)
    angle, steps = 0.0, 0
    t0 = time.perf_counter()
    while not ctx.stopped:
        dt = p["dt"]
        for _ in range(p["steps_per_frame"]):  # kick-drift-kick leapfrog
            vel += acc * (dt / 2)
            pos += vel * dt
            acc = gravity(pos, mass, p["softening"], chunk)
            vel += acc * (dt / 2)
        steps += p["steps_per_frame"]
        angle += p["camera_speed"] * 0.02

        def frame():
            c, s = math.cos(angle), math.sin(angle)
            x = pos[:, 0] * c - pos[:, 1] * s
            y = (pos[:, 0] * s + pos[:, 1] * c) * 0.55 + pos[:, 2] * 0.85  # tilted view
            px = ((x / 4.0 + 0.5) * size).long()
            py = ((0.5 - y / 4.0) * size).long()
            keep = (px >= 0) & (px < size) & (py >= 0) & (py < size)
            img = torch.bincount(py[keep] * size + px[keep], minlength=size * size).float().view(size, size)
            glow = F.conv2d(img[None, None], blur[None, None], padding=2)[0, 0]
            return torch.log1p(glow * 4).pow(0.8)

        ctx.image("sky", frame, cmap=p["cmap"], vmin=0, title="Sky", caption=f"step {steps}")
        if ctx.every(1.0):
            ctx.sync()
            now = time.perf_counter()
            rate = steps / (now - t0)
            ctx.stats("perf", {"steps": steps, "steps/s": round(rate, 2),
                               "interactions/s": f"{rate * n * n / 1e9:.2f} G"}, title="Performance")
            ctx.series("speed", {"G interactions/s": rate * n * n / 1e9}, step=steps, title="Throughput")


DISTRIBUTIONS = {
    "normal": lambda n, dev: torch.randn(n, device=dev),
    "uniform": lambda n, dev: torch.rand(n, device=dev),
    "exponential": lambda n, dev: torch.empty(n, device=dev).exponential_(),
    "cauchy": lambda n, dev: torch.empty(n, device=dev).cauchy_(),
    "sum_of_uniforms (CLT)": lambda n, dev: torch.rand(12, n, device=dev).sum(0) - 6,
}


@experiment(
    "noise_stats",
    title="GPU Noise Lab",
    category="Statistics",
    tags=["random", "statistics"],
    params=[
        Choice("distribution", "normal", list(DISTRIBUTIONS), live=True),
        Int("samples", 10_000_000, 10_000, 200_000_000, step=10_000, live=True, help="Samples per batch"),
        Int("bins", 80, 10, 400, live=True),
    ],
)
def noise_stats(ctx):
    """Generate hundreds of millions of random numbers per second and watch the histogram and
    moments converge. Try cauchy to see a distribution with no mean, or the CLT demo."""
    p = ctx.params
    total = 0
    t0 = time.perf_counter()
    while not ctx.stopped:
        dist = p["distribution"]
        start = time.perf_counter()
        data = DISTRIBUTIONS[dist](p["samples"], ctx.device)
        mean, std = data.mean(), data.std()
        z = (data - mean) / std
        skew, kurt = z.pow(3).mean(), z.pow(4).mean() - 3
        sub = data[: 1_000_000].float()
        q = torch.quantile(sub, torch.tensor([0.01, 0.25, 0.5, 0.75, 0.99], device=sub.device))
        lo, hi = q[0].item(), q[-1].item()
        hist = torch.histc(data.float(), bins=p["bins"], min=lo, max=hi)
        ctx.sync()
        elapsed = time.perf_counter() - start
        total += p["samples"]
        edges = torch.linspace(lo, hi, p["bins"] + 1)
        ctx.bars("histogram", [f"{x:.2f}" for x in edges[:-1].tolist()], {"density": (hist / hist.sum()).tolist()},
                 title=f"{dist} (1st–99th percentile)")
        ctx.stats("moments", {"mean": round(mean.item(), 5), "std": round(std.item(), 5),
                              "skewness": round(skew.item(), 4), "excess kurtosis": round(kurt.item(), 4),
                              "p25 / p50 / p75": " / ".join(f"{x:.3f}" for x in q[1:4].tolist()),
                              "total samples": f"{total / 1e9:.2f} G"}, title="Moments")
        ctx.series("rate", {"G samples/s": p["samples"] / elapsed / 1e9},
                   step=round(time.perf_counter() - t0, 1), title="Throughput")
        if ctx.sleep(0.05):
            break
