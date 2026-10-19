import math

import torch
import torch.nn.functional as F

from potato.experiments.common import to_pixel
from potato.registry import Choice, Float, Int, Text, experiment


def _rps_like(names):
    """Zero-sum cyclic game (odd n): strategy i beats the n//2 strategies before it."""
    n = len(names)
    m = torch.zeros(n, n)
    for i in range(n):
        for k in range(1, n // 2 + 1):
            j = (i - k) % n
            m[i, j], m[j, i] = 1.0, -1.0
    return names, m


GAMES = {
    # 10-round iterated prisoner's dilemma (T=5, R=3, P=1, S=0) between three fixed strategies.
    "prisoners_dilemma": (["Always Cooperate", "Always Defect", "Tit-for-Tat"],
                          torch.tensor([[30.0, 0, 30], [50, 10, 14], [30, 9, 30]])),
    "rock_paper_scissors": _rps_like(["Rock", "Paper", "Scissors"]),
    "rock_paper_scissors_lizard_spock": (
        ["Rock", "Paper", "Scissors", "Lizard", "Spock"],
        torch.tensor([[0.0, -1, 1, 1, -1], [1, 0, -1, -1, 1], [-1, 1, 0, 1, -1],
                      [-1, 1, -1, 0, 1], [1, -1, 1, -1, 0]])),
    "hawk_dove": (["Hawk", "Dove"], torch.tensor([[-1.0, 4], [0, 2]])),
    "stag_hunt": (["Stag", "Hare"], torch.tensor([[4.0, 0], [3, 3]])),
    "random": None,
    "custom": None,
}


def parse_matrix(text):
    rows = [r for r in text.replace("\n", ";").split(";") if r.strip()]
    m = torch.tensor([[float(v) for v in r.replace(" ", ",").split(",") if v.strip()] for r in rows])
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError("payoff matrix must be square, e.g. '3,0;5,1'")
    return m


def _simplex_xy(pop):
    """Barycentric (3,) -> image coords in [0,1]^2 for a triangle with vertex 0 on top."""
    verts = torch.tensor([[0.5, 0.06], [0.06, 0.92], [0.94, 0.92]], device=pop.device)
    return pop @ verts


def _from_simplex_xy(x, y):
    (x0, y0), (x1, y1), (x2, y2) = (0.5, 0.06), (0.06, 0.92), (0.94, 0.92)
    det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    l0 = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / det
    l1 = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / det
    lam = torch.tensor([l0, l1, 1 - l0 - l1]).clamp_min(1e-3)
    return lam / lam.sum()


@experiment(
    "replicator",
    title="Replicator Dynamics",
    category="Game Theory",
    tags=["evolution", "interactive", "classic"],
    params=[
        Choice("game", "rock_paper_scissors", list(GAMES)),
        Text("payoffs", "3,0;5,1", suggestions=["3,0;5,1", "0,-1,1;1,0,-1;-1,1,0", "2,0,0;0,1,0;0,0,3"],
             help="Custom payoff matrix: rows separated by ';' (used when game = custom)"),
        Int("strategies", 1000, 3, 20000, step=1, help="Number of strategies for game = random"),
        Float("selection", 0.15, 0.001, 5.0, step=0.001, live=True, log=True, help="Selection strength"),
        Float("mutation", 1e-4, 0.0, 0.1, step=1e-5, live=True, log=True),
        Int("steps_per_frame", 4, 1, 1000, live=True),
    ],
)
def replicator(ctx):
    """Evolutionary game dynamics: strategies grow in proportion to their payoff against the
    current population. With 3 strategies you get a live simplex portrait (click it to drop the
    population anywhere); with thousands of random strategies it becomes a GPU workout."""
    p = ctx.params
    game = p["game"]
    if game == "random":
        n = p["strategies"]
        names = [f"s{i}" for i in range(n)]
        payoff = torch.randint(0, 11, (n, n), device=ctx.device).float()
    elif game == "custom":
        payoff = parse_matrix(p["payoffs"]).to(ctx.device)
        names = [f"S{i + 1}" for i in range(payoff.shape[0])]
    else:
        names, payoff = GAMES[game]
        payoff = payoff.to(ctx.device)
    n = len(names)
    scale = payoff.abs().max().clamp_min(1e-9)
    pop = torch.rand(n, device=ctx.device) * 0.5 + 0.5
    pop /= pop.sum()
    ctx.log(f"{game}: {n} strategies")

    trail = torch.zeros(360, 400, device=ctx.device) if n == 3 else None
    if trail is not None:
        # Faint triangle outline for orientation.
        t = torch.linspace(0, 1, 800, device=ctx.device)[:, None]
        corners = torch.eye(3, device=ctx.device)
        edge = torch.cat([corners[i] * (1 - t) + corners[(i + 1) % 3] * t for i in range(3)])
        exy = _simplex_xy(edge)
        outline = torch.zeros_like(trail)
        outline[(exy[:, 1] * 359).long(), (exy[:, 0] * 399).long()] = 0.25
    gen = 0
    while not ctx.stopped:
        for ev in ctx.events():
            if trail is not None and ev.get("type") == "click":
                pop = _from_simplex_xy(ev["x"], ev["y"]).to(ctx.device)
        points = []
        for _ in range(p["steps_per_frame"]):
            fitness = payoff @ pop
            mean = pop @ fitness
            pop = pop * torch.exp(p["selection"] * (fitness - mean) / scale)
            pop = pop / pop.sum()
            pop = (1 - p["mutation"]) * pop + p["mutation"] / n
            gen += 1
            if trail is not None:
                points.append(pop)
        if n <= 12:
            ctx.series("population", {name: v for name, v in zip(names, pop.tolist())}, step=gen,
                       title="Population share")
        entropy = -(pop * pop.clamp_min(1e-30).log2()).sum().item()
        if trail is not None:
            xy = _simplex_xy(torch.stack(points))
            h, w = trail.shape
            trail.mul_(0.997)
            ys = (xy[:, 1] * (h - 1)).long().clamp(1, h - 2)
            xs = (xy[:, 0] * (w - 1)).long().clamp(1, w - 2)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    trail[ys + dy, xs + dx] = 1.0
            ctx.image("simplex", lambda: torch.maximum(trail, outline).pow(0.5), cmap="viridis", vmin=0, vmax=1,
                      title="Simplex trajectory", interactive="pick",
                      caption=f"top: {names[0]} · left: {names[1]} · right: {names[2]} — click to reposition")
        if n > 12:
            if ctx.every(0.25, "big"):
                top = torch.topk(pop, min(12, n))
                ctx.bars("leaders", [names[i] for i in top.indices.tolist()], {"share": top.values.tolist()},
                         title="Top strategies")
                side = math.ceil(math.sqrt(n))
                grid = torch.zeros(side * side, device=ctx.device)
                grid[:n] = pop
                ctx.image("landscape", grid.view(side, side).sqrt(), cmap="magma",
                          title="Strategy landscape (√share)")
            ctx.series("diversity", {"entropy (bits)": entropy, "effective strategies": 2**entropy},
                       step=gen, title="Diversity")
        if ctx.every(1.0, "stats"):
            lead = int(pop.argmax())
            ctx.stats("state", {"generation": gen, "leader": names[lead], "leader share": round(pop[lead].item(), 4),
                                "entropy (bits)": round(entropy, 3)}, title="State")
        ctx.sleep(0.02 if n <= 12 else 0)
    ctx.result({"generations": gen, "final": dict(zip(names[:50], pop.tolist()[:50]))})


ARCHETYPES = {
    "ALLC": (1, 1, 1, 1),
    "ALLD": (0, 0, 0, 0),
    "TFT": (1, 0, 1, 0),
    "WSLS": (1, 0, 0, 1),
    "GRIM": (1, 0, 0, 0),
}


def play_memory_one(strats, rounds, noise):
    """All-pairs iterated prisoner's dilemma between memory-one strategies, fully on device.

    strats is Nx5: P(cooperate) on the first move, then after CC, CD, DC, DD (mine, theirs).
    Returns (per-round payoff matrix NxN for the row player, overall cooperation rate)."""
    n = strats.shape[0]
    dev = strats.device
    rows = torch.arange(n, device=dev)[:, None]
    cols = torch.arange(n, device=dev)[None, :]
    a = torch.rand(n, n, device=dev) < strats[:, 0][:, None]
    b = torch.rand(n, n, device=dev) < strats[:, 0][None, :]
    payoff = torch.zeros(n, n, device=dev)
    coop = torch.zeros((), device=dev)
    for r in range(rounds):
        if r:
            state_a = 1 + (~a).long() * 2 + (~b).long()
            state_b = 1 + (~b).long() * 2 + (~a).long()
            a_next = torch.rand(n, n, device=dev) < strats[rows, state_a]
            b = torch.rand(n, n, device=dev) < strats[cols, state_b]
            a = a_next
        if noise:
            a = a ^ (torch.rand(n, n, device=dev) < noise)
            b = b ^ (torch.rand(n, n, device=dev) < noise)
        # R=3 (both C), S=0 (I cooperate, they defect), T=5 (I defect, they cooperate), P=1.
        payoff += torch.where(a, torch.where(b, 3.0, 0.0), torch.where(b, 5.0, 1.0))
        coop += a.float().mean()
    return payoff / rounds, (coop / rounds).item()


def classify(strats, tolerance=0.3):
    probs = strats[:, 1:]
    names = list(ARCHETYPES)
    refs = torch.tensor([ARCHETYPES[k] for k in names], device=strats.device, dtype=strats.dtype)
    dist = (probs[:, None, :] - refs[None]).abs().amax(-1)
    best = dist.argmin(1)
    best[dist.min(1).values > tolerance] = len(names)
    return best, names + ["other"]


@experiment(
    "evolve_cooperation",
    title="Evolution of Cooperation",
    category="Game Theory",
    tags=["evolution", "axelrod", "gpu heavy"],
    params=[
        Int("agents", 256, 16, 2048, step=16, help="Population size (cost grows as agents²)"),
        Int("rounds", 50, 1, 500, help="Rounds per pairwise iterated game"),
        Float("noise", 0.02, 0.0, 0.5, step=0.005, live=True, help="Chance a move is flipped by mistake"),
        Float("mutation", 0.02, 0.0, 0.5, step=0.005, live=True, help="Chance an offspring gets a random strategy"),
        Float("selection", 2.0, 0.0, 20.0, step=0.1, live=True),
        Choice("start", "all_defect", ["all_defect", "random", "all_cooperate", "tft_invasion"]),
    ],
)
def evolve_cooperation(ctx):
    """An Axelrod-style tournament on the GPU: a population of memory-one strategies plays every
    other agent in a noisy iterated prisoner's dilemma, then reproduces by payoff. Watch waves of
    defection, Tit-for-Tat and Win-Stay-Lose-Shift rise and collapse."""
    p = ctx.params
    n = p["agents"]
    dev = ctx.device
    start = p["start"]
    if start == "random":
        strats = torch.rand(n, 5, device=dev)
    else:
        base = {"all_defect": ARCHETYPES["ALLD"], "all_cooperate": ARCHETYPES["ALLC"],
                "tft_invasion": ARCHETYPES["ALLD"]}[start]
        strats = torch.tensor([base[0], *base], device=dev, dtype=torch.float32).repeat(n, 1)
        if start == "tft_invasion":
            strats[: n // 10] = torch.tensor([1.0, *ARCHETYPES["TFT"]], device=dev)
    strats = (strats * 0.98 + 0.01).clamp(0, 1)
    gen = 0
    while not ctx.stopped:
        payoff, coop = play_memory_one(strats, p["rounds"], p["noise"])
        fitness = payoff.mean(1)
        weights = torch.softmax(p["selection"] * fitness, 0)
        kind, names = classify(strats)
        gen += 1
        counts = torch.bincount(kind, minlength=len(names)).float() / n
        ctx.series("mix", dict(zip(names, counts.tolist())), step=gen, title="Strategy mix")
        ctx.series("cooperation", {"cooperation rate": coop}, step=gen, title="Cooperation")

        def matrix():
            order = torch.argsort(kind * 10 + strats[:, 1:].mean(1))
            return payoff[order][:, order]

        ctx.image("payoffs", matrix, cmap="viridis", vmin=0, vmax=5, fps=4,
                  title="Pairwise payoffs (sorted by strategy type)",
                  caption=" · ".join(f"{k} {v:.0%}" for k, v in zip(names, counts.tolist()) if v > 0))
        if ctx.every(1.0):
            ctx.stats("state", {"generation": gen, "cooperation": f"{coop:.1%}",
                                "mean payoff": round(fitness.mean().item(), 3),
                                "dominant": names[int(counts.argmax())]}, title="State")
        # Wright-Fisher reproduction with mutation.
        parents = torch.multinomial(weights, n, replacement=True)
        strats = strats[parents]
        mutants = torch.rand(n, device=dev) < p["mutation"]
        strats[mutants] = torch.rand(int(mutants.sum()), 5, device=dev)
    ctx.result({"generations": gen})


@experiment(
    "spatial_dilemma",
    title="Spatial Prisoner's Dilemma",
    category="Game Theory",
    tags=["cellular automata", "interactive", "kaleidoscope"],
    params=[
        Int("size", 201, 21, 2001, step=2, help="Grid side (odd sizes give symmetric kaleidoscopes)"),
        Float("temptation", 1.85, 1.0, 3.0, step=0.01, live=True,
              help="Payoff b for defecting against a cooperator; 1.8-2.0 is the chaotic sweet spot"),
        Choice("start", "single_defector", ["single_defector", "random"]),
        Float("cooperators", 0.9, 0.0, 1.0, step=0.01, help="Initial cooperator share for random start"),
        Int("steps_per_frame", 1, 1, 100, live=True),
        Float("fps", 12, 1, 60, step=1, live=True),
    ],
)
def spatial_dilemma(ctx):
    """Nowak & May's spatial game: every cell plays its 8 neighbours, then copies the best scorer
    nearby. Blue = cooperator, red = defector, green/yellow = just switched. A single defector
    grows into an endless kaleidoscope. Click to drop defectors (shift-click for cooperators)."""
    p = ctx.params
    size = p["size"]
    dev = ctx.device
    if p["start"] == "single_defector":
        coop = torch.ones(size, size, device=dev)
        coop[size // 2, size // 2] = 0
    else:
        coop = (torch.rand(size, size, device=dev) < p["cooperators"]).float()
    ones = torch.ones(3, 3, device=dev)
    palette = torch.tensor([[0.85, 0.12, 0.1], [0.15, 0.8, 0.25], [1.0, 0.85, 0.1], [0.15, 0.35, 0.9]], device=dev)
    prev = coop.clone()
    gen = 0
    while not ctx.stopped:
        for ev in ctx.events():
            if ev.get("type") in ("click", "drag"):
                x, y = to_pixel(ev, size, size)
                coop[max(0, y - 1): y + 2, max(0, x - 1): x + 2] = 1.0 if ev.get("shift") else 0.0
        for _ in range(p["steps_per_frame"]):
            prev = coop
            padded = F.pad(coop[None, None], (1, 1, 1, 1), mode="circular")[0, 0]
            coop_neighbours = F.conv2d(padded[None, None], ones[None, None])[0, 0]  # includes self
            score = torch.where(coop > 0, coop_neighbours, p["temptation"] * coop_neighbours)
            score_p = F.pad(score[None, None], (1, 1, 1, 1), mode="circular")
            strat_p = F.pad(coop[None, None], (1, 1, 1, 1), mode="circular")
            scores = F.unfold(score_p, 3)[0]  # 9 x size²
            scores[4] += 1e-6  # ties keep their own strategy
            best = scores.argmax(0, keepdim=True)
            coop = F.unfold(strat_p, 3)[0].gather(0, best).view(size, size)
            gen += 1
        share = coop.mean().item()
        ctx.series("share", {"cooperators": share}, step=gen, title="Cooperator share")
        ctx.image("grid", lambda: palette[(prev * 2 + coop).long()], title="Cooperators vs defectors",
                  interactive="paint", caption=f"generation {gen} · b = {p['temptation']:.2f} · {share:.1%} cooperate",
                  force=True)
        if ctx.sleep(1.0 / p["fps"]):
            break
    ctx.result({"generations": gen, "final_cooperators": coop.mean().item()})
