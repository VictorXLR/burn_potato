# 🥔 GPU Potato

A live, pluggable playground for heating up your GPU. Pick an experiment in the browser and watch
it stream in real time. Most of them react to your mouse. Tweak parameters while they run, or
drop in your own experiment as a single Python file.

Runs on **CUDA**, **Apple Silicon (MPS)** or plain **CPU**, so every experiment works on any machine
(a CPU just makes for a cooler potato).

## Quick start

```bash
pip install -r requirements.txt        # or: pip install -e ".[telemetry]"
python -m potato serve --open          # dashboard on http://localhost:8050
```

Headless, in the terminal:

```bash
python -m potato list -v                               # every experiment and its parameters
python -m potato run burn -p dtype=fp16 -d 60          # one minute of half-precision heat
python -m potato run mandelbrot --save-frames frames   # write the zoom as PNGs
python -m potato run potato_score                      # benchmark suite → one number
python -m potato info                                  # device + live telemetry
```

The old entry points still work: `python burn_potato.py 1` … `7` and `python viz_potato.py`.

## Experiments

| Category | Experiment | What you get |
|---|---|---|
| Stress | **Burn the Potato** (`burn`) | Sustained matmul / memory / mixed load with a live duty-cycle knob and throughput chart |
| Benchmarks | **Matmul Benchmark** | TFLOPS across sizes × precisions (fp32 / fp16 / bf16) |
| | **Memory Bandwidth** | Copy, fill, reduce and PCIe host↔device GB/s across buffer sizes |
| | **CNN Throughput** | Images/s for a configurable CNN, inference or training, optional AMP |
| | **Potato Score** | Mini-suite folded into one score, with a leaderboard on the Results page |
| Fractals & Art | **Fractal Explorer** | Mandelbrot, Burning Ship, Tricorn, Multibrot. Click/scroll to zoom, auto-dive, fp64 deep zoom |
| | **Julia Morph** | Julia sets morphing as *c* orbits. Click to pick *c* |
| | **Strange Attractors** | Millions of particles on Clifford / De Jong maps, rendered as a glowing density field. Click for random parameters |
| Game Theory | **Replicator Dynamics** | RPS, RPSLS, Hawk–Dove, Stag Hunt, iterated PD, custom matrices or thousands of random strategies. Live simplex portrait you can click |
| | **Evolution of Cooperation** | Axelrod-style tournament of memory-one strategies on the GPU, with noise, mutation and selection |
| | **Spatial Prisoner's Dilemma** | Nowak–May kaleidoscopes. Paint defectors with the mouse |
| Simulations | **Life-like Automata** | Any B/S rule (Conway, HighLife, Day & Night…), glowing trails, paint new cells |
| | **Reaction–Diffusion** | Gray–Scott Turing patterns with presets. Paint chemicals, slide feed/kill live |
| | **Galaxy Collider** | Direct O(N²) gravity for tens of thousands of stars: two spiral galaxies collide |
| Statistics | **GPU Noise Lab** | Random-number throughput, live histograms and moments (incl. Cauchy and a CLT demo) |
| Plugins | **Plasma** | The example plugin. Copy it to start your own |

Parameters marked ⚡ **live** can be changed while an experiment runs. Telemetry in the sidebar
(GPU temperature, utilization, power, clocks, VRAM; CPU and RAM) comes from NVML when
`nvidia-ml-py` is installed, otherwise from `nvidia-smi`, `psutil` or the OS. The potato in the
header glows as your hardware heats up.

## Write your own experiment

Any `*.py` file in `./plugins` (or in a directory listed in `$POTATO_PLUGINS`) is loaded automatically.
**Reload plugins** in the dashboard picks up new files without a restart.

```python
from potato.registry import experiment, Int, Float

@experiment("ripples", title="Ripples", category="Plugins",
            params=[Int("size", 512, 64, 2048), Float("speed", 1.0, 0, 5, live=True)])
def ripples(ctx):
    """Shown in the dashboard as the description."""
    import torch
    y, x = torch.meshgrid(*(torch.linspace(-1, 1, ctx.params["size"], device=ctx.device),) * 2, indexing="ij")
    t = 0.0
    while not ctx.stopped:
        t += 0.05 * ctx.params["speed"]                 # live params update in place
        for ev in ctx.events():                         # clicks / drags / wheel from the browser
            ctx.log(f"clicked at {ev['x']:.2f}, {ev['y']:.2f}")
        ctx.image("waves", torch.sin(10 * (x**2 + y**2).sqrt() - t), cmap="viridis", interactive="pick")
        if ctx.every(0.5):
            ctx.series("clock", {"t": t})
```

The `ctx` API:

| Call | Renders as |
|---|---|
| `ctx.image(key, tensor, cmap=…, interactive="zoom"/"pick"/"paint")` | Live image (HxW scalar field or HxWx3 RGB). Colormapping and downscaling happen on the GPU, and frames over the fps budget are skipped before any copy |
| `ctx.series(key, {"name": value, …})` | Multi-series line chart with hover readout |
| `ctx.bars(key, labels, values or {series: values})` | (Grouped) bar chart |
| `ctx.stats(key, {…})` · `ctx.log(text)` · `ctx.progress(0..1)` | Stat tiles, log console, progress bar |
| `ctx.result({…})` | Saved to `./results/*.json` and listed on the Results page |
| `ctx.events()` · `ctx.changed(*names)` · `ctx.set_param(name, v)` | Interaction, live-param change detection, pushing params back to the UI |
| `ctx.stopped` · `ctx.sleep(s)` · `ctx.every(s)` · `ctx.sync()` | Cooperative stop, interruptible sleep, rate limiting, device sync |

## Stream from anything

Other processes, in any language, can feed the dashboard over HTTP:

```bash
curl -X POST localhost:8050/api/ingest -H 'content-type: application/json' -d '{
  "run": "my-training", "title": "ResNet on my data",
  "events": [{"kind": "series", "key": "loss", "values": {"train": 0.42}, "step": 100},
             {"kind": "log", "text": "epoch 3 done"}]}'
```

## How it scales

* **Coalescing hub**: experiments publish as fast as they like. Images, bars and stats are latest-wins and
  series are batched, so a 1000 fps simulation costs the browser no more than a 30 fps one.
* **GPU-side rendering**: colormaps and downscaling run on the device, so only a small uint8 frame crosses
  PCIe, PNG-encoded with zlib.
* **One WebSocket per viewer, bounded queues**: images go only to viewers looking at that run. A slow
  viewer is resynced from a snapshot instead of slowing everyone down or growing memory.
* **Concurrent runs**: several experiments can run side by side in their own threads (`--max-runs`).
  Finished runs are pruned, and every run supports cooperative stop.
* **Canvas charts with decimation, no frontend build or dependencies**: the dashboard is three static
  files and works offline.

Server options: `python -m potato serve --host 0.0.0.0 --port 8050 --fps 24 --max-side 720 --max-runs 8`,
and `--device cuda:1` (or `POTATO_DEVICE`) to pick a device.

## Development

```bash
pip install -e ".[dev]"
pytest -q          # every experiment is smoke-tested on CPU, plus the API and WebSocket protocol
```

## Safety note

This project makes your hardware work hard on purpose. Modern GPUs throttle and protect themselves,
but keep an eye on the telemetry sidebar. The **duty** knob on *Burn the Potato* lets you hold a
gentler load.
