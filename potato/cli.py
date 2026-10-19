"""Command line: `python -m potato serve | list | run NAME -p key=value | info`."""

import argparse
import base64
import sys
import textwrap
import threading
import time
from pathlib import Path

from potato import registry


def _device(args):
    from potato.device import pick_device

    return pick_device(getattr(args, "device", None))


def cmd_list(args):
    experiments = registry.discover()
    by_cat = {}
    for exp in experiments.values():
        by_cat.setdefault(exp.category, []).append(exp)
    for cat in sorted(by_cat):
        print(f"\n{cat}")
        for exp in sorted(by_cat[cat], key=lambda e: e.name):
            print(f"  {exp.name:<22} {exp.title}")
            if args.verbose:
                print(textwrap.indent(textwrap.fill(" ".join(exp.description.split()), 76), " " * 6))
                for p in exp.params:
                    live = " (live)" if p.live else ""
                    print(f"      -p {p.name}={p.default!r}{live}  {p.help}")
    for err in registry.LOAD_ERRORS:
        print(f"\n⚠ failed to load {err['source']}:\n{err['error']}", file=sys.stderr)


def cmd_info(args):
    from potato.device import device_info
    from potato.metrics import MetricsSampler
    from potato.hub import Hub

    device = _device(args)
    for k, v in device_info(device).items():
        print(f"{k:>18}: {v}")
    for k, v in MetricsSampler(Hub(), device).sample().items():
        print(f"{k:>18}: {v:.2f}")


def parse_overrides(pairs):
    out = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"bad -p {pair!r}; expected key=value")
        key, value = pair.split("=", 1)
        out[key.strip()] = value
    return out


class ConsolePrinter(threading.Thread):
    """Drains the hub and prints a compact, human-friendly feed for headless runs."""

    def __init__(self, hub, frames_dir=None, interval=1.0):
        super().__init__(daemon=True)
        self.hub = hub
        self.interval = interval
        self.frames_dir = Path(frames_dir) if frames_dir else None
        self.frame_count = 0
        self.stop_event = threading.Event()
        self.latest_series = {}

    def run(self):
        while not self.stop_event.wait(self.interval):
            self.flush()
        self.flush()

    def flush(self):
        for item in self.hub.drain():
            if item["run"] == "system":
                continue
            kind = item["kind"]
            if kind == "log":
                for _, level, text in item["lines"]:
                    print(("⚠ " if level != "info" else "") + text, flush=True)
            elif kind == "series" and item["points"]:
                step, values = item["points"][-1]
                self.latest_series[item["key"]] = values
                shown = "  ".join(f"{k}={v:.4g}" for k, v in list(values.items())[:6])
                print(f"  [{item['title']}] step {step}: {shown}", flush=True)
            elif kind == "stats":
                print("  " + " | ".join(f"{k}: {v}" for k, v in item["values"].items()), flush=True)
            elif kind == "progress":
                print(f"  progress {item['value']:.0%} {item.get('label') or ''}", flush=True)
            elif kind == "image" and self.frames_dir is not None:
                self.frames_dir.mkdir(parents=True, exist_ok=True)
                self.frame_count += 1
                data = base64.b64decode(item["src"].split(",", 1)[1])
                (self.frames_dir / f"{item['key']}_{self.frame_count:05d}.png").write_bytes(data)


def cmd_run(args):
    from potato.hub import Hub
    from potato.runner import Runner

    device = _device(args)
    hub = Hub()
    runner = Runner(hub, device, results_dir=args.results, max_fps=args.fps)
    printer = ConsolePrinter(hub, frames_dir=args.save_frames)
    printer.start()
    try:
        run = runner.start(args.experiment, parse_overrides(args.param))
    except (KeyError, ValueError) as exc:
        raise SystemExit(str(exc))
    deadline = time.time() + args.duration if args.duration else None
    try:
        while run.thread.is_alive():
            run.thread.join(0.2)
            if deadline and time.time() > deadline:
                print(f"⏱ {args.duration}s elapsed, stopping")
                runner.stop(run.id)
                deadline = None
    except KeyboardInterrupt:
        print("\n🧊 stopping…")
        runner.stop(run.id)
        run.thread.join(10)
    printer.stop_event.set()
    printer.join(2)
    if run.result_file:
        print(f"💾 result saved to {Path(args.results) / run.result_file}")
    return 0 if run.status != "error" else 1


def cmd_serve(args):
    from potato.server import serve

    serve(_device(args), host=args.host, port=args.port, results_dir=args.results, open_browser=args.open,
          max_concurrent=args.max_runs, max_fps=args.fps, max_side=args.max_side)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="potato", description="🥔 GPU Potato: heat your GPU, beautifully.")
    parser.add_argument("--device", help="cuda, cuda:1, mps or cpu (default: best available / $POTATO_DEVICE)")
    parser.add_argument("--results", default="results", help="Directory for saved results")
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("serve", help="Start the live dashboard")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8050)
    p.add_argument("--open", action="store_true", help="Open a browser tab")
    p.add_argument("--max-runs", type=int, default=8, help="Concurrent experiment limit")
    p.add_argument("--fps", type=int, default=24, help="Max image frames per second per panel")
    p.add_argument("--max-side", type=int, default=720, help="Downscale streamed frames to this many pixels")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("list", help="List experiments")
    p.add_argument("-v", "--verbose", action="store_true", help="Show descriptions and parameters")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("run", help="Run one experiment headless in the terminal")
    p.add_argument("experiment")
    p.add_argument("-p", "--param", action="append", metavar="KEY=VALUE", help="Override a parameter (repeatable)")
    p.add_argument("-d", "--duration", type=float, help="Stop after this many seconds")
    p.add_argument("--save-frames", metavar="DIR", help="Write every streamed frame as PNG into DIR")
    p.add_argument("--fps", type=int, default=4, help="Frame budget when saving frames")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("info", help="Show device and telemetry")
    p.set_defaults(func=cmd_info)

    args = parser.parse_args(argv)
    if not args.command:
        args = parser.parse_args([*(sys.argv[1:] if argv is None else argv), "serve"])
    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())
