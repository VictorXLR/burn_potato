"""Backwards-compatible entry point: `python burn_potato.py 1` still burns the potato.

The real work now lives in the `potato` package; see `python -m potato --help`.
"""

import sys

from potato.cli import main

LEGACY = {
    "1": ["burn"],
    "2": ["replicator", "-p", "game=prisoners_dilemma"],
    "3": ["replicator", "-p", "game=random", "-p", "strategies=1000"],
    "4": ["matmul_bench"],
    "5": ["mandelbrot"],
    "6": ["noise_stats"],
    "7": ["cnn_bench"],
}

if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) == 1 and args[0] in LEGACY:
        sys.exit(main(["run", *LEGACY[args[0]]]))
    if not args:
        print("Usage: python burn_potato.py [1-7]   (or: python -m potato run <experiment>)")
        for key, cmd in LEGACY.items():
            print(f"  {key}: {' '.join(cmd)}")
        print("\nFor the live dashboard: python -m potato serve --open")
        sys.exit(1)
    sys.exit(main(["run", *args]))
