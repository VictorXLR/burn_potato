"""Backwards-compatible entry point for the dashboard: same as `python -m potato serve`."""

import sys

from potato.cli import main

if __name__ == "__main__":
    sys.exit(main(["serve", *sys.argv[1:]]))
