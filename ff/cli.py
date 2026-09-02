"""Command-line entry point: ``python -m ff <command>`` (implemented in a later step)."""

from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ff", description="Fantasy football ML system")
    p.add_argument("--league", default=None, help="path to league YAML (default configs/league.yaml)")
    sub = p.add_subparsers(dest="command")
    for name in ("update-data", "build-features", "train", "backtest", "project", "draft-board", "draft",
                 "sync", "lineup", "waivers", "trade", "sim", "report"):
        sub.add_parser(name)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.command:
        build_parser().print_help()
        return 0
    print(f"command {args.command!r} not implemented yet", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
