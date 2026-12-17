from __future__ import annotations

import argparse
import asyncio
import sys

from hotel_agent.config import Settings
from hotel_agent.engine import HotelEngine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hotel-run",
        description="Run the automated Azzurro Hotel operations agent.",
    )
    parser.add_argument(
        "--no-ui",
        action="store_true",
        help="Disable the live Rich terminal UI and log plain output.",
    )
    return parser


def cli(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings.from_env()
    if not settings.api_key:
        print("Error: HOTEL_API_KEY is not set in .env or environment.", file=sys.stderr)
        return 2

    use_ui = (not args.no_ui) and sys.stdout.isatty()
    engine = HotelEngine(settings=settings, use_ui=use_ui)
    try:
        asyncio.run(engine.run())
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
