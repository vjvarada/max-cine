"""`python -m maxcine.app [--mock]`: run the control server."""

from __future__ import annotations

import argparse
import sys

import uvicorn

from .backend import LiveBackend, MockBackend
from .server import DEFAULT_PORT, create_app

LOOPBACK = {"127.0.0.1", "localhost"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="maxcine.app", description="Max Cine control service")
    parser.add_argument("--mock", action="store_true", help="use the mock backend (no renderer, no capture)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)
    if args.host not in LOOPBACK:
        print(f"refusing non-loopback host {args.host!r}: the control API is local only", file=sys.stderr)
        return 2
    backend = MockBackend() if args.mock else LiveBackend()
    app = create_app(backend, port=args.port)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
