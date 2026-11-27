"""``python -m agentrun`` / ``agentrun``: serve the API with background workers."""

from __future__ import annotations

import argparse
import logging


def main() -> None:
    import uvicorn

    from agentrun.app import create_app

    parser = argparse.ArgumentParser(prog="agentrun")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    uvicorn.run(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
