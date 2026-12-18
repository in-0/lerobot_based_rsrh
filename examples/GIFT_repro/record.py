#!/usr/bin/env python
"""Record a demonstration episode for later GIFT target extraction.

Robot I/O is not wired yet. This entry point reserves the LeRobot-style
record command and checks that the output directory can be created.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="LeRobot dataset repo id or local root")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-episodes", type=int, default=1)
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"record target={args.dataset} episodes={args.num_episodes} dir={out}")


if __name__ == "__main__":
    main()
