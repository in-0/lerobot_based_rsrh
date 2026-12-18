#!/usr/bin/env python
"""Replay recorded actions from a LeRobot dataset episode."""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--episode", type=int, default=0)
    args = parser.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(args.dataset)
    print(f"replay episode={args.episode} frames={ds.meta.total_frames} root={ds.root}")


if __name__ == "__main__":
    main()
