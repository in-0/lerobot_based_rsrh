#!/usr/bin/env python
"""Teleoperate entry point for collecting GIFT demonstrations.

Hardware drivers are not attached. The command records the robot and
teleoperator names so a later session can bind them the same way as the
other examples under ``examples/``.
"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", default="so100_follower")
    parser.add_argument("--teleop", default="so100_leader")
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()
    print(f"teleoperate robot={args.robot} teleop={args.teleop} fps={args.fps}")


if __name__ == "__main__":
    main()
