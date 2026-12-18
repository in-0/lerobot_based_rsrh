#!/usr/bin/env python
"""Run a GIFT-VLA checkpoint on one observation and print the action chunk."""

from __future__ import annotations

import argparse

import torch

from lerobot.policies.gift_vla.runtime import load_policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch", required=True, help="observation tensors, without action targets")
    parser.add_argument("--model", default="/ckpts/Qwen3.5-4B")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    policy = load_policy(args.model, args.checkpoint, args.device)
    batch = torch.load(args.batch, map_location=args.device, weights_only=True)
    with torch.no_grad():
        actions = policy(batch)["actions"]
    print(actions.detach().cpu())


if __name__ == "__main__":
    main()
