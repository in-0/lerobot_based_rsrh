#!/usr/bin/env python
"""Score a GIFT-VLA checkpoint on one prepared batch (.pt).

The batch uses the keys documented on ``GiftVLAPolicy.forward``, including
``action`` when an action loss should be reported.
"""

from __future__ import annotations

import argparse

import torch

from lerobot.policies.gift_vla.runtime import load_policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch", required=True, help="torch.save'd dict of model inputs")
    parser.add_argument("--model", default="/ckpts/Qwen3.5-4B")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    policy = load_policy(args.model, args.checkpoint, args.device)
    batch = torch.load(args.batch, map_location=args.device, weights_only=True)
    with torch.no_grad():
        out = policy(batch)
    print({k: float(v) if v.ndim == 0 else tuple(v.shape) for k, v in out.items()})


if __name__ == "__main__":
    main()
