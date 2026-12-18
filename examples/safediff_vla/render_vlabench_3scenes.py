#!/usr/bin/env python
"""Roll a trained SafeDiff-VLA checkpoint on three VLABench scenes and save mp4s.

One episode per task (select_poker, select_fruit, select_toy), seed 1000.
Writes <output-dir>/<task>/videos/eval_episode_0.mp4 and summary.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from lerobot.envs import make_env, make_env_pre_post_processors
from lerobot.envs.configs import VLABenchEnv
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.safediff_vla.modeling_safediff_vla import SafeDiffVLAPolicy
from lerobot.scripts.lerobot_eval import eval_policy

TASKS = ("select_poker", "select_fruit", "select_toy")
RENAME_MAP = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.second_image": "observation.images.camera2",
    "observation.images.wrist_image": "observation.images.camera3",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"loading {args.checkpoint}", flush=True)
    policy = SafeDiffVLAPolicy.from_pretrained(args.checkpoint)
    policy = policy.to(args.device)
    policy.eval()

    summary: dict = {"checkpoint": args.checkpoint, "tasks": {}}
    for task in TASKS:
        print(f"=== rollout {task} ===", flush=True)
        env_cfg = VLABenchEnv(task=task)
        envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
        env = envs[task][0]
        videos = out / task / "videos"
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=policy.config,
            pretrained_path=args.checkpoint,
            preprocessor_overrides={
                "device_processor": {"device": args.device},
                "rename_observations_processor": {"rename_map": RENAME_MAP},
            },
        )
        env_preprocessor, env_postprocessor = make_env_pre_post_processors(
            env_cfg=env_cfg, policy_cfg=policy.config
        )
        try:
            with torch.no_grad():
                info = eval_policy(
                    env=env,
                    policy=policy,
                    env_preprocessor=env_preprocessor,
                    env_postprocessor=env_postprocessor,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                    n_episodes=1,
                    max_episodes_rendered=1,
                    videos_dir=videos,
                    start_seed=args.seed,
                )
        finally:
            env.close()
        agg = info["aggregated"]
        summary["tasks"][task] = {
            "pc_success": agg["pc_success"],
            "eval_s": agg["eval_s"],
            "video_paths": info.get("video_paths", []),
        }
        print(task, agg["pc_success"], agg["eval_s"], info.get("video_paths"), flush=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print("SCENES_DONE", flush=True)


if __name__ == "__main__":
    main()
