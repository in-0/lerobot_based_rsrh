#!/usr/bin/env python
"""Evaluate a qwen35_action LIBERO checkpoint with ``lerobot-eval``.

Writes suite success rates to ``eval_info.json``, a compact
``performance_summary.txt``, a full ``eval.log``, and the rollout videos from
the performance run. The checkpoint and the Qwen3.5-4B backbone are local paths.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TextIO

# Each standard suite has 10 tasks. ``lerobot-eval`` saves the rollout video
# under ``videos/<suite>_<task_id>/``.
PERF_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")

LIBERO_PKG = Path("/lerobot/.venv/lib/python3.12/site-packages/libero/libero")
ASSET_DIR = Path("/data/VLA_DATASET/libero-assets")
PACKAGE_ASSET_DIR = LIBERO_PKG / "assets"


def ensure_libero_assets() -> None:
    """Point the installed LIBERO package at the assets already on disk.

    The package only treats ``libero/libero/assets`` as local. Without this
    link it re-downloads ``lerobot/libero-assets``.
    """
    if not ASSET_DIR.is_dir():
        raise FileNotFoundError(f"LIBERO assets not found at {ASSET_DIR}")
    if PACKAGE_ASSET_DIR.is_symlink() or PACKAGE_ASSET_DIR.exists():
        if PACKAGE_ASSET_DIR.resolve() == ASSET_DIR.resolve():
            return
        raise FileExistsError(f"{PACKAGE_ASSET_DIR} exists and is not {ASSET_DIR}")
    PACKAGE_ASSET_DIR.symlink_to(ASSET_DIR, target_is_directory=True)


def ensure_libero_config() -> None:
    """LIBERO asks for paths on first import when ``~/.libero/config.yaml`` is missing."""
    ensure_libero_assets()
    config_path = Path.home() / ".libero" / "config.yaml"
    if config_path.is_file():
        return
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        "\n".join(
            [
                f"assets: {ASSET_DIR}",
                f"bddl_files: {LIBERO_PKG / 'bddl_files'}",
                f"datasets: {LIBERO_PKG.parent / 'datasets'}",
                f"init_states: {LIBERO_PKG / 'init_files'}",
                "",
            ]
        ),
        encoding="utf-8",
    )


class _Tee:
    def __init__(self, *streams: TextIO) -> None:
        self.streams = streams

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def _compact_metrics(metrics: dict) -> dict:
    return {
        key: metrics[key]
        for key in ("avg_sum_reward", "avg_max_reward", "pc_success", "n_episodes", "eval_s", "eval_ep_s")
        if key in metrics
    }


def write_performance_summary(output_dir: Path, policy_path: Path, info: dict) -> dict:
    per_task = []
    for task in info.get("per_task", []):
        successes = task["metrics"]["successes"]
        n_success = int(sum(bool(x) for x in successes))
        per_task.append(
            {
                "suite": task["task_group"],
                "task_id": task["task_id"],
                "n_episodes": len(successes),
                "n_success": n_success,
                "pc_success": 100.0 * n_success / max(len(successes), 1),
                "successes": successes,
            }
        )
    summary = {
        "policy_path": str(policy_path),
        "overall": _compact_metrics(info.get("overall", {})),
        "per_suite": {name: _compact_metrics(group) for name, group in info.get("per_group", {}).items()},
        "per_task": per_task,
    }
    (output_dir / "performance_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        f"policy: {summary['policy_path']}",
        (
            f"overall: {summary['overall'].get('pc_success', float('nan')):.2f}%  "
            f"({summary['overall'].get('n_episodes', 0)} episodes)"
        ),
        "",
        "suite                 success    episodes",
    ]
    for name, group in summary["per_suite"].items():
        lines.append(f"{name:<20} {group.get('pc_success', float('nan')):6.2f}%   {group.get('n_episodes', 0)}")
    lines += ["", "suite                 task  success  n_success/n"]
    for task in per_task:
        lines.append(
            f"{task['suite']:<20} {task['task_id']:>4}  {task['pc_success']:6.1f}%  "
            f"{task['n_success']}/{task['n_episodes']}"
        )
    (output_dir / "performance_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def run_eval(
    *,
    policy_path: Path,
    output_dir: Path,
    task: str,
    n_episodes: int,
    seed: int,
) -> dict:
    cmd = [
        "lerobot-eval",
        f"--policy.path={policy_path}",
        "--policy.device=cuda",
        "--env.type=libero",
        f"--env.task={task}",
        "--env.observation_height=256",
        "--env.observation_width=256",
        "--env.control_mode=relative",
        "--eval.batch_size=1",
        f"--eval.n_episodes={n_episodes}",
        "--eval.use_async_envs=false",
        f"--seed={seed}",
        f"--output_dir={output_dir}",
    ]
    print(" ".join(cmd), flush=True)
    with subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
        returncode = proc.wait()
    if returncode != 0:
        raise subprocess.CalledProcessError(returncode, cmd)
    info_path = output_dir / "eval_info.json"
    return json.loads(info_path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy.path",
        dest="policy_path",
        default="/lerobot/results/train/qwen35_action_libero_50k/checkpoints/021000/pretrained_model",
    )
    parser.add_argument("--output_dir", default="/lerobot/results/eval/qwen35_action_libero")
    parser.add_argument("--n_episodes", type=int, default=10, help="Episodes per task for the success-rate run.")
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args()

    policy_path = Path(args.policy_path)
    if not (policy_path / "config.json").is_file():
        raise FileNotFoundError(f"Checkpoint not found: {policy_path}")
    if shutil.which("lerobot-eval") is None:
        raise FileNotFoundError("lerobot-eval is not on PATH")

    os.environ.setdefault("MUJOCO_GL", "egl")
    ensure_libero_config()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "eval.log"
    summary_path = output_dir / "summary.json"

    with log_path.open("a", encoding="utf-8") as log_file:
        stdout = sys.stdout
        stderr = sys.stderr
        sys.stdout = _Tee(stdout, log_file)
        sys.stderr = _Tee(stderr, log_file)
        try:
            info = run_eval(
                policy_path=policy_path,
                output_dir=output_dir / "performance",
                task=",".join(PERF_SUITES),
                n_episodes=args.n_episodes,
                seed=args.seed,
            )
            summary = {
                "policy_path": str(policy_path),
                "performance": write_performance_summary(output_dir, policy_path, info),
            }
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print((output_dir / "performance_summary.txt").read_text(encoding="utf-8"), flush=True)
            print(f"Wrote {summary_path}", flush=True)
            print(f"Wrote {output_dir / 'performance_summary.txt'}", flush=True)
            print(f"Wrote {log_path}", flush=True)
        finally:
            sys.stdout = stdout
            sys.stderr = stderr


if __name__ == "__main__":
    sys.exit(main())
