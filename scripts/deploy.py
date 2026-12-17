#!/usr/bin/env python3
"""RM75 点到达策略统一部署薄入口：所有设备写操作与运动均需显式传入 --execute。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.deployment.policy import DEFAULT_FIXED_TARGET, DEFAULT_MODEL, export_actor
from src.deployment.runtime import (
    check_model,
    inspect_device,
    run_policy,
    write_json,
)
from src.deployment.safety import load_config


def print_motion_brief(command: str, report: dict, output_dir: Path) -> None:
    """在 --brief 模式下打印紧凑的回位或单回合策略结果摘要。"""
    if report.get("error"):
        print(
            f"{output_dir.name} 失败：{report['error']}，日志 {output_dir / 'summary.json'}",
            file=sys.stderr,
            flush=True,
        )
    elif command == "prepare-start":
        print(
            f"{output_dir.name} 回位完成，状态 {report['entry_arm_status']} → 0",
            flush=True,
        )
    else:
        result = (
            "达到门限" if report["position_threshold_observed"] else "未达到门限"
        )
        distance = report.get("final_distance_m")
        distance_text = (
            f"，模型距离 {distance * 100:.2f} cm" if distance is not None else ""
        )
        stopped = (
            "已确认停稳"
            if report.get("stationary_feedback_confirmed")
            else "无停稳确认"
        )
        print(
            f"seed={report['seed']} {result}，策略 {report['elapsed_s']:.2f} s"
            f"{distance_text}，{stopped}",
            flush=True,
        )


def main() -> int:
    """解析部署子命令、校验参数门控并分派至对应离线或真机流程。"""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "command",
        choices=(
            "export",
            "probe",
            "feedback-setup",
            "model",
            "shadow",
            "prepare-start",
            "run",
        ),
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--actor-dir", type=Path, default=ROOT / "assets/model/point_actor"
    )
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--brief",
        action="store_true",
        help="Print a compact motion summary while retaining the full report on disk",
    )
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--seed", type=int, default=42)
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument("--target-pos", type=float, nargs=3)
    targets.add_argument("--random-target", action="store_true")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Explicitly authorize feedback reconfiguration or real motion",
    )
    parser.add_argument(
        "--from-software-stop",
        action="store_true",
        help="Operator confirms status 9 came from a software trajectory stop",
    )
    cli = parser.parse_args()

    if cli.brief and cli.command not in ("prepare-start", "run"):
        parser.error("--brief is only supported by prepare-start and run")
    if cli.from_software_stop and cli.command != "prepare-start":
        parser.error(
            "--from-software-stop is only supported by prepare-start"
        )
    write_commands = ("feedback-setup", "prepare-start", "run")
    if cli.execute != (cli.command in write_commands):
        parser.error(
            "feedback-setup, prepare-start and run require --execute; other commands reject it"
        )
    if cli.command != "export" and cli.config is None:
        parser.error("--config is required")
    if cli.seconds is None:
        cli.seconds = (
            0.0
            if cli.command in ("probe", "feedback-setup", "model", "export")
            else 5.0
        )
    if not np.isfinite(cli.seconds) or not 0 <= cli.seconds <= 120:
        parser.error("--seconds must be finite and in [0,120]")
    if cli.command in ("run", "shadow") and cli.seconds < 1:
        parser.error("run/shadow require --seconds >= 1")
    if cli.target_pos is not None and not np.isfinite(cli.target_pos).all():
        parser.error("Target must be finite robot-base XYZ")
    if cli.output_dir.exists():
        parser.error("Select a new output directory")

    torch.set_num_threads(1)
    if cli.command == "export":
        report = export_actor(cli.model_path, cli.output_dir)
    else:
        config = load_config(cli.config, cli.command)
        cli.output_dir.mkdir(parents=True)
        write_json(cli.output_dir / "site_config.json", config)
        if cli.command == "model":
            report = check_model(cli.actor_dir, config)
            write_json(cli.output_dir / "summary.json", report)
        elif cli.command in ("probe", "feedback-setup"):
            report = inspect_device(cli, config)
        else:
            if cli.target_pos is None and not cli.random_target:
                cli.target_pos = DEFAULT_FIXED_TARGET
            report = run_policy(cli, config)

    if cli.brief:
        print_motion_brief(cli.command, report, cli.output_dir)
    else:
        print(json.dumps(report, indent=2, allow_nan=False))
    return 1 if report.get("error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
