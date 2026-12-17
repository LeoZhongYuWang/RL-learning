#!/usr/bin/env python3
"""RM75 PPO 训练、微调与断点续训薄命令行入口。"""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tyro

from src.algorithms.ppo import Args, train


def main() -> None:
    """解析 tyro 命令行参数并启动 PPO 训练主流程。"""
    args = tyro.cli(Args)
    train(args)


if __name__ == "__main__":
    main()
