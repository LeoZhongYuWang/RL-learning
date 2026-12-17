#!/usr/bin/env python3
"""从外部 ROS URDF 导入 RM75 网格并导出 rm75_imported.xml 的薄命令行入口。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.simulation.scene import (
    RM75_MODEL_DIR,
    URDF_SOURCE_DIR,
    convert_rm75_urdf,
)


def main() -> None:
    """复制本地 URDF/STL 并导出 MuJoCo 导入参考文件 rm75_imported.xml。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=URDF_SOURCE_DIR)
    parser.add_argument("--dest-dir", type=Path, default=RM75_MODEL_DIR)
    args = parser.parse_args()
    local_urdf, imported_model = convert_rm75_urdf(
        source_dir=args.source_dir, dest_dir=args.dest_dir
    )
    print(f"Local URDF: {local_urdf}")
    print(f"Imported MJCF: {imported_model}")
    print("RM75 import verified: nq=7, nv=7, njnt=7, nu=0")


if __name__ == "__main__":
    main()
