#!/usr/bin/env python3
"""独立 RM75 MuJoCo 场景查看器（无需策略模型），支持交互窗口与离屏渲染检查。"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from src.simulation.collision import build_collision_model, classify_contacts
from src.simulation.controller import apply_position_ctrl, ee_pos
from src.simulation.scene import (
    DEFAULT_HOME_Q,
    DEFAULT_START_POS,
    RM75_SCENE_XML,
    build_rm75_scene,
    update_visualization_sites,
)

import mujoco as mj


def parse_args() -> argparse.Namespace:
    """解析独立场景查看器的命令行参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene-xml",
        type=Path,
        default=RM75_SCENE_XML,
        help="MuJoCo scene.xml 路径，默认 model/rm75/scene.xml。",
    )
    parser.add_argument(
        "--direction",
        action="store_true",
        help="显示方向到达任务的向下切入方向指示圆柱。",
    )
    parser.add_argument(
        "--q",
        type=float,
        nargs=7,
        default=None,
        metavar=("J1", "J2", "J3", "J4", "J5", "J6", "J7"),
        help="可选七轴初始关节角（rad），默认使用 home 姿态。",
    )
    parser.add_argument(
        "--target-pos",
        type=float,
        nargs=3,
        default=(-0.4, 0.0, 0.2905),
        metavar=("X", "Y", "Z"),
        help="示例目标点可视化位置（基座系，米）。",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="无窗口模式：仅打印场景体检信息，配合 --render 可输出离屏 PNG。",
    )
    parser.add_argument(
        "--render",
        type=Path,
        default=None,
        help="在 --headless 模式下离屏渲染并保存 PNG 图像路径。",
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    return parser.parse_args()


def _save_png(rgb: np.ndarray, output_path: Path) -> None:
    """将 RGB 图像数组保存为 PNG 文件。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image

        Image.fromarray(rgb).save(output_path)
        return
    except ImportError:
        pass
    import cv2

    cv2.imwrite(str(output_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def main() -> None:
    """加载 RM75 场景、校验构型并启动交互窗口或离屏渲染。"""
    args = parse_args()
    scene = build_rm75_scene(
        args.scene_xml, require_direction=args.direction
    )
    collision_model = build_collision_model(
        scene.model,
        table_geom_ids=scene.table_geom_ids,
        floor_geom_id=scene.floor_geom_id,
    )

    q_init = (
        np.asarray(args.q, dtype=np.float64)
        if args.q is not None
        else DEFAULT_HOME_Q.copy()
    )
    scene.data.qpos[: scene.nq] = q_init
    scene.data.qvel[:] = 0.0
    apply_position_ctrl(scene.data, q_init, nu=scene.nu)
    goal_pos = np.asarray(args.target_pos, dtype=np.float64)
    update_visualization_sites(
        scene.model,
        start_sid=scene.start_sid,
        goal_sid=scene.goal_sid,
        goal_direction_sid=scene.goal_direction_sid,
        start_pos=DEFAULT_START_POS,
        goal_pos=goal_pos,
        goal_direction=np.array([0.0, 0.0, -1.0], dtype=np.float64),
    )
    tcp = ee_pos(scene.model, scene.data, scene.ee_sid)
    contacts = classify_contacts(scene.model, scene.data, collision_model)

    print(f"Scene XML: {args.scene_xml}")
    print(f"Joints={scene.nq}, Actuators={scene.nu}, Robot geoms={len(collision_model.robot_geom_ids)}")
    print(f"Initial q (rad): {np.round(q_init, 4).tolist()}")
    print(f"TCP pos (m):     {np.round(tcp, 4).tolist()}")
    print(f"Goal pos (m):    {np.round(goal_pos, 4).tolist()}")
    print(f"Collisions:      {len(contacts)}")

    if args.headless:
        if args.render is not None:
            renderer = mj.Renderer(
                scene.model, height=args.height, width=args.width
            )
            try:
                renderer.update_scene(scene.data)
                rgb = renderer.render()
            finally:
                renderer.close()
            _save_png(rgb, args.render)
            print(f"Rendered preview saved to: {args.render} ({rgb.shape[1]}x{rgb.shape[0]})")
        return

    try:
        import mujoco.viewer as mjv

        if sys.platform == "darwin" and not os.path.basename(
            sys.executable
        ).startswith("mjpython"):
            raise RuntimeError("macOS built-in viewer requires mjpython")
        print("[ViewScene] 右侧面板可调整执行器滑块，关闭窗口退出。")
        with mjv.launch_passive(scene.model, scene.data) as viewer:
            while viewer.is_running():
                apply_position_ctrl(scene.data, q_init, nu=scene.nu)
                mj.mj_step(scene.model, scene.data)
                viewer.sync()
    except Exception as exc:
        print(f"Built-in viewer unavailable ({exc}), trying mujoco-python-viewer...")
        import mujoco_viewer

        viewer = mujoco_viewer.MujocoViewer(scene.model, scene.data)
        try:
            while True:
                apply_position_ctrl(scene.data, q_init, nu=scene.nu)
                mj.mj_step(scene.model, scene.data)
                viewer.render()
        except KeyboardInterrupt:
            pass
        finally:
            viewer.close()


if __name__ == "__main__":
    main()
