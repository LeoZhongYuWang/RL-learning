"""RM75 场景装配、MJCF 模型构建、索引校验与 URDF 资源导入。"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import sys

import numpy as np


def ensure_mujoco_gl() -> None:
    """在导入 MuJoCo 前按平台与显示环境设置默认渲染后端。"""
    if sys.platform == "darwin":
        os.environ.setdefault("MUJOCO_GL", "glfw")
    elif not os.environ.get("DISPLAY"):
        os.environ.setdefault("MUJOCO_GL", "egl")


ensure_mujoco_gl()

import mujoco as mj
from dm_control import mjcf


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RM75_MODEL_DIR = PROJECT_ROOT / "model" / "rm75"
RM75_SCENE_XML = RM75_MODEL_DIR / "scene.xml"

JOINT_NAMES = [f"joint_{i}" for i in range(1, 8)]
ACTUATOR_NAMES = [f"joint_{i}_pos" for i in range(1, 8)]
TABLE_NAMES = ("table_1", "table_2")
TABLE_HALF_SIZE = np.array([0.8 / 2, 1.2 / 2, 0.1405 / 2], dtype=np.float64)
TABLE_HEIGHT = 0.0
TABLE_XY = np.array([0.3 + 0.8 / 2, 0.1405 / 2], dtype=np.float64)

DEFAULT_HOME_Q = np.array(
    [-0.003093, 0.447318, 0.003770, 1.458466, -0.000539, 0.552761, 0.0],
    dtype=np.float64,
)
DEFAULT_START_POS = np.array([0.4, 0.0, 0.1405 + 0.150], dtype=np.float64)

URDF_SOURCE_DIR = Path(
    "/home/zhongyu/Realman_Control/Rl_ws/src/harvest_arm_rm/urdf/urdf_rm75"
)
URDF_PACKAGE_PREFIX = "package://harvest_arm_rm/urdf/urdf_rm75/"
URDF_MESH_FILENAMES = [
    "base_link.STL",
    *[f"link_{index}.STL" for index in range(1, 8)],
]


@dataclass
class RM75Scene:
    """封装编译后的 RM75 MuJoCo 模型、数据及关键实体索引。"""

    model: mj.MjModel
    data: mj.MjData
    nq: int
    nu: int
    ee_site_name: str
    geom_name2id: dict[str, int]
    site_name2id: dict[str, int]
    ee_sid: int
    start_sid: int
    goal_sid: int
    goal_direction_sid: int
    table_names: list[str]
    table_geom_ids: set[int]
    floor_geom_id: int


def build_rm75_scene(
    scene_xml: Path = RM75_SCENE_XML,
    *,
    require_direction: bool = False,
) -> RM75Scene:
    """加载 RM75 场景 XML、装配双桌与可视化标记并校验七轴映射。"""
    scene = mjcf.from_path(str(scene_xml))
    world = scene.worldbody

    ee_site = scene.find("site", "ee_site")
    if ee_site is None:
        raise RuntimeError("RM75 model must define site 'ee_site' on link_7")

    table_centers = [
        np.array(
            [TABLE_XY[0], TABLE_XY[1], TABLE_HEIGHT + TABLE_HALF_SIZE[2]],
            dtype=np.float64,
        ),
        np.array(
            [-TABLE_XY[0], TABLE_XY[1], TABLE_HEIGHT + TABLE_HALF_SIZE[2]],
            dtype=np.float64,
        ),
    ]
    for name, center in zip(TABLE_NAMES, table_centers):
        world.add(
            "geom",
            name=name,
            type="box",
            size=TABLE_HALF_SIZE,
            pos=center.tolist(),
            rgba=[0.6, 0.4, 0.3, 1.0],
            friction=[0.6, 0.005, 0.0001],
        )

    world.add(
        "site",
        name="start_site",
        size=[0.012],
        rgba=[1.0, 0.2, 0.2, 0.9],
        pos=[0, 0, 1],
    )
    world.add(
        "site",
        name="goal_site",
        size=[0.012],
        rgba=[0.2, 1.0, 0.2, 0.9],
        pos=[0, 0, 1],
    )
    world.add(
        "site",
        name="goal_direction_site",
        type="cylinder",
        size=[0.004, 0.08],
        pos=[0, 0, 1],
        quat=[0, 1, 0, 0],
        rgba=[0.1, 0.9, 0.2, 0.85],
    )

    xml = scene.to_xml_string()
    assets = scene.get_assets()
    model = mj.MjModel.from_xml_string(xml, assets=assets)
    data = mj.MjData(model)

    actual_joints = [
        mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, i)
        for i in range(model.njnt)
    ]
    if actual_joints != JOINT_NAMES:
        raise RuntimeError(f"Unexpected RM75 joint order: {actual_joints}")

    actual_actuators = [
        mj.mj_id2name(model, mj.mjtObj.mjOBJ_ACTUATOR, i)
        for i in range(model.nu)
    ]
    if actual_actuators != ACTUATOR_NAMES:
        raise RuntimeError(
            f"Unexpected RM75 actuator order: {actual_actuators}"
        )

    actuator_joints = [
        mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, int(joint_id))
        for joint_id in model.actuator_trnid[:, 0]
    ]
    if actuator_joints != JOINT_NAMES:
        raise RuntimeError(
            f"RM75 actuator-to-joint mapping is incorrect: {actuator_joints}"
        )

    geom_name2id = {
        mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, i): i
        for i in range(model.ngeom)
    }
    site_name2id = {
        mj.mj_id2name(model, mj.mjtObj.mjOBJ_SITE, i): i
        for i in range(model.nsite)
    }
    ee_sid = site_name2id["ee_site"]
    start_sid = site_name2id["start_site"]
    goal_sid = site_name2id["goal_site"]
    goal_direction_sid = site_name2id["goal_direction_site"]
    model.site_rgba[goal_direction_sid, 3] = 0.85 if require_direction else 0.0

    table_names = list(TABLE_NAMES)
    table_geom_ids = {geom_name2id[name] for name in table_names}
    floor_geom_id = geom_name2id["floor"]

    return RM75Scene(
        model=model,
        data=data,
        nq=7,
        nu=7,
        ee_site_name="ee_site",
        geom_name2id=geom_name2id,
        site_name2id=site_name2id,
        ee_sid=ee_sid,
        start_sid=start_sid,
        goal_sid=goal_sid,
        goal_direction_sid=goal_direction_sid,
        table_names=table_names,
        table_geom_ids=table_geom_ids,
        floor_geom_id=floor_geom_id,
    )


def update_visualization_sites(
    model: mj.MjModel,
    *,
    start_sid: int,
    goal_sid: int,
    goal_direction_sid: int,
    start_pos: np.ndarray | None,
    goal_pos: np.ndarray | None,
    goal_direction: np.ndarray,
) -> None:
    """同步起点、目标点及方向任务切入方向圆柱在仿真中的位置。"""
    if start_pos is not None:
        model.site_pos[start_sid] = start_pos
    if goal_pos is None:
        return
    model.site_pos[goal_sid] = goal_pos
    model.site_pos[goal_direction_sid] = goal_pos - 0.08 * goal_direction


def copy_urdf_source_assets(
    source_dir: Path = URDF_SOURCE_DIR,
    dest_dir: Path = RM75_MODEL_DIR,
) -> Path:
    """从外部 ROS 包复制 RM75 的 URDF 与八个 STL 网格到本地模型目录。"""
    source_urdf = source_dir / "RM75.urdf"
    source_mesh_dir = source_dir / "meshes"
    if not source_urdf.is_file():
        raise FileNotFoundError(source_urdf)
    if not source_mesh_dir.is_dir():
        raise FileNotFoundError(source_mesh_dir)

    dest_dir.mkdir(parents=True, exist_ok=True)
    destination_mesh_dir = dest_dir / "meshes"
    destination_mesh_dir.mkdir(parents=True, exist_ok=True)

    for mesh_filename in URDF_MESH_FILENAMES:
        source_mesh = source_mesh_dir / mesh_filename
        if not source_mesh.is_file():
            raise FileNotFoundError(source_mesh)
        shutil.copy2(source_mesh, destination_mesh_dir / mesh_filename)

    urdf_text = source_urdf.read_text(encoding="utf-8")
    if URDF_PACKAGE_PREFIX not in urdf_text:
        raise RuntimeError(
            f"Expected ROS package prefix is absent: {URDF_PACKAGE_PREFIX}"
        )
    local_urdf_text = urdf_text.replace(URDF_PACKAGE_PREFIX, "")
    if "package://" in local_urdf_text:
        raise RuntimeError(
            "The copied RM75 URDF still contains unresolved package:// paths."
        )

    local_urdf = dest_dir / "RM75.urdf"
    local_urdf.write_text(local_urdf_text, encoding="utf-8")
    return local_urdf


def validate_imported_rm75_model(model: mj.MjModel) -> None:
    """校验由 URDF 导入的 MuJoCo 模型是否具备预期七轴自由度与顺序。"""
    dimensions = (model.nq, model.nv, model.njnt, model.nu)
    if dimensions != (7, 7, 7, 0):
        raise RuntimeError(
            "Unexpected RM75 imported model dimensions: "
            f"nq={model.nq}, nv={model.nv}, njnt={model.njnt}, nu={model.nu}"
        )
    joint_names = [
        mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, index)
        for index in range(model.njnt)
    ]
    if joint_names != JOINT_NAMES:
        raise RuntimeError(f"Unexpected RM75 joint order: {joint_names}")


def convert_rm75_urdf(
    source_dir: Path = URDF_SOURCE_DIR,
    dest_dir: Path = RM75_MODEL_DIR,
) -> tuple[Path, Path]:
    """复制本地 URDF/STL 并导出 MuJoCo 原始导入文件 rm75_imported.xml。"""
    local_urdf = copy_urdf_source_assets(
        source_dir=source_dir, dest_dir=dest_dir
    )
    model = mj.MjModel.from_xml_path(str(local_urdf))
    validate_imported_rm75_model(model)
    imported_model_path = dest_dir / "rm75_imported.xml"
    mj.mj_saveLastXML(str(imported_model_path), model)
    return local_urdf, imported_model_path
