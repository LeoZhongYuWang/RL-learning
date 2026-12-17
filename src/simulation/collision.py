"""RM75 碰撞体识别、邻接连杆过滤与接触事实查询。"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco as mj


@dataclass(frozen=True)
class RM75CollisionModel:
    """保存 RM75 碰撞检测所需的几何体集合与合法邻接连杆对。"""

    robot_geom_ids: frozenset[int]
    base_geom_ids: frozenset[int]
    table_geom_ids: frozenset[int]
    floor_geom_id: int
    allowed_adjacent_robot_geom_pairs: frozenset[frozenset[int]]


def build_collision_model(
    model: mj.MjModel,
    *,
    table_geom_ids: set[int],
    floor_geom_id: int,
) -> RM75CollisionModel:
    """提取底座与七个连杆碰撞体并生成相邻连杆的结构接触白名单。"""
    link_body_ids = {
        f"link_{index}": mj.mj_name2id(
            model, mj.mjtObj.mjOBJ_BODY, f"link_{index}"
        )
        for index in range(1, 8)
    }
    if -1 in link_body_ids.values():
        raise RuntimeError("RM75 link body lookup failed")

    link_geom_ids = {
        link_name: {
            geom_id
            for geom_id in range(model.ngeom)
            if int(model.geom_bodyid[geom_id]) == body_id
        }
        for link_name, body_id in link_body_ids.items()
    }
    robot_geom_ids = set().union(*link_geom_ids.values())

    base_mesh_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_MESH, "base_link")
    if base_mesh_id < 0:
        raise RuntimeError("RM75 base_link mesh lookup failed")
    base_geom_ids = {
        geom_id
        for geom_id in range(model.ngeom)
        if (
            int(model.geom_type[geom_id]) == int(mj.mjtGeom.mjGEOM_MESH)
            and int(model.geom_dataid[geom_id]) == base_mesh_id
        )
    }
    robot_geom_ids.update(base_geom_ids)

    if len(robot_geom_ids) != 8:
        raise RuntimeError(
            "Expected eight RM75 collision geoms "
            "(base_link plus link_1..link_7), got "
            f"{sorted(robot_geom_ids)}"
        )

    adjacent_groups = [
        base_geom_ids,
        *[link_geom_ids[f"link_{index}"] for index in range(1, 8)],
    ]
    allowed_pairs = frozenset(
        frozenset((left_geom, right_geom))
        for left_group, right_group in zip(
            adjacent_groups, adjacent_groups[1:]
        )
        for left_geom in left_group
        for right_geom in right_group
    )

    return RM75CollisionModel(
        robot_geom_ids=frozenset(robot_geom_ids),
        base_geom_ids=frozenset(base_geom_ids),
        table_geom_ids=frozenset(table_geom_ids),
        floor_geom_id=int(floor_geom_id),
        allowed_adjacent_robot_geom_pairs=allowed_pairs,
    )


def contact_pair_kind(
    collision_model: RM75CollisionModel,
    geom1: int,
    geom2: int,
) -> str | None:
    """判定一对接触几何体属于桌面碰撞、地面碰撞、非相邻自碰撞或忽略。"""
    g1 = int(geom1)
    g2 = int(geom2)
    g1_table = g1 in collision_model.table_geom_ids
    g2_table = g2 in collision_model.table_geom_ids
    if g1_table or g2_table:
        return None if (g1_table and g2_table) else "table"

    g1_floor = g1 == collision_model.floor_geom_id
    g2_floor = g2 == collision_model.floor_geom_id
    if g1_floor or g2_floor:
        other = g2 if g1_floor else g1
        if (
            other in collision_model.robot_geom_ids
            and other not in collision_model.base_geom_ids
        ):
            return "floor"
        return None

    if (
        g1 in collision_model.robot_geom_ids
        and g2 in collision_model.robot_geom_ids
    ):
        pair = frozenset((g1, g2))
        if pair not in collision_model.allowed_adjacent_robot_geom_pairs:
            return "self"
    return None


def classify_contacts(
    model: mj.MjModel,
    data: mj.MjData,
    collision_model: RM75CollisionModel,
) -> list[dict[str, int | str]]:
    """执行前向动力学并列出当前所有触发碰撞规则的接触事实。"""
    mj.mj_forward(model, data)
    hits: list[dict[str, int | str]] = []
    for i in range(data.ncon):
        contact = data.contact[i]
        kind = contact_pair_kind(collision_model, contact.geom1, contact.geom2)
        if kind is not None:
            hits.append(
                {
                    "kind": kind,
                    "geom1": int(contact.geom1),
                    "geom2": int(contact.geom2),
                }
            )
    return hits


def check_collision(
    model: mj.MjModel,
    data: mj.MjData,
    collision_model: RM75CollisionModel,
) -> bool:
    """执行前向动力学并在检测到任意合法碰撞规则命中时立即返回真。"""
    mj.mj_forward(model, data)
    for i in range(data.ncon):
        contact = data.contact[i]
        if (
            contact_pair_kind(collision_model, contact.geom1, contact.geom2)
            is not None
        ):
            return True
    return False
