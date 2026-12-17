# acRM75-RL 工程结构迁移记录（2026-12-16）

## 1. 迁移目标与执行原则

按《强化学习项目结构与迁移交接说明》对 `/home/zhongyu/wzy_master/acRM75-RL` 实施职责分层整理：
- 保持原有 PPO 算法、观测布局（21D / 28D 兼容 / 31D）、奖励公式、MuJoCo 动力学与真机部署门控行为不变；
- 仿真（`src/simulation/`）、统一单文件 RL 环境（`src/envs/env_rm75.py`，中文分区 + 每函数一行中文注释）、算法（`src/algorithms/`）与真机部署（`src/deployment/`）职责解耦；
- 保留独立场景查看（`scripts/view_scene.py`）与策略演示（`scripts/demo_ppo.py`）两个独立入口；
- 不建立空置的 `src/sim2real/`，不删除原始文件，不启动训练，不连接真机，不执行 Git 提交/推送。

## 2. 关键架构决策（用户确认：1A + 2A + 3A）

1. **冻结真机模型 `point_actor` 的完整性校验（1A）**：
   - 将 2026-11-17/18 真机测试过的原始 `deployment/artifacts/point_actor/` 原封归档至 `archive/deployment_history/point_actor_20261117/`；
   - 更新 `src/algorithms/policy.py` 与 `src/deployment/policy.py` 的 `model_inputs_sha256` 清单，真实哈希生效中的 `src/simulation/{scene,collision,controller}.py`、`src/envs/env_rm75.py` 与 `model/rm75/*`；
   - 由同一源权重（`RM75-v4-high-success.best.cleanrl_model`，`source_sha256=75ebb95c...`）重新导出至 `assets/model/point_actor/`，离线校验新旧 `actor.pt` 在 128 组样本上的最大绝对误差为 `0.000e+00`，起点构型、TCP 与限位误差均为 `0.000e+00`。
   - **注意**：由于 `actor.pt` 重新序列化且 `model_inputs_sha256` 更新，下次上机前需重新执行 `scripts/deploy.py model` 与 `shadow` 核验。
2. **UR5 历史代码与资产归档（2A）**：
   - `env.py`、`ik.py`、`ik_solver.py`、`ik_solver.mlx`、`Algorithms/td3_ur5.py`（已缺依赖）、`Scripts/record_hd.py`（已缺依赖）、`assets/{ur5e.xml,scene.xml,assets/}`、`Videos/` 与 `runs/UR5-v3/` 完整归档至 `archive/ur5_legacy/`；
   - `scripts/demo_ppo.py` 与 `scripts/evaluate.py` 对 `(19, 6)` 权重保留按需加载 `archive/ur5_legacy/env.py` 的兼容回退，旧 `UR5-v3` 仍可运行展示。
3. **训练脚本与历史实验归档（3A）**：
   - `runs/` 仅保留 4 组核心在役/被依赖运行（21D `3cm-90p-v8`、28D `v4-high-success`、31D `direction-v6-finetune`、31D `direction-v5-near-coordination`）；其余 10 组 RM75 过程运行归档至 `archive/experiments/runs/`；
   - `scripts/train_rm75_point.sh` 的默认 `--init-from` 更新指向 90% 的 `RM75-point-3cm-90p-v8.best.cleanrl_model`。
4. **保留项**：`.trash/`（273 MB，361 个 Git 跟踪文件）、`wandb/`（22 MB）、`archive/docs-before-audit-20261013/`、`archive/post-v4-pose-2026-10-12/`、`docs/superpowers/plans/2026-11-17-rm75-stop-validation.md` 均原位保留未动。

## 3. 文件路径映射摘要

| 旧路径 | 新路径 / 归档路径 |
| --- | --- |
| `assets/rm75/*` | `model/rm75/*`（原位移动，SHA256 全部不变） |
| `env_rm75.py` | 拆分为 `src/simulation/{scene,collision,controller}.py` + `src/envs/env_rm75.py`；原件归档 `archive/legacy_layout/env_rm75.py` |
| `__init__.py` | Gym 注册并入 `src/envs/env_rm75.py`；原件归档 `archive/legacy_layout/__init__.py` |
| `Algorithms/ppo_continuous_action.py` | 拆分为 `src/algorithms/{policy,ppo}.py` + `scripts/train.py`；原件归档 `archive/legacy_layout/Algorithms/` |
| `Scripts/visualize_agent.py` | `LegacyRM75ObservationEnv` 迁回 `src/envs/env_rm75.py`；演示迁至 `scripts/demo_ppo.py` + `scripts/evaluate.py`；新增 `scripts/view_scene.py`；原件归档 `archive/legacy_layout/Scripts/` |
| `Scripts/train_rm75_{v4,direction}.sh` | `scripts/train_rm75_{point,direction}.sh`；原件归档 `archive/legacy_layout/Scripts/` |
| `tools/convert_rm75_urdf.py` | 核心并入 `src/simulation/scene.py`，薄入口 `scripts/convert_rm75_urdf.py`；原件归档 `archive/legacy_layout/tools/` |
| `deployment/{config,sdk,policy,runtime}.py` | `src/deployment/{calibration,safety,communication,policy,runtime}.py` |
| `deployment/{deploy,validate_sim}.py` | `scripts/{deploy,validate_deploy_sim}.py` |
| `deployment/site.{example,local}.json` | `config/deployment/site.{example,local}.json` |
| `deployment/requirements.txt` | `requirements-deploy.txt` |
| `deployment/artifacts/point_actor/` | 原件归档 `archive/deployment_history/point_actor_20261117/`；新导出 `assets/model/point_actor/` |
| `deployment/reports/` | `archive/deployment_history/reports_20261117_20261118/` |
| `deployment/*_zh-CN.md` | `docs/deployment/*_zh-CN.md` |
| `deployment/tests/test_deployment.py` | `tests/test_deployment.py`（另新增 `tests/test_rm75_env.py`、`tests/test_migration.py`） |
| `env.py`、`ik*.py`、`ik_solver.mlx`、`td3_ur5.py`、`record_hd.py`、`assets/{ur5e.xml,scene.xml,assets/}`、`Videos/`、`runs/UR5-v3` | `archive/ur5_legacy/` |
| `report_work/` | `archive/misc/report_work/` |

## 4. 离线验证与未验证项

- **已离线验证**：
  - `model/rm75/*` 全部 XML/STL SHA256 与迁移前完全一致；
  - `RM75-v0`（21D）、`LegacyRM75ObservationEnv`（28D）、`RM75Direction-v0`（31D）10 步固定动作轨迹与基线最大绝对误差 `0.000e+00`；
  - `v8`（21/7）、`v4`（28/7）、`direction-v6`（31/7）与归档 `UR5-v3`（19/6）确定性 15 步推理误差 `0.000e+00`；
  - 重导出 `assets/model/point_actor/` 与 2026-11-17 原件在 128 组输入、起点构型、TCP 与限位上误差 `0.000e+00`；
  - 全量 `unittest`（`tests/`）、`scripts/view_scene.py --headless --render`、`scripts/demo_ppo.py --headless`、`scripts/evaluate.py`、`scripts/deploy.py model`、`scripts/validate_deploy_sim.py` 全部离线通过。
- **未验证范围**：真机 TCP/UDP 实时连接、实机 `prepare-start`/`run` 运动、以及 PPO 从头重新训练收敛。

## 5. 回滚方式

完整迁移前备份位于仓库内隐藏目录 `.backup_before_reorg_20261216/`（约 98 MB，不含 `.venv`、`.git`、`.trash`、`wandb`）。如需彻底回滚：

```bash
cd /home/zhongyu/wzy_master/acRM75-RL
# 1. 移除本次新建目录与文件
rm -rf src scripts model config assets/model README.md AGENTS.md requirements-deploy.txt \
       docs/deployment docs/MIGRATION_20261216.md \
       tests/test_deployment.py tests/test_rm75_env.py tests/test_migration.py \
       archive/ur5_legacy archive/experiments archive/deployment_history archive/legacy_layout archive/misc
# 2. 从备份完整恢复原工作区
tar -cf - -C .backup_before_reorg_20261216 . | tar -xf - -C .
```
