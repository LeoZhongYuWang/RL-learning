# acRM75-RL：RM75 七轴单臂强化学习仿真与真机部署

本仓库包含 RM75-B 七轴机械臂的 MuJoCo 强化学习仿真、CleanRL PPO 训练/评估与 RealMan SDK 1.1.4 真机点到达部署适配器。

## 1. 当前在役模型与任务契约

| 模型 | 路径 | 观测 / 动作 | 任务与结果口径 |
| --- | --- | ---: | --- |
| **RM75 点到达 3 cm 最佳（v8）** | `runs/RM75-v0__RM75-point-3cm-90p-v8__2__1792482897/RM75-point-3cm-90p-v8.best.cleanrl_model` | `21 / 7` | 3 cm 阈值随机点到达；固定 100 种子 **90% 成功、0% 碰撞**（3.63 cm 均末距） |
| **RM75 点到达历史 V4（真机部署源）** | `runs/RM75-v0__RM75-v4-high-success__1__1791429044/RM75-v4-high-success.best.cleanrl_model` | `28 / 7` | 5 cm 阈值历史点到达（含 7 维跟踪误差）；固定 100 种子 **84% 成功、0% 碰撞** |
| **RM75 真机冻结 Actor** | `assets/model/point_actor/actor.pt` | `28 / 7` | 由 V4 best 冻结导出的 TorchScript 确定性策略，绑定当前 `src/` 与 `model/rm75/` 源码哈希 |
| **RM75 方向到达最佳（v6-finetune）** | `runs/RM75Direction-v0__RM75-direction-v6-finetune__1__1791869875/RM75-direction-v6-finetune.best.cleanrl_model` | `31 / 7` | 随机位置 + 固定向下切入方向（`<5 cm` 且 `<15°` 连续保持 5 步）；选模 100 种子 **97%**，新 200 种子 **93%、1% 碰撞** |
| **UR5-v3（归档兼容）** | `archive/ur5_legacy/runs/UR5-v3/ppo_continuous_action.cleanrl_model` | `19 / 6` | 早期 UR5 随机点到达历史基线（归档保留，`scripts/demo_ppo.py` 兼容加载） |

> 方向任务目前仅针对固定世界 `-Z` 切入方向（绕该轴旋转自由），不包含随机倾角/方位角或夹爪抓取。

## 2. 目录结构与代码阅读路线

```text
acRM75-RL/
├── model/rm75/                 # RM75 URDF、MJCF (scene.xml / rm75.xml) 与 8 个 STL 网格
├── config/deployment/          # 真机部署模板 site.example.json 与本地现场配置 site.local.json
├── assets/model/point_actor/   # 冻结真机 TorchScript 策略 actor.pt 与 metadata.json
├── src/
│   ├── simulation/
│   │   ├── scene.py            # MJCF 场景与双桌装配、七轴映射校验、URDF 转换
│   │   ├── collision.py        # 底座+7连杆碰撞体、邻接连杆白名单与接触分类
│   │   └── controller.py       # 位置伺服、物理子步、DLS 位置/方向 IK 与状态快照
│   ├── envs/
│   │   └── env_rm75.py         # 单文件 RM75 任务环境（21D / 28D 兼容 / 31D 方向 + Gym 注册）
│   ├── algorithms/
│   │   ├── policy.py           # Actor-Critic、探索标准差调度、28→31 维扩展与冻结导出
│   │   └── ppo.py              # CleanRL PPO 训练循环、方向前置起点包装器、固定评估与续训
│   └── deployment/
│       ├── calibration.py      # 零位/方向/速度单位 SI 坐标映射
│       ├── safety.py           # 现场配置 schema 与七项人工确认门控
│       ├── communication.py    # RealMan SDK 1.1.4 边界、UDP 回调与停稳确认
│       ├── policy.py           # PointPolicy（28 维观测构造、源码哈希校验与跟踪差拦截）
│       └── runtime.py          # model / probe / feedback-setup / shadow / prepare-start / run
├── scripts/
│   ├── view_scene.py           # 独立 MuJoCo 场景查看器（无需策略，支持 GUI 与 --headless --render）
│   ├── demo_ppo.py             # 策略仿真演示与实时诊断
│   ├── evaluate.py             # 离线固定种子批量评估（输出 JSON）
│   ├── train.py                # PPO 训练/微调/续训薄入口
│   ├── train_rm75_point.sh     # 点到达微调脚本模板
│   ├── train_rm75_direction.sh # 方向到达微调脚本模板
│   ├── convert_rm75_urdf.py    # URDF 导入转换脚本
│   ├── deploy.py               # 真机部署统一薄入口
│   └── validate_deploy_sim.py  # 离线正/反重力与部署安全门禁诊断
├── tests/                      # 仿真/环境、历史模型兼容与真机部署离线回归测试
├── docs/                       # 迁移记录（MIGRATION_20261216.md）与真机部署文档
├── runs/                       # 在役核心检查点与结果清单（README_RM75_RESULTS.md）
└── archive/                    # 历史实验、UR5 遗留、旧源码布局、2026-11-17 原冻结产物与现场报告
```

**推荐阅读路线**（顺着一次仿真与更新主线）：
`src/simulation/scene.py` → `src/simulation/collision.py` → `src/simulation/controller.py` → `src/envs/env_rm75.py`（reset → obs → action → step → reward） → `src/algorithms/policy.py` → `src/algorithms/ppo.py` → `src/deployment/{calibration,safety,policy,communication,runtime}.py`。

## 3. 常用命令

所有命令均在仓库根目录使用项目虚拟环境 `.venv/bin/python` 执行：

```bash
cd /home/zhongyu/wzy_master/acRM75-RL

# 1. 独立查看 RM75 场景（无需策略模型）
.venv/bin/python -B scripts/view_scene.py
# 无显示环境离屏截图检查：
.venv/bin/python -B scripts/view_scene.py --headless --direction --render /tmp/rm75_scene.png

# 2. 演示 21 维 3cm 最佳点到达模型
.venv/bin/python -B scripts/demo_ppo.py \
  --model-path runs/RM75-v0__RM75-point-3cm-90p-v8__2__1792482897/RM75-point-3cm-90p-v8.best.cleanrl_model \
  --dist-success-thresh 0.03 --episodes 5

# 3. 演示 31 维方向到达最佳模型
.venv/bin/python -B scripts/demo_ppo.py \
  --model-path runs/RM75Direction-v0__RM75-direction-v6-finetune__1__1791869875/RM75-direction-v6-finetune.best.cleanrl_model \
  --episodes 5

# 4. 演示 28 维历史 V4 点到达模型（自动启用 28D 兼容）
.venv/bin/python -B scripts/demo_ppo.py \
  --model-path runs/RM75-v0__RM75-v4-high-success__1__1791429044/RM75-v4-high-success.best.cleanrl_model \
  --episodes 5

# 5. 离线固定种子批量评估（JSON 输出）
.venv/bin/python -B scripts/evaluate.py \
  --model-path runs/RM75-v0__RM75-point-3cm-90p-v8__2__1792482897/RM75-point-3cm-90p-v8.best.cleanrl_model \
  --dist-success-thresh 0.03 --episodes 20 --seed 30000

# 6. 运行全部离线单元测试（不连接真机）
.venv/bin/python -B -m unittest discover -s tests -v
```

## 4. 真机部署与离线检查

真机部署依赖 `requirements-deploy.txt`（`robotic-arm==1.1.4`），详细操作手册见 [docs/deployment/README_zh-CN.md](docs/deployment/README_zh-CN.md)，2026-11-17/18 倒吊实测记录见 [docs/deployment/FIELD_TEST_20261117_zh-CN.md](docs/deployment/FIELD_TEST_20261117_zh-CN.md)。

```bash
# 纯离线策略契约与哈希自检（不连接设备）
.venv/bin/python -B scripts/deploy.py model \
  --config config/deployment/site.local.json \
  --output-dir /tmp/rm75_model_check
```

## 5. 许可与迁移记录

- 上游许可保留在 [LICENSE](LICENSE)。
- 2026-12-16 工程结构迁移映射、数值等价性验收与回滚说明见 [docs/MIGRATION_20261216.md](docs/MIGRATION_20261216.md)。
