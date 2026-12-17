# acRM75-RL 工程约束与协作指南

- **职责分离**：
  - `src/simulation/`：MuJoCo 场景装配（`scene.py`）、碰撞规则与接触事实（`collision.py`）、位置伺服/步进/IK（`controller.py`），不承载奖励与训练逻辑。
  - `src/envs/env_rm75.py`：唯一 RM75 任务环境文件，按中文注释分区，每函数首行保留中文功能说明；同时集中维护 21 维点到达、28 维历史兼容（`LegacyRM75ObservationEnv`）与 31 维向下切入方向任务。
  - `src/algorithms/`：网络结构、权重迁移与导出在 `policy.py`，PPO 训练/续训/评估在 `ppo.py`。
  - `src/deployment/`：标定变换（`calibration.py`）、配置门控（`safety.py`）、RealMan SDK 1.1.4 通信（`communication.py`）、冻结策略封装（`policy.py`）与编排运行时（`runtime.py`）。
  - 当前不存在系统辨识或独立域随机化模块，不建立空的 `src/sim2real/`。
- **双独立演示入口**：
  - 独立场景查看（无需策略）：`scripts/view_scene.py`
  - 策略仿真演示与诊断：`scripts/demo_ppo.py`
- **模型与部署契约**：
  - `model/rm75/` 下的 MJCF 与 STL 为训练与部署共享资产，改动后必须重新导出并核对 `assets/model/point_actor/metadata.json` 中的 `model_inputs_sha256`。
  - `scripts/deploy.py` 的 `feedback-setup`、`prepare-start`、`run` 均需显式 `--execute` 及 `config/deployment/site.local.json` 七项人工确认；严禁在自动化测试中连接实机或绕过门控。
  - `config/deployment/site.local.json` 包含现场实机标定与 IP 配置，已列入 `.gitignore`，勿误提交。
- **验证与归档约定**：
  - 仿真与环境测试优先使用真实 MuJoCo（`tests/test_rm75_env.py`、`tests/test_migration.py`），部署协议边界测试在 `tests/test_deployment.py` 使用离线假 SDK 对象。
  - 历史实验、UR5 遗留代码、2026-11-17 原冻结产物与现场报告均保留在 `archive/`；`.trash/` 保持原位，未获用户明确批准不删除原始文件、不启动训练、不连接真机、不执行 Git 提交/推送。
