# RM75倒吊机械臂点到点策略部署

这套模块使用原RM75 V4点任务权重，直接调用RealMan Python SDK。运行位置为当前电脑，目标统一表达为机械臂基座坐标中的XYZ，单位m。原策略输入28维、输出7维，策略周期20ms，位置成功阈值5cm。

2026年11月17日已完成有线SDK连接、UDP真实反馈、单位与现场配置核对、代码MoveJ回训练起点、短时固定/随机测试，以及一次seed42完整真机模型位置到达：22.88秒进入5cm门限，停稳后模型距离约4.55cm。冻结Actor未修改，现场动作缩放为0.125。该记录不代表刀尖外部测量精度、多目标成功率或整个工作空间验收。详细证据见[真机测试记录](FIELD_TEST_20261117_zh-CN.md)。

学习手册位于 `/home/zhongyu/wzy_master/RL-pre/deployment/`，包含Markdown与Word。此目录是文档目录；运行命令仍在 `/home/zhongyu/wzy_master/acRM75-RL` 执行。

## 策略部署的前期准备工作

### 1 文件与数据流

```text
scripts/deploy.py                 接收终端命令，解析参数并分派入口
scripts/validate_deploy_sim.py    正装与倒吊重力仿真验证
src/deployment/
├─ safety.py                      读取指定现场配置并执行安全门控校验
├─ calibration.py                 关节零位、方向与速度单位 SI 坐标转换
├─ runtime.py                     组织探测、shadow、回位与策略运行，保存部署日志
├─ policy.py                      加载冻结模型、选目标、构造 28 维观测和计算参考
└─ communication.py               封装官方 SDK，连接、接收反馈、下发运动和停止
config/deployment/
├─ site.local.json                当前机器实际使用的现场配置（git ignored）
└─ site.example.json              新现场配置模板
assets/model/point_actor/
├─ actor.pt                       已导出的冻结策略
└─ metadata.json                  模型约定、训练起点和成功门限
tests/test_deployment.py          离线回归测试
requirements-deploy.txt           SDK 依赖（robotic-arm==1.1.4）
```

**命令启动流程**

```text
终端命令 → scripts/deploy.py 解析命令和 --config
         → safety.py 读取并校验指定的现场文件
         → scripts/deploy.py 保存 site_config.json 并分派
         → runtime.py 按命令组织 probe、shadow、prepare-start 或 run
         → policy.py 加载冻结策略并确定目标（策略或回位分支）
         → communication.py 通过官方 SDK 连接控制器、注册反馈并执行对应操作
         → runtime.py 保存本轮部署轨迹和 summary.json
```

`deploy.py` 把 `--config` 后的路径解析为 `cli.config`，再调用 `load_config(cli.config, cli.command)`。例如传入 `--config config/deployment/site.local.json`，`Path(path).read_text()` 就读取该本地文件，`json.loads()` 负责把文本解析成配置数据。传入 `site.example.json` 就读取模板。缺少 `--config` 时，`run` 和 `prepare-start` 都会报错。`deploy.py` 也可以直接分派离线 `export` 和 `model`。其中 `export` 调用 `policy.py` 导出 Actor，正常 `run` 加载已有的 `actor.pt`。

**终端子命令**

`deploy.py` 后的第一个位置参数选择子命令。下面的名称由本项目定义。

| 子命令             | 作用                                                                                                      | 对设备的影响                                |
| ------------------ | --------------------------------------------------------------------------------------------------------- | ------------------------------------------- |
| `export`         | 从训练权重导出冻结 Actor 和元数据。                                                                       | 离线。                                      |
| `model`          | 加载冻结 Actor、仿真模型和配置，核对观测构造和策略推理是否能走通。                                        | 离线。                                      |
| `probe`          | 连接控制器，读取型号、当前状态、工具、安装、限位和 UDP 设置。给定 `--seconds` 可采样已配置的 UDP 反馈。 | 只读。                                      |
| `feedback-setup` | 备份原 UDP 配置，写入并读回新的反馈目的地址、周期和字段。                                                 | 修改控制器的 UDP 配置，需要 `--execute`。 |
| `shadow`         | 用真机 UDP 反馈进行观测构造和策略推理，记录动作和候选参考。                                               | 不下发运动。                                |
| `prepare-start`  | 通过 SDK 发一次 MoveJ 回到选定的起始关节构型，再用反馈确认到位。                                          | 真机运动，需要 `--execute`。              |
| `run`            | 从已确认的起点运行策略，按周期计算并下发关节参考。                                                        | 真机运动，需要 `--execute`。              |

**命令连接与反馈地址。** 当 `probe` 传入 `--config config/deployment/site.local.json` 时，`communication.py` 把其中的 `robot_ip` 和 `robot_port` 交给官方接口 `rm_create_robot_arm(robot_ip, robot_port)`。本次的 `192.168.1.18:8080` 是机械臂控制器的 SDK 服务地址。UDP 则由控制器发向策略电脑的 `feedback_ip:feedback_port`，本次为 `192.168.1.100:8089`。

**策略运行时的命令与 UDP 反馈闭环**

```text
Python 项目代码（runtime.py → communication.py）下发候选关节参考
 → 官方 RealMan SDK 调用 rm_movej_canfd(..., follow=False)
 → 底层控制器执行关节指令
 → 控制器按配置每 5 ms 向部署机主动发送 UDP 状态
 → 官方 SDK 接收并解析 UDP，通过回调把数据交给 Python
 → communication.py 缓存最新反馈（关节角、速度、使能、故障、状态）
 → runtime.py 每 20 ms 从缓存读取反馈并检查序号、时效和状态
 → calibration.py 转换关节坐标和单位
 → policy.py 构造 28 维观测、推理 7 维动作并生成关节参考
 → runtime.py 检查参考变化率，communication.py 检查控制器限位并转换成度
 → 回到下一次 Python → SDK 下发
```

启动时先注册回调并收到有效反馈，再计算和下发第一帧。控制器的 UDP 上报与 Python 策略循环并行进行，Python 每轮读取最新快照。以下时间条件由项目 Python 代码检查：

| 时间或条件         | 检查位置与实际行为                                                                                                                 |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------- |
| 5 ms UDP 上报周期  | `sdk.py` 核对控制器的推送配置。本次配置相当于 200 Hz。                                                                           |
| 20 ms 策略周期     | `runtime.py` 按 50 Hz 排程。单轮读反馈、推理、发送及追加内存记录用完该轮时间预算，会报 `Policy/SDK work overran 20ms` 并退出控制循环。 |
| 新反馈序号         | `runtime.py` 每轮读取的回调序号必须比上一轮新。重复读取旧快照会报 `No new UDP feedback for this policy tick`。                 |
| 40 ms 反馈年龄     | `sdk.py` 依据本机接收时间拒绝过期反馈，`runtime.py` 发指令前再检查一次。配置字段为 `max_feedback_age_s`。                    |
| 40 ms 最大循环间隔 | `runtime.py` 检查相邻控制循环开始之间的时间。配置字段为 `max_control_gap_s`。                                                  |

20 ms 是 Python 策略的周期和本轮处理时限。当前项目通过回调序号与反馈年龄发现 UDP 反馈异常，代码中没有设置一个「SDK 等不到 UDP 满 20 ms 就向 Python 报错」的门限。`prepare-start` 则单独发送一次 MoveJ，再用反馈确认到位。

**UDP 机械臂状态码**

控制器在 UDP 包中上报 `arm_current_status`。官方 SDK 解包后，`sdk.py` 的回调将 `int(packet.arm_current_status)` 保存到快照的 `arm_status`，`runtime.py` 使用该值做启动检查和日志记录。SDK 函数返回值使用另一套编码，例如 `rm_set_arm_stop()` 返回 0 表示调用成功，UDP 状态 0 表示使能且空闲。[RealMan UDP 状态枚举](https://develop.realman-robotics.com/robot/ros2/rosInterfaces/) · [Python 运动状态控制](https://develop.realman-robotics.com/en/robot/apipython/classes/motionControl/)

| 值 | 官方枚举                         | 含义                                 |
| -- | -------------------------------- | ------------------------------------ |
| 0  | `RM_IDLE_E`                    | 已使能，处于空闲                     |
| 1  | `RM_MOVE_L_E`                  | MoveL 运动中                         |
| 2  | `RM_MOVE_J_E`                  | MoveJ 运动中                         |
| 3  | `RM_MOVE_C_E`                  | MoveC 运动中                         |
| 4  | `RM_MOVE_S_E`                  | MoveS 运动中                         |
| 5  | `RM_MOVE_THROUGH_JOINT_E`      | 关节角透传                           |
| 6  | `RM_MOVE_THROUGH_POSE_E`       | 位姿透传                             |
| 7  | `RM_MOVE_THROUGH_FORCE_POSE_E` | 力控透传                             |
| 8  | `RM_MOVE_THROUGH_CURRENT_E`    | 电流环透传                           |
| 9  | `RM_STOP_E`                    | 快速停止，官方中文文档称「急停状态」 |
| 10 | `RM_SLOW_STOP_E`               | 缓停                                 |

官方英文 Python 文档将 9 称为 *Quick stop state*。官方将 `rm_set_arm_stop()` 定义为轨迹停止。控制器执行受控停止，停止后维持供电，原轨迹不能继续。状态码给出控制器的运动状态，触发来源和是否停稳还要结合命令、故障和速度反馈判断。[中文枚举](https://develop.realman-robotics.com/robot/apipython/type/) · [英文枚举](https://develop.realman-robotics.com/en/robot/apipython/type/) · [轨迹停止接口](https://develop.realman-robotics.com/en/robot/apipython/classes/motionControl/)

本次完整 seed 42 回合到达后，程序按 `stop_mode=quick` 请求软件轨迹停止，UDP 状态从 5 变为 9，并由速度反馈确认停稳。因此这一次的 9 可记为「任务到达后，由软件请求快速停止」。网页松手后出现的 9 也属于同一枚举，具体触发命令未核实。单独看到 9 时，仍需确认实际停止来源。[本次真机记录](FIELD_TEST_20261117_zh-CN.md)

### 2 权重与观测约定

源权重为

```text
runs/RM75-v0__RM75-v4-high-success__1__1791429044/RM75-v4-high-success.best.cleanrl_model
```

| obs下标 | 内容                  | 单位或定义         |
| ------- | --------------------- | ------------------ |
| 0到6    | 实际关节位置q         | rad                |
| 7到13   | 同帧UDP真实关节速度dq | rad/s              |
| 14到20  | 请求参考减实际位置    | q_ref − q，rad    |
| 21到23  | 模型FK计算的TCP       | 基座坐标，m        |
| 24到26  | 目标位置              | 同一基座坐标，m    |
| 27      | 当前模型碰撞标志      | 检测碰撞时阻断下发 |

Actor结构为28→64→64→7，确定性动作采用tanh(actor_mean(obs))。输出各项属于[-1,1]。

```text
q_ref,next = clip(q_ref + 0.02 × policy_action_scale × action, 模型下限, 模型上限)
q_model = sign × radians(q_sdk_deg − zero_deg)
dq_model = sign × speed_native × 速度单位换算系数
q_sdk_ref_deg = zero_deg + sign × degrees(q_ref,next)
```

跟踪误差使用策略请求参考，低跟随执行造成的实际滞后会反映在该输入中。程序分别记录请求参考和实际位置。policy_action_scale只缩放累计关节参考增量，不改变冻结Actor，也不是控制器速度上限。参考变化率与实际速度分别受配置阈值检查，超限会停止本次运行；本版本不独立生成加速度或jerk受限轨迹，底层低跟随响应需要实测。

### 3 环境准备与已导出模型

```bash
cd /home/zhongyu/wzy_master/acRM75-RL
.venv/bin/python -m pip install -r requirements-deploy.txt
.venv/bin/python -B scripts/deploy.py --help
```

本次已在该项目venv安装robotic-arm==1.1.4，继续使用项目原有Torch、MuJoCo和dm_control。无需ROS。SDK通过网口连接控制器，函数名中的CANFD指机器人控制器内部的角度透传接口，无需电脑另接USB-CAN。

已导出的Actor位于assets/model/point_actor。仅更换权重或训练约定时重新导出，并使用新的目录。

```bash
.venv/bin/python -B scripts/deploy.py export \
  --model-path runs/RM75-v0__RM75-v4-high-success__1__1791429044/RM75-v4-high-success.best.cleanrl_model \
  --output-dir assets/model/point_actor_new
```

后续默认读取point_actor。使用其他导出目录时，给model、shadow、prepare-start、run同时传入相同的`--actor-dir`。

metadata记录源权重与模型输入文件哈希、维度、字段、缩放、周期、阈值及所选起点。原权重只有网络参数，起点来自当前LegacyRM75ObservationEnv.reset(seed=42)的IK初始化与默认预热结果。该起点是此次选定的部署起点，不是从原权重恢复出的训练元数据。

## 连接与现场配置

### 4 先连接机器人网络

用网线连接部署电脑与机器人。通过控制器或示教器确认机器人的 IP 和 SDK 端口。直连时将两端放在同一子网，为电脑选用未占用的主机地址。本次部署电脑为 `192.168.1.100`，机器人为 `192.168.1.18`。

```bash
ip -brief address
ip route get 192.168.1.18
ping -I 192.168.1.100 -c 5 -W 1 192.168.1.18
```

`ping` 验证 IP 可达性，下一步用 `probe` 验证 SDK 连接并读取控制器配置。

主机的PREEMPT_RT与FIFO99不是本接口写死的启动条件；50Hz循环是否稳定由控制间隔、SDK耗时和实际反馈验证。新的SDK接口、控制周期或网络状态需要相应复查。

所有工具的输出目录必须使用新路径。以下SESSION只用于管理记录，可替换成每次新的绝对路径。

```bash
SESSION="$PWD/runs/deploy_reports/site_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$SESSION"
```

### 5 用最少的配置建立 SDK 连接并读回参数

`probe` 从指定的 JSON 读取控制器的 SDK 服务地址 `robot_ip:robot_port`。首次部署可从模板创建 `site.local.json`，已有文件时核对其中的地址。

```bash
cp -n config/deployment/site.example.json config/deployment/site.local.json
nano config/deployment/site.local.json
```

先填 `robot_ip` 和 `robot_port`（本次为 `192.168.1.18:8080`）。下列命令只查询设备，未开启 UDP 采样。此时 `feedback_ip`、安装与工具字段、速度单位和执行门限可沿用模板值，连接之后再补齐。

```bash
.venv/bin/python -B scripts/deploy.py probe \
  --config config/deployment/site.local.json --output-dir "$SESSION/probe"
cat "$SESSION/probe/summary.json"
```

预期error为null，controller.robot_info显示RM_75、7轴；报告还包含软件信息、真实/仿真模式、当前关节角、安装角度、工具与负载、当前工作坐标、关节限位、速度/加速度限制和UDP设置。SDK返回码异常时报告具体函数，不进入执行。

将已确认的安装角度数组复制到expected_install_pose_deg，将完整tool字典复制到expected_tool。prepare-start/run会读取真机并核对这些字段及真实硬件模式。程序不会自动设置安装、零点、负载或清除故障。

### 6 配置 UDP 并验证真机反馈

在现场配置中填入电脑实际接收网口的feedback_ip、空闲的feedback_port。默认反馈周期为5ms。SDK的cycle以5ms为单位，本程序设置cycle=1，并打开joint_speed和arm_current_status上报。

```bash
.venv/bin/python -B scripts/deploy.py feedback-setup \
  --config config/deployment/site.local.json --execute --seconds 3 \
  --output-dir "$SESSION/feedback_setup"
```

这个命令会修改控制器的UDP上报目标，先保存feedback_before.json，再设置和读取核对。原来有其他UDP消费者时，需协调上报目标。正常shadow/run只检查已有UDP设置，不隐式重配置。

以后只采集原始数据时运行

```bash
.venv/bin/python -B scripts/deploy.py probe \
  --config config/deployment/site.local.json --seconds 5 \
  --output-dir "$SESSION/raw_feedback"
```

查看raw_feedback.jsonl，包含同帧q_deg、speed_native、使能、错误及接收时间。时间戳是电脑回调接收时间，不能据此证明控制器内部采样时刻或网络中绝无缓存延迟。

速度单位必须现场核对。本机SDK 1.1.4注释写度每秒，而部分官网结构体文档写RPM。模板joint_speed_unit保留null，根据实际SDK/控制器记录与已验证的示教器低速运动确定为deg_s或rpm。可将同一轴的角度变化除以时间，与原始速度比较。禁止把缺失速度填0作为策略输入。UDP配置必须明确打开速度字段。

### 7 按参数来源完成现场配置

`site.local.json` 汇合了模型和驱动约定、控制器读回值、现场核对结果与部署门限。训练使用的 URDF 和仿真模型提供关节名称、轴定义、几何关系及模型限位。SDK 提供接口和字段定义。实机安装、当前工具、控制器实际限位和 UDP 反馈要连接后确认。

| 参数来源                               | 对应字段                                                                                                                                                              | 如何取得和填写                                                                                                                                                                                                 |
| -------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 模型和项目代码直接确定                 | `format`、`joint_names`、`goal_frame`                                                                                                                           | 沿用模板的配置格式、7 轴顺序和 `robot_base`。策略起点、观测维度和成功距离由 `artifacts/point_actor/metadata.json` 提供，模型关节限位由程序加载。                                                           |
| SDK 和网络部署可直接确认               | `sdk_version`、`robot_ip`、`robot_port`                                                                                                                         | 核对项目固定的 SDK 版本和实际控制器地址，8080 是模板端口，用 `probe` 验证连接。                                                                                                                              |
| 连接后读回并核对                       | `expected_install_pose_deg`、`expected_tool`                                                                                                                      | 从 `probe/summary.json` 取得安装角和完整工具字典，再核对实物。本次为倒吊 `[180, 0, 0]`，`minisci` 沿法兰 Z 偏移 190 mm，负载 0.46 kg。控制器关节限位、速度与加速度上限也从报告读取，供比对和选门限使用。 |
| 依据现场网络填写并实测                 | `feedback_ip`、`feedback_port`、`feedback_cycle_ms`                                                                                                             | 填机器人能访问的部署机地址和空闲端口，本次为 `192.168.1.100:8089`，周期 5 ms。以控制器读回和实际采样核对。                                                                                                   |
| 现场标定或复核                         | `joint_sign`、`joint_zero_deg`、TCP 和坐标对应                                                                                                                    | 先用模型和驱动定义确定映射，再对照已知构型的实机关节角与模型 FK，必要时核对单轴方向和零点。已有 TCP、负载或工作坐标参数与实物一致时可以复用。工具、安装或工装变化后，按涉及的参数复核或重标。                  |
| 现场反馈测试                           | `joint_speed_unit`                                                                                                                                                  | 用同轴角度变化率与原始速度对照。本次核对为 `deg_s`。                                                                                                                                                         |
| 结合现场测试确定的项目门限             | `policy_action_scale`、`max_tracking_error_rad`、`max_joint_velocity_rad_s`、`max_reference_velocity_rad_s`                                                   | 用短测核对动作倍率。后三项是每轴 7 项，分别限制请求与实测位置差、实际关节速度、参考变化率。结合控制器读数、模型限制和实测记录选值，实际速度门限不得超过控制器上限。                                            |
| 结合现场测试确定的时序、回位和停止参数 | `max_feedback_age_s`、`max_control_gap_s`、`prepare_speed_percent`、`prepare_timeout_s`、`stop_timeout_s`、`stop_mode`、`stop_velocity_threshold_rad_s` | 以模板初值为起点，用反馈年龄和循环间隔统计、回位记录、停稳速度和停止耗时核对。本次反馈年龄和循环间隔门限都是 40 ms。停稳速度判据要求连续满足 0.1 s。                                                           |

最后按证据填写确认字段。`calibration_confirmed` 对应关节映射，`velocity_units_confirmed` 对应反馈单位，`installation_payload_confirmed` 和 `tcp_and_scene_confirmed` 对应安装、负载、控制点和环境，`motion_limits_confirmed` 对应执行门限，`physical_stop_confirmed` 和 `stop_behavior_confirmed` 对应现场停止手段与实际停止行为。普通 `probe` 的成功只确认读取成功。软件停止请求依赖运行进程和通信，整机急停和控制器失联处理需要现场确认。

倒吊安装改变世界到基座的关系及重力方向。首版目标使用机械臂基座坐标，SDK关节仍按原定义读取，不能仅因倒吊就把所有关节角取反。世界坐标目标应在外部先转换。模型TCP是link_7上的ee_site，实际工具不同则要完成TCP对应。expected_tool只是控制器配置核对，不会自动改写网络使用的模型TCP；需明确并验证要到达目标的物理控制点。

原模型含地面和两张虚拟桌面。当前几何检查继续使用该场景，实际天花板、支架和工具并未自动建立模型。它检查当前构型和目标IK终点，MoveJ准备路径及透传过程中未来轨迹需要现场另行审查。

## 真机部署前检查

### 8 策略离线检查与真机数据流检查

`model` 用于离线发现冻结策略、观测和模型不匹配，`shadow` 用于在静止实机上检验 UDP 数据、关节映射、模型位姿、策略输出和循环时序。两步用不同输入检查同一条计算链。真机短测还要验证机械臂的跟踪和停止表现。

从命令依赖看，`prepare-start` 和 `run` 不读取之前的 `model` 或 `shadow` 报告，两步都可以单独执行或按已有证据省略。首次部署、更换模型或现场配置后先完成对应检查。同一模型、设备、工具和网络已有记录时，可以复用这些证据。真机命令仍会在本轮校验现场配置、安装和工具、UDP 反馈、使能与停稳状态。正式 `run` 还要求实机已在选定起点，位置未对上时先做回位并确认结果。

无需连接设备的软件检查如下。示例配置可用于先核对导出格式。

```bash
.venv/bin/python -B scripts/deploy.py model \
  --config config/deployment/site.example.json --output-dir "$SESSION/model"
```

预期software_contract_passed=true、obs_dim=28、action_dim=7、devices_connected=false。该结果只说明软件约定可以共同加载。

完成关节映射、速度单位和每轴限制填写后，保持设备静止进行shadow。

```bash
.venv/bin/python -B scripts/deploy.py shadow \
  --config config/deployment/site.local.json --seconds 3 \
  --target-pos -0.4816151735 -0.1451321551 0.2905 --output-dir "$SESSION/shadow"
```

预期sent_reference_packets=0，并有真实状态、TCP、action和候选参考日志。shadow报告fixed_start_passed，但允许在其他合法静止构型核对输入；run要求已经到训练起点。

shadow也累计候选参考，实物静止时可能触发tracking gap并结束。该报错与真实动态跟踪失败需要区分。TCP应与同一基座坐标下、相同TCP定义的独立测量或SDK位姿对照。SDK当前工作/工具坐标不一定与模型一致。

## 策略真机验证

### 9 回到策略起点并确认停稳

metadata中的初始角度由导出时自动计算，可先查看文件。当前选定值约为

```text
rad [0.01682739, 0.46070049, -0.03118547, 1.44511029,
     0.00303996, 0.55424579, -0.00033602]
TCP基座m [0.40283051, -0.00357192, 0.28900462]
```

执行条件确认后，由操作者确认当前位置到该构型的MoveJ路径可用。项目本地配置 `config/deployment/site.local.json` 已同步2026年11月17日的现场参数，适用于安装、工具和网络与该次测试一致的现场。

```bash
cd /home/zhongyu/wzy_master/acRM75-RL
PREP="$PWD/runs/deploy_reports/prepare_start_$(date +%Y%m%d_%H%M%S)"

.venv/bin/python -B scripts/deploy.py prepare-start \
  --config config/deployment/site.local.json \
  --execute --from-software-stop \
  --output-dir "$PREP"
```

程序要求机器人已使能、静止、空闲，核对型号、安装、工具和控制器限位，再以5%速度比例发一次非阻塞MoveJ，持续读取真实反馈。达到每轴0.02rad误差且速度接近0、状态空闲并持续稳定后，报告prepared_start=true。

正常到位时，程序要求状态已回到空闲并用新反馈连续确认至少0.1秒，然后直接结束，不再额外发送停止命令。未到位、故障、超时或中断会记录错误并按stop_mode请求停止、确认停止。SDK返回0只表示接口调用成功，程序继续检查实际反馈。fixed_start_passed记录准备前误差，最终看prepared_start；frames和sent_reference_packets不统计MoveJ。

若现场操作者确认状态 9 来自本次软件轨迹停止，现场急停与联锁均未触发，可手动发起一次回位。在上面的 `prepare-start` 命令中加入 `--from-software-stop`，并使用新的输出目录。程序直接检查实时反馈中的使能、故障和停稳速度，随后请求一次 MoveJ。回位成功仍以 `prepared_start=true` 为准，要求到位、静止且状态为 0。控制器能否在状态 9 下接受 MoveJ 仍待真机验证。多种子脚本遇到 9 继续暂停，由操作者决定是否发起这次回位。

### 10 固定目标短测与随机目标到达

每条run命令开始前重新准备并核对起点。当前现场使用scale=0.125，固定短测目标为[-0.4,0,0.2905]，已完成1秒与2秒测试。早期scale=1的seed44仿真结果不能替代当前倍率证据。先使用1秒观察窗口；这里site.local.json表示操作者按证据建立的配置，实际2026年11月17日使用的site.session.json位置见真机测试记录。

```bash
.venv/bin/python -B scripts/deploy.py run \
  --config config/deployment/site.local.json --execute --seconds 1 \
  --target-pos -0.4 0 0.2905 --output-dir "$SESSION/run_short"
```

检查方向、跟踪差、回调间隔和退出停稳。该窗口不要求到达。run中的SDK角度透传为低跟随，每20ms发送一次，应用后的单步变化不超过0.02×policy_action_scale rad。若配置的参考变化率门限更小，程序会阻断超限请求，不自动改变策略输出。trace同时记录冻结Actor的action和缩放后的applied_action。停止请求后的每帧另写入stop_trace.jsonl，用于量化停止延迟、停止后位移、速度和状态。

短时检查通过并重新准备起点后，再逐步验证同一固定目标。以下2秒对应已完成的现场阶段，不作为完整到达证明。--seconds允许1到120秒，但延长时间需要对应场景与停止证据。

```bash
.venv/bin/python -B scripts/deploy.py run \
  --config config/deployment/site.local.json --execute --seconds 2 \
  --target-pos -0.4 0 0.2905 --output-dir "$SESSION/run_fixed"
```

进入模型FK计算的5cm范围后，报告position_threshold_observed=true，并请求停止。final_distance_m记录最后一帧策略观测的距离；停止确认另保存stopped_q_deg与stopped_speed_native。physical_success_verified始终为false，实际停稳后的目标误差还需现场测量。该字段避免把模型估计直接标成物理验收。

随机目标先使用--seconds 1完成短测。重新准备成功并确认完整运动空间和停止路径后，本次seed42使用30秒上限，在22.88秒自动提前停止；不是所有种子都已验证。

```bash
cd /home/zhongyu/wzy_master/acRM75-RL
RUN="$PWD/runs/deploy_reports/run_random_42_$(date +%Y%m%d_%H%M%S)"

.venv/bin/python -B scripts/deploy.py run \
  --config config/deployment/site.local.json --execute --seconds 30 \
  --random-target --seed 42 --output-dir "$RUN"
```

此示例自行生成项目内的日志路径，`$RUN/summary.json` 保存本轮结果。

随机候选为基座x∈[-0.50,-0.35]m、y∈[-0.30,0.30]m、z=0.2905m，沿用当前环境的IK终点筛选，最多50次。终点可达不能保证执行路径。下一回合需重新准备起点，并使用新的输出目录。修改seed改变随机目标。部署随机采样直接对目标生成器播种；可视化reset还会先消耗初值噪声和摩擦随机数，因此同名种子不保证与可视化得到相同目标，应比较打印出的XYZ。

正常提前结束按一次Ctrl+C。异常运动按现场急停流程处理。程序按 `stop_mode` 请求缓停（`slow`）或软件轨迹快速停止（`quick`）。软件快速停止后实测出现过 0 和 9。常规启动要求状态 0，状态 9 的回位条件见第 9 节。本次现场以重启恢复9，厂商适配恢复方法仍待确认，不宣称所有状态9必须重启。确认失败时报告stop_error，保留stop_trace.jsonl。停止命令不保证瞬时冻结；完整到达停止后仍有约1.67度最大关节净位移。

#### 10.1 多个随机种子连续验证

批次先从状态 0 用 `prepare-start` 回训练起点，然后按 seed 顺序运行。每轮成功到达并确认停稳后立即用 MoveJ 回位，包括最后一轮。回位须确认到位、静止且状态为 0，才会继续下一轮或报告批次完成。

使用部署代码的实际采样函数筛选与 seed 42 相距 10 cm 以内的目标。seed 43 和 44 分别相距 23.78 cm 和 14.60 cm，本批选用 42、45、51。45 和 51 分布于 42 的 Y 轴两侧，采用 0.125 倍率的倒吊重力仿真时，分别在 24.96 秒和 22.46 秒达到 5 cm 门限。现场仍需确认运动与回位路径，尤其是工具和线缆的扫掠空间。

| Seed | 基座坐标 XYZ（m）              | 距 seed 42 | 验证证据         |
| ---- | ------------------------------ | ---------- | ---------------- |
| 42   | [-0.383907, -0.036673, 0.2905] | 0 cm       | 已完整到达并复测 |
| 45   | [-0.414030, 0.017095, 0.2905]  | 6.16 cm    | 倒吊仿真通过     |
| 51   | [-0.358634, -0.115717, 0.2905] | 8.30 cm    | 倒吊仿真通过     |

整段脚本会连续执行真机运动，中间无需输入。启动前确认本批各段路径与回位路径，并在现场监护。只有本批刚完成的回合记录显示软件快速停止已请求、已停稳且停止末帧为 9 时，脚本才会为该轮回位传入 `--from-software-stop`，随后由实时反馈检查。控制器接受该 MoveJ 并回到状态 0 的行为仍需真机验证。若上一批结束后仍在状态 9，先用第 9 节的独立回位命令处理，再从所需种子启动新批次。异常时按现场急停流程处理，并结束批次。

```bash
(
  cd /home/zhongyu/wzy_master/acRM75-RL || exit 1
  CONFIG=config/deployment/site.local.json
  BATCH=$(mktemp -d "$PWD/runs/deploy_reports/random_batch_XXXXXXXX") || exit 1
  printf '批次日志 %s\n' "$BATCH"
  trap 'exit 130' INT
  trap 'exit 143' TERM

  prepare() {
    local prep="$1"
    shift
    .venv/bin/python -B scripts/deploy.py prepare-start \
      --config "$CONFIG" --execute --brief "$@" --output-dir "$prep" || return 1
    .venv/bin/python -B - "$prep/summary.json" <<'PY'
import json, sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text())
if summary["error"] is not None or summary.get("prepared_start") is not True:
    sys.exit("回位未确认，结束本批")
PY
  }

  prepare "$BATCH/initial_prepare" || exit 1
  for seed in 42 45 51; do
    run="$BATCH/seed_${seed}_run"
    printf 'seed=%s 开始策略运行\n' "$seed"
    .venv/bin/python -B scripts/deploy.py run \
      --config "$CONFIG" --execute --brief --seconds 30 --random-target \
      --seed "$seed" --output-dir "$run" || exit 1
    status=$(.venv/bin/python -B - "$run" <<'PY'
import json, sys
from pathlib import Path

run = Path(sys.argv[1])
summary = json.loads((run / "summary.json").read_text())
if (summary["error"] is not None
        or summary.get("stop_requested") is not True
        or summary.get("stationary_feedback_confirmed") is not True):
    sys.exit("停稳未确认，结束本批")
if summary.get("position_threshold_observed") is not True:
    sys.exit(f"seed={summary['seed']} 未达到门限，结束本批")
frames = (run / "stop_trace.jsonl").read_text().splitlines()
if not frames:
    sys.exit("停止日志没有反馈，结束本批")
status = json.loads(frames[-1])["arm_status"]
print(f"seed={summary['seed']} 停止末帧状态={status}", file=sys.stderr)
if status != 0 and (status != 9 or summary.get("stop_mode") != "quick"):
    sys.exit(f"停止末帧状态为 {status}，结束本批")
print(status)
PY
    ) || exit 1
    prepare_options=()
    if [ "$status" = 9 ]; then
      prepare_options=(--from-software-stop)
    fi
    prepare "$BATCH/seed_${seed}_return" "${prepare_options[@]}" || exit 1
  done
  printf '所有目标到达，最后一次回位已确认。日志 %s\n' "$BATCH"
)
```

若 30 秒内未达到 5 cm，或启动、运行、停稳、回位确认出错，脚本保留日志并结束本批。统计时分别记录计划种子、已尝试、到达、超时、保护中断和未执行的种子。

可离线运行下列回归。它用真实的 seed 目标采样和 `prepare-start` / `run` 调度，模拟运动和控制器反馈，覆盖一轮结束为 0 后成功回位并运行下一种子，以及下一轮结束为 9 后拦住第三轮 MoveJ。

```bash
.venv/bin/python -B -m unittest \
  tests.test_deployment.PolicyTests.test_random_episodes_return_to_start_and_halt_on_stop_state
```

### 11 日志与故障定位

批次通过 `--brief` 打印阶段、目标、到达耗时、模型距离、停稳状态和回位结果。SDK 版本及第三方警告仍按原样输出。单独执行 `prepare-start` 或 `run` 时可加 `--brief`，默认终端仍打印完整 JSON。

批次根目录为 `runs/deploy_reports/random_batch_XXXXXXXX/`，由 `mktemp -d` 创建。每次命令在 `initial_prepare/`、`seed_<种子>_run/` 或 `seed_<种子>_return/` 中保存数据。启动时写入 `site_config.json`，运动和停稳确认期间将逐帧记录暂存在内存，停止处理后分别写入 JSONL，退出时写入完整 `summary.json`。简报不改变这些文件的内容。命令在创建输出目录之前失败时，错误保留在终端。

| 字段或文件                    | 含义                                                  |
| ----------------------------- | ----------------------------------------------------- |
| site_config.json              | 本次现场配置快照                                      |
| summary.json                  | 目标、权重哈希、帧数、下发数、距离和退出结果          |
| trace.jsonl                   | 实际q_deg/speed_native、模型q/dq、TCP、请求参考和动作 |
| stop_trace.jsonl              | 停止请求后每个新UDP帧、速度、状态与相对时间           |
| raw_feedback.jsonl            | probe或feedback-setup的原始同帧反馈                   |
| feedback_before.json          | 显式UDP重配置前的完整读回设置                         |
| fixed_start_passed            | 初始实际角度与选定起点是否符合0.02rad门限             |
| stationary_feedback_confirmed | 停止后新反馈连续0.1s满足配置速度门限                  |

当程序已尝试下发运动时，停止请求优先于反馈校验和日志落盘。`stop_attempted` 表示尝试调用停止接口，`stop_requested` 表示停止接口返回成功，`stationary_feedback_confirmed` 表示请求后收到新反馈并确认停稳。停稳未确认时查看 `stop_error`，日志落盘异常分别记录为 `trace_error` 或 `stop_trace_error`。

UDP missing/stale时检查网卡、上报IP、端口、防火墙、推送项和接收周期；mapping/limits错误时检查顺序、方向、单位与模型；SDK返回错误时按记录的函数和错误码处理。启动仅做读取查询，不会自动清故障或重新使能。

计算和SDK发送若耗时超过20ms，程序报错停止，避免追赶式连续下发。时序数据是当前电脑观察到的间隔。执行过程中若主机完全失去调度、程序被强制杀死或网络断开，Python停止路径无法独立保证停机，需与设备侧失联处理和现场急停共同验收。

## 附录

### 12 本次离线验证与复查命令

```bash
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B scripts/validate_deploy_sim.py \
  --episodes 3 --output "$SESSION/sim_validation.json"

.venv/bin/python -B scripts/validate_deploy_sim.py \
  --episodes 3 --policy-action-scale 0.25 \
  --output "$SESSION/sim_validation_scale025.json"
```

具体结果见VALIDATION_zh-CN.md和reports/sim_validation_20261117.json。短仿真在同一选定起点比较原重力与反向重力，固定目标每组1次、随机目标每组3次。记录严格部署限位首次会阻断的位置，同时仅在独立仿真中继续原策略，以区分原策略表现和部署保护结果。

倒吊重力诊断没有模拟实际SDK低跟随、控制器补偿、网络、真实工具或天花板。少量样本不构成总体成功率结论。

代码位置和逐函数变化见CHANGES_zh-CN.md。

### 13 接口资料

- [RealMan角度透传与周期要求](https://develop.realman-robotics.com/en/robot/apipython/classes/movePlan/)
- [RealMan UDP配置与5ms周期单位](https://develop.realman-robotics.com/en/robot/apipython/classes/udpConfig/)
- [SDK关节状态结构体](https://develop.realman-robotics.com/en/robot/apic/struct/jointStatus/)
- [JSON UDP字段定义](https://develop.realman-robotics.com/en/robot/json/udpConfig/)

本次接口核对同时使用本机SDK 1.1.4源码。速度单位差异需要按实际控制器和SDK读取验证后在site配置中确认。
