# RM75部署新增文件与函数说明

本次在原项目中新增deployment模块，并在项目venv安装robotic-arm==1.1.4。原V4权重用于导出，模型源文件、环境观测和可视化函数作为对照依赖。

## 功能对应

| 原有功能或条件 | 新增部署实现 |
| --- | --- |
| 仿真历史28维点任务 | policy复用LegacyRM75ObservationEnv恢复观测 |
| MuJoCo位置执行器 | RealMan SDK低跟随角度透传 |
| 仿真reset起点 | 导出固定seed42构型，显式prepare-start低速到位 |
| 仿真q/dq | SDK UDP同帧真实关节状态 |
| 仅保存网络参数 | 增加Actor导出、metadata和源文件哈希 |
| 倒吊与原正装动力学差异 | 独立反向重力仿真报告 |

## 函数位置与职责

| 文件 | 函数与起始行 | 职责 |
| --- | --- | --- |
| [deploy.py](deploy.py) | main，第19行 | 命令行解析与执行分派 |
| [policy.py](policy.py) | sha256，第19行 | 计算权重和模型输入文件摘要 |
| [policy.py](policy.py) | Actor.__init__，第24行 | 建立28→64→64→7网络 |
| [policy.py](policy.py) | Actor.forward，第31行 | 确定性tanh动作 |
| [policy.py](policy.py) | export_actor，第36行 | 提取Actor、数值对照、seed42起点与metadata导出 |
| [policy.py](policy.py) | PointPolicy.__init__，第94行 | 核对约定和哈希，加载预热Actor与运动学模型 |
| [policy.py](policy.py) | PointPolicy.close，第119行 | 释放本地环境资源 |
| [policy.py](policy.py) | PointPolicy.build_obs，第122行 | 真实q/dq写入模型，构建历史28维观测并检查当前碰撞 |
| [policy.py](policy.py) | PointPolicy.action，第141行 | CPU前向推理得到7维动作 |
| [policy.py](policy.py) | PointPolicy.next_reference，第148行 | 按现场倍率缩放0.02rad增量、累加、裁剪和跟踪差检查 |
| [policy.py](policy.py) | PointPolicy.select_goal，第156行 | 固定目标或原分布随机目标的IK终点筛选 |
| [config.py](config.py) | load_config，第17行 | 集中核对现场字段与显式执行确认项 |
| [config.py](config.py) | map_feedback，第83行 | SDK度与原始速度转换为模型rad和rad/s |
| [config.py](config.py) | driver_reference，第91行 | 模型关节参考逆转换成SDK度 |
| [sdk.py](sdk.py) | checked，第12行 | 处理SDK返回码和数据二元组 |
| [sdk.py](sdk.py) | check_code，第20行 | 处理SDK单返回码 |
| [sdk.py](sdk.py) | Realman.__init__，第39行 | 保存配置、反馈缓存与SDK所有权 |
| [sdk.py](sdk.py) | Realman.connect，第52行 | SDK1.1.4三线程连接并核对RM_75七轴型号 |
| [sdk.py](sdk.py) | Realman.probe，第67行 | 读取版本、安装、工具、限制、状态和UDP配置 |
| [sdk.py](sdk.py) | Realman.check_site，第88行 | 真实模式及安装/工具/起点范围/速度限制核对 |
| [sdk.py](sdk.py) | Realman.configure_feedback，第111行 | 显式保存旧UDP配置并设置5ms推送 |
| [sdk.py](sdk.py) | Realman.check_push_config，第126行 | 核对接收地址、周期与必要上报字段 |
| [sdk.py](sdk.py) | Realman.start_feedback，第134行 | 注册SDK回调，不重配置控制器 |
| [sdk.py](sdk.py) | Realman._receive，第139行 | 复制同帧位置、速度、使能、错误与接收时间 |
| [sdk.py](sdk.py) | Realman.read_snapshot，第163行 | 读取最新帧并检查时效、故障和可选使能条件 |
| [sdk.py](sdk.py) | Realman.wait_feedback，第177行 | 启动后等待首个有效反馈 |
| [sdk.py](sdk.py) | Realman.send_reference，第184行 | 控制器限位检查后发送低跟随绝对角度 |
| [sdk.py](sdk.py) | Realman.prepare_start，第190行 | 一次5%比例非阻塞MoveJ |
| [sdk.py](sdk.py) | Realman.stop_and_confirm，第195行 | 配置化缓停/轨迹急停、停止阶段逐帧记录与收紧停稳确认 |
| [sdk.py](sdk.py) | Realman.close，第216行 | 关闭本次拥有的句柄和SDK线程 |
| [runtime.py](runtime.py) | write_json，第15行 | 保存JSON报告 |
| [runtime.py](runtime.py) | check_model，第20行 | 不连接设备的软件约定检查 |
| [runtime.py](runtime.py) | inspect_device，第39行 | 组织只读查询、显式UDP设置和原始采集 |
| [runtime.py](runtime.py) | run_policy，第75行 | 组织目标、SDK、起点、运行与统一停止退出 |
| [runtime.py](runtime.py) | wait_for_start，第141行 | MoveJ后的真实到位与静止反馈检查 |
| [runtime.py](runtime.py) | execute_loop，第161行 | 50Hz状态读取、推理、保护、发送和逐帧记录 |
| [validate_sim.py](validate_sim.py) | evaluate，第20行 | 原重力与倒吊重力的原策略和严格保护分开诊断 |
| [validate_sim.py](validate_sim.py) | main，第113行 | 短仿真参数解析与报告保存 |

## 参数与记录

新增CLI参数包括command、config、actor-dir、model-path、output-dir、seconds、seed、target-pos、random-target和execute。run、prepare-start与feedback-setup必须显式传execute，其余命令拒绝该参数。现场配置中的policy_action_scale在shadow/run中显式缩放0.02rad参考增量；日志同时保存原始action和applied_action。

新增现场参数的单位、填写依据与确认项见README第7节。时效默认40ms，起点每轴容差0.02rad；准备起点仍用0.01rad/s判据，退出停止采用配置stop_velocity_threshold_rad_s并持续0.1s。本次最终现场为0.007rad/s、确认超时3秒。计算和SDK调用若超出20ms停止，避免补发追赶。

prepare-start与run启动时核对真实模式、型号、安装和工具读回。prepare-start正常到位且已确认空闲后不再额外停止；异常、超时或中断仍请求停止。run正常或异常退出均请求配置指定的停止，部分发送失败也会请求停止。停止阶段记录stop_trace.jsonl及最终关节状态。

2026年11月17日现场最终动作缩放0.125、跟踪门0.05rad；一次seed42真机模型位置到达通过。新增FIELD_TEST_20261117_zh-CN.md保存配置、状态9分析和证据索引。函数表历史行号可能随修改变化，定位以函数名为准。

## 必要验证

八项unittest覆盖观测与动作对照、部署动作倍率、单位转换、真实回调ABI、速度非零字段、UDP配置、时效和故障、起点与部分发送失败、shadow发送数为0及停止确认。测试实现位于tests/test_deployment.py。

结果和适用范围见[离线验证记录](VALIDATION_zh-CN.md)。这份函数清单按本次最终源文件生成，未来代码变更后行号可能变化。
