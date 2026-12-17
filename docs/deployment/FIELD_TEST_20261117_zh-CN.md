# RM75倒吊真机测试记录 2026年11月17日

本记录覆盖TCP连接、UDP采集、代码回起点及单回合策略到达。学习手册与Word位于`/home/zhongyu/wzy_master/RL-pre/deployment/`。此文件用于仓库内复用，运行代码仍在本仓库。

## 1 现场与最终配置

RM_75七轴、三代控制器、SDK 1.1.4、ctrl/plan V1.7.5。机器人192.168.1.18:8080，部署机enp3s0地址192.168.1.100/24。UDP目的192.168.1.100:8089，cycle=1即5ms，joint_speed与arm_current_status开启。Wi-Fi、边缘机及容器方案未在此现场验证。

安装角[180,0,0]度。工具minisci：pose=[0,0,0.19,0,0,0]（位置米、姿态弧度），payload=0.46kg，质心[0,0,60]mm。World零变换。工具设置读回核对不会自动改变训练模型TCP；本次成功判据采用模型link_7原点，尚未验收物理刀尖目标。

|配置|最终现场值|
|---|---|
|joint_speed_unit|deg_s 实验与文档交叉核对|
|policy_action_scale|0.125|
|max_tracking_error_rad|每轴0.05|
|max_joint_velocity_rad_s|[0.35,0.25,0.30,0.35,0.35,0.40,0.15]|
|max_reference_velocity_rad_s|[0.22,0.15,0.19,0.23,0.21,0.25,0.09]|
|max_feedback_age_s / max_control_gap_s|0.04 / 0.04|
|prepare_speed_percent / prepare_timeout_s|5 / 60|
|stop_mode / stop_timeout_s|quick / 3|
|stop_velocity_threshold_rad_s|0.007 连续0.1秒|

这些值是本次现场候选与测试值，不能视为其他设备通用安全许可。模板默认仍可能不同，不要将人工确认项直接拷贝成新现场验收证据。

## 2 已验证顺序与命令

部署机执行，所有输出使用新目录。先检查网络和只读反馈，再准备起点。prepare-start/run需要现场观察、路径空间可用和实体急停可触达。

```bash
cd /home/zhongyu/wzy_master/acRM75-RL
BASE="/home/zhongyu/.codex/.chatgpt-projects/g-p-6a8d3341667c819191089cec1a9c99b7/output/rm75_udp_20261117"
ip -brief address
ip route get 192.168.1.18
ping -I 192.168.1.100 -c 5 -W 1 192.168.1.18

CHECK="$BASE/probe_$(date +%Y%m%d_%H%M%S)"
.venv/bin/python -B deployment/deploy.py probe \
  --config "$BASE/site.session.json" --seconds 2 --output-dir "$CHECK"
```

反馈未配置时先用--seconds 0查询，再显式feedback-setup并保留feedback_before.json。状态须静止、全使能、无故障且为0。

```bash
PREP="$BASE/prepare_$(date +%Y%m%d_%H%M%S)"
.venv/bin/python -B deployment/deploy.py prepare-start \
  --config "$BASE/site.session.json" --execute --output-dir "$PREP"
cat "$PREP/summary.json"
```

只有error=null且prepared_start=true才进入下一步。fixed_start_passed描述MoveJ前状态，可能为false；策略frames和sent_reference_packets不统计MoveJ。训练初始角约[0.9641,26.3962,-1.7868,82.7987,0.1742,31.7559,-0.0193]度。成功准备连续确认状态0后不再额外停止。

首次测试先1秒固定点[-0.4,0,0.2905]，再2秒固定点；每次先回训练起点。随机点先1秒短测。验证停止和控制数据后，本次完整seed42命令为：

```bash
RUN="$BASE/run_random_seed42_complete30s_$(date +%Y%m%d_%H%M%S)"
.venv/bin/python -B deployment/deploy.py run \
  --config "$BASE/site.session.json" --execute --seconds 30 \
  --random-target --seed 42 --output-dir "$RUN"
cat "$RUN/summary.json"
```

网页速度当时保持10%，实际运动速度以反馈为准；不能把网页百分比假定为所有透传命令通用的倍率。--seconds是最大策略窗口，程序首次模型距离小于5cm即退出并请求停止，尚未要求在范围内停留一段时间。

## 3 完整随机目标证据

证据目录：`$BASE/run_random_seed42_complete30s_20261117_163316/`。目标[-0.3839065927,-0.0366729361,0.2905]米。summary中error=null、frames=1145、actor_evaluations=1144、sent_reference_packets=1144、position_threshold_observed=true、physical_success_verified=false。

策略耗时22.8803秒；首次范围内误差0.0498632米。用stopped_q_deg重新FK得到模型点[-0.3896362,-0.0525735,0.3327128]米，目标距离约0.0454706米。全过程最大实际速度约6.24deg/s，最大跟踪误差0.0431846rad，最大接收年龄5.5987ms，最大控制间隔20.0661ms。

停止确认1.0271秒，最终速度均在0.007rad/s门限内；不是绝对零速证明。停止后最大关节净变化1.671度，状态由5到9。该回合仅证明单个模型位置目标到达；未验证多目标成功率、刀尖外测精度或目标姿态。

Actor SHA256：

```text
cf9b949b01f67df0d0477956989d4df584f8808b0d9972ba79dd24e3d9d5e9b3
```

## 4 状态9及停止问题

runtime.py启动要求速度不超过0.01rad/s且状态0，并检查全部使能；状态9即使速度全0也会报`Start with an enabled, stationary and idle robot`。本次网页长按初始姿态松手后观察到9。官方说明松手停止，网页内部具体命令未抓包证实。

rm_set_arm_emergency_stop(False)返回-4，本地SDK解释为三代控制器不支持；continue用于暂停恢复，不能盲当急停复位。IO检查普通输入/输出，无急停复用模式5。代码MoveJ正常完成可回0；run退出显式执行quick轨迹停止，实测随后出现过0，也出现过9。0可直接prepare-start，9保留启动阻断。本次以重启恢复到0，厂商适配恢复方法仍待确认。

scale0.25缓停时，关节6从最后运行反馈到停稳多走约4.64度。改scale0.125并用quick，短测约2.33度、完整到达约1.67度。倍率与停止模式同时变化，不能把减少位移全部归因于quick。quick本身没有证明瞬时冻结，跟踪门也不保证停止位移上限。

prepare超时由30秒延至60秒，是低速MoveJ未及时到位；未提高速度。停止确认0.003rad/s、2秒时受速度量化及微动影响未连续满足0.1秒，后来改0.007与3秒；门限变化是工程判据修订，不代表旧记录必然完全静止。

## 5 证据与恢复

保存summary、site_config、trace、stop_trace，stop_trace记录每个轮询观察到的新快照，最新缓存架构不保证无遗漏采到全部200Hz包。时间是主机接收时间，不能直接证明控制器内部采样时间或精确网络丢包率。

原UDP备份`$BASE/feedback_setup/feedback_before.json`：目的.101:8089、cycle=3即15ms、arm_current_status=0。恢复会停止本机.100接收，退出部署采集后才执行：

```bash
.venv/bin/python -B "$BASE/restore_feedback.py" \
  --config "$BASE/site.session.json" \
  --backup "$BASE/feedback_setup/feedback_before.json" \
  --output-dir "$BASE/restore_$(date +%Y%m%d_%H%M%S)" --execute
```

只有restored=true、error=null且完整读回匹配才声明恢复。本轮文档更新未执行恢复或任何运动。
