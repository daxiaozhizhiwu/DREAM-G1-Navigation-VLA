# G1对象级数字孪生与nvblox整合文档

> 本文由同主题阶段文档合并而成。各来源按文件名中的日期从新到旧排列；内容冲突或重复时，以靠前（更新）的来源为准。旧阶段内容仅用于追溯当时的实现、验证和故障背景。

## 来源与优先级

1. `G1完整自主感知导航多视角物体孪生真机启动_20260810.md`
2. `G1完整实时感知场景物体孪生与导航影子启动_20260810.md`
3. `G1主动感知与物体级实时数字孪生_系统整合验收_20260810.md`
4. `G1主动感知建图与物体级实时数字孪生_离线全链调试与实机开机清单_20260809.md`
5. `G1实机_nvblox数字孪生场景构建_诊断测试_20260807_164800.md`
6. `完整房间_G1大范围扫描_头部相机随动_nvblox全场景在线重建_验收_20260807.md`
7. `nvblox碗状Mesh修复与在线OmniGibson验收_20260807.md`
8. `G1物体级实时数字孪生_离线仿真预验收与实机接入说明_20260807.md`
9. `G1物体级实时数字孪生_P4-P7_开发交付与验收_20260807.md`
10. `G1_nvblox_P0-P3_完全在线验收_20260807.md`
11. `G1主动感知建图与物体级实时数字孪生_开发交付与验收_20260806.md`
12. `G1_nvblox_P0-P3_开发与验收_20260806.md`
13. `可乐罐资产与G1物体级实时数字孪生_开发验收_20260805.md`
14. `G1实机模型与操作期RGBD_FoundationPose接入验收_20260805.md`
15. `对象级数字孪生资产制作流程_20260804.md`
16. `对象级实时数字孪生_场景初始化与增量更新验收说明_20260804.md`
17. `对象级实时数字孪生_在线同步开发与验收说明_20260804.md`
18. `Gates对象级实时数字孪生_DatasetObject动态演示与验收_20260804.md`
19. `FoundationPose同外观三瓶无身份提示数字孪生验收_20260804.md`
20. `FoundationPose仿真RGBD三窗口对象级数字孪生验收_20260804.md`

---

## 来源：G1 完整自主感知、真实导航、多视角细检与对象孪生启动

> 原文件：`G1完整自主感知导航多视角物体孪生真机启动_20260810.md`


日期：2026-08-11（已同步导航组最新运行包）

#### 1. 交付结论

真实运动入口已经独立于原零运动 shadow 入口：

- 零运动诊断仍使用 `tools/run_g1_complete_shadow_twin.sh`；
- 真实全流程使用 `tools/run_g1_complete_active_twin.sh`；
- active 入口自动启动导航终端 1/2/3/4、Token、NX SONIC、DREAM 语义建图、
  FoundationPose、nvblox、OmniGibson/Rerun、圆桌多视角细检和未知数量可乐罐孪生；
- 感知主机只发布高层 `/g1pilot/goal`、`/g1pilot/cancel` 和故障时的
  `/g1pilot/emergency_stop_request`，绝不发布 `/g1pilot/cmd_vel` 或
  `/g1pilot/auto_enable`；
- `/g1pilot/cmd_vel` 仍只能由导航主机的 `nav2point_sonic` 发布；
- 导航主机操作员控制台仍是“解除急停/解锁运动”的唯一权限源。
- DREAM 旁路订阅新的 `/g1pilot/navigation_state`，记录 `HOLD_*`、`TURN_SETTLE`、
  `TURN_IN_PLACE`、`FORWARD_SLOW_CAUTION`、`FORWARD_NORMAL` 和 `GOAL_REACHED`；该主题
  只在状态变化时发布，因此只用于诊断，不被错误地当作连续心跳。

全链统一使用实时、按 RGB 时间匹配的导航 `map_T_base`，并使用真实
`base_T_camera` 得到 `map_T_camera`；OmniGibson 会话继续规定 `sim == map`。不恢复
静态 `map_T_odom` 或人工三地标 `sim_T_map`。

#### 2. 真实控制与派发门禁

启动分成两个独立门：

1. 导航启动门：实时二维图、`map_T_base`、激光、安全心跳、唯一速度发布者、规划器
   goal/cancel 订阅均健康，机器人起点不在未知区、障碍或 0.50 m 规划膨胀层内，且
   `emergency_stop=true`、`auto_enable=false`；
2. 自主派发门：Token 已完成 POSE、方向复验通过、语义建图至少处理一个真实关键帧、
   FoundationPose 健康、RGB-D operation stream 已启动、至少一帧时间同步
   `map_T_camera` 已通过地面门、nvblox/孪生进程存活、细检 worker ready。

第二个门打开后，仍不会替操作员解除急停或解锁。只有控制台实际变为
`emergency_stop=false` 且 `auto_enable=true` 后，高层桥才开始串行派发目标。

队列优先级为：桌面多视角检查 `inspection=100`，普通前沿探索 `frontier=10`。每个目标
在发布前再次验证 frame、map session、膨胀、净空和机器人可达连通分量。规划器 8 秒
内未返回匹配路径，或单目标超过 240 秒，目标会取消并记录失败。路径时间戳必须不早于
本次目标，且匹配路径建立后有 0.25 秒结果保护窗，以忽略上一目标迟到的 path/
`goal_reached` 样本。

到达桌面拍摄位后，active 桥强制等待 `inspection_hold_latest.json` 完成：

```text
arrival_stable_capture_pending
  -> recognition_and_graph_materialization
  -> released
```

HOLD 期间不发下一个前沿或检查位。到达后 20 秒内没有出现 HOLD 握手会请求急停并
fail closed，避免 G1 在高分辨率拍摄、Qwen/SAM2 或跨视图融合时提前离开。
若细检的连续 `map_T_base` 样本已判定稳定到达，但 G1Pilot 的
`goal_reached` 比 HOLD 稍晚，active 桥会先发取消来停止规划器位姿微调，并仅在
HOLD 目标桌与当前 inspection 目标 ID 一致时将该段记为成功。

#### 3. 现场前置条件

执行真实命令前必须同时满足：

1. 实体急停人员全程在场，防摔保护已安装，机器人预期路线和四周净空；
2. G1 已人工放到距墙和障碍约 0.8 m 以上的开阔已知区域；若仍处于规划膨胀层，程序
   会在启动 Token/SONIC 前拒绝继续；
3. 感知主机 `192.168.0.185`、导航主机 `192.168.0.194`、NX `192.168.0.240`
   的 Wi-Fi/SSH 可用；
4. 导航主机图形桌面在线，操作员能看到 G1Pilot 控制台；
5. 目标 D435i 在线，且配置使用 `base_footprint_T_camera`；
6. 准备好 `DASHSCOPE_API_KEY`；若当前 shell 没有导出，启动器会安全隐藏提示输入一次，
   Key 只保存在本次进程环境，不写入命令历史或报告；
7. 不存在另一套终端 1/2/3/4、Token、SONIC 或 nvblox 实例。

启动器会在索取 DashScope Key 前只读扫描导航主机和 NX；发现同事的终端 1/2/3/4、
Token 或 SONIC 会立即退出，绝不自动结束对方进程。随后还会检查开发源码与部署运行包
是否同步、校验最新 goal/cancel/navigation_state/转向/慢速/单实例合同，并把所有关键控制
源文件的 SHA-256 指纹和工作区状态写入报告。方向复验记录也绑定这份扩展指纹；
`turn_execution_gate.py`、`operator_console.py` 或 `token_remote.py` 任一变化都会强制复验。

#### 4. 当前候选外参下的全功能诊断测试

当前候选配置的 roll/pitch/z 已由多姿态地面观测检查，但 x/y/yaw 尚未完成完整物理
测量。因此这条命令会运行完整真实运动和物体级功能，但结果只能标记为诊断测试，不能
作为正式 6DoF 精度验收：

```bash
cd /opt/DREAM
DREAM_HOST_IP=192.168.0.185 \
ROBOT_CAMERA_CONFIG=$PWD/configs/robots/g1_d435i_remount_20260810_ground_multipose_candidate.yaml \
ALLOW_UNVALIDATED_CAMERA_EXTRINSIC=1 \
FORMAL_ACCEPTANCE=0 \
OMNI_KIT_ACCEPT_EULA=YES \
SONIC_REAL_CONTROL_ACK=PHYSICAL_ESTOP_READY \
DURATION_SEC=1800 \
bash tools/run_g1_complete_active_twin.sh
```

这是一个 shell 命令块；不要另外手工启动终端 1/2/3/4、Token 或 SONIC。

#### 5. 启动后的人工交互顺序

命令会自动打开两个本机可见终端窗口，并在导航主机桌面打开控制台：

1. `G1 导航终端 1 · NX 感知`：如出现 NX sudo 提示，只在该窗口输入一次密码；
2. 终端 1 的 odom/cloud/map 门通过后，主命令启动终端 2和本机 active bridge；
3. `G1 导航终端 3 · Token` 打开后先等待；终端 4 在后台启动 NX SONIC；
4. 主命令看到终端 4 的 `Init Done` 后自动执行 Token `arm`；
5. 转到终端 3：第一次 Enter 后只观察站立稳定，再按第二次 Enter；必须看到
   `POSE stand complete; navigation enabled`；
6. 首次运行会要求方向复验。此时自主派发门仍关闭：
   - 在导航控制台依次“解除急停”→“解锁运动”；
   - 用当前 X/Y 只做 `+10°` 慢速左转与 `-10°` 慢速右转；
   - 同时检查实体方向、控制台 map yaw、IMU yaw 和停转；
   - 任何异常立即按实体急停；
   - 两项通过后在控制台点击取消/急停，使其回到锁定零速度；
   - 在主命令终端输入 `DIRECTION_OK_ESTOP_LOCKED`；
7. 程序启动并等待完整感知/孪生门；看到“全链已就绪，自主派发门已打开”后，才在
   导航控制台再次“解除急停”→“解锁运动”；
8. 之后无需手工输入目标：DREAM 自动执行前沿探索、发现 table/cabinet/fridge、只对
   table 规划多个拍摄位、融合全部未知数量可乐罐并更新数字孪生。

一次方向复验通过后会生成：

```text
<本次输出>/navigation/direction_validation.json
```

若 30 天内再次运行且远端导航脚本/规划器/Token 控制器的内容指纹完全相同，可在启动
命令中增加：

```bash
DIRECTION_VALIDATION_RECORD=/上次输出/navigation/direction_validation.json
```

任何远端控制代码变化、记录超期或指纹不一致都会强制重新复验，不能用旧记录跳过。

#### 6. 完整物理外参后的正式命令

相机完整 6DoF 物理确认后，使用正式 YAML，移除诊断开关并开启正式验收：

```bash
cd /opt/DREAM
DREAM_HOST_IP=192.168.0.185 \
ROBOT_CAMERA_CONFIG=/绝对路径/g1_base_footprint_T_camera.surveyed.yaml \
FORMAL_ACCEPTANCE=1 \
OMNI_KIT_ACCEPT_EULA=YES \
SONIC_REAL_CONTROL_ACK=PHYSICAL_ESTOP_READY \
DURATION_SEC=1800 \
bash tools/run_g1_complete_active_twin.sh
```

正式 YAML 必须满足 `physically_validated_complete_6dof: true`，并使用导航合同中的
`frames.base_frame: base_footprint`。

#### 7. 正常停止和异常停止

正常结束或需要提前结束时，在最初运行命令的终端按一次 `Ctrl+C`。不要先单独关闭
终端 3/4。自动收尾顺序为：

1. 删除自主派发门；
2. 发布 `/g1pilot/cancel` 和锁存的外部急停请求；
3. 停 Token，触发其 `finally` 向 NX 发送底层 STOP；
4. 停 NX SONIC；
5. 停终端 2规划/控制台；
6. 停终端 1 感知；
7. 保存语义图、场景图、细检进度、孪生验收和总报告。

若现场出现跌倒风险、方向错误、碰撞风险或软件急停没有确认，不等待脚本收尾，立即使用
实体急停。

#### 8. 输出与检查

默认输出目录为：

```text
debug/g1_complete_active_twin_<时间>/
```

关键文件：

```text
complete_stack_summary.json
complete_runtime_status.json
navigation/orchestrator_summary.json
navigation/runtime_status.json
navigation/active_bridge/summary.json
navigation/active_bridge/events.jsonl
navigation/active_bridge/sent_goal_latest.json
semantic/<session>/live_status.json
semantic/<session>/inspection_multiview_progress.json
semantic/<session>/fine_grained_inspection_status.json
semantic/<session>/inspection_hold_latest.json
twin/active_object/foundationpose_health.json
twin/active_object/pose_tf/poses.jsonl
twin/acceptance_report.json
```

`complete_runtime_status.json` 进入 `autonomous_navigation_active` 才表示真实派发门和操作员
解锁均已通过。最终报告中的 `zero_motion` 必须为 `false`；每个真实 goal、path、完成、
取消、急停请求及数据帧率都写入审计文件。

#### 9. 2026-08-11 零运动同步与回归

- active backend 单元测试覆盖：目标发布、匹配路径门、goal_reached、无路径超时取消、
  迟到 path/result 拒绝、细检 HOLD→released 握手、四终端启动/逆序停机、关机未确认
  报告和全栈门控顺序；
- ROS Domain 231（`ROS_LOCALHOST_ONLY=1`）隔离集成测试已实际运行：合成 G1Pilot 收到
  1 个前沿目标并返回
  `SUCCEEDED`，active bridge `bootstrap_ok=true`、`readiness.ok=true`、没有创建
  cmd_vel publisher、锁定态非零速度计数为 0；
- 隔离 fixture 明确拒绝 ROS Domain 0 和真实导航 Domain 50，不连接 Token、SONIC、
  NX 或 Unitree。
- 导航运行包自身修改项回归：ROS 导航/控制台 57 项通过，Token 意图与序列器 17 项通过；
  开发源码到部署包共检查 129 个映射文件，126 个完全一致、3 个声明的部署覆盖、0 个
  未分类漂移、0 个运行包独有文件；
- DREAM 最终全量回归：`847 passed, 1 skipped`；静态编译和所有 shell 语法检查通过；
- 真实两主机只读预检检测到同事正在运行的 Token（PID 1686087）后，在启动任何终端、
  ROS 发布器或运动组件前按设计退出；没有停止或修改该进程。因此本轮没有进行真机运动，
  最终 Demo 仍须等并发采集结束后按本文件的实体安全步骤完成。

以上验证证明代码/ROS 高层协议可工作，不替代开机后的 NX SSH、真实方向、真实运动、
相机外参和现场帧率验收。


---

## 来源：G1 完整实时感知、导航影子与对象孪生启动（2026-08-10）

> 原文件：`G1完整实时感知场景物体孪生与导航影子启动_20260810.md`


#### 1. 当前架构

完整入口为 `tools/run_g1_complete_shadow_twin.sh`。本轮安全合同固定为：导航终端
1/2 可以启动；急停保持 `true`、`auto-enable=false`；终端 3/4、Token、SONIC 和
任何 G1 运动发布器均不启动。DREAM 生成前沿点和桌面检查点，但导航输出仅写入
`would-send` 审计文件。

全链统一使用导航 ROS Odometry 话题中的、按 RGB header 时间戳匹配的
`map_T_base`：

```text
navigation map_T_base(t_rgb)
  + real base_T_camera
  -> map_T_camera(t_rgb)
  -> semantic mapping / nvblox / FoundationPose

live nvblox map mesh
  -> create OmniGibson world with sim == map
  -> sim_T_map = I by construction
```

导航主机的正式桥发布 `map -> base_footprint`；最新相机文件保留原矩阵数值，只把
同一地面机器人中心的旧 `base_link` 标签规范为 `base_footprint`。启动器自动生成
`dream/live-map-session/v1` 会话合同，记录 map/base frame、导航位姿
话题、最大 RGB/pose 时间差及 `sim_alignment_policy=identity_by_construction`。主流程
不再读取静态 `map_T_odom`，也不再要求三地标 `sim_T_map`。旧文件只保留给历史回放，
同时提供时会被新入口拒绝。

真实 `base_T_camera` 不能取消，因为它描述相机相对机器人本体的安装关系。

#### 2. 圆桌与未知数量可乐罐

默认 `SUPPORT_SURFACE_MODE=vision`，不输入圆桌中心、半径、长宽或桌面高度：

1. RGB-D 语义 scene graph 持续产生并更新 table 三维点云包围范围；
2. 在线支撑面服务从观测几何估计圆形 footprint、半径和 support Z；
3. nvblox Mesh 是 OmniGibson 中桌子和环境的实际几何，不创建旧矩形桌代理；
4. FoundationPose 的深度恢复服务周期性热加载在线支撑范围。

保留的回退支线为 `SUPPORT_SURFACE_MODE=surveyed`，仅在视觉几何现场失败时才输入
人工测量文件；它不是当前默认路径。

只有 `table` 进入细粒度检查；粗粒度类别为 `table,cabinet,fridge`。可乐罐没有期望
数量：每个检查视图运行 GroundingDINO/SAM2/Qwen，跨视图在 map 坐标中一对一融合。
当前照片中的两个罐永不互相合并；只有当前检测与历史同类、同一桌面实例在 7 cm
中心门内才能继承身份。

每个新持久实例都会产生一个包含精确 RGB-D/K/SAM2 mask 的动态注册包。
FoundationPose 在线监视该目录并注册新 ID；后续视图中的已有 ID不会重复创建。
数量不是输入参数；当前资源上限为 32 个，足以覆盖 12 罐的大桌测试。每帧最多追踪
3 个实例并轮询全部 ID，避免随罐数线性阻塞 RGB-D；若实际超过 32 个会明确停止并
报告扩容需求，不会静默漏建孪生。

#### 3. 大会议圆桌多视角仿真验收

执行：

```bash
cd /opt/DREAM
bash tools/run_large_round_table_multiview_demo.sh
```

冻结验收产物位于：

```text
debug/large_round_table_multiview_20260810_final/
  large_round_table_multiview_demo.mp4
  first_view.png
  final_fused_view.png
  inspection_plan.json
  capture_reports.json
  fused_digital_twin.json
  report.json
```

该测试使用半径 2 m 的圆桌、窄视场相机和 12 个数量未知的可乐罐。结果为：单视图
最大桌面覆盖率 61.07%，因此不能单张完成；规划器选择 3 个导航拍摄位，联合覆盖
97.74%；12 个罐全部成为 12 个持久对象，重复观测完成 16 次跨视角融合。报告状态
为 `PASS`。仿真真值只用于最终计数验收和绘图，不输入规划器或融合器。

#### 4. 一条命令启动完整零运动链

当前现场仍缺少“完整 6DoF 物理确认”的相机外参。现有最新候选为：

```text
configs/robots/g1_d435i_remount_20260810_ground_multipose_candidate.yaml
```

它的 roll/pitch/z 已由多姿态地面观测验证，但 x/y/yaw 沿用旧安装值，文件明确标记
`physically_validated_complete_6dof: false`。因此下面分为诊断链和正式链。

当前无运动数据/帧率联调命令（明确带诊断标记）：

```bash
cd /opt/DREAM
DREAM_HOST_IP=192.168.0.185 \
ROBOT_CAMERA_CONFIG=$PWD/configs/robots/g1_d435i_remount_20260810_ground_multipose_candidate.yaml \
ALLOW_UNVALIDATED_CAMERA_EXTRINSIC=1 \
DASHSCOPE_API_KEY="$DASHSCOPE_API_KEY" \
DURATION_SEC=1800 \
bash tools/run_g1_complete_shadow_twin.sh
```

正式链在完成相机 x/y/yaw 和安装高度的物理确认后，只需替换文件并移除诊断开关：

```bash
cd /opt/DREAM
DREAM_HOST_IP=192.168.0.185 \
ROBOT_CAMERA_CONFIG=/绝对路径/g1_base_T_camera.surveyed.yaml \
DASHSCOPE_API_KEY="$DASHSCOPE_API_KEY" \
DURATION_SEC=1800 \
bash tools/run_g1_complete_shadow_twin.sh
```

正式 YAML 的 `frames.base_frame` 必须写成导航合同使用的 `base_footprint`，其
`extrinsics.base_to_camera.matrix` 才能直接表示保留的真实
`base_footprint_T_camera`。

不再设置以下变量：

```text
TARGET_CONFIG
MAP_REFERENCE_ALIGNMENT
SIM_MAP_CALIBRATION
DEPTH_RECOVERY_SUPPORT_SURFACE
```

`TARGET_CONFIG` 仍可作为历史固定目标的可选冷启动输入，但默认是检查后动态注册。
如无 DashScope 凭证，只想测试 RGB-D/nvblox/导航数据链，可显式设置
`ENABLE_FINE_INSPECTION=0`；这不构成完整细粒度验收。

#### 5. 启动、门禁与输出

入口依次：

1. 创建 live-map session 合同并做本机/GPU/nvblox/配置预检；
2. 远程启动导航终端 1，等待 odom/cloud/map 连续性门；
3. 启动终端 2与本机影子桥，验证急停、auto-enable 和锁定态零速度；
4. 启动语义体素、粗粒度 scene graph、前沿/多视角检查队列；
5. 启动视觉圆桌支撑面热更新；
6. 启动 G1 RGB-D、FoundationPose 动态注册、nvblox、OmniGibson/Rerun；
7. 启动连续桌面细粒度检查 worker。

任一关键子链提前退出会 fail closed，并按细粒度检查→语义建图→支撑面→对象/场景
孪生→导航的顺序清理。输出根目录中的 `complete_stack_summary.json` 汇总安全状态、
导航报告、场景图、动态多视角进度和孪生帧率报告。

启动阶段还会等待 FoundationPose 模型健康响应，并要求至少一个 RGB 时间戳匹配的
`map_T_base × base_T_camera` 通过地面一致性门后才宣布孪生就绪；帧名、主机时钟或
位姿延迟异常会在约 60 秒内 fail closed，而不是运行 30 分钟后才发现空链路。

#### 6. 真实运动入口

本文件中的 shadow 命令仍永久保持零运动合同，不得通过环境变量绕过。经用户明确授权
后新增的真实全流程入口为：

```text
tools/run_g1_complete_active_twin.sh
```

它会统一启动终端 1/2/3/4、Token、SONIC 和感知/孪生链，并在完整感知健康门、人工
方向复验、Token POSE、操作员急停/解锁全部通过后派发真实前沿与多视角检查目标。完整
现场前置条件、人工交互、停机顺序及命令见：

```text
docs/G1对象级数字孪生与nvblox整合文档.md
```


---

## 来源：G1 主动感知与物体级实时数字孪生：系统整合验收

> 原文件：`G1主动感知与物体级实时数字孪生_系统整合验收_20260810.md`


日期：2026-08-10  
范围：G1 未连接时的工作站仿真整链路验收；不构成实机性能或实机精度结论。

#### 1. 本次整合结论

主动感知建图、可乐罐首次细检初始化、操作期 FoundationPose、G1 状态与 FK、官方 nvblox 在线 Mesh、OmniGibson 对象池已经接入同一任务流程，并写入同一个 Rerun application/recording。

最终自动验收结果：

- 系统整合门禁：`PASS`，10/10；
- 离线主线门禁：`OFFLINE_CHAIN_PASS`，35/35；
- 对象级数字孪生门禁：`PASS`，45/45；
- Rerun RRD：校验通过，包含主动感知、初始化和操作期三类实体；
- 视频：1920×1080、20 FPS、397.95 s、7959 帧，三阶段均已录制。

最终产物目录：

```text
/opt/DREAM/debug/g1_integrated_visual_final_20260810_v1
```

#### 2. 统一后的数据流

```text
阶段 1：OmniGibson RGB-D / 平面 LiDAR
        -> DREAM 在线语义体素图
        -> 粗粒度桌体跟踪、导航队列、主动观察位
        -> 到达后 1920×1080 细检采集
        -> Rerun 主动感知面板

阶段 2：首个操作期原子 RGB-D 帧
        -> GroundingDINO 候选框
        -> SAM2 实例掩膜
        -> 3 个持久可乐罐 ID 与 FoundationPose 初始化配置
        -> Rerun RGB / 掩膜 / 深度 / 数据契约

阶段 3：同源 RGB-D + 相机位姿 + G1 状态
        -> FoundationPose 逐目标 6D 位姿
        -> 持久身份关联
        -> Rerun 对象/G1/FK/nvblox
        -> OmniGibson 对象池与 G1 模型

同源 RGB-D + 相机位姿
        -> 官方 nvblox TSDF/ESDF/Mesh
        -> 增量 Mesh 块合并
        -> Rerun 与 OmniGibson 环境显示
```

仿真真值仅在运行结束后用于评测。主动建图、首次检测、FoundationPose 与孪生更新均不消费仿真器物体 ID、物体位姿或语义标签。

#### 3. Rerun 系统性整合内容

所有阶段复用：

- application ID：`DREAM_G1_integrated_mission`；
- recording ID：`g1-integrated-9af178f0-1a4f-40c9-be76-de99901fe30e`；
- 中央 Rerun gRPC 服务负责聚合和写盘；
- 单独 Rerun Viewer 始终连接中央服务；
- `/world/...` 保存主动感知地图；
- `/mission/bootstrap/...` 保存首次目标初始化；
- `/mission/operation/...` 保存操作期对象、G1 和 nvblox，避免不同坐标语义互相覆盖；
- `mission_phase` 序列时间轴记录 1/3、2/3、3/3 阶段切换。

阶段蓝图分别显示：

1. 语义三维地图、RGB、语义占据图、LiDAR 导航图、关系图、导航队列和建图状态；
2. 可乐罐 RGB、实例分割叠加、深度和初始化契约；
3. 对象级孪生三维视图、G1 关节曲线、FK、nvblox 和同步状态。

RRD 实体计数：

| 数据实体 | 记录计数 |
|---|---:|
| 主动语义点 `/world/point_cloud` | 160 |
| LiDAR 导航 `/world/lidar_map` | 160 |
| 在线关系图 `/online_world_model/relation_hierarchy` | 160 |
| 初始化掩膜 `/mission/bootstrap/overlay` | 1 |
| nvblox Mesh `/mission/operation/world/nvblox_mesh` | 21868 |
| 6D 对象 `/mission/operation/world/objects` | 2311 |
| G1/FK `/mission/operation/world/g1` | 9171 |
| G1 关节 `/mission/operation/joints` | 97902 |

#### 4. 画面与视频时间段

最终视频：

```text
/opt/DREAM/debug/g1_integrated_visual_final_20260810_v1/integrated_active_perception_object_twin.mp4
```

视频由三段未加速的实时屏幕录制无损串联，只省略各仿真器启动等待：

| 时间范围 | 内容 |
|---|---|
| 00:00–04:33.55 | Rerun 主动感知建图 + OmniGibson 场景 |
| 04:33.55–04:45.95 | Rerun 可乐罐首次检测、掩膜和深度 |
| 04:45.95–06:37.95 | RGB-D + Rerun + OmniGibson 操作期孪生 |

播放：

```bash
vlc /opt/DREAM/debug/g1_integrated_visual_final_20260810_v1/integrated_active_perception_object_twin.mp4
```

重放统一 Rerun 记录：

```bash
/opt/miniforge3/envs/dream/bin/rerun \
  /opt/DREAM/debug/g1_integrated_visual_final_20260810_v1/integrated_mission.rrd
```

#### 5. 本轮实测结果

以下全部是本轮离线仿真测量，不是实机指标：

| 指标 | 本轮结果 |
|---|---:|
| 主动感知处理帧 | 160 |
| 语义点 | 43389 |
| 主动运动路径 | 31.135 m |
| 语义计算有效频率 | 0.784 Hz |
| 主动 1080p 细检目标 | 1 |
| 首次检测可乐罐 | 3 |
| FoundationPose 每目标有效频率 | 7.350 Hz |
| FoundationPose sensor-to-estimate 中位延迟 | 93.870 ms |
| FoundationPose 平移误差中位数 | 2.617 mm |
| FoundationPose 平移误差 P95 | 54.676 mm |
| 轴对称 ADD-S P95 | 37.756 mm |
| nvblox 输入 Mesh 更新 | 4.083 Hz |
| nvblox 重建范围 | 6.018×5.081×2.850 m |
| nvblox 最终顶点/三角面 | 53170 / 81953 |
| 模拟 G1 状态发布 | 30.009 Hz |
| 模拟 G1 根节点 XY 跨度 | 4.100×3.240 m |
| OmniGibson 渲染 | 13.085 FPS |
| OmniGibson 对象显示写入 | 14.124 Hz |

语义场景图的本轮节点 F1 仅为 `0.0625`，这是当前快速 160 帧开放词汇场景识别的真实结果，不能写成已经达到产品级粗粒度识别。整合验收的通过条件是链路、真值隔离和数据契约完整，不代表该项语义质量已经达标。

#### 6. 修复的稳定性问题

餐厅场景中，相邻桌子的语义点偶尔会由稀疏桥接点连接为一个超大聚类。此前该聚类约为 2.52×3.23 m，导致所有观察位都无法让桌体包围盒满足 8% 图像安全边界，主动细检因此被严格拒绝。

现在对超过 3.0 m 的桌面聚类启用物理间隙/密度谷拆分，拆分阈值为 0.35 m；无法合理拆分的超大桌体会被拒绝，不再被重复调度。本轮修复后成功生成 1 个“机器人到达目标观察位后”的 1920×1080 细检目标，没有降低图像边界、到达残差或真值隔离门禁。

#### 7. 一键复验

```bash
cd /opt/DREAM
export OMNI_KIT_ACCEPT_EULA=YES

/opt/miniforge3/envs/dream/bin/python \
  tools/run_g1_integrated_visual_acceptance.py \
  --quick \
  --output-root debug/g1_integrated_visual_acceptance_$(date +%Y%m%d_%H%M%S)
```

命令会自动启动中央 Rerun 服务、Rerun Viewer、主动感知仿真、细检初始化、FoundationPose、nvblox、模拟 G1 状态和 OmniGibson，并录制三阶段视频。输出目录必须是不存在的新目录。

验收时确认：

1. `integrated_visual_acceptance.json` 的 `status` 为 `PASS`；
2. `checks` 全部为 `true`；
3. `pipeline/acceptance.json` 为 `OFFLINE_CHAIN_PASS`；
4. `pipeline/object_twin/acceptance_report.json` 为 `PASS`；
5. 视频包含上述三个时间段；
6. `rerun rrd verify integrated_mission.rrd` 返回无错误。

#### 8. 尚未完成的实机闭环

当前 `live_ready=false`，仍需在 G1 可用后完成：

1. 重新标定已经移动过的 D435i 完整 6DoF 外参；
2. 重定位后测量 `map_T_odom`；
3. 使用至少三个不共线地标标定 `sim_T_map`；
4. 输出真实桌面的 map 坐标中心、XY 尺寸和桌面高度，用于遮挡/漂移恢复；
5. 实测 G1 与工作站时钟偏移、无线网络、RGB-D/关节/里程计话题；
6. 使用 AprilTag、测量工装或动捕提供独立位姿真值，才能给出实机 6D 精度；
7. 按实机输入重新实测语义帧率、FoundationPose 帧率、端到端延迟与 OmniGibson 显示帧率。

因此，本次结论是“工作站仿真整链路已系统性打通并有统一可视化证据”，不是“G1 实机链路已验收”。

#### 9. 校验信息

```text
MP4 SHA-256: 09d40c3bfb3fa01278890af50994eaa550cd61afbf5add352e69fd5ba0eec3ce
RRD SHA-256:  66ce1b79c4872fdf9e35d753e44942de47b3905bcbadb694a374214a4ae15c60
```


---

## 来源：G1 主动感知建图与物体级实时数字孪生：离线全链调试与实机开机清单

> 原文件：`G1主动感知建图与物体级实时数字孪生_离线全链调试与实机开机清单_20260809.md`


日期：2026-08-09

#### 1. 当前结论

目前可以在 G1 关机时完成一套可重复的“生产形态”离线验收：主动感知 RGB-D、平面激光雷达占据图、语义特征图、粗粒度场景图、到达后 1080p 细检取图，以及另一阶段的 G1 状态流、头部 RGB-D、官方 NVIDIA nvblox 在线 Mesh、FoundationPose 三个同类可乐罐 6D 跟踪、OmniGibson 对象池和 Rerun 同步显示。

这里的“离线通过”只表示接口、调度、坐标变换、真值隔离、错误恢复和性能门禁在仿真输入上通过。它不等于实机已经通过。当前 `live_ready=false`，原因至少包括：移动后的 D435i 外参尚未重新标定、`map_T_odom` 和 `sim_T_map` 尚未现场测定、真实桌面支撑面尚未导出、无线操作流尚未复测、真实 6D 精度没有独立真值。

#### 2. Demo 主线与各模块职责

主线按工作阶段运行，不要求所有重计算模块以同一频率执行：

1. 感知建图阶段：G1 移动并发送关键帧 RGB-D、里程计和激光雷达数据；DREAM 维护语义特征图、二维导航占据图和粗粒度场景图。粗粒度 Demo 类别当前重点为桌子。
2. 到达/细检阶段：机器人到达待检查桌子后采集 1920×1080 RGB-D burst；Qwen、GroundingDINO 和 SAM2 输出桌面细粒度实例。无 API 密钥的离线验收只验证取图与可重放输入，不冒充已经执行 VLM。
3. 对象初始化阶段：检测器在一个原子 640×360 RGB-D 帧中产生 2–3 个互不重叠的可乐罐实例掩码；按该帧一次性分配持久 ID，并用用户提供的公制可乐罐资产进行 FoundationPose 注册。模型匹配不逐帧执行。
4. 操作阶段：10 Hz 操作 RGB-D 独立于低频关键帧通道；FoundationPose 按持久 ID 跟踪，并利用当前深度中的实例提议进行漂移检测和重注册。估计只消费 RGB、Depth、内参、相机/机器人同步位姿和初始掩码，不读取仿真物体坐标或实例 ID。
5. 数字孪生阶段：机器人关节/根位姿、对象位姿和 nvblox 环境 Mesh 分三个时钟域进入 OmniGibson。机器人和对象显示循环保持高频；Mesh 合并、限流并只用于环境显示，避免约 2 Hz Mesh 把整个 GUI 拉到 2 Hz。
6. 操作事件阶段：抓取确认后发出 `ATTACH`，物体位姿权切换到对应手部 FK；释放确认后发出 `DETACH`，随后恢复视觉跟踪。真实夹爪事件和双手抓取仍需实机验收。

#### 3. 仿真验收为何分成两个场景

主动感知建图回归使用 OmniGibson `restaurant_brunch` 大场景，目的是验证长距离探索、二维激光雷达、语义图、粗粒度桌子发现和主动细检取图。对象孪生回归使用可控完整房间、桌子和三个同类可乐罐，目的是给 6D 跟踪提供充分运动、遮挡和可隔离的评测真值，同时验证官方 nvblox 在线重建。

两个场景由总验收器统一审核，但不声称它们是同一段传感器录制。实机 Demo 中它们对应同一任务的“建图阶段”和“操作阶段”；阶段切换时继承的是 `map` 坐标、场景图对象 ID、资产绑定和 G1 状态，而不是让 CLIP 场景图、FoundationPose 和 Mesh 发布器强制共用一个低频时钟。

#### 4. 已完成的离线技术门禁

- 语义算法输入只含渲染 RGB-D、相机内参和配置的位姿流；仿真语义标签、对象状态和可通行真值只在算法结束后用于评估。
- 二维导航图由 OmniGibson ScanSensor 射线实时生成；DREAM 从传感器图选目标。仿真可通行图仅充当 Nav2 执行代理，不作为目标选择输入。
- 高分辨率细检只在到达门禁通过后生成，并保存可重放的 1080p RGB-D burst。
- Coke 首帧使用 GroundingDINO+SAM2，要求候选数为 2 或 3、掩码互不重叠、深度有效，并冻结 RGB、Depth、内参和哈希。
- FoundationPose 启动注册使用冻结首帧；在线跟踪失败或与当前深度提议偏差超过门限时，使用当前 RGB-D 掩码重注册。恢复过程不读取仿真真值。
- 三个相同可乐罐的身份从首帧锁定，后续由跟踪和全局匈牙利关联维持；后处理真值审计要求 ID 错配为 0。
- nvblox 使用官方 Isaac ROS 节点从同源 RGB-D 在线融合；动态可乐罐深度从静态环境融合中剔除，避免运动物体在环境 Mesh 中留下“鬼影”。
- nvblox Mesh 在 OmniGibson 中为视觉层且关闭碰撞；桌子/地面等规划与物理碰撞应来自干净代理资产或导航图，避免预扫描大物体残片阻塞放置。
- Mesh 更新采用增量块和短时间窗合并；默认不再无条件周期发送全量快照。新订阅者出现时由 XPUB 事件触发一次恢复快照，对象与机器人各自消费最新状态，渲染循环不等待 Mesh。这避免完整房间 Mesh 的周期性重建造成 OmniGibson 卡顿。
- 增加了动态障碍物到 FQPlanner 的交接、过期状态剔除和测试。
- 激光占据证据至少累积 3 帧后才允许下发首个前沿目标；规划障碍膨胀已按头部相机相对导航根节点前伸量扩大为 0.55 m。相机连续近障深度另设 fail-closed 门禁，防止导航代理尚未碰墙而头部相机已经进入墙面/货架内部。
- 所有生产形态离线输出明确标记 `synthetic_mock`，不会写成实机性能。

#### 5. 已实测的对象孪生结果

证据目录：`debug/offline_mainline_final_optimized_20260809`。

该次完整房间回归的总门禁为 45/45 通过。主要实测值如下：

- 三个对象共 1212 次估计，404 个操作帧；失败 0，身份错配 0。
- 每目标有效更新率 7.344 Hz；FoundationPose 单对象推理中位数 21.608 ms，P95 34.660 ms。启动注册与偶发重注册不应混入稳态帧率。
- 平移误差中位数 2.610 mm，P95 52.088 mm；轴对称 ADD-S 中位数 1.852 mm，P95 34.767 mm。以上是仿真隔离真值结果，不是实机精度。
- 原始旋转误差中位数 5.034°、P95 30.276°。可乐罐近似轴对称，绕罐体轴的纹理朝向在证据不足时不可观，因此交付主指标采用轴对称 ADD-S。
- 传感器时间戳到估计完成中位数 83.567 ms，P95 421.598 ms，最大 1017.381 ms；长尾主要来自重注册。
- OmniGibson 实测渲染 13.268 FPS，对象显示 14.307 Hz；对象应用延迟中位数 52.605 ms、P95 163.182 ms。
- mock G1 状态 30.009 Hz，扫描路径 11.573 m，平面跨度约 4.10 m × 3.24 m。
- nvblox 接收 438 次 Mesh 回调并发布 256 次合并更新；最终 Mesh 为 53,268 顶点、82,117 三角形，范围约 6.020 m × 5.080 m × 2.856 m。
- 地面拟合倾角 0.574°，地面内点残差 P95 45.014 mm；桌面重建中位高度 0.749 m。该检查用于阻止“碗状/坐标放歪”的 Mesh 进入验收结果。

Mesh 发布频率低于对象位姿频率是设计结果，不是整套孪生帧率。Mesh 表示静态/缓慢变化环境；机械臂和可乐罐由独立状态队列实时更新。

补充的主动建图烟测证据目录为 `debug/simulated_fine_inspection_validation/restaurant_brunch/offline_mainline_navigation_warmup_smoke_20260809`。该次 160 帧输入全部处理和融合，RGB-D 拒绝为 0，运动路径 18.922 m，关键帧最大位移 0.378 m；没有仿真随机目标回退，相机深度中值最低 1.638 m。DREAM 首两帧只积累 LiDAR 证据，第 3 帧才开始前沿导航。该结果是仿真主动建图回归，不是 G1 实机指标。

正式主动建图证据目录为 `simulated experiments/restaurant_brunch/offline_mainline_semantic_safe_final_v2_20260809`，总汇总为 `debug/g1_offline_mainline_acceptance_20260809/acceptance.json`。本次 600 帧为硬上限，算法在第 260 帧确认世界模型收敛后正常停止；260 帧全部处理/融合、拒绝 0，运动路径 22.304 m，语义点 45,643 个，关键帧最大位移 0.390 m，相机深度中值最低 1.069 m。在线粗粒度图确认 6 个对象，`table_2` 在第 68 帧触发并完成一次 1920×1080、5 帧 burst 输入准备。LiDAR 首目标预热、相机安全间距、无随机回退和算法收敛停止均通过。

该次全场景后评估的粗粒度对象 F1 仅为 0.033；按类别看，桌子 precision=1.0、recall=0.059、F1=0.111。原因之一是主动流程在完成当前任务桌的检查后收敛，而评估集合包含整个餐厅内 17 张桌子、34 个货架和 3 台冰箱。当前总验收没有项目方给出的全房间 F1 门限，因此只把这些数值作为测量结果，不把低精度写成已达标。若 8 月 Demo 要求完整房间资产清单而非“发现并检查当前任务桌”，必须单独冻结覆盖率/召回率门限并继续优化探索策略与类别模型。

从空输出目录执行的一键快速档复验证据为 `debug/g1_offline_oneclick_quick_v3_20260809/acceptance.json`，最终状态为 `OFFLINE_CHAIN_PASS`，35/35 主链检查通过，且 `live_ready=false`。该次不是复用前一轮目标配置：运行器先完成 160 帧主动建图，再从一个新的原子 RGB-D 帧独立检测 3 个可乐罐，随后启动生产 FoundationPose 服务、官方 nvblox、mock G1、OmniGibson 和 Rerun。实测 160 帧逐帧语义计算时间中位数 1.030 s、P95 1.677 s、compute-only 有效频率 0.914 Hz；该频率属于关键帧语义建图，不是操作期 6D 跟踪频率。对象阶段每目标更新 7.547 Hz，mock G1 发布 30.009 Hz，OmniGibson 渲染 13.411 FPS、对象显示写入 14.380 Hz。nvblox 最终为 53,146 顶点、81,854 三角面，地面倾角 0.738°、地面内点残差 P95 44.101 mm。上述全部是本机仿真输入实测，不是实机结果。

#### 5.1 频率域与性能结论

系统不能把所有模块串成一个同步 `for` 循环。交付运行时分为四个频率域：

- 机器人状态：目标 30 Hz，消费最新根位姿/关节状态；不等待图像和 Mesh。
- 操作对象：输入目标 640×360 @ 10 Hz，FoundationPose 完成后立即覆盖最新对象状态；不等待场景 Mesh。
- 语义建图：处理运动关键帧，计算量由 SigLIP 特征提取和体素融合主导；允许低于操作流频率。
- nvblox 环境：持续融合深度，但只将合并后的 Mesh 增量限频送入 OmniGibson；Mesh 慢时丢弃过时显示更新，不反压机器人和对象队列。

因此“全链帧率”不是一个有意义的单值。当前可报告的仿真对象更新率、OmniGibson 渲染率见上节；语义建图烟测 160 帧端到端耗时包含约两分钟 OmniGibson 场景加载、主动导航、高分辨率 burst 和最终场景图模型加载，不能拿总耗时反推实机对象跟踪帧率。实机开启后必须分别记录传感器到达率、语义关键帧处理率、FoundationPose 每目标更新率、G1 状态应用率、Mesh 应用率和渲染率。

#### 6. 一键离线运行

完整回归会启动多次 Isaac Sim/OmniGibson、GPU 语义模型、FoundationPose、官方 nvblox 容器和三个可视化窗口，耗时较长，输出目录不可复用：

```bash
cd /opt/DREAM
export OMNI_KIT_ACCEPT_EULA=YES
bash tools/run_g1_offline_mainline_acceptance.sh
```

快速回归（160 帧语义场景、仍走生产形态对象链）：

```bash
bash tools/run_g1_offline_mainline_acceptance.sh --quick --no-video
```

运行器会在任何耗时阶段开始前检查 OmniGibson robot assets、语义配置、离线相机外参和支撑面 fixture；输出目录已存在时会拒绝覆盖。直接调用 Isaac Sim Python 不会执行 conda 激活钩子，因此脚本显式设置 `OMNIGIBSON_DATA_PATH`，防止第二次 OmniGibson 启动错误回退到缺少 robot assets 的目录。

最终查看新目录中的：

- `acceptance.json`：总结果必须为 `OFFLINE_CHAIN_PASS`，同时仍应看到 `live_ready: false`。
- `object_twin/acceptance_report.json`：FoundationPose、nvblox、OmniGibson、Rerun 和 mock G1 的逐项门禁。
- `object_twin/foundationpose_simulated_evaluation.json`：隔离真值的精度、身份和延迟。
- `object_twin/nvblox_scene_quality.json`：完整房间、地面、桌面与 Mesh 几何质量。
- `readiness.json`：实机启动前仍未满足的现场门禁。

本轮全量代码回归实测为 761 passed、1 skipped；skip 和 warning 的具体原因保留在运行日志中。回归通过不改变上述实机门禁状态。

仅运行代码回归：

```bash
bash tools/run_g1_offline_regression.sh
```

#### 7. G1 开机后的必做清单

以下项目不能用仿真替代，也不能在 G1 关机时标记完成：

1. 重新标定已移动的 D435i，生成 `readiness=surveyed` 的 `base_T_camera`；同时检查彩色/深度对齐和头部关节零位。
2. G1 重定位后测定 `map_T_odom`；用至少三个不共线地标测定 `sim_T_map`，禁止正式验收使用诊断单位矩阵。
3. 从场景图中的桌子节点导出 `map` 坐标下的中心、XY 尺寸和桌面高度，生成 `dream/support-surface/v1`、`readiness=surveyed` 的配置，供深度一致性恢复使用。
4. 在真实操作流的原子 640×360 帧上检测 2–3 个可乐罐，检查 overlay 后生成目标包。不要把命令示例中的 `/path/to/...` 当成真实路径。
5. 复测 640×360 @ 10 Hz 无线 RGB-D：发送、接收、JPEG/PNG 解码、队列丢弃、时钟偏差和断流恢复；必须记录报告，不能引用仿真 7.344 Hz 作为实机结果。
6. 运行真实 nvblox，并检查地面门禁、相机 TF、Mesh 尺寸和桌面高度；若新外参未通过，TF bridge 应 fail-closed，不能继续生成看似合理但放歪的 Mesh。
7. 同步根节点、腰部、双臂和夹爪关节，实测 G1→OmniGibson 的应用频率和延迟。
8. 分别用左右手完成一次 `ATTACH`/遮挡携带/`DETACH`，确认视觉离开视野时由手部 FK 接管，释放后能够重捕获。
9. 用 AprilTag、测量夹具或动捕提供独立真值，实测真实平移、旋转、遮挡恢复和身份保持；没有独立真值只能报告稳定性，不能报告精度。
10. 有 DashScope 密钥时执行一次真实 VLM 细检；离线 prepare-only 结果只证明输入就绪。

桌面支撑面分两步生成。先用感知结果产生候选文件，仅用于检查，不会被正式验收当作测量标定：

```bash
/opt/miniforge3/envs/dream/bin/python \
  tools/prepare_g1_support_surface_config.py \
  --scene-graph /绝对路径/scene_graph.json \
  --object-id table_001 \
  --output /绝对路径/table_support.candidate.json
```

现场测量桌面中心、长宽和台面高度后，再显式生成 `surveyed` 文件。三项测量值和确认说明缺一不可，脚本也会拒绝明显不合理的桌面尺寸：

```bash
/opt/miniforge3/envs/dream/bin/python \
  tools/prepare_g1_support_surface_config.py \
  --scene-graph /绝对路径/scene_graph.json \
  --object-id table_001 \
  --surveyed \
  --override-center-xy 1.25,-0.40 \
  --override-size-xy 1.20,0.70 \
  --override-surface-z 0.76 \
  --confirmation-note "卷尺测量，2026-08-09，map 坐标" \
  --output /绝对路径/table_support.surveyed.json
```

开机后先运行只读检查，不启动机器人运动控制：

```bash
cd /opt/DREAM

/opt/miniforge3/envs/dream/bin/python tools/check_g1_mainline_readiness.py \
  --target-config /绝对路径/g1_coke_targets.json \
  --robot-camera-config /绝对路径/g1_base_T_camera.surveyed.yaml \
  --map-reference-alignment /绝对路径/map_T_odom.surveyed.json \
  --sim-map-calibration /绝对路径/sim_T_map.surveyed.json \
  --depth-recovery-support-surface /绝对路径/table_support.surveyed.json \
  --output /绝对路径/readiness_preflight.json
```

这是开机后的文件/环境预检，预期仍把网络/主题、源主机时钟和独立位姿真值列为现场项，因此此时不应使用 `--require-live-ready`。这些门禁由正式启动器及 `finalize_g1_full_twin_run.py --formal` 根据本次运行证据判定；不能靠手工把 JSON 改成 `true`。

完整对象孪生启动命令的关键环境变量如下。它只读 G1 状态和传感器，不发布运动命令：

```bash
cd /opt/DREAM
export DREAM_HOST_IP=192.168.0.185
export TARGET_CONFIG=/绝对路径/g1_coke_targets.json
export ROBOT_CAMERA_CONFIG=/绝对路径/g1_base_T_camera.surveyed.yaml
export MAP_REFERENCE_ALIGNMENT=/绝对路径/map_T_odom.surveyed.json
export SIM_MAP_CALIBRATION=/绝对路径/sim_T_map.surveyed.json
export DEPTH_RECOVERY_SUPPORT_SURFACE=/绝对路径/table_support.surveyed.json
export FORMAL_ACCEPTANCE=1
export RECORD_SCREEN=1
bash tools/run_g1_full_twin_p4_p7.sh
```

#### 8. 尚未完成或仍需协同的事项

- 实机 D435i 新安装位姿标定：感知建图组负责执行，机械/机器人同事协助确认安装不再变化。
- `map_T_odom` 与机器人重定位接口：需与定位/导航同事约定 frame、时间戳和重定位更新规则。
- `sim_T_map` 地标：感知建图组与 Demo 场地负责人共同测量。
- 真实桌面粗粒度节点到 OmniGibson 桌子资产的尺寸/姿态初始化：现有链路支持代理桌，但需用现场场景图实测。
- 实机操作 RGB-D 的持续 10 Hz 与无线带宽：需机器人空闲后压测。
- 真实 Coke 检测首帧、FoundationPose 首次注册与遮挡恢复：需保持 2–3 个罐可见后完成。
- 双臂真实 FK、夹爪确认事件和抓取状态机：代码链已存在，物理验收未完成。
- nvblox 对真实房间的地面、墙体、桌面质量：仿真已过门禁，真实相机外参变化后必须重测。
- 语义场景图的最终精度目标需项目方冻结。当前验收器始终记录 F1、覆盖率和中心误差；只有给出明确门限后才应把它们作为交付 PASS/FAIL，而不是把工程目标当结果。

#### 9. 故障定位顺序

实机开启后若链路异常，按以下顺序排查：

1. `readiness.json`：先看标定、端口、CUDA、容器和目标包。
2. RGB-D receiver：确认帧尺寸、时间戳、Depth 单位、fanout 丢帧数。
3. pose/TF bridge：确认 `map_T_camera` 连续，地面门禁通过；失败时停止 nvblox，禁止用视觉调平掩盖错误。
4. FoundationPose：先查首帧掩码和当前深度提议，再查模型/纹理；不要用对象真值坐标替代估计。
5. OmniGibson：分别看 G1、对象、Mesh 三类接收/应用计数；Mesh 慢不应导致对象慢。
6. Rerun：作为传感器、估计和坐标诊断窗口，不替代 OmniGibson 最终孪生显示。
7. 正式验收：只使用本次输出 JSON 和独立真值，不从视频观感反推精度或帧率。


---

## 来源：G1 实机 nvblox 数字孪生场景构建诊断测试

> 原文件：`G1实机_nvblox数字孪生场景构建_诊断测试_20260807_164800.md`


日期：2026-08-07 16:48–16:53  
证据目录：`debug/g1_nvblox_live_test_20260807_164800`  
安全边界：只读接收 G1 D435i、关节状态和 `/dog_odom`；未发送速度、导航、关节或机械臂控制命令。

#### 1. 结论

本轮证明真实 G1 数据链已经连通，并能驱动官方 nvblox 在线生成增量 Mesh，再同步到 OmniGibson 与 Rerun。严格来源/传输交叉验收为 16/16 PASS。

本轮不能证明场景几何质量合格。机器人正在被同事使用，90 秒显示窗口内头部视野主要覆盖附近地毯和柜体；同时当前诊断相机外参在首轮地面检查中表现出约 13.1–13.7°倾斜。最终 PLY 只覆盖约 1.11 m × 1.95 m × 0.68 m，地面几何审计因覆盖不足而 FAIL。

因此本轮准确结论是：

- 实机 RGB-D、位姿、nvblox、Mesh ZMQ、真实 G1、OmniGibson、Rerun 链路通过；
- 场景覆盖不足，外参未正式标定，不能宣称已经得到完整、水平、可用于碰撞的数字孪生场景。

#### 2. 首轮安全门诊断

首次启动保持地面一致性门限：最大允许倾斜 3°。20 个连续观测全部被拒绝，实测世界地面倾斜约 13.1–13.7°，地面高度误差约 0.07–0.08 m；安全门主动停止了相机 TF 发布，因此 nvblox 没有在错误标定下继续建图。

由于当时机器人不能配合调整站姿或头部，本轮第二次启动明确关闭地面门，只做诊断链路测试。没有修改或覆盖正式相机外参文件。

首轮报告：`rgbd_source/pose_tf/report.json`  
首轮逐帧地面审计：`rgbd_source/pose_tf/ground_consistency.jsonl`

#### 3. 实测数据

| 项目 | 实测值 |
|---|---:|
| G1 网络 ping | 0% 丢包，RTT 3.46–9.16 ms |
| RGB-D 最近频率 | 中位数 10.25 Hz，最小采样窗口 7.87 Hz |
| RGB-D 网络吞吐 | 中位数 7.08 Mbps |
| 相机位姿包 | 接收/发布 2,068/2,068，拒绝 0 |
| RGB–base 位姿时间差 | 中位数 0.263 ms，P95 2.813 ms |
| nvblox 深度融合 | 8.7 Hz |
| nvblox 彩色融合 | 4.3 Hz |
| nvblox Mesh | 官方 rates 4.9 Hz；ZMQ 输入 4.705 Hz |
| Mesh 流 | 接收 801，合并后发布 237 |
| OmniGibson G1 | 接收/应用 4,411/4,410，拒绝 0，未使用 mock |
| OmniGibson Mesh | 接收/应用 125/125，拒绝 0，序列缺口 0 |
| Mesh USD 应用 | 中位数 15.757 ms，P95 22.517 ms |
| OmniGibson 无头渲染 | 14.733 FPS |
| Rerun | 状态 4,450，FK 3,742，同序列匹配 3,734 |
| 最终 PLY | 1,175 顶点，1,691 三角面 |
| 最终范围 | 1.112 m × 1.950 m × 0.681 m |
| 几何审计 | FAIL：`insufficient_lower_surface_cells`，32/40 个地面栅格 |

本轮 nvblox Mesh 频率高于此前约 2 Hz 的实测，原因包括 Mesh 很小、场景覆盖有限以及本轮运行配置不同；不能据此推断完整房间重建也能稳定达到 4.9 Hz。

#### 4. 证据文件

- 总链路验收：`debug/g1_nvblox_live_test_20260807_164800/acceptance_report.json`
- 几何质量审计：`debug/g1_nvblox_live_test_20260807_164800/mesh_geometry_audit.json`
- 官方 nvblox PLY：`debug/g1_nvblox_live_test_20260807_164800/nvblox_artifacts/online_reconstruction_mesh.ply`
- 官方 rates：`debug/g1_nvblox_live_test_20260807_164800/nvblox_artifacts/online_rates.txt`
- 官方 timings：`debug/g1_nvblox_live_test_20260807_164800/nvblox_artifacts/online_timings.txt`
- 实机相机/位姿报告：`debug/g1_nvblox_live_test_20260807_164800/rgbd_source_v2/pose_tf/report.json`
- Mesh 传输报告：`debug/g1_nvblox_live_test_20260807_164800/mesh_stream/report.json`
- OmniGibson 报告：`debug/g1_nvblox_live_test_20260807_164800/display/live/omnigibson/report.json`
- Rerun 报告：`debug/g1_nvblox_live_test_20260807_164800/display/live/rerun/report.json`
- 最后一帧 RGB/深度：`debug/g1_nvblox_live_test_20260807_164800/rgbd_source_v2/frames/rgb_latest.png`、`depth_latest.png`

#### 5. 下一次完整场景复验条件

等机器人可配合后再进行 3–5 分钟复验：

1. 机器人保持正常站姿，先让头部相机看到不少于 2 m × 2 m 的平整地面；
2. 保持地面一致性门开启，先修正并冻结 `T_base_camera`，要求倾斜门限实际通过；
3. 让机器人低速覆盖房间，头部按“地面—平视—上方墙面”循环扫描，而非长时间只看同一区域；
4. 使用真实重定位结果替换诊断 identity `map_T_odom`；
5. 重新运行几何审计，至少要求覆盖范围、地面平面、墙高和 Mesh 连通性通过；
6. 再进行 GUI 录屏和人工场景辨识度验收。

在线重建 Mesh 继续保持 visual-only、无 PhysX CollisionAPI；在地面质量和动态物体剔除通过前，不用于机器人碰撞规划。


---

## 来源：完整房间、G1 大范围扫描、头部相机随动与 nvblox 在线重建验收

> 原文件：`完整房间_G1大范围扫描_头部相机随动_nvblox全场景在线重建_验收_20260807.md`


#### 1. 本版结论与边界

本版已在离线仿真输入上打通以下并行链路，并完成三窗口录屏：

1. G1 根节点沿房间内约 11.62 m 的闭合路径运动，头部 RGB-D 相机与根节点保持刚性外参并随动；
2. 同一 RGB-D 数据以 8 Hz 输入官方 nvblox，在线生成整个房间的 TSDF Mesh，并增量写入 OmniGibson 和 Rerun；
3. 到达桌面操作位后，FoundationPose 从无对象 ID、无实例 mask、无物体真值位姿的 RGB-D 中初始化三个相同可乐罐实例；
4. 三个罐子依次平移、抬起和翻转，估计位姿同时驱动 Rerun 与 OmniGibson；
5. G1、对象和 Mesh 使用独立调度预算，低频 Mesh 更新不会把机器人/对象同步锁到 Mesh 频率。

本次是离线仿真验收。G1 状态源在报告中明确标记为 `synthetic_mock`，不能据此声称已完成真实 G1 大范围运动实测；房间也是为链路测试构造的 6.0 m × 5.0 m 仿真房间，并非实机场景复刻。

#### 2. 可视化和报告

- 三窗口视频：`debug/full_room_g1_headcam_nvblox_20260807_v5_final/full_scene_g1_foundationpose_twin.mp4`
- 总验收：`debug/full_room_g1_headcam_nvblox_20260807_v5_final/acceptance_report.json`
- nvblox 场景质量：`debug/full_room_g1_headcam_nvblox_20260807_v5_final/nvblox_scene_quality.json`
- FoundationPose 精度与身份审计：`debug/full_room_g1_headcam_nvblox_20260807_v5_final/foundationpose_accuracy.json`
- OmniGibson 运行报告：`debug/full_room_g1_headcam_nvblox_20260807_v5_final/omnigibson/report.json`
- nvblox 传输报告：`debug/full_room_g1_headcam_nvblox_20260807_v5_final/nvblox_mesh_stream/report.json`
- G1 轨迹报告：`debug/full_room_g1_headcam_nvblox_20260807_v5_final/g1_room_scan/report.json`
- 最终 PLY：`debug/full_room_g1_headcam_nvblox_20260807_v5_final/nvblox/reconstruction_mesh.ply`

视频时间线：

- 0–48 秒：G1 在完整房间内大范围扫描；左侧为随头部运动的 RGB-D，右侧可看到 nvblox Mesh 逐步增长；
- 约 48 秒：OmniGibson 自动切换到桌面操作近景，FoundationPose 开始初始化三个持久对象 ID；
- 约 55–70 秒：第一个可乐罐运动；
- 约 71–86 秒：第二个可乐罐运动；
- 约 87–102 秒：第三个可乐罐运动。

#### 3. 本次实测结果

以下数字只对应 `v5_final` 离线仿真运行，不外推为实机性能：

| 项目 | 实测结果 |
|---|---:|
| 自动验收 | 35/35 PASS |
| RGB-D | 800 帧；采集间隔中位频率 8.004 Hz |
| 头部相机路径 | 10.950 m |
| G1 状态发布 | 30.009 Hz；根节点路径 11.621 m；XY 跨度约 4.10 m × 3.24 m |
| 重建范围 | 6.015 m × 5.073 m × 2.850 m |
| 最终重建 | 54,309 顶点；83,793 三角面 |
| nvblox 原始 Mesh 回调 | 413 次；按有效源时长折算 4.151 Hz |
| 合并后显示消息 | 256 次；OmniGibson 写入 20,201 个 Mesh 块 |
| OmniGibson 渲染 | 13.200 FPS |
| FoundationPose | 354 个操作帧；1,062 个对象估计；失败帧 0 |
| FoundationPose 跟踪耗时 | 单对象中位数 20.38 ms；P95 34.32 ms |
| FoundationPose 重新注册 | 中位数 815.12 ms；共 11 次 |
| 固定对象 ID 审计 | 1,062 次关联；身份错配 0 |
| 固定 ID 平移误差 | 中位数 2.46 mm；P95 118.26 mm；最大 293.08 mm |
| 旋转误差 | 中位数 2.60°；P95 112.75° |
| OmniGibson 对象显示写入 | 12.515 次位姿写入/秒 |
| 估计完成到 OmniGibson 应用 | 中位数 58.36 ms；P95 161.18 ms |
| 录屏 | 1920×1080、20 FPS、107.85 秒、2,157 帧 |

可乐罐近似轴对称，快速翻转和重新注册会造成旋转等价解以及 P95/最大平移误差尖峰。因此本结果证明链路已连通且大多数帧稳定，不应描述为“所有帧均达到毫米级”或“旋转 P95 已达工程交付精度”。

#### 4. “可乐罐卡住”的原因和修复

此前画面停顿是三类问题叠加：

1. 旧演示故意为每个罐子设置 1.5 秒全遮挡，策略是在遮挡期间保持最后可见位姿；本版将演示遮挡设为 0 秒。
2. nvblox Mesh 每次包含大量 USD Mesh 块更新，会与前景对象争用 OmniGibson 主线程；本版按对象/G1 优先处理，Mesh 以 0.75 秒窗口合并重复块，并限制每条消息最多 128 块。
3. 让 FoundationPose 在绕场建图时持续跟踪桌面小物体，会在远距离、单实例可见阶段污染同类实例 ID。本版以第 384 个源帧作为操作生命周期边界：建图期帧不送入对象跟踪，操作期才用无标签深度连通域按空间顺序初始化 ID；之后使用观测质心和匈牙利关联维持身份。

第三项边界是任务状态，不包含物体位姿、对象 ID 或源端实例 mask。最终审计确认输入头中未出现这些 oracle 字段，操作期 1,062 次身份关联错配为 0。

仍可能看到小于 1 秒的局部停顿，主要来自 FoundationPose 遮挡恢复/快速翻转后的重新注册；实测重新注册中位数约 815 ms。这与 nvblox 约 4.15 Hz 的 Mesh 回调是两个独立瓶颈。

#### 5. 一键运行

```bash
cd /opt/DREAM
chmod +x tools/run_full_room_g1_headcam_nvblox_demo.sh
bash tools/run_full_room_g1_headcam_nvblox_demo.sh
```

也可以把新的空输出目录作为第一个参数：

```bash
bash tools/run_full_room_g1_headcam_nvblox_demo.sh \
  /opt/DREAM/debug/my_full_room_acceptance
```

端口冲突时设置：

```bash
export DREAM_TWIN_BASE_PORT=56900
export DREAM_TWIN_RERUN_PORT=9916
```

脚本拒绝覆盖非空输出目录。完整运行约需 2–3 分钟（包括 Isaac Sim/OmniGibson 启动和收尾审计），结束时应输出总状态 `PASS`。

#### 6. 回归测试

```bash
cd /opt/DREAM
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  /opt/miniforge3/envs/isaacsim51/bin/python -m pytest -q \
  tests/test_room_scan_demo.py \
  tests/test_twin_identical_pose_validation.py \
  tests/test_twin_nvblox_geometry_quality.py \
  tests/test_twin_nvblox_mesh.py \
  tests/test_twin_nvblox_ply_replay.py \
  tests/test_twin_g1_camera.py \
  tests/test_twin_g1_state.py \
  tests/test_twin_foundationpose_stream.py \
  tests/test_twin_omnigibson_assets.py
```

本次结果为 35 passed。

#### 7. 接实机前仍需完成

1. 用 G1 实际根位姿、关节状态替换 `synthetic_mock`，并实测丢包、时间同步和显示延迟；
2. 标定并冻结 `T_base_camera`、`T_map_odom`/`T_sim_map`，验证头部运动时 RGB-D 位姿没有明显漂移；
3. 用真实操作期 640×360 RGB-D 流复验 FoundationPose 帧率、重新注册次数和遮挡恢复；
4. 将实际桌面/墙体的动态对象掩膜策略接入 nvblox，防止被操作的可乐罐烙入静态场景 Mesh；
5. 实机运行后重新生成独立验收目录，不能直接沿用本离线仿真指标。


---

## 来源：nvblox 碗状 Mesh 修复与在线 OmniGibson 验收

> 原文件：`nvblox碗状Mesh修复与在线OmniGibson验收_20260807.md`


日期：2026-08-07

#### 1. 结论

本轮没有隐藏 nvblox Mesh，也没有用预制 PLY 代替在线重建。验收链路为：

`OmniGibson RGB-D + 同帧 map_T_camera -> ROS -> NVIDIA nvblox -> 增量 Mesh ZMQ -> OmniGibson / Rerun`

最终运行目录：

`debug/full_scene_object_twin_online_nvblox_20260807_v7_map_growth`

最终录像：

`debug/full_scene_object_twin_online_nvblox_20260807_v7_map_growth/full_scene_g1_foundationpose_twin.mp4`

录像约第 1 秒显示 nvblox 环境为空；随后同源 RGB-D/TF 开始发布，约第 4–8 秒形成水平地面和桌面；之后三罐依次运动，FoundationPose 输出驱动 Rerun 和 OmniGibson 中的可乐罐，同时 G1 mock 关节流继续同步。这里的 G1 明确是离线仿真 mock，不是实机数据。

#### 2. 原“碗状”问题根因

旧 PLY 的弯曲不是 OmniGibson 把正确 Mesh 变弯，而是实机 RGB-D 的相机外参与地面不一致后被 nvblox 累积：

- 旧输入中，深度地面经当时的 `map_T_camera` 投影后相对世界水平面约有 31.2° 倾斜；
- 配置同时标记 `physically_validated_complete_6dof: false`；
- 平稳片段还存在接近 1 m 的里程计漂移证据；
- 旧 PLY 的低表面无法由一个连贯水平面解释，因此呈环形/碗状。

本轮改为每一帧同时发布模拟传感器的 RGB、米制深度、内参和同时间戳 `map_T_camera`，杜绝把不同坐标或不同时刻的数据混合进 nvblox。

#### 3. 本轮代码调整

- `tools/run_sim_nvblox_rgbd_bridge.py`
  - 订阅无身份 RGB-D 源；
  - 发布 ROS RGB、32FC1 深度、CameraInfo 和 `map -> camera` TF；
  - 相机位姿只用于建图坐标变换，不包含物体 ID、mask 或物体真值位姿；
  - 用深度和已知支撑面产生无语义实例候选，在静态 nvblox 分支剔除动态罐体深度。
- `tools/run_nvblox_mesh_stream.py`
  - 增加 `simulated_rgbd` 来源标签；
  - 该来源不能冒充 `--require-live` 实机输入。
- `tools/run_full_scene_object_twin_demo.py`
  - 默认环境模式改为 `online_nvblox`；
  - 直接启动官方 NVIDIA nvblox、RGB-D/TF 桥和增量 Mesh 流；
  - OmniGibson 与 Rerun 直接订阅本轮在线 Mesh；
  - 在线模式不再额外放置桌子资产遮挡重建桌面；
  - 录像包含从空 Mesh 到在线形成场景的阶段；
  - 结束前保存本轮官方 nvblox PLY 并执行几何/来源验收。
- `src/dream/twin/nvblox_geometry_quality.py`
  - 地面拟合只用主地面内点计算平面残差；
  - 桌面等合法高表面不再被误判成弯曲地面；
  - 无主平面的碗状低包络仍然失败关闭。
- `tools/evaluate_sim_nvblox_scene.py`
  - 验证地面方向、高度、覆盖范围、桌面高度、动态物体剔除、输入来源及 Mesh 来源。
- `tools/finalize_full_scene_object_twin_demo.py`
  - 在线验收必须确认 OmniGibson 实际写入三角 Mesh block、Rerun 实际显示 block、Mesh 未被抑制且没有碰撞 API。

#### 4. 本轮实测结果

以下均来自 v7 报告，不是工程目标值：

| 指标 | 实测 |
|---|---:|
| nvblox 最终 Mesh | 7,745 顶点 / 11,380 三角面 / 152 blocks |
| Mesh 边界 | 4.530 × 2.665 × 0.754 m |
| 地面法向倾角 | 0.0362° |
| 地面原点高度误差 | 0.649 mm |
| 地面内点占低包络比例 | 90.16% |
| 地面内点残差 P95 | 0.920 mm |
| 桌面输入高度 | 0.7500 m |
| 桌面重建高度中位数 | 0.74956 m |
| nvblox Mesh 原始更新率 | 3.65 Hz |
| OmniGibson Mesh 更新应用 | 1,158 次，0 拒绝 |
| OmniGibson 变更 block 写入 | 31,745 次 |
| OmniGibson 实测渲染率 | 13.76 FPS |
| FoundationPose 输出 | 1,365 个估计，0 失败帧 |
| FoundationPose 单物体跟踪 | 中位 20.67 ms，P95 33.75 ms |
| 物体估计到 OmniGibson 应用 | 中位 62.67 ms，P95 107.23 ms |
| G1 状态应用 | 2,461 次 |
| 总验收 | 26/26 checks PASS |

静态环境 Mesh 的最高点为 0.75099 m，说明动态可乐罐没有被固化进静态环境 Mesh；可乐罐仍由 FoundationPose 估计流单独驱动。

#### 5. 复验命令

```bash
cd /opt/DREAM
export OMNI_KIT_ACCEPT_EULA=YES

/opt/miniforge3/envs/dream/bin/python \
  tools/run_full_scene_object_twin_demo.py
```

默认即为在线 nvblox 模式。若并行运行其他实验，可显式设置未占用端口：

```bash
/opt/miniforge3/envs/dream/bin/python \
  tools/run_full_scene_object_twin_demo.py \
  --environment-mode online_nvblox \
  --base-port 62000 \
  --rerun-port 9898
```

只复核已有运行，不重跑仿真：

```bash
RUN=/opt/DREAM/debug/full_scene_object_twin_online_nvblox_20260807_v7_map_growth

/opt/miniforge3/envs/dream/bin/python \
  tools/finalize_full_scene_object_twin_demo.py \
  --run-dir "$RUN" \
  --output "$RUN/acceptance_report_recheck.json"
```

几何与来源报告：

- `nvblox_scene_quality.json`
- `acceptance_report.json`
- `nvblox/reconstruction_mesh.ply`
- `nvblox_mesh_stream/report.json`
- `nvblox_rgbd_bridge/report.json`
- `omnigibson/report.json`
- `rerun/report.json`

#### 6. 边界

- 本轮证明了离线仿真同源 RGB-D/TF 到官方 nvblox、OmniGibson 和 Rerun 的完整在线链路，并解决了这条链路中的碗状 Mesh 问题。
- 本轮不能替代实机外参验收。实机重新接入时仍必须先通过 RGB-D 地面一致性门禁；不合格外参不能进入 nvblox。
- G1 状态源在本轮录像中为 `synthetic_mock`，不能作为实机机器人同步性能结果。
- nvblox 环境 Mesh 当前为视觉层，碰撞关闭。桌子/可乐罐的规划碰撞仍应使用独立、干净的代理几何，不能直接使用噪声重建 Mesh。


---

## 来源：G1 物体级实时数字孪生：离线仿真预验收与实机接入说明

> 原文件：`G1物体级实时数字孪生_离线仿真预验收与实机接入说明_20260807.md`


日期：2026-08-07

#### 1. 本轮结论

本轮已经完成不依赖 G1 实机的链路开发，并用 Isaac Sim / OmniGibson 合成 RGB-D、真实 FoundationPose 运行时、合成 G1 关节流、已保存的 nvblox 三角网格和真实可乐罐资产做了整链路预验收。

离线整链路自动验收结果为 `PASS`，21 项检查全部通过。该结果证明软件接口、进程编排、对象身份、位姿传输、OmniGibson 更新、Rerun 显示、G1 模型同步、环境三角网格接入、视频录制和无真值泄漏约束可以协同运行。

该结果不是实机验收。合成相机不能验证 G1 无线链路、D435i 实际噪声、实机外参、地图重定位、真实遮挡、真实关节消息和现场算力竞争；仿真测得的位姿精度及频率也不能直接作为实机交付指标。

#### 2. 本轮完成的开发内容

##### 2.1 两至三个可乐罐的首次初始化

- 新增从接收端最新一组原子 RGB-D 帧自动生成目标配置的工具。
- 支持 GroundingDINO + SAM2，检测提示词固定为 `coca cola can`；也支持导入已有细粒度场景图。
- 只接受 2 至 3 个质量合格实例，检查检测置信度、掩码面积、有效深度、边界裁切和掩码重叠。
- 初始化成功后才按图像从左到右冻结为 `coke_can_001..003`；后续帧不再按左右位置重新编号。
- RGB、深度、内参和实例掩码复制到不可变初始化目录，并记录数据类型、尺寸和 SHA256；FoundationPose 注册时复核哈希。

相关入口：

- `tools/prepare_g1_coke_targets_from_rgbd.py`
- `tools/prepare_g1_coke_targets_from_latest_frame.py`
- `src/dream/twin/coke_target_bootstrap.py`

##### 2.2 FoundationPose 与动态环境建图隔离

- 每个可乐罐只在初始化或跟踪恢复时注册，正常帧沿用对象身份并执行跟踪，不做逐帧资产匹配。
- FoundationPose 始终接收未经修改的原始 RGB-D。
- 新增动态深度过滤器：严格按 `source_frame_seq` 对齐 RGB-D 与对象位姿，使用可乐罐真实尺度网格投影生成动态掩码，仅向 nvblox 发布过滤后的深度。
- 同一帧缺少任一目标位姿时不向 nvblox 发布该深度，避免运动物体被融合进静态环境网格形成拖影。
- 过滤模块和数字孪生模块都不读取仿真真值。

相关入口：

- `tools/run_g1_foundationpose_operation_service.py`
- `tools/run_dynamic_object_depth_filter.py`
- `tools/run_g1_active_object_twin.sh`
- `tools/run_g1_full_twin_p4_p7.sh`

##### 2.3 OmniGibson 对象状态平滑与多速率解耦

- 环境 mesh、G1 状态、对象 6D 位姿分别以独立频率进入 OmniGibson，不再由约 2 Hz 的 nvblox mesh 更新频率锁住机器人和对象。
- 对象显示采用有界接收时钟 SE(3) 插值：平移线性插值、旋转 Slerp、默认 50 ms 显示缓冲、不外推；发生状态跳变时重置插值器。
- 本次仿真中对象源估计约 7.25 Hz，OmniGibson 对象位姿写入约 28.0 Hz，G1 状态写入独立运行；环境 mesh 的低频增量只更新环境层。

相关入口：

- `src/dream/twin/pose_interpolator.py`
- `tools/run_g1_omnigibson_mirror.py`
- `src/dream/twin/g1_object_sync.py`

##### 2.4 环境三角网格、G1、Rerun 与视频

- 不再使用彩色球点云作为默认环境展示；将已保存的 nvblox PLY 三角网格切分为空间块，通过与在线 mesh 相同的 ZMQ 消息接口渐进回放。
- 环境网格在本轮为可视化层，碰撞关闭，避免扫描到的旧桌椅或可移动物体阻塞机器人和操作对象。
- Rerun 可显示实际 `Mesh3D` 三角块，OmniGibson 同时显示环境、桌子、三个可乐罐和 G1。
- 三窗口自动排布后再开始录屏，降低启动阶段窗口无响应对交付视频的影响。
- 离线 G1 流明确标为 `synthetic_mock`；环境网格明确标为保存的 nvblox PLY 回放，不伪装为当前在线传感器数据。

相关入口：

- `src/dream/twin/nvblox_ply_replay.py`
- `tools/replay_saved_nvblox_mesh.py`
- `tools/run_g1_state_rerun.py`
- `tools/run_full_scene_object_twin_demo.py`
- `tools/finalize_full_scene_object_twin_demo.py`

##### 2.5 相同外观对象、遮挡与恢复

- 三个相同可乐罐在第一帧锁定持久对象 ID，后续只使用 RGB-D 估计结果和运动连续性关联，不把仿真对象 ID、真值位姿或可见性标志发给估计器/数字孪生端。
- 离线场景对每个罐分别施加约 1.5 秒完全遮挡。
- 遮挡时发布 `OCCLUDED` 并保持最后一个可信可见位姿，不允许错误跟踪结果推动孪生物体；恢复后强制用掩码重新注册。
- 本轮记录到 36 次遮挡保持和 3 次遮挡后重新注册。

#### 3. 已生成的验收证据

运行目录：

`/opt/DREAM/debug/full_scene_object_twin_mesh_demo_20260807_v3_occlusion_fix`

主要文件：

- 三窗口视频：`full_scene_g1_foundationpose_twin.mp4`
- Rerun 记录：`rerun/full_scene.rrd`
- 自动验收：`acceptance_report.json`
- 位姿与身份评估：`pose_identity_evaluation.json`
- 各进程报告及日志：运行目录下对应子目录和 `logs/`

视频属性：H.264，1920×1080，20 FPS，60.85 秒，1217 帧。

文件校验：

- 视频 SHA256：`13c409955867fb8cc6d8645d5e8600b0d2d0c3e13baa8ad4f0b4b2f87f7ef185`
- RRD SHA256：`8f99b461cc98859afd8e353d7f3acc7d5eed43d468e01ddb2d4c51cf18d5228d`

#### 4. 本次实测结果及边界

以下均为离线合成 RGB-D 条件下的本机实测，不是 G1 实机结果：

| 项目 | 实测结果 |
| --- | ---: |
| FoundationPose 有效估计 | 1368 条，失败帧 0 |
| 每个对象有效更新率 | 7.249 Hz |
| 跟踪计算耗时/对象 | 中位 18.57 ms，P95 30.48 ms |
| 传感器时间到估计完成 | 中位 75.74 ms，P95 307.32 ms |
| 估计到 OmniGibson 接收确认 | 中位 3.08 ms，P95 17.80 ms |
| 传感器时间到孪生接收确认 | 中位 82.57 ms，P95 315.58 ms |
| OmniGibson 对象显示写入 | 27.995 Hz |
| OmniGibson 实际渲染 | 14.838 FPS |
| nvblox 三角网格 | 48,830 顶点，67,302 三角面，148 空间块 |
| 三罐身份切换/错误分配 | 0 / 0 |
| 位移误差 | 中位 1.78 mm，P95 181.00 mm |
| ADD-S | 中位 1.70 mm，P95 143.11 mm |
| 原始旋转误差 | 中位 13.92°，P95 151.36° |

身份防作弊审计通过，估计器与孪生端没有读取真值；真值只经独立日志/端口交给离线评估器。

位移、ADD-S 和旋转的 P95 长尾很大，主要发生在激进翻转、大位移和重新注册附近。圆柱形可乐罐本身存在绕轴外观对称，但这不能解释全部长尾。因此本轮只能证明异常不会在遮挡期间持续推动孪生对象，以及链路具备恢复机制；不能宣称强运动下 6D 精度已达到交付要求。

#### 5. 离线复现实验

环境要求：Docker/nvblox 已安装，Isaac Sim 5.1、OmniGibson 3.8、FoundationPose 和 `dream` 环境可用，并已接受 NVIDIA EULA。

```bash
cd /opt/DREAM
export OMNI_KIT_ACCEPT_EULA=YES

/opt/miniforge3/envs/dream/bin/python \
  tools/run_full_scene_object_twin_demo.py \
  --environment-mode nvblox_mesh \
  --output-dir \
  "/opt/DREAM/debug/full_scene_object_twin_mesh_demo_$(date +%Y%m%d_%H%M%S)"
```

该命令会启动 RGB-D、Rerun 和 OmniGibson 三窗口，运行 FoundationPose、环境 mesh 与 mock G1 同步，自动录制并在结束时生成验收报告。不要把输出目录指向已有目录。

查看现有视频：

```bash
xdg-open /opt/DREAM/debug/full_scene_object_twin_mesh_demo_20260807_v3_occlusion_fix/full_scene_g1_foundationpose_twin.mp4
```

查看并验证现有 Rerun 记录。这里使用绝对路径，避免从主目录执行时出现 `No such file or directory`：

```bash
/opt/miniforge3/envs/dream/bin/rerun rrd verify \
  /opt/DREAM/debug/full_scene_object_twin_mesh_demo_20260807_v3_occlusion_fix/rerun/full_scene.rrd

/opt/miniforge3/envs/dream/bin/rerun \
  /opt/DREAM/debug/full_scene_object_twin_mesh_demo_20260807_v3_occlusion_fix/rerun/full_scene.rrd
```

重新检查已有运行，输出文件必须为新文件名：

```bash
cd /opt/DREAM
PYTHONPATH=/opt/DREAM/src \
/opt/miniforge3/envs/dream/bin/python \
  tools/finalize_full_scene_object_twin_demo.py \
  --run-dir /opt/DREAM/debug/full_scene_object_twin_mesh_demo_20260807_v3_occlusion_fix \
  --output /tmp/full_scene_object_twin_acceptance_recheck.json
```

运行单元与集成测试：

```bash
cd /opt/DREAM
PYTHONPATH=/opt/DREAM/src \
/opt/miniforge3/envs/isaacsim51/bin/python -m pytest -q \
  tests/test_twin_*.py \
  tests/test_finalize_g1_full_twin_run.py \
  tests/test_attachment_tracker_process.py
```

本轮结果：`97 passed`。

#### 6. G1 恢复可用后的最短接入步骤

##### 6.1 用真实最新 RGB-D 帧建立目标包

先用现有接收器获得包含桌面上 2 至 3 个可乐罐的完整原子帧，再执行：

```bash
cd /opt/DREAM

/opt/miniforge3/envs/dream/bin/python \
  tools/prepare_g1_coke_targets_from_latest_frame.py \
  --receiver-dir /实际接收会话/rgbd_frames \
  --output-dir /opt/DREAM/debug/g1_coke_bootstrap_$(date +%Y%m%d_%H%M%S)
```

若自动检测依赖尚未就绪，可增加 `--local-scene-graph /实际细粒度场景图.json`，但该场景图必须与接收器 `latest.json` 指向的同一帧严格对应。工具会在检测数量、掩码或深度不合格时拒绝生成配置，不会使用占位路径继续运行。

##### 6.2 启动真实整链路

```bash
cd /opt/DREAM

export DREAM_HOST_IP=192.168.0.185
export TARGET_CONFIG=/上一步输出/g1_coke_targets.json
export ROBOT_CAMERA_CONFIG=/真实D435i内外参配置.json
export MAP_REFERENCE_ALIGNMENT=/真实map_T_odom配置.json
export SIM_MAP_CALIBRATION=/真实sim_T_map配置.json
export ENABLE_DYNAMIC_DEPTH_FILTER=1
export OMNI_KIT_ACCEPT_EULA=YES

bash tools/run_g1_full_twin_p4_p7.sh
```

四个配置必须存在且来自本次现场数据。禁止用诊断单位矩阵代替正式标定后宣称通过实机验收。

#### 7. 仿真能替代和不能替代的验证

完成本批任务后，可以直接用仿真环境做以下预验收：

- RGB-D → FoundationPose → 持久对象 ID → ZMQ → OmniGibson/Rerun 的数据契约与时序；
- 三个相同可乐罐依次运动、翻转、短时完全遮挡和恢复；
- G1 根节点/关节流与对象流、环境 mesh 流的多频率并行更新；
- 环境 mesh 低频更新不会把 G1 和对象同步频率拉到同一低频；
- 三窗口可视化、录屏、报告、哈希和防真值泄漏审计。

以下必须等 G1 实机可用后验证：

- D435i 实际 640×360 操作期 RGB-D 的无线带宽、丢帧、时间戳、解码和抖动；
- 真实 `base_T_camera`、`map_T_odom`、`sim_T_map` 及机器人根节点重定位；
- 真实关节状态、左右手 FK、夹爪状态和 ATTACH/DETACH 事件；
- 真实光照、反光罐体、手臂遮挡和出视野后的 FoundationPose 恢复；
- 动态深度过滤后在线 nvblox 是否仍有物体拖影，以及环境网格写入对 OmniGibson 的真实负载；
- 使用独立真值来源得到的真实位姿精度、刷新率和端到端延迟。

因此，仿真结果可作为实机前的软件链路验收和故障隔离基线，但不能作为最终实机验收本身。


---

## 来源：G1 物体级实时数字孪生 P4–P7：开发交付与验收

> 原文件：`G1物体级实时数字孪生_P4-P7_开发交付与验收_20260807.md`


日期：2026-08-07

#### 1. 结论和边界

P4–P7 的软件开发已经落地，包含抓取状态融合、完整链路编排、故障/性能验收和一键交付入口。2026-08-07 还用真实 G1 RGB-D、真实 G1 关节状态和官方 Isaac ROS nvblox 做了一轮只读优化复验。

当前不能宣称“真实可乐罐操作闭环已通过”。现场尚未提供同一操作首帧中的 2–3 个真实实例 mask、细粒度持久 `object_id`、控制器确认的抓取/释放事件，以及独立 6D 位姿真值。代码会将这些缺口判为 FAIL 或 `NOT_MEASURED`，不会用仿真坐标、手工结果或方案目标补齐。

P4–P7 在本项目中的定义为：

| 阶段 | 已实现的软件能力 | 当前验证状态 |
|---|---|---|
| P4 | `GRASP_SUCCESS → ATTACHED → CARRIED → RELEASE_PENDING → PLACED`；遮挡期由真实 G1 左/右手 FK 接管 | 状态机、FK 坐标转换和进程诊断通过；真实抓取事件待现场 |
| P5 | 一份 RGB-D 同时供 FoundationPose 与 nvblox；场景 Mesh、G1、对象池、Rerun、OmniGibson 和前后快照差分联合运行 | 启动器和回归通过；真实对象输入待现场 |
| P6 | 丢包、对象遮挡、固定延迟注入；下游 OmniGibson 恢复、ID/池槽稳定和性能门禁 | 工具与测试通过；正式故障跑待真实对象流 |
| P7 | 一键只读启动、可选桌面录屏、严格汇总报告和正式/诊断模式隔离 | 启动入口完成；正式视频待真实对象和操作 |

#### 2. nvblox 卡顿调整与实测

本轮调整没有让场景 Mesh 阻塞 G1 和对象高频通道：

- nvblox Mesh 配置频率由 2 Hz 调整到 5 Hz；真实输出实测为 4.9 Hz（服务统计）和 4.60 Hz（桥接报告的完整运行区间）。
- Mesh 传输改为增量块，只有新订阅者立即收到完整恢复快照；周期恢复快照由 2 秒改为 60 秒。
- OmniGibson 不再删除并重建整个 Mesh 根节点；按 block 内容指纹只改变化块、删除失效块。
- 每个主循环最多处理一个 Mesh 消息、最多处理三个对象消息；G1、对象和窗口事件优先，Mesh 积压被明确记录为 deferred，不拖低高优先级状态通道。
- nvblox Mesh 仍是视觉层，`collision=false`；桌子/罐子/G1 的物理碰撞继续来自结构化低成本代理。
- 基础配置保留 3 cm 体素用于高细节重建/导出；P7 实时启动器默认以 `NVBLOX_VOXEL_SIZE_M=0.05` 使用 5 cm 交互显示档。该档位效果必须看后续实测，不能由体素参数直接推断。

实机证据目录：`debug/g1_nvblox_optimized_live_20260807_1/`。

| 指标 | P0–P3 基线 | 本轮实测 | 解释 |
|---|---:|---:|---|
| nvblox Mesh | 2.0 Hz | 4.9 Hz（当前窗口）；4.60 Hz（全段） | 达到本轮 5 Hz 配置附近 |
| OmniGibson G1 apply | 2634/60 s，约 43.9 Hz | 1865/45 s，约 41.4 Hz | 未被 Mesh 降到 2/5 Hz |
| Rerun G1 state | 未用于本表对比 | 2229/45 s，约 49.5 Hz | 独立高频显示 |
| Mesh apply median / P95 | 41.37 / 96.81 ms | 30.41 / 48.54 ms | USD 写入仍是主要显示开销 |
| OmniGibson render | 13.86 FPS | 14.47 FPS | 仍受 Isaac/渲染和 USD authoring 限制 |
| nvblox GPU Mesh integrate mean | — | 0.451 ms | Mesh 生成计算不是本轮主要瓶颈 |
| RGB-D depth / color integrate | 9.5 / 4.7 Hz（旧跑） | 7.6 / 4.4 Hz（本轮） | 网络/输入不是 2 Hz Mesh 的根因；本轮输入波动需继续现场观测 |

本表来自不同时间窗口，适合确认架构解耦和卡顿改善，不是严格 A/B 基准。正式性能验收应固定机器人运动、相机轨迹、窗口布局、GPU 功耗状态和运行时长后复测。

随后又做了两轮规模测试，新的 500 ms Mesh 队列门禁成功识别出 3 cm 场景增长问题：

| 运行 | 场景规模 | Mesh apply median / P95 | Mesh bridge→apply P95 | G1 apply | 渲染 |
|---|---:|---:|---:|---:|---:|
| 3 cm，60 s 显示 | 1067 blocks / 232,304 vertices | 39.20 / 80.41 ms | 515.16 ms | 1616/60 s = 26.93 Hz | 12.07 FPS |
| 5 cm，45 s 显示 | 26 blocks / 约 1,508 vertices | 20.26 / 32.10 ms | 33.93 ms | 2041/45 s = 45.35 Hz | 14.56 FPS |

3 cm 运行超过了 500 ms 队列 P95 目标，因此不会被 P7 严格验收接受。5 cm 运行通过该性能门限，nvblox Mesh 仍实测 4.9 Hz。两轮机器人/相机轨迹和最终地图范围不同，不能把数值差全部归因于体素大小；它们证明了为何一键交互档必须记录场景规模和队列延迟，并保留 3 cm 作为单独高细节导出档。

两轮 Isaac/OmniGibson 启动日志都提示主机 CPU governor 为 `powersave`。本次没有修改系统级电源策略。正式录屏前可先检查：

```bash
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
```

若用户确认允许修改主机性能策略，再由管理员使用发行版支持的 `cpupower`/电源配置切换到 performance，并在录制结束后恢复；该系统调整不属于当前已完成结果。

原始证据：

- `debug/g1_nvblox_optimized_live_20260807_1/nvblox/rates.txt`
- `debug/g1_nvblox_optimized_live_20260807_1/nvblox/timings.txt`
- `debug/g1_nvblox_optimized_live_20260807_1/nvblox/reconstruction_mesh.ply`
- `debug/g1_nvblox_optimized_live_20260807_1/nvblox/mesh_stream/report.json`
- `debug/g1_nvblox_optimized_live_20260807_1/display/live/omnigibson/report.json`
- `debug/g1_nvblox_optimized_live_20260807_1/display/live/rerun/report.json`
- `debug/g1_nvblox_optimized_live_20260807_2/display/omnigibson/report.json`（3 cm 规模增长复验）
- `debug/g1_nvblox_optimized_live_20260807_3_5cm/display/omnigibson/report.json`（5 cm 交互档复验）

#### 3. P4：抓取、遮挡、掉落和释放

正式位姿权威如下：

```text
可见且未抓取：FoundationPose 的 map_T_object
确认抓取瞬间：hand_T_object = inverse(map_T_hand) × map_T_object
遮挡/携带期间：map_T_object = map_T_hand × hand_T_object
确认释放瞬间：手部 FK 给出临时释放位姿，状态为 RELEASE_PENDING
重新看见：FoundationPose 重定位；有支撑 parent_id 才进入 PLACED
```

`map_T_hand` 来自 OmniGibson G1 mirror 对真实关节状态计算的左右手掌 FK，再通过 `sim_T_map` 逆变换回 map。正式模式拒绝非 `unitree_sdk2py_read_only` FK、过期 FK 和控制器直接提供的替代矩阵。

控制器向 `tcp://<DREAM_HOST_IP>:56126` 发送 PUSH JSON。最小消息示例：

```json
{"schema_version":"dream/grasp-lifecycle/v1","type":"GRASP_SUCCESS","stamp_ns":CHANGE_ME789,"object_id":"coke_can_001","attachment_link":"right_hand"}
```

```json
{"schema_version":"dream/grasp-lifecycle/v1","type":"RELEASE_SUCCESS","stamp_ns":123556789,"object_id":"coke_can_001","attachment_link":"right_hand","provisional_parent_id":"table_001"}
```

还支持 `GRASP_FAILED` 和 `DROP_DETECTED`。失败不会把物体伪装成已抓取；掉落进入 `RELEASE_PENDING` 并等待视觉重定位。

#### 4. P5：完整数据链路

```text
G1 D435i 640×360@10 Hz 单路无线输入
  ├─ host ROS RGB-D + map_T_camera ─> 官方 nvblox ─> 增量视觉 Mesh
  └─ 同一压缩帧 fan-out ─> FoundationPose ─> ObjectTwinState

G1 LowState + dog_odom ─> G1 root/29DOF/左右手 FK
ObjectTwinState + grasp events + FK ─> attachment tracker

Mesh + G1 + tracked objects + table proxy
  ├─ OmniGibson：数字孪生和 PhysX/显示
  └─ Rerun：输入、状态、轨迹和审计
```

系统没有读取仿真对象坐标来生成 FoundationPose 结果。对象首次绑定来自持久 `object_id + first-frame instance mask + coke_can_v1 registration mesh`；之后沿用同一 tracker 和同一 `object_id → pool slot`。

可选的前后场景快照差分只表示场景图变化，不作为物理真值。粗糙环境 Mesh 继续保持无碰撞；桌子使用 OmniGibson 资产和隐藏 Box 碰撞代理，可乐罐使用低成本圆柱碰撞代理。

#### 5. P6：故障与性能门禁

故障注入必须显式加 `--diagnostic-only`，避免误用于正式数据：

```bash
/opt/miniforge3/envs/dream/bin/python \
  tools/run_object_state_fault_proxy.py \
  --input-endpoint tcp://127.0.0.1:56125 \
  --output-endpoint tcp://0.0.0.0:56129 \
  --output-dir debug/object_fault_manual \
  --diagnostic-only \
  --drop-every-n 10 \
  --blackout-start-sec 5 \
  --blackout-duration-sec 2
```

代理恢复不等于下游恢复。运行结束后必须再验证同一对象 ID 和同一源序号确实被 OmniGibson 应用：

```bash
/opt/miniforge3/envs/dream/bin/python \
  tools/evaluate_object_fault_recovery.py \
  --fault-events debug/object_fault_manual/events.jsonl \
  --omnigibson-object-states /path/to/omnigibson/object_states.jsonl \
  --output debug/object_fault_manual/downstream_recovery_report.json
```

正式汇总器分别检查输入/推理、对象频率、G1 apply、对象桥接 P95、Mesh、渲染、抓取闭环、故障恢复、ID 稳定、标定、时钟和独立位姿真值。没有独立真值时精度固定为 `NOT_MEASURED`。

#### 6. P7：一键运行和录屏

先根据细粒度场景图和同一操作首帧 mask 生成目标配置：

```bash
/opt/miniforge3/envs/dream/bin/python \
  tools/prepare_g1_coke_target_config.py \
  --scene-graph /path/to/fine_scene_graph.json \
  --operation-masks-dir /path/to/640x360_instance_masks \
  --output /path/to/g1_coke_targets.json
```

完整诊断跑（真实 G1 和真实 RGB-D，但允许尚未完成的诊断标定）：

```bash
cd /opt/DREAM
export DREAM_HOST_IP=192.168.0.185
export G1_ODOM_UDP_PORT=56032
export TARGET_CONFIG=/path/to/g1_coke_targets.json
export ROBOT_CAMERA_CONFIG=$PWD/configs/robots/g1_d435i_remount_20260731_head_pitch_20260801_floor_candidate.yaml
export MAP_REFERENCE_ALIGNMENT=$PWD/configs/twin/map_reference_alignment.diagnostic_identity.json
export SIM_MAP_CALIBRATION=$PWD/configs/twin/sim_map_calibration.diagnostic_identity.json
export ALLOW_UNVALIDATED_CAMERA_EXTRINSIC=1
export ALLOW_DIAGNOSTIC_MAP_REFERENCE_ALIGNMENT=1
export ALLOW_DIAGNOSTIC_CALIBRATION=1
export DURATION_SEC=120
export RERUN_DURATION_SEC=120
export OPERATION_TIMEOUT_SEC=120
export RECORD_SCREEN=1
### 实时显示默认 5 cm；如需高细节导出可另跑 3 cm，不建议与现场交互抢同一窗口预算
export NVBLOX_VOXEL_SIZE_M=0.05

bash tools/run_g1_full_twin_p4_p7.sh
```

同时做 P6 诊断故障跑时额外设置：

```bash
export ENABLE_FAULT_INJECTION=1
export FAULT_DROP_EVERY_N=10
export FAULT_BLACKOUT_START_SEC=20
export FAULT_BLACKOUT_DURATION_SEC=2
```

正常最终演示不要开启故障注入。录屏默认保存为本次输出目录下的 `g1_full_twin_desktop.mp4`。脚本不发布机器人运动命令；机器人运动和抓取仍由现有控制系统负责。

正式验收去掉全部 `ALLOW_*`，提供 surveyed 标定，并增加：

```bash
export FORMAL_ACCEPTANCE=1
export POSE_ACCURACY_REPORT=/path/to/independent_pose_truth_evaluation.json
```

独立真值报告必须由工具显式生成，例如：

```bash
/opt/miniforge3/envs/dream/bin/python \
  tools/evaluate_twin_pose_stream.py \
  --predicted /path/to/foundationpose_states.jsonl \
  --ground-truth /path/to/apriltag_or_mocap_states.jsonl \
  --independent-ground-truth \
  --ground-truth-provenance "mocap export /path/to/session" \
  --output /path/to/independent_pose_truth_evaluation.json
```

默认正式精度门限为至少 30 个匹配样本、平移 P95 ≤3 cm、对称性修正后的旋转 P95 ≤10°。这些是工程验收目标，不是当前已实现的实测精度。

#### 7. 验收输出和通过条件

主报告：`debug/g1_full_twin_p4_p7_<timestamp>/acceptance_report.json`。

重点检查：

1. `status=PASS`，`failure_reasons=[]`；
2. FoundationPose 是真实模式、真实 G1 RGB-D 输入、失败帧为 0；
3. G1 apply 不低于配置门限，且 `mock_state_consumed=false`；
4. 2–3 个 ID 的对象池槽不切换，OmniGibson 与 Rerun 均收到对象；
5. `ATTACHED/CARRIED/RELEASE_PENDING/PLACED` 和仿真父关系转换都有记录；
6. Mesh 源为 `live_ros`、频率达标、碰撞关闭；
7. 故障验收同时包含代理注入报告和 OmniGibson 下游恢复报告；
8. 正式验收的相机外参、`map_T_odom`、`sim_T_map`、时钟和独立 6D 真值全部有效；
9. 视频可由 `ffprobe` 解析、时长至少 30 秒，三个窗口内容清楚。

默认门限是工程验收目标，不是已完成结果：G1 apply ≥20 Hz、活动对象 ≥5 Hz、Mesh ≥3 Hz、渲染 ≥10 FPS、对象 producer→OmniGibson apply P95 ≤100 ms、Mesh bridge→OmniGibson apply P95 ≤500 ms。最后一项用于发现长时间运行后的 Mesh 队列积压。只有主报告 `measured` 字段才是当次实测。

#### 8. 本次代码验证

```bash
PYTHONPATH=src /opt/miniforge3/envs/isaacsim51/bin/python \
  -m pytest -q \
  tests/test_twin*.py \
  tests/test_finalize_g1_full_twin_run.py \
  tests/test_finalize_g1_nvblox_live_run.py \
  tests/test_evaluate_object_fault_recovery.py \
  tests/test_attachment_tracker_process.py
```

2026-08-07 本机回归实测为 `90 passed`。其中包含 attachment tracker 的独立进程测试：真实来源标记的 G1 FK 驱动同一对象依次经过 `ATTACHED/CARRIED/RELEASE_PENDING/PLACED`，控制器未提供 `map_T_hand`。这证明数据结构、状态机、增量 Mesh、故障验收和汇总门禁的代码行为，不替代真实抓取、真实 6D 精度或正式标定验收。

#### 9. 现场仍需提供的最小输入

1. 2–3 个真实罐在同一首帧中的 640×360 非重叠实例 mask；文件名与持久 `object_id` 对应。
2. 细粒度场景图中的持久 `object_id` 和桌子 `parent_id`。
3. 控制器在真实成功/失败时发送的 `GRASP_SUCCESS`、`GRASP_FAILED`、`DROP_DETECTED`、`RELEASE_SUCCESS`；无需提供手部位姿矩阵。
4. 正式 `base_T_camera`、`map_T_odom`、`sim_T_map` 和源机/主机时钟同步证据。
5. 若要宣称 6D 精度，提供与 FoundationPose 输入独立的 AprilTag、mocap 或机械量具真值。

获得第 1–3 项即可运行诊断闭环和录制三窗口视频；第 4–5 项齐全后才能给出正式空间精度与端到端延迟结论。


---

## 来源：G1 + nvblox + OmniGibson P0–P3 完全在线验收

> 原文件：`G1_nvblox_P0-P3_完全在线验收_20260807.md`


日期：2026-08-07  
范围：真实 G1 状态、G1 D435i 操作期 RGB-D、官方 Isaac ROS 3.2 nvblox、增量 Mesh、OmniGibson 与 Rerun 的同窗联调。  
安全边界：全程只读机器人状态和传感器，没有发送 G1 运动指令。

#### 1. 验收结论

机器交叉报告：`debug/g1_nvblox_p3_live_acceptance_20260807_092400/acceptance_report.json`，状态 `PASS`，16/16 检查通过。

该结果证明同一个在线时间窗口中实际存在以下链路：

`G1 D435i RGB-D + 同步里程计位姿 → ROS 2 → 官方 nvblox TSDF/Mesh → ZMQ 增量 Mesh → OmniGibson USD Stage`

同时存在：

`G1 真实关节 + dog_odom → FK → OmniGibson G1 / Rerun G1`

没有使用静态 PCD 点球、仿真坐标 oracle、Mesh fixture 或 mock G1 作为本次通过依据。场景 Mesh 是在线 RGB-D 的实时重建结果；G1 关节和根位姿来自实机只读数据。

#### 2. 同窗实测

| 指标 | 实测值 |
|---|---:|
| RGB-D 操作流 median / min | 10.24 / 8.05 Hz |
| RGB-D 网络吞吐 median | 9.85 Mbps |
| nvblox 深度 / 彩色融合 | 9.5 / 4.7 Hz |
| nvblox Mesh | 2.0 Hz |
| Mesh 几何 | 3,448 顶点 / 5,219 三角面 / 58 blocks |
| OmniGibson G1 状态收到 / 应用 | 2,643 / 2,634 |
| OmniGibson Mesh 收到 / 应用 / 拒绝 / 序列缺口 | 148 / 148 / 0 / 0 |
| Mesh USD apply median / P95 | 41.370 / 96.806 ms |
| G1 host receive→apply median / P95 | 2.378 / 7.087 ms |
| OmniGibson headless 渲染 | 13.863 FPS |
| Rerun 状态 / FK / 同序列匹配 | 2,996 / 1,956 / 1,955 |
| RGB–base pose 时间差 median / P95 | 0.236 / 0.480 ms |

原始证据包括：

- `rgbd_source/receiver.log`：G1 RGB-D 接收频率与网络吞吐；
- `rgbd_source/pose_tf/report.json`：只读来源、相机 TF、同步差与拒绝数；
- `mesh_stream/report.json`：`live_ros` 来源、Mesh 频率、序列和拒绝数；
- `nvblox_artifacts/online_reconstruction_mesh.ply`：官方 nvblox 导出的 Mesh；
- `nvblox_artifacts/online_rates.txt`、`online_timings.txt`：官方 nvblox 原始统计；
- `display/live/omnigibson/report.json`：G1 与 Mesh 的 Stage 应用统计；
- `display/live/rerun/report.json` 与 `g1_live_fk.rrd`：真实 G1/FK 可视化证据。

#### 3. 尚不能宣称完成的事项

- 相机外参仍为诊断候选，`physically_validated_complete_6dof=false`；
- `map_T_odom` 仍为诊断 identity，不是现场重定位或测量标定；
- G1 与宿主时钟没有证明同步，`host receive→apply` 不是完整端到端延迟；
- PLY 已生成不等于视觉质量通过，本轮没有把人工场景辨识度写成 PASS；
- nvblox Mesh 是视觉层，未加 PhysX CollisionAPI；碰撞由地板、桌子等简化代理负责；
- 未加入机器人/可乐罐动态 mask，移动目标可能在静态 TSDF 留下残影；
- 左右 Dex3 状态仍缺失；FoundationPose 可乐罐、ATTACH/DETACH 尚未并入本次 nvblox 在线窗口；
- 16/16 严格交叉验收本身为无头运行；后续已另做 GUI 可视化录制，见第 7 节。GUI 录制不能反向替代严格报告中的来源和计数门禁。

#### 4. 快速检查

```bash
cd /opt/DREAM

python3 - <<'PY'
import json
from pathlib import Path
p = Path('debug/g1_nvblox_p3_live_acceptance_20260807_092400/acceptance_report.json')
d = json.loads(p.read_text())
print('status:', d['status'])
print('failed:', d['failure_reasons'])
print('checks:', sum(d['checks'].values()), '/', len(d['checks']))
print(json.dumps(d['measured'], indent=2, ensure_ascii=False))
PY

head -n 15 \
  debug/g1_nvblox_p3_live_acceptance_20260807_092400/nvblox_artifacts/online_reconstruction_mesh.ply
```

预期为 `status: PASS`、`failed: []`、`checks: 16 / 16`；PLY 头应包含非零 `element vertex` 和 `element face`。

#### 5. 可视化复验

完整四终端命令见 `docs/G1对象级数字孪生与nvblox整合文档.md` 第 6.5 节。GUI 终端不要设置 `HEADLESS=1`；如之前导出过该变量，先执行：

```bash
unset HEADLESS
export DURATION_SEC=180
export RERUN_DURATION_SEC=180
bash tools/run_g1_active_scene_twin.sh
```

应同时看到：OmniGibson 中的真实 G1、桌子碰撞代理及在线重建 Mesh，以及 Rerun 中的 G1 关节/FK。当前在线 Mesh 更新实测约 2 Hz，因此不应期望场景几何以 15 FPS 重新建模；15 FPS 是显示循环目标，传感器融合和 Mesh 发布具有各自实测频率。

#### 6. 回归测试

```bash
cd /opt/DREAM
PYTHONPATH=src /opt/miniforge3/envs/isaacsim51/bin/python -m pytest -q \
  tests/test_twin_*.py \
  tests/test_g1_ground_extrinsic_calibration.py \
  tests/test_g1_semantic_lidar_alignment.py \
  tests/test_finalize_g1_nvblox_live_run.py
```

本次结果：`90 passed in 0.71s`。

#### 7. GUI 可视化补充（2026-08-07）

证据目录：`debug/g1_nvblox_p3_live_visual_20260807_094600_v2`。本轮重新连接真实 G1，清理重复的远端 RealSense 进程后，RGB-D 恢复到约 10.2–10.4 Hz，并同时打开 OmniGibson 与 Rerun。

可视化文件：

- `media/g1_nvblox_omnigibson_rerun_live_30s.mp4`：OmniGibson 与 Rerun 并排的 30 秒实时录屏，1338×600、15 FPS；
- `media/omnigibson_live.png`：OmniGibson 实时截图；
- `media/rerun_live.png`：Rerun 实时截图；
- `media/combined_midpoint.png`：并排视频中间帧。

该轮 Mesh 流报告为 `PASS`：持续 481.87 s，官方 Mesh 输入 1.9749 Hz，发布 1,192 次更新，其中 240 次完整快照，0 拒绝、0 序列缺口；最终 969 blocks、390,328 顶点、296,218 三角面。官方 nvblox PLY 为 `nvblox_artifacts/live_visual_mesh.ply`，原始 rates 显示深度融合 9.4 Hz、彩色融合 4.6 Hz、Mesh 2.0 Hz。

Rerun 的 180 s 报告为 `PASS`：收到 8,959 个真实 G1 状态、1,968 个 FK，1,963 个状态/FK 同序列匹配，无 mock。OmniGibson 窗口确实显示了 G1、桌子和持续增长的在线 Mesh；但 Kit 在 GUI 退出阶段停滞，受控停止后没有生成本轮 OmniGibson JSON 报告。因此本轮只作为直接画面证据，严格数据门禁仍引用第 1–2 节的同窗无头报告。

画面质量的实际观察是：当前 Mesh 能呈现相机附近地面和大块表面，但仍有明显薄片、破洞、漂浮残片和动态拖影，尚不能当作高质量完整场景资产。主要原因包括头部相机视野有限、`map_T_odom` 与相机外参仍是诊断标定、没有剔除机器人/动态对象、深度噪声和累积位姿误差。该结果证明“实时构建并更新到仿真”成立，同时也证明后续仍需动态 mask、测量标定、关键帧/TSDF 策略和 Mesh 简化优化。


---

## 来源：G1 主动感知建图与物体级实时数字孪生：开发交付与验收

> 原文件：`G1主动感知建图与物体级实时数字孪生_开发交付与验收_20260806.md`


日期：2026-08-06

> 2026-08-07 更新：P0–P3 已完成 G1 在线 RGB-D → 官方 nvblox → OmniGibson Mesh 的严格验收；P4–P7 的后续实现和当前实测状态见 `docs/G1对象级数字孪生与nvblox整合文档.md`。本文保留 2026-08-06 阶段证据，不应用来替代新报告。

#### 1. 交付结论

本批次已经把以下模块接到同一套 OmniGibson / Rerun 显示链路：

```text
预建 PCD ─┐
在线 /cloud_registered ─┴─> 有界体素地图证据 ─> OmniGibson + Rerun（无碰撞）

G1 LowState + odom ─> G1 根节点/29DOF ─> OmniGibson ─> 双手 FK ─> Rerun

G1 D435i 640x360@10Hz RGB-D
  ─> 首帧实例 mask + 可乐罐 registration Mesh
  ─> FoundationPose register/track
  ─> map-frame ObjectTwinState
  ─> ATTACH/DETACH 与手部 FK 融合
  ─> OmniGibson 可乐罐 USD + Rerun 位姿
```

当前可以直接验收两项结果：

1. 离线三窗口完整链路：RGB-D 输入、FoundationPose 解算、Rerun 位姿、OmniGibson 中 G1/桌子/三罐/场景点云的同步；已有 58.6 秒录屏和严格验收报告。
2. 实机 G1 只读链路：真实 G1 根节点和 29 个本体关节已在 OmniGibson 与 Rerun 同步，预建点云和桌子同时加载。

以下内容还不能写成实机完成结果：

- 真实可乐罐的首帧实例 mask 和持久对象 ID 尚未由细粒度识别链路提供，因此本批次没有实机 FoundationPose 可乐罐位姿样本。
- `base_T_camera` 尚不是物理完整 6DOF 标定，`map_T_odom` 和 `sim_T_map` 尚未现场测量。
- 当前 G1 没有运行 `/cloud_registered`，且远端 Docker 启动需要用户输入 sudo 凭据，所以在线主动建图只完成了代码接口和离线流验收。
- 本次真实 G1 数据中左右 Dex3 hand-state 话题均无样本，手指关节不能宣称已实机同步。
- ATTACH/DETACH 已做进程级协议验收，但真实控制器还需发布“抓取成功/释放成功”和对应手部 FK，才能完成实机抓取验收。

#### 2. 场景创建与碰撞策略

##### 2.1 初始场景

启动时加载三层内容：

1. 预建 PCD 的 10 cm 体素版本作为定位和视觉背景；
2. OmniGibson `breakfast_table/nvoqyl` 作为桌子视觉资产，并用隐藏的桌面和四条腿 Box 作为稳定碰撞代理；
3. G1 官方 USD 和对象池中的可乐罐 USD。

预建地图的 828,839 个原始点已经生成三档缓存：

| 体素分辨率 | 点数 | 用途 |
|---:|---:|---|
| 5 cm | 166,295 | 离线观察细节 |
| 10 cm | 42,903 | 交互默认档 |
| 20 cm | 10,690 | 低负载预览 |

源 PCD SHA-256 为 `6631067ccad832e4a522da45ff6d7abcb36263ad98087c2c0e98252111ad79f0`。缓存清单位于 `assets/twin/scene_evidence/new_point_20260806/manifest.json`。

##### 2.2 为什么预建地图中的旧物体不会阻塞操作

PCD 和在线增量点云统一创建为 `UsdGeom.Points`，并显式记录 `collision_enabled=false`。因此点云中即使包含扫描时的桌子、沙发或其他物体，也不会参与 PhysX 接触、导航阻塞或抓取碰撞。

物理碰撞的唯一权威来源是结构化资产：

- 桌子：隐藏 Box 代理；
- 可乐罐：半径 0.029 m、高 0.096 m 的低成本圆柱碰撞代理；
- G1：官方 USD 自带 articulation/collision。

这种设计解决的是“重复几何导致物理阻塞”，不能自动解决点云和结构化资产在视觉上的重影。正式 Demo 应在场景图确认桌子后，从渲染点云中排除桌子占据区域，或降低该区域点透明度；不可直接把粗糙 Poisson Mesh 当作全场景碰撞体。

##### 2.3 在线增量地图

`run_scene_evidence_bridge.py` 可以订阅 ROS 2 `sensor_msgs/PointCloud2`，将预建 PCD 与在线注册点云合并到有界体素集合，按默认 2 Hz 发布单帧可覆盖快照。消息采用 conflation，只保留最新地图，避免仿真落后时积压历史大包。

输入点云必须已经位于 `map` 或 Fast-LIO 常见的 `camera_init` 全局参考帧。相机原始帧点云不会被静默当成 map；错误 frame ID 会被拒绝并写入报告。

#### 3. 对象状态与抓取状态

##### 3.1 同类三罐的身份

真实链路不按“第几个仿真罐子”写死：

- 细粒度识别为每个物理罐分配持久 `object_id`；
- 目标配置将该 `object_id` 与它在首次操作 RGB-D 帧中的 640x360 二值 mask 绑定；
- FoundationPose 对每个对象首次 `register`，后续 `track_one`，不是每帧重新匹配资产；
- OmniGibson 对象池维护 `object_id -> pool slot` 映射，同一 ID 始终更新同一仿真实例。

资产匹配为 `object_id -> asset_id=coke_can_v1`。可乐罐资产的视觉 USD、registration OBJ、碰撞代理和真实尺寸都由 `configs/twin/assets.coke_can_demo.json` 统一声明。

##### 3.2 抓取、遮挡和释放

仅依赖视觉时，罐子离开视野会使 6D 跟踪失效。现有融合器采用以下状态机：

```text
TRACKING
  ── GRASP_SUCCESS ─> ATTACHED
  ── 实时 G1 手部 FK ─> CARRIED（map_T_hand × hand_T_object）
  ── RELEASE_SUCCESS > RELEASE_PENDING
  ── 视觉重定位＋支撑确认 ─> PLACED
```

`GRASP_SUCCESS` 与 `RELEASE_SUCCESS` 必须来自控制器/夹爪确认，不能由“物体靠近手”猜测。手部位姿不再要求控制器提供矩阵，而是自动使用 OmniGibson 中由真实 G1 关节状态求得并验证过的左右手掌 FK；控制器只需给出左/右手标识。融合器只输出对象状态和审计事件，不发布机器人控制命令。

进程级诊断已经实际生成 1 个 ATTACH、1 个 CARRIED 和 1 个 DETACH/RELEASE_PENDING 状态；证据位于 `debug/attachment_process_smoke_20260806_v1/`。该结果是协议夹具，不是实机抓取结果。

#### 4. 已实现文件

新增的场景链路：

- `src/dream/twin/scene_evidence.py`：PCD/NPZ 读取、裁剪、确定性体素降采样、坐标变换及 ZMQ 单帧协议。
- `src/dream/twin/scene_bootstrap.py`：OmniGibson 桌子资产和隐藏碰撞代理配置。
- `tools/prepare_twin_scene_evidence.py`：生成多分辨率缓存和可追溯 manifest。
- `tools/run_scene_evidence_bridge.py`：预建 PCD、在线 PointCloud2 和有界累计地图桥接。
- `tools/run_g1_active_scene_twin.sh`：G1、场景点云、桌子、OmniGibson、Rerun 联合启动。

新增的总链路与验收工具：

- `tools/run_full_scene_object_twin_demo.py`：离线三窗口完整演示与录屏。
- `tools/finalize_full_scene_object_twin_demo.py`：验证视频、FoundationPose、对象、场景、G1 和无碰撞策略。
- `tools/run_g1_active_object_twin.sh`：实机 RGB-D、FoundationPose、抓取融合、G1/场景/对象显示的一键只读启动器。

扩展的既有模块：

- `tools/run_g1_omnigibson_mirror.py`：点云、桌子、对象池、G1、固定相机和性能报告。
- `tools/run_g1_state_rerun.py`：点云、桌子、对象和 G1/FK 的统一 Rerun 记录。
- `tools/run_g1_live_twin_display.sh`：将上述输入独立组合，场景不再依赖对象流。
- `tools/run_attachment_tracker.py`：视觉位姿与确认抓取/手部 FK 的融合。

#### 5. 实测结果

##### 5.1 离线完整三窗口验收

证据目录：`debug/full_scene_object_twin_demo_20260806_v3/`。

| 指标 | 实测 |
|---|---:|
| 严格验收 | PASS，14/14 检查通过 |
| RGB-D 处理帧 | 419 |
| 3 个对象位姿输出 | 1,257 |
| FoundationPose 失败帧 | 0 |
| 每对象 track median / P95 | 20.413 / 33.683 ms |
| 重新 register median / P95 | 793.294 / 938.578 ms |
| RGB-D source 到位姿输出 median / P95 | 81.275 / 421.271 ms |
| OmniGibson 对象更新 | 1,257，拒绝 0 |
| 位姿输出到 OmniGibson apply median / P95 | 7.647 / 13.668 ms |
| OmniGibson G1 状态更新 | 2,422 |
| 在线场景快照更新 | 157，拒绝 0 |
| 14,360 点场景 apply median / P95 | 2.366 / 3.841 ms |
| OmniGibson 实测渲染频率 | 14.771 FPS（请求 15） |
| Rerun 对象 / FK / 场景更新 | 1,257 / 2,407 / 157 |
| 视频 | H.264，1920x1080，20 FPS，58.6 s，1,172 帧 |

这组试验的 RGB-D 源没有向估计器或孪生端发送对象 ID、mask 或真实位姿，`ground_truth_consumed_by_estimator_or_twin=false`。不过图像来自仿真，G1 状态源也是明确标记的 `synthetic_mock`，所以该结果只证明离线系统闭环与性能，不代表实机精度。

报告中的 `association_distance_m` 是多目标关联代价，不是 6D 位姿误差，不能当作精度指标。真实精度还需 AprilTag/标定工装、机械测量或 mocap 真值。

##### 5.2 真实 G1 加场景验收

证据目录：`debug/g1_live_active_scene_readonly_20260806_v1/`。

| 指标 | 实测 |
|---|---:|
| 实机 G1 状态应用 | 581，拒绝 0 |
| 状态来源 | `unitree_sdk2py_read_only` 581/581 |
| 根节点来源 | `dog_odom_udp` 581/581 |
| 每帧本体关节 | 29 |
| 状态 apply median / P95 | 6.358 / 9.159 ms |
| 主机收到状态到 apply median / P95 | 7.168 / 10.478 ms |
| Viewer/PhysX 55 刚体同步 | PASS |
| OmniGibson 实测渲染频率 | 9.999 FPS（请求 10） |
| 预建地图 | 42,903 点，无碰撞 |
| Rerun FK / 精确序号匹配 | 579 / 578 |
| 左右 Dex3 状态缺失 | 581 / 581 |

该实机试验仍使用 diagnostic identity 对齐和 0.13 m 诊断高度补偿，只验证状态链路与显示，不证明场景绝对位置正确。两机时钟也未证明同步，因此没有报告从 G1 采样时刻开始的单向端到端延迟。

##### 5.3 动态点云接口验收

证据目录：`debug/scene_dynamic_dual_smoke_20260806_v2/`。

- OmniGibson 接收并应用 16 个 42,903 点快照，拒绝 0；apply median/P95 为 16.481/20.885 ms。
- Rerun 可视化 44 个快照，拒绝 0。
- 地图碰撞关闭，桌子碰撞代理开启。
- 该测试使用离线点云流，不是实机 `/cloud_registered`。

##### 5.4 单元回归

本批次相关定向回归为 `26 passed`，覆盖场景证据、G1 状态/相机、资产、FoundationPose 流、同类对象身份、标定、抓取状态机；完整 `tests/test_twin*.py` 回归实测为 `64 passed`。

#### 6. 验收指令

以下命令均在 `/opt/DREAM` 执行。

##### 6.1 直接查看已录制的完整演示

```bash
ffplay -autoexit \
  debug/full_scene_object_twin_demo_20260806_v3/full_scene_g1_foundationpose_twin.mp4
```

三个主要区域分别是 RGB-D 输入、Rerun 解算结果和 OmniGibson 数字孪生。OmniGibson 窗口不是 RGB-D 真值窗口，它只订阅解算后的对象状态、G1 状态和场景证据。

检查严格报告：

```bash
sed -n '1,260p' \
  debug/full_scene_object_twin_demo_20260806_v3/acceptance_report.json
```

期望 `status` 为 `PASS`，全部 `checks` 为 `true`。

##### 6.2 重新运行并录制离线完整链路

需要可用的图形桌面，且用户已经接受 NVIDIA EULA：

```bash
export OMNI_KIT_ACCEPT_EULA=YES
export OMNIGIBSON_DATA_PATH=/home/dream/omnigibson_data

/opt/miniforge3/envs/dream/bin/python \
  tools/run_full_scene_object_twin_demo.py \
  --output-dir debug/full_scene_object_twin_demo_manual
```

输出目录必须不存在或为空。脚本会自动启动三个窗口、录屏、结束进程并生成 `report.json` 与 `acceptance_report.json`。

##### 6.3 当前可执行的实机 G1＋预建场景

以下仍是诊断坐标对齐，不是正式地图对齐：

```bash
export DREAM_HOST_IP=192.168.0.185
export G1_ODOM_UDP_PORT=56032
export ALLOW_DIAGNOSTIC_CALIBRATION=1

bash tools/run_g1_active_scene_twin.sh
```

验收：

- OmniGibson 中应同时出现 G1、桌子和场景点云；
- Rerun 中应出现 G1 关节/FK、桌子和点云；
- G1 的根节点、腰部和双臂随实机状态运动；
- 退出后检查 `debug/g1_active_scene_twin_*/live/omnigibson/report.json` 的 `status=PASS`、`live_g1_state_consumed=true`、`viewer_sync_verified=true`。

##### 6.4 加入主动建图点云

先在 G1 端启动已有 mapping 链路，并在主机确认能看到注册点云：

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=50
ros2 topic hz /cloud_registered
ros2 topic echo /cloud_registered --once --field header
```

确认 header.frame_id 是 `map` 或 `camera_init` 后运行：

```bash
export DREAM_HOST_IP=192.168.0.185
export G1_ODOM_UDP_PORT=56032
export ALLOW_DIAGNOSTIC_CALIBRATION=1
export ACTIVE_MAP_TOPIC=/cloud_registered
export ACTIVE_MAP_PUBLISH_HZ=2

bash tools/run_g1_active_scene_twin.sh
```

查看 `scene_evidence_bridge_report.json`：`input_messages>0`、`snapshots_sent>0`、`rejected_messages=0`。若话题未运行或 frame ID 不符合要求，不应接受该项验收。

##### 6.5 真实可乐罐完整链路

先复制 `configs/twin/g1_foundationpose_coke_cans.example.json`，只保留实景中实际检测到的两或三个罐：

- 每个 `object_id` 使用细粒度场景图的持久 ID；
- 每个 `initial_mask_path` 是同一首次操作帧的 640x360 单通道二值 PNG；
- mask 间不能重叠，且分别覆盖正确物理实例；
- 不要把手工 ROI 结果写成真实自动识别。

诊断接通命令如下：

```bash
export DREAM_HOST_IP=192.168.0.185
export G1_ODOM_UDP_PORT=56032
export TARGET_CONFIG=/absolute/path/to/g1_foundationpose_coke_cans.json
export ROBOT_CAMERA_CONFIG=/opt/DREAM/configs/robots/g1_d435i_remount_20260731_head_pitch_20260801_floor_candidate.yaml
export MAP_REFERENCE_ALIGNMENT=/opt/DREAM/configs/twin/map_reference_alignment.diagnostic_identity.json
export SIM_MAP_CALIBRATION=/opt/DREAM/configs/twin/sim_map_calibration.diagnostic_identity.json
export ALLOW_UNVALIDATED_CAMERA_EXTRINSIC=1
export ALLOW_DIAGNOSTIC_MAP_REFERENCE_ALIGNMENT=1
export ALLOW_DIAGNOSTIC_CALIBRATION=1

bash tools/run_g1_active_object_twin.sh
```

该命令会启动：实机操作期 RGB-D、FoundationPose、抓取融合器、G1 状态、场景点云、桌子、可乐罐对象池、OmniGibson 和 Rerun。所有机器人数据连接都是只读；脚本没有 Unitree 命令发布器。

上面的三项 `ALLOW_*` 仅用于接通诊断。正式验收必须换成物理验证的 `base_T_camera`、实测 `map_T_odom` 和 surveyed `sim_T_map`，并去掉所有诊断允许变量。

##### 6.6 控制器发送抓取事件

默认融合器在主机 `tcp://0.0.0.0:56126` 绑定 PULL；控制器用 PUSH 连接 `tcp://<DREAM_HOST_IP>:56126`。消息 schema 为 `dream/grasp-lifecycle/v1`，事件依次为：

- `GRASP_SUCCESS`：`object_id`、`attachment_link`、`stamp_ns`；
- `RELEASE_SUCCESS`：`object_id`、`attachment_link`、`provisional_parent_id`、`stamp_ns`；
- 可选 `GRASP_FAILED` / `DROP_DETECTED`：用于明确失败和掉落审计。

实时 `map_T_hand` 由已接通的 G1 关节状态和左右手 FK 自动提供。兼容旧协议的 `HAND_POSE` 只在显式诊断模式、且没有 FK 输入时使用；正式链路不会让控制器提供的矩阵覆盖真实 FK。

审计事件由 `tcp://0.0.0.0:56127` 发布，并保存到本次输出目录的 `attachment/events.jsonl`。如果控制器尚未接事件，可以设置 `ENABLE_ATTACHMENT_TRACKER=0`，此时视觉状态直接进入仿真，但遮挡期间不会由手部 FK 接管。

##### 6.7 回归测试

```bash
PYTHONPATH=src /opt/miniforge3/envs/isaacsim51/bin/python \
  -m pytest -q \
  tests/test_twin_scene_evidence.py \
  tests/test_twin_g1_state.py \
  tests/test_twin_g1_camera.py \
  tests/test_twin_asset_registry.py \
  tests/test_twin_foundationpose_stream.py \
  tests/test_twin_identical_pose_validation.py \
  tests/test_twin_sim_map_calibration.py \
  tests/test_twin_attachment_manager.py
```

期望结果：`26 passed`。

完整孪生回归：

```bash
PYTHONPATH=src /opt/miniforge3/envs/isaacsim51/bin/python \
  -m pytest -q tests/test_twin*.py
```

本次实测结果：`64 passed`。

#### 7. 实机最终验收清单

只有以下各项都有证据，才能称为“机器人自主感知建图＋物体级实时数字孪生实机闭环”：

1. `/cloud_registered` 有数据、frame ID 合法，场景报告无拒绝；
2. `map_T_odom` 和 `sim_T_map` 来自现场对应点标定，不使用 diagnostic identity；
3. G1 相机外参完成可观测的完整 6DOF 验证；
4. 两或三个真实罐具有持久 ID 和正确首帧 mask；
5. FoundationPose 报告 `foundationpose_estimates>0`，失败、重注册和遮挡恢复有记录；
6. OmniGibson 报告同时满足 G1、对象和场景的 applied>0、rejected=0；
7. 抓取时收到真实 `GRASP_SUCCESS/RELEASE_SUCCESS`，对象在遮挡期由对应手实时 FK 驱动，释放后视觉重定位并修复支撑关系；
8. 用独立真值测量 6D 精度；用同步时钟测量端到端延迟；不能用仿真真值、画面相似或关联距离代替；
9. 录屏清楚包含真实 RGB-D、Rerun 和 OmniGibson，并保存本次所有 JSON/JSONL 报告。

#### 8. 当前剩余工作的最短路径

1. 由现有细粒度识别输出两/三个可乐罐持久 ID 和同一 640x360 首帧 mask；这是启动实机对象链路的最小数据缺口。
2. 由地图同事启动 `/cloud_registered`，无需额外重建 Mesh；PCD/注册点云即可接入。
3. 在现场选取至少三个不共线对应点生成正式 `sim_T_map`，并提供定位输出对应的正式 `map_T_odom`。
4. 用可观测 yaw/x/y/z/roll/pitch 的标定目标完成 G1 头部 D435i 外参验证。
5. 控制器只需发布确认抓取/失败/掉落/确认释放事件；实时手部位姿已由 G1 关节状态 FK 接管。恢复 Dex3 state topic 后再补做手指关节同步验收。
6. 最后执行 6.5 的完整实机命令并按第 7 节验收、录屏和统计。


---

## 来源：G1 + nvblox + OmniGibson P0–P3 开发与验收

> 原文件：`G1_nvblox_P0-P3_开发与验收_20260806.md`


日期：2026-08-06；在线复验更新：2026-08-07  
范围：P0 真实数据源与可追溯基线、P1 Isaac ROS 3.2 nvblox 隔离环境/离线回放、P2 RGB-D/LiDAR/融合配置、P3 增量 Mesh 到 OmniGibson。  
安全边界：所有 G1 测试均为只读数据采集，没有发送机器人运动指令。

#### 1. 当前结论

P0–P3 的离线开发链路已经打通：真实 G1 D435i RGB-D 与真实 MID-360 注册点云已形成可追溯 MCAP；官方 Isaac ROS 3.2 nvblox 已在 RTX 4090 GPU 容器内完成构建和执行；RGB-D、LiDAR、融合三种模式均在同一 25.37 s 真实数据窗上生成了 Mesh；RGB-D 重建的官方 `nvblox_msgs/Mesh` 已通过增量 ZMQ 写入 OmniGibson USD Stage。

2026-08-07 网络恢复后，已经在同一个时间窗口完成“真实 G1 + 640×360@10 Hz 操作期 RGB-D + 官方 nvblox + `live_ros` 增量 Mesh + OmniGibson + Rerun”严格复验，交叉报告为 `debug/g1_nvblox_p3_live_acceptance_20260807_092400/acceptance_report.json`，16/16 检查通过。该结果补齐了 2026-08-06 离线验收遗留的在线项，但完整 6-DoF 相机外参、测量级 `map_T_odom`、时钟同步、Mesh 人工视觉质量和 GUI 视频仍未完成，不能把诊断标定或文件存在写成物理精度与视觉质量已经合格。

| 阶段 | 当前状态 | 已完成 | 未完成/阻塞 |
|---|---|---|---|
| P0 | 真实输入基线通过（带标定限制） | D435i RGB-D、同步里程计相机位姿、TF、真实 MID-360 注册点云、MCAP、来源门禁、时间戳/TF 审计 | `map_T_odom` 仍为诊断 identity；相机外参不是完整物理标定 |
| P1 | 通过 | 官方 `release-3.2` 源码、CUDA 构建、真实 RGB-D 离线执行、PLY/rates/timings/Mesh stream | 重建视觉质量仍需人工确认，不能由文件存在自动判定 |
| P2 | 三模式执行通过 | 同一真实数据窗的 RGB-D、LiDAR、融合三组报告和 PLY | LiDAR Mesh 很稀疏；相机 map 与 Faster-LIO map 尚无实测对齐，因此不自动推荐 fused |
| P3 | 在线链路通过（带标定/视觉限制） | 同窗真实 G1、10 Hz 操作流、官方 nvblox、`live_ros` Mesh、OmniGibson、Rerun；0 Mesh 拒绝/缺口/碰撞 | 无测量级 `map_T_odom` 与完整相机外参；未人工确认 Mesh 视觉质量；无 GUI 视频；动态 mask 尚未完成 |

#### 2. P0 实现

新增真实源 fail-closed 门禁：字符串中含 `mock`、`synthetic`、`fixture`、`oracle` 或 `ground_truth` 的来源不能通过生产门禁。G1 联合启动默认要求 `unitree_sdk2py_read_only`，nvblox 联合启动默认要求 Mesh 来源为 `live_ros`。

RGB-D 接收端新增独立的：

- `/g1_operation/color/camera_info`
- `/g1_operation/depth/camera_info`

两类 `CameraInfo` 分别重打为对应图像的原始时间戳。原因是 Isaac ROS 3.2 nvblox 使用图像与内参精确同步，不能共用一个不同时间戳的内参消息。

相机 TF 桥从每个压缩 RGB-D 包中的同步 `base_pose_matrix` 读取里程计位姿，再与 `base_T_camera` 相乘。它不会从仿真读取真值坐标，也不会把 `odom` 静默改名为 `map`；非 `map` 数据必须提供显式 `map_T_odom` 文件。

相关实现：

- `src/dream/twin/live_source_gate.py`
- `tools/g1_rgbd_compressed_receiver.py`
- `tools/run_g1_rgbd_pose_tf_bridge.py`
- `tools/record_g1_nvblox_rgbd_baseline.sh`
- `tools/run_g1_nvblox_rgbd_live_source.sh`
- `tools/audit_nvblox_rosbag.py`

##### 2.1 真实采集实测

合格基线：`debug/g1_nvblox_p0_rgbd_20260806_v2`

| 指标 | 实测值 |
|---|---:|
| 包时长 | 8.2307 s |
| 深度图 | 80 帧，9.7197 Hz |
| RGB 图 | 38 帧，4.6169 Hz |
| 相机位姿 | 84 帧，10.2057 Hz |
| TF | 84 帧，10.2057 Hz |
| RGB/内参精确时间戳匹配 | 38/38，100% |
| 深度/内参精确时间戳匹配 | 80/80，100% |
| RGB–base pose 时间差 | median 0.254 ms，p95 0.463 ms，max 92.005 ms |
| MCAP 大小 | 63,288,000 bytes |
| MCAP SHA-256 | `69da40a199d84e88d1410d6738565ccb691b2138fb42e46342e61c6a11986417` |

严格审计文件：`debug/g1_nvblox_p0_rgbd_20260806_v2/input_audit_exact_sync.json`。

第一次 SQLite 录包 `v1` 的 RGB 只有 3.3156 Hz，已经由严格审计标记为 `FAIL`，不得作为合格基线。

##### 2.2 P0 尚存限制

- 本次使用的相机外参状态是 `live_no_motion_validated_floor_observable_candidate`，`physically_validated_complete_6dof=false`。
- 本次使用的 `map_T_odom` 是 `diagnostic_identity_map_T_odom`，不是测量得到的场景重定位。
- 位姿时间差最大值出现一次 92.005 ms 离群点，虽然低于当前 100 ms 拒绝阈值，但正式演示前应延长采集并评估 p99/丢帧恢复。
- 早期 G1 上 7.533 s 的只读 rosbag 探测中，`/utlidar/cloud_livox_mid360` 为 0；随后确认 ROS domain 50 的 `/cloud_registered_body` 有真实数据。本次同窗数据中记录 228 帧、8.9865 Hz，每帧点数 min/median/max 为 9,454/18,338/19,677，frame 为 `mid360_real_frame`，且 TF 审计确认 `map` 可达该 frame。

#### 3. P1 实现与环境验收

采用 Isaac ROS `release-3.2`，原因是当前主机为 Ubuntu 22.04/ROS Humble/CUDA 12 系列环境。官方源码固定为：

| 仓库 | commit |
|---|---|
| `isaac_ros_common` | `fcf4d9e17f8f0a7f47f1d22d6a18421ce3768c01` |
| `isaac_ros_nvblox` | `7908a183acf84f4f1ab3fda7b6d6caf3eefc1f78` |
| `nvblox_core` 子模块 | `669ff1071529ed3c7e811ab584572753eb82b71b` |

源码位于 `/home/dream/isaac_ros_ws`。官方 `nvblox_msgs` 已在独立宿主工作区 `/home/dream/isaac_ros_nvblox_msgs_ws` 构建通过，DREAM 没有修改现有 Isaac Sim/OmniGibson/FoundationPose 环境。

安装前环境审计 `debug/nvblox_environment_audit_20260806.json` 的结果为 `BLOCKED`，保留为历史证据。安装后审计 `debug/nvblox_environment_audit_20260806_v2.json` 为 `PASS`：RTX 4090、固定源码、Docker daemon、NVIDIA runtime、root 与普通用户 GPU 容器均通过。对应实现：

- `deploy/nvblox/setup_isaac_ros_3_2.sh`
- `deploy/nvblox/build_inside_container.sh`
- `deploy/nvblox/run_g1_nvblox_node.sh`
- `deploy/nvblox/run_offline_profile.sh`
- `tools/finalize_nvblox_profile_run.py`

本机实测安装版本：Docker Engine `29.7.1`、containerd `2.2.6`、NVIDIA Container Toolkit `1.19.1`；Docker 与 containerd 均为 `enabled`、`active`。`hello-world` 和 `ubuntu:22.04 nvidia-smi` 均以 root 与用户 `fq` 通过。官方开发镜像和 `nvblox_ros` 已在持久容器 `dream_nvblox_runtime` 中构建通过；首次核心 CUDA 构建耗时 5 min 6 s，随后 10 包增量构建耗时 3.39 s。

P1 真实 RGB-D 证据：`debug/nvblox_rgbd_offline_20260806_183401/report.json`，状态 `PASS`。输出 Mesh 为 4,615 顶点、7,030 三角面、70 blocks；收到 16 次 Mesh 更新并发布 22 次 ZMQ 更新（6 次全快照），实测输入 1.9737 Hz，回调 median/P95 为 13.328/15.154 ms，拒绝与序列缺口均为 0。该结果证明 nvblox 已实际执行并导出 Mesh，但报告仍将 `mesh_visual_quality_verified` 和 `omnigibson_render_verified` 保持为 `false`。

#### 4. P2 实现

三份配置为：

- `configs/twin/nvblox_g1_rgbd.yaml`：3 cm voxel，深度积分目标 15 Hz，颜色 5 Hz，Mesh 更新目标 3 Hz。
- `configs/twin/nvblox_g1_mid360.yaml`：5 cm voxel，LiDAR 10 Hz，Mesh 更新目标 3 Hz；已用真实扫描执行，但当前稀疏质量尚未通过人工验收。
- `configs/twin/nvblox_g1_rgbd_mid360_fused.yaml`：4 cm voxel，RGB-D + LiDAR 融合。

配置中的目标频率不是实测。为公平比较，三种模式使用同一个 25.3714 s 数据窗：`debug/g1_nvblox_p2_fused_simultaneous_20260806_190200/fused_overlap_mcap`。该 MCAP 为 406,716,545 bytes，SHA-256 为 `a664fbb352cbae01ec1d85cfa950855a5a81567c4dd33b3ff59ef97791c1e7b3`；RGB/深度/相机位姿/LiDAR 实测分别为 5.8728/9.8536/10.2084/8.9865 Hz。输入审计还验证了 CameraInfo 精确同步、非空 LiDAR 点数以及 `map` 到 `mid360_real_frame` 的 TF 可达性。

| 模式 | 报告 | 顶点 / 三角面 / blocks | Mesh 输入 Hz | 回调 median / P95 ms |
|---|---|---:|---:|---:|
| RGB-D | `debug/nvblox_rgbd_same_window_offline_20260806_191000/report.json` | 3,215 / 4,896 / 50 | 1.9743 | 9.518 / 11.162 |
| LiDAR | `debug/nvblox_lidar_same_window_offline_20260806_191300/report.json` | 178 / 118 / 19 | 3.7483 | 8.304 / 14.811 |
| fused | `debug/nvblox_fused_offline_20260806_190700/report.json` | 2,070 / 2,820 / 63 | 3.8878 | 12.515 / 28.819 |

三组均为 `PASS` 且拒绝/序列缺口为 0。比较报告 `debug/nvblox_profile_comparison_same_window_20260806.json` 为 `PASS`，但 `recommended_profile=null` 是刻意设计：LiDAR 结果非常稀疏，且相机桥的诊断 `map` 与 Faster-LIO 的 `map` 只是同名，尚未通过现场外参证明为同一个物理坐标系。因此执行成功不等于融合对齐正确，当前不推荐直接交付 fused。

当前固定使用 static TSDF。它会把进入深度/雷达视野的机器人和可乐罐短期融合进背景；P0–P3 尚未实现基于机器人 mask、对象 mask 的动态区域剔除或 TSDF decay。正式对象操作演示前必须增加这一步，否则移动物体可能留下“残影”。

#### 5. P3 实现

增量协议严格复现官方 `nvblox_msgs/Mesh` 语义：

- `clear=true` 清空全部 block；
- 非空 block 创建或替换对应 USD Mesh；
- 空 block 删除对应 USD prim；
- 每 2 s 默认发送一次完整快照，允许晚加入订阅者恢复；
- 不对增量 ZMQ 使用 `CONFLATE`，防止静默丢掉删除/更新；
- 所有顶点和法线通过 `sim_T_map` 转到仿真坐标；
- nvblox 重建层只负责视觉，禁止附着 PhysX CollisionAPI；可行走地面、墙体和桌子碰撞仍由独立简化代理负责。

相关实现：

- `src/dream/twin/nvblox_mesh.py`
- `tools/run_nvblox_mesh_stream.py`
- `tools/run_g1_omnigibson_mirror.py`
- `tools/run_g1_live_twin_display.sh`
- `tools/run_g1_active_scene_twin.sh`
- `tools/finalize_nvblox_omnigibson_run.py`

`NVBLOX_MESH_ENDPOINT` 存在时，主动场景启动器默认关闭旧静态点云球回退；只有显式设置 `USE_POINTCLOUD_FALLBACK=1` 才显示旧点云。

##### 5.1 真实重建 Mesh 到 OmniGibson 实测

证据目录：`debug/g1_nvblox_p3_actual_rgbd_offline_20260806_193500`；严格交叉报告：`acceptance_report.json`，10/10 检查为 `true`，状态 `PASS`。

输入是 P2 同窗真实 G1 D435i 录包，经官方 nvblox RGB-D 节点生成 Mesh，再通过 ZMQ 增量协议写入 OmniGibson。该测试不是静态 PCD 点球，也不是 Mesh 协议夹具。

| 指标 | 实测值 |
|---|---:|
| nvblox 最终 Mesh | 3,215 顶点 / 4,896 三角面 / 50 blocks |
| nvblox Mesh 输入 | 1.9784 Hz |
| ZMQ 发布 / 全快照 | 58 / 13 |
| OmniGibson Mesh 收到 / 应用 / 拒绝 | 58 / 58 / 0 |
| 序列缺口 / CollisionAPI prim | 0 / 0 |
| OmniGibson Mesh apply median / P95 | 42.309 / 93.406 ms |
| OmniGibson headless 渲染 | 14.220 FPS（请求 15） |

范围限制也被写入同一报告：`mesh_source=recorded_rosbag`、`online_nvblox_verified=false`、`g1_source_counts.synthetic_mock=3378`、`live_g1_verified=false`、`visual_quality_verified=false`、`physical_map_alignment_verified=false`。换言之，P3 的真实重建 Mesh 接入已通过，但这不是完全在线实机验收，也没有自动宣称画面质量合格。

##### 5.2 协议与实时 G1 联合进程实测

最终协议验收：`debug/g1_nvblox_p3_omnigibson_protocol_fixture_20260806_v4`。

本次 G1 为实时只读来源，但 Mesh 输入来自 `publish_nvblox_mesh_fixture.py`，来源明确为 `protocol_fixture_not_sensor_data`，只验证协议和 Stage，不代表重建质量。它与 5.1 是两份互补证据，不能拼接成“同一次完全在线运行”。

| 指标 | 实测值 |
|---|---:|
| 官方 Mesh 消息输入 | 12，2.9921 Hz |
| ZMQ 增量 + 全快照发布 | 34（其中全快照 22） |
| 协议拒绝/序列间隙 | 0 / 0 |
| OmniGibson G1 状态应用 | 196 |
| G1 来源 | `unitree_sdk2py_read_only`，无 mock |
| OmniGibson Mesh 应用/拒绝 | 4 / 0 |
| Mesh USD 应用耗时 | median 13.462 ms，p95 16.072 ms |
| Stage 中 nvblox CollisionAPI prim | 0（实测） |
| OmniGibson headless 渲染 | 14.497 FPS |
| Rerun 状态 | `PASS` |
| Rerun 收到状态/FK/精确 seq 匹配 | 1,011 / 196 / 196 |

注意：该 G1 状态流本次左右 Dex3 状态均缺失；29 个身体关节与 `/dog_odom` 正常。手指同步仍是独立待修项。

##### 5.3 完全在线同窗复验（2026-08-07）

证据目录：`debug/g1_nvblox_p3_live_acceptance_20260807_092400`；严格交叉报告：`acceptance_report.json`，16/16 检查为 `true`，状态 `PASS`。本轮没有从仿真读取相机或物体真值，也没有使用静态 PCD 点球或 Mesh fixture：RGB-D 来源为 G1 D435i 只读 TCP 流，G1 关节来源为 `unitree_sdk2py_read_only`，根位姿来源为 `dog_odom_udp`，Mesh 来源为官方 nvblox 的 ROS topic。

FastDDS 在跨容器时能够发现 topic，但本机实测出现 nvblox/NITROS 回调和 TF 数据不稳定。完全在线复验统一显式使用 `rmw_cyclonedds_cpp`；该选择恢复了图像、CameraInfo、TF 与 Mesh 的持续传输。失败的 FastDDS 输出保留在 `debug/g1_nvblox_p3_live_online_20260807_091000` 下，不计入通过结果。

| 指标 | 同窗实测值 |
|---|---:|
| G1 RGB-D 接收最近频率 median / min | 10.24 / 8.05 Hz（45 个操作期样本） |
| RGB-D 网络吞吐 median | 9.85 Mbps |
| nvblox 深度 / 彩色融合 | 9.5 / 4.7 Hz |
| nvblox Mesh stream | 2.0 Hz；流报告 1.9647 Hz |
| 最终 Mesh | 3,448 顶点 / 5,219 三角面 / 58 blocks |
| OmniGibson G1 状态收到 / 应用 | 2,643 / 2,634（60.016 s） |
| OmniGibson Mesh 收到 / 应用 / 拒绝 / 缺口 | 148 / 148 / 0 / 0 |
| Mesh USD 应用 median / P95 / max | 41.370 / 96.806 / 108.788 ms |
| G1 host receive→OmniGibson apply median / P95 | 2.378 / 7.087 ms |
| OmniGibson headless 渲染 | 13.863 FPS（请求 15） |
| Rerun 状态 / FK / 同序列匹配 | 2,996 / 1,956 / 1,955 |
| RGB–base pose 时间差 median / P95 / max | 0.236 / 0.480 / 95.888 ms |

`host receive→apply` 仅覆盖宿主收到 G1 状态后的处理，不是传感器采集到显示的完整端到端延迟；G1 与宿主时钟没有在本轮证明同步。保存的 PLY、rates 和 timings 证明官方 nvblox 执行和导出成功，但 `mesh_visual_quality_verified=false`。本轮相机外参仍为 `physically_validated_complete_6dof=false`，`map_T_odom` 仍是诊断 identity；因此不能用本轮结果声称场景物理对齐或几何精度已通过。

新增 `tools/finalize_g1_nvblox_live_run.py`，会交叉验证相机操作期频率、官方 nvblox rates/产物、`live_ros` Mesh、真实 G1 来源、OmniGibson 应用计数、Rerun FK、序列完整性和碰撞隔离；任一输入降为 mock/fixture、实测频率未达门槛或报告缺失都会返回非零。

#### 6. 复现与验收指令

##### 6.1 重采 P0 真实 RGB-D 基线

```bash
cd /opt/DREAM
export DREAM_HOST_IP=192.168.0.185
export CAPTURE_SEC=30
bash tools/record_g1_nvblox_rgbd_baseline.sh
```

验收新目录中的 `input_audit.json`。它必须为 `PASS`，RGB/深度与各自 CameraInfo 精确匹配比例必须为 1.0。报告只证明输入，不证明 nvblox 已运行。

##### 6.2 P1 环境检查与重新构建

本机已经安装并构建完成；一般复验只需：

```bash
cd /opt/DREAM
bash deploy/nvblox/install_docker_nvidia_ubuntu2204.sh verify
docker ps --filter name=dream_nvblox_runtime
docker exec dream_nvblox_runtime bash -lc \
  'source /opt/ros/humble/setup.bash; source /workspaces/isaac_ros-dev/install/setup.bash; ros2 pkg prefix nvblox_ros'
```

以下安装步骤仅用于重装新机器，不需要在当前机器重复执行。

先由管理员安装 Docker Engine 和 NVIDIA Container Toolkit。本项目已提供限定 Ubuntu 22.04 amd64、拒绝自动卸载冲突包且包含 CPU/GPU 容器验证的一键脚本：

```bash
cd /opt/DREAM
sudo bash deploy/nvblox/install_docker_nvidia_ubuntu2204.sh install
```

本机若继续使用当前 `127.0.0.1:7890` 网络代理，应显式传给提权后的安装流程；脚本也会据此配置 Docker daemon 拉取镜像的代理：

```bash
cd /opt/DREAM
sudo INSTALL_PROXY_URL=http://127.0.0.1:7890/ \
  bash deploy/nvblox/install_docker_nvidia_ubuntu2204.sh install
```

安装成功后注销并重新登录，使 `docker` 组成员身份在当前桌面会话生效，然后验证：

```bash
cd /opt/DREAM
bash deploy/nvblox/install_docker_nvidia_ubuntu2204.sh verify
```

再执行：

```bash
cd /opt/DREAM
bash deploy/nvblox/setup_isaac_ros_3_2.sh check

/home/dream/isaac_ros_ws/src/isaac_ros_common/scripts/run_dev.sh \
  -d /home/dream/isaac_ros_ws \
  -a '-v /opt/DREAM:/workspaces/isaac_ros-dev/DREAM:rw'
```

进入容器后：

```bash
bash /workspaces/isaac_ros-dev/DREAM/deploy/nvblox/build_inside_container.sh
```

##### 6.3 P1 RGB-D 离线重建

在构建好的容器内执行：

```bash
bash /workspaces/isaac_ros-dev/DREAM/deploy/nvblox/run_offline_profile.sh \
  rgbd \
  /workspaces/isaac_ros-dev/DREAM/debug/g1_nvblox_p0_rgbd_20260806_v2/rosbag \
  /workspaces/isaac_ros-dev/DREAM/debug/g1_nvblox_p0_rgbd_20260806_v2/input_audit_exact_sync.json \
  /workspaces/isaac_ros-dev/DREAM/debug/nvblox_rgbd_offline_$(date +%Y%m%d_%H%M%S)
```

验收 `report.json`、`reconstruction_mesh.ply`、`timings.txt`、`rates.txt` 全部存在，且报告为 `PASS`。随后必须人工查看 PLY；脚本不会把“文件存在”写成“视觉质量合格”。

##### 6.4 一键复验 P3 离线真实 Mesh 接入

该命令会明确使用 mock G1 作为离线显示驱动；它只验收真实传感器录包到 OmniGibson Mesh，不会声称实时 G1：

```bash
cd /opt/DREAM
export ALLOW_SYNTHETIC_G1=1
bash tools/run_nvblox_p3_offline_acceptance.sh
```

输出 `acceptance_report.json` 必须为 `PASS`，并同时检查 Mesh source、接收、应用、拒绝、序列缺口和 CollisionAPI。`scope.online_nvblox_verified` 与 `scope.live_g1_verified` 预期都为 `false`。如果以后提供真实 G1State JSONL，可改设 `G1_STATE_INPUT_JSONL=/absolute/path/states.jsonl`，无需允许 synthetic。

该一键命令已实际复验通过，证据为 `debug/g1_nvblox_p3_oneclick_verified_20260806_194500`：64 次 Mesh 收到并应用、0 拒绝、0 序列缺口、0 CollisionAPI prim；Mesh apply median/P95 为 37.429/86.464 ms，headless 渲染为 13.961 FPS。该组数值与 5.1 的首次分步运行属于两次独立实测，不应混用。

##### 6.5 完整实时四终端链路

四个终端必须统一使用 CycloneDDS，并在 `OPERATION_TIMEOUT_SEC` 到期前启动终端 4。以下命令只读取 G1 数据，不发送运动命令。

终端 1，G1 RGB-D + TF（当前诊断标定，600 秒操作期）：

```bash
cd /opt/DREAM
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DOMAIN_ID=0
export DREAM_HOST_IP=192.168.0.185
export ALLOW_UNVALIDATED_CAMERA_EXTRINSIC=1
export ALLOW_DIAGNOSTIC_MAP_REFERENCE_ALIGNMENT=1
export OPERATION_TIMEOUT_SEC=600
bash tools/run_g1_nvblox_rgbd_live_source.sh
```

终端 2，在持久容器内启动官方 nvblox：

```bash
docker exec -it \
  -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  -e ROS_DOMAIN_ID=0 \
  dream_nvblox_runtime bash -lc \
  'cd /workspaces/isaac_ros-dev/DREAM && \
   bash deploy/nvblox/run_g1_nvblox_node.sh rgbd'
```

终端 3，在同一容器内发布增量 Mesh：

```bash
docker exec -it \
  -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  -e ROS_DOMAIN_ID=0 \
  dream_nvblox_runtime bash -lc \
  'source /opt/ros/humble/setup.bash && \
   source /workspaces/isaac_ros-dev/install/setup.bash && \
   cd /workspaces/isaac_ros-dev/DREAM && \
   python3 tools/run_nvblox_mesh_stream.py \
     --mesh-topic /nvblox_node/mesh \
     --bind-endpoint tcp://0.0.0.0:56050 \
     --source live_ros --require-live \
     --output-dir debug/nvblox_mesh_live_$(date +%Y%m%d_%H%M%S)'
```

终端 4，OmniGibson + Rerun + 真实 G1：

```bash
cd /opt/DREAM
export DREAM_HOST_IP=192.168.0.185
export G1_ODOM_UDP_PORT=56032
export ALLOW_DIAGNOSTIC_CALIBRATION=1
export NVBLOX_MESH_ENDPOINT=tcp://127.0.0.1:56050
export REQUIRE_LIVE_G1=1
export REQUIRE_LIVE_NVBLOX=1
export USE_POINTCLOUD_FALLBACK=0
export ADD_TABLE=1
bash tools/run_g1_active_scene_twin.sh
```

正式验收时，OmniGibson 报告必须同时满足：

- `status=PASS`
- `live_g1_verified=true`
- `mock_state_consumed=false`
- `nvblox_mesh_sync_verified=true`
- `latest_nvblox_mesh_metadata.source=live_ros`
- `nvblox_mesh_applied>0`
- `nvblox_mesh_rejected=0`
- `nvblox_collision_api_prim_count=0`

Rerun 报告必须满足 `status=PASS`、`fk_received>0`、`state_fk_exact_seq_matches>0`。

自动验收时先设置 `HEADLESS=1`、`DURATION_SEC=60` 和统一输出目录；保存 nvblox PLY/rates/timings 后运行：

```bash
cd /opt/DREAM
python3 tools/finalize_g1_nvblox_live_run.py \
  --mesh-stream-report "$RUN/mesh_stream/report.json" \
  --omnigibson-report "$RUN/display/live/omnigibson/report.json" \
  --rerun-report "$RUN/display/live/rerun/report.json" \
  --pose-tf-report "$RUN/rgbd_source/pose_tf/report.json" \
  --receiver-log "$RUN/rgbd_source/receiver.log" \
  --ply "$RUN/nvblox_artifacts/online_reconstruction_mesh.ply" \
  --timings "$RUN/nvblox_artifacts/online_timings.txt" \
  --rates "$RUN/nvblox_artifacts/online_rates.txt" \
  --output "$RUN/acceptance_report.json"
```

默认门槛是相机操作流 median ≥8 Hz、nvblox 深度融合 ≥8 Hz、Mesh ≥1 Hz。它们是验收门槛，不是配置目标冒充的实测结果；报告中的数值来自 receiver log 与官方 nvblox rates。

##### 6.6 回归测试

```bash
cd /opt/DREAM
PYTHONPATH=src /opt/miniforge3/envs/isaacsim51/bin/python -m pytest -q \
  tests/test_twin_*.py \
  tests/test_g1_ground_extrinsic_calibration.py \
  tests/test_g1_semantic_lidar_alignment.py
```

2026-08-07 在线复验后的结果：90 passed。

#### 7. 下一步顺序

1. 用 GUI 模式复现 6.5 并录制视频，人工确认在线 Mesh 的场景可辨识度；本轮自动验收只证明数据与 USD Stage 更新，不证明视觉效果。
2. 取得测量级 `map_T_odom`、相机完整 6-DoF 外参，以及 D435i map 与 Faster-LIO map 的实测刚体变换；在此之前 RGB-D 是默认推荐，fused 不作为物理正确结果交付。
3. 对 P1/P2/P3 的 PLY 和 OmniGibson GUI 进行人工视觉检查；重点处理视野受限、LiDAR Mesh 过稀和地图表面质量，保留检查截图/视频。
4. 加入机器人/可乐罐 mask 或 TSDF 清除/衰减策略，避免动态对象烘焙进静态场景。
5. 恢复左右 Dex3 真实状态，并将 FoundationPose 可乐罐、ATTACH/DETACH 和手部 FK 接到同一在线运行。
6. 最后用独立真值和同步时钟实测位姿精度、遮挡恢复、完整端到端延迟与持续刷新率；配置目标不得替代这些实测。

参考：NVIDIA [Isaac ROS nvblox release-3.2 文档](https://nvidia-isaac-ros.github.io/v/release-3.2/repositories_and_packages/isaac_ros_nvblox/isaac_ros_nvblox/index.html) 与 [nvblox 技术说明](https://nvblox.readthedocs.io/en/public/md_pages_technical.html)。


---

## 来源：可乐罐资产与 G1 物体级实时数字孪生开发验收说明

> 原文件：`可乐罐资产与G1物体级实时数字孪生_开发验收_20260805.md`


日期：2026-08-05

#### 1. 当前结论

本轮已经把用户提供的混元 3D 可乐罐 OBJ 处理为统一米制资产，并在真实
OmniGibson 3.8 / Isaac Sim 5.1 运行时中打通以下仿真链路：

1. 三个外观、几何和类别相同的可乐罐依次运动；
2. RGB-D 源只发布彩色图、深度和相机内参，不发布对象 ID、mask 或位姿；
3. NVlabs FoundationPose 用三个不同的首帧实例 mask 初始化三个独立 tracker；
4. 估计状态同时驱动 Rerun 和 OmniGibson 中的可乐罐；
5. G1 官方 USD、G1 关节/FK 和三个可乐罐可在同一个 OmniGibson 场景中同步；
6. 实机操作期服务已支持 2～3 个细粒度对象 ID、2～3 个首帧 mask 和同一可乐罐资产；
7. 正式坐标链支持 `camera -> odom/reference -> map -> sim`，没有
   `map_T_odom` 时拒绝把 odom 偷当 map；
8. FoundationPose 可选输出 map-frame `ObjectTwinState`，可继续接入已有
   ATTACH/DETACH 状态机。

这不等于实机验收完成。G1 目前关机，因此真实 D435i 图像、真实网络、真实
相机外参、真实 `map_T_odom`、真实精度/帧率/延迟和真实抓取事件均未在本轮
测量。下面的性能数字只属于 RTX 4090 本机上的 OmniGibson 合成 RGB-D 测试。

#### 2. 可乐罐资产处理结果

输入归档：

`/opt/dream-workspace/物体模型和图片/可乐罐/411d90f95077a3638d66f1262dea0c4c.zip`

归档 SHA-256：

`767281ad4b1b0d2552fc98e60612110d8efdf69b33103cf48f1dcbd2f666b5dd`

原始 OBJ 为 24,998 顶点、50,000 三角面，原始坐标为 `+Y` 朝上，包含四张
4096×4096 PBR 纹理。构建脚本完成了：

- 按实测直径 0.058 m、高度 0.096 m 做非猜测式米制归一化；
- 统一为 `+Z` 朝上、`+X` 为正面、罐底中心为对象原点；
- 运行时视觉网格纹理感知简化为 15,000 面；
- FoundationPose 注册网格为 15,000 面；
- 纹理缩小为 2048×2048；
- 碰撞代理为 32 边圆柱，128 面；
- 生成可由 OmniGibson 直接载入的 USDA。

最终资产目录：`assets/twin/coke_can_v1/`，总大小约 12 MiB。资产边界为：

```text
bbox_min = [-0.029, -0.029, 0.000] m
bbox_max = [ 0.029,  0.029, 0.096] m
```

关键文件：

- `visual/coke_can_v1.usda`：OmniGibson/Isaac Sim 视觉资产；
- `registration/coke_can_v1_registration.obj`：FoundationPose 网格；
- `collision/coke_can_v1_collision.obj`：低面数碰撞代理；
- `asset_build.json`：来源、尺寸、面数、纹理哈希和声明边界；
- `configs/twin/assets.coke_can_demo.json`：运行时资产注册表。

原始 50k 面模型本身不是问题，但三个对象若同时使用 4k PBR 纹理，会增加
显存、资产上传和渲染开销。本链路没有直接使用原始 50k 网格，而是复用同一个
15k 面 USD。碰撞也不使用高面视觉网格。

当前只允许运动学位姿同步。用户尚未提供满罐质量、质心和惯量，因此没有把
“PhysX 真实跌落、接触、抓取动力学”写成已完成。若要做动力学验收，需要至少
补测罐体质量；质心可先采用圆柱几何中心并明确为近似，再做接触实测。

混元生成资产及纹理的外部分发许可本轮没有独立核验，发布 Demo 资产包前仍需
确认许可和可乐品牌纹理的使用范围。

#### 3. 对象身份不是按结果写死

仿真反作弊测试中，RGB-D 传输包明确不包含对象 ID、实例 mask、对象位姿或
仿真 ground truth。三个对象的处理流程是：

1. 首帧从 RGB-D 深度连通域得到三个无身份候选；
2. 每个候选各自初始化一个 FoundationPose tracker；
3. tracker 根据上一帧估计、当前 RGB-D 和 Hungarian 关联维持身份；
4. ground truth 只在运行结束后由离线评估器从独立日志读取。

实机链路不使用深度候选命名，而是使用细粒度场景图中的持久
`object_id`，并要求每个物理罐对应一个不同的真实首帧实例 mask。服务为每个
`object_id` 创建独立 FoundationPose tracker。`prepare_g1_coke_target_config.py`
会拒绝对象数量不在 2～3、mask 尺寸不符、mask 太小、mask 缺失或 ID 重复的
配置。

这套方法没有读取仿真坐标，但它也不是永久不会串 ID：两个完全相同的罐长时间
完全遮挡、交叉并重新出现时，仅靠外观和单目视角无法保证身份可观。正式 Demo
应让可乐罐依次操作；抓取成功后使用控制器确认的 ATTACH 和手部 FK 维持身份，
而不是让遮挡后的视觉 tracker 猜测。

可乐罐近似绕 `+Z` 轴连续对称。标签纹理证据不稳定时，罐体 yaw 本身不可观，
因此验收应以平移误差、轴向姿态和对称感知 ADD-S 为主，不应把任意 yaw 误差
当成位置同步失败。

#### 4. 桌子和初始场景方案

当前 G1+可乐罐统一场景支持一个固定桌面代理：尺寸 1.20×0.82×0.10 m，默认
中心高度 0.70 m，即桌面顶面为 0.75 m。可乐罐使用罐底中心原点，因此把罐位姿
设在桌面顶面即可，不需要再加半个罐高。

建议分两阶段：

1. 实机首轮验收使用固定桌面代理，只验证 G1、相机、可乐罐 ID、位姿和抓取；
2. 最终 Demo 从粗粒度场景图读取桌子中心、朝向和包围盒，换成现有
   DatasetObject/已有桌子 USD，并只在粗粒度场景发生显著变化时更新。桌子不应
   每帧由 FoundationPose 跟踪。

可乐罐对象池在 OmniGibson 启动时预创建，首个状态到达时将持久对象 ID 分配给
固定池槽。后续只更新 pose，不反复创建或解析 USD，因此避免实时运行中导入资产
造成卡顿。

#### 5. 坐标与数据流

正式数据流如下：

```text
细粒度场景图 object_id + 每实例首帧 mask + coke_can_v1 注册网格
                                |
G1 D435i 640x360@10Hz RGB-D ----+--> FoundationPose 多实例服务
                                          |
                                camera_T_object
                                          |
                 odom_T_base * base_T_camera * camera_T_object
                                          |
                         map_T_odom * odom_T_object
                                          |
                          ObjectTwinState(frame=map)
                               /                    \
                        Rerun                 T_sim_map
                                                   |
                                        OmniGibson 可乐罐对象池
```

G1 根节点使用同一个 `map_T_odom` 和 `T_sim_map`，因此机器人与可乐罐不会使用
两套互不相干的世界坐标。新增的 `MapReferenceAlignment` 对 `/odom` 和 `odom`
做 ROS 风格规范化，但会拒绝其他不匹配的 frame ID。

`map_T_odom` 可以由同一时刻的两个机器人基座位姿得到：

```text
map_T_odom = map_T_base * inverse(odom_T_base)
```

输入必须对应同一个物理姿态，默认时间差不得超过 50 ms。生成工具默认只写
`diagnostic_fixture`；只有人工确认来源和时间同步后才可使用 `--surveyed`。

#### 6. 本轮仿真实测结果

测试输出：

`debug/coke_can_foundationpose_smoke_20260805_1500/`

测试硬件为 NVIDIA RTX 4090；RGB-D、推理、Rerun 和 OmniGibson 均在同一台
主机。结果如下：

| 指标 | 实测结果 | 说明 |
|---|---:|---|
| RGB-D 输入 | 80 帧，9.986 Hz 中位数 | OmniGibson 合成 RGB-D |
| FoundationPose | 51 个处理帧，153 个对象估计 | 29 个旧帧主动丢弃，失败 0 |
| 首次注册 | 1027.93 ms/对象中位数 | 3 个对象各注册一次 |
| 后续跟踪 | 18.54 ms/对象中位数，30.25 ms p95 | 150 个跟踪估计 |
| 每对象有效更新率 | 6.455 Hz | 不是实机结果 |
| 平移误差 | 1.563 mm 中位数，2.003 mm p95 | 仅合成环境 |
| 对称感知 ADD-S | 1.509 mm 中位数，1.863 mm p95 | 适合轴对称罐 |
| estimate→twin | 6.52 ms 中位数，12.40 ms p95 | 本机进程间通信 |
| sensor→twin | 89.78 ms 中位数，3110.46 ms p95 | p95 被三次首帧注册阻塞，不代表稳态 |
| OmniGibson 对象状态 | 应用 153，拒绝 0 | Viewer 19.77 FPS |
| Rerun | 可视化 153 个估计 | 未读取 ground truth |
| 身份审计 | 153 次分配、0 次映射变化 | 此段仿真运动下成立 |

离线反作弊评估：

`debug/coke_can_foundationpose_smoke_20260805_1500/evaluation_coke_asset_v2.json`

旧的 `evaluation.json` 是修复资产标签前生成的，内部曾错误标记
`temporary_asset=true`；算法和数值未变。重新评估的 `evaluation_coke_asset_v2.json`
已确认 `temporary_asset=false`，以后新运行也使用正确标签。

统一 G1+可乐罐 OmniGibson 短测：

`debug/g1_coke_unified_smoke_20260805_1515/omnigibson/report.json`

- G1 应用 223 帧，Viewer/Fabric 关节与 link 读回通过；
- 可乐罐状态接收/应用 232/232，拒绝 0；
- 3 个对象 ID 分配到 3 个预创建池槽；
- 对象 estimate→apply 8.04 ms 中位数、24.87 ms p95；
- 渲染 14.66 FPS。

该统一测试使用 mock G1 和明确开启的 diagnostic world-as-sim 覆盖，不是实机和
正式标定结果。

实机多目标服务接口用合成帧做了额外回归：三 tracker、2 帧、6 个估计、失败
0，并确认报告为 `live_g1_foundationpose_inference_claim=false`。带诊断
`map_T_odom` 的一帧测试发布了 3/3 个 map-frame 对象状态。

#### 7. 仿真验收命令

##### 7.1 资产注册检查

```bash
cd /opt/DREAM

conda run --no-capture-output -n dream python - <<'PY'
from dream.twin.asset_registry import AssetRegistry
r = AssetRegistry.load('configs/twin/assets.coke_can_demo.json')
a = r.get('coke_can_v1')
a.require_production_ready()
print(a)
PY
```

如需从原 ZIP 重建，请写入一个新的空目录，不要覆盖稳定资产：

```bash
conda run --no-capture-output -n isaacsim51 python \
  tools/prepare_coke_can_asset.py \
  --input-zip '/opt/dream-workspace/物体模型和图片/可乐罐/411d90f95077a3638d66f1262dea0c4c.zip' \
  --output-dir debug/coke_can_asset_rebuild_check
```

##### 7.2 三窗口完整仿真

```bash
cd /opt/DREAM
export OMNI_KIT_ACCEPT_EULA=YES
export OMNIGIBSON_DATA_PATH=/home/dream/omnigibson_data

bash tools/run_coke_can_foundationpose_triple_view_demo.sh
```

快速无录像回归：

```bash
bash tools/run_coke_can_foundationpose_triple_view_demo.sh \
  --no-record-video \
  --no-arrange-windows \
  --pre-sequence-hold-sec 5 \
  --max-source-frames 80
```

验收时应查看输出目录中的：

- `triple_view_report.json`；
- `evaluation.json`；
- `source/source_report.json`；
- `pose/service_report.json`；
- `twin/twin_report.json`；
- `rerun/rerun_report.json`。

要求 estimator/twin 均为 `ground_truth_consumed=false`，对象状态 `rejected=0`，
且报告明确 `real_g1_claim=false`。

#### 8. 实机开启后的操作步骤

##### 8.1 准备首帧对象 ID 和 mask

先保持 G1 头部、桌子和 2～3 个罐静止。用现有细粒度识别链得到每个罐的持久
`object_id`。FoundationPose 的首帧 mask 必须与即将输入的 640×360 操作帧对齐；
不能直接复用另一个视角或分辨率下的旧 mask。

mask 文件命名为：

```text
<operation_masks_dir>/<persistent_object_id>.png
```

然后生成目标配置：

```bash
conda run --no-capture-output -n dream python \
  tools/prepare_g1_coke_target_config.py \
  --scene-graph /ABS/PATH/to/fine_scene_graph.json \
  --operation-masks-dir /ABS/PATH/to/operation_masks \
  --output /ABS/PATH/to/g1_coke_targets.json
```

##### 8.2 准备 map_T_odom

把同一时刻的 `map_T_base`、`odom_T_base` 和时间戳填入
`configs/twin/map_reference_pose_pair.example.json` 的副本，然后运行：

```bash
conda run --no-capture-output -n dream python \
  tools/create_map_reference_alignment.py \
  --input /ABS/PATH/to/map_odom_pose_pair.json \
  --output /ABS/PATH/to/map_T_odom.json \
  --surveyed
```

只有确认两个 pose 描述同一物理基座姿态且时间同步后才能加 `--surveyed`。

##### 8.3 不启用 ATTACH 的首次联调

终端 A：启动 G1+Rerun+OmniGibson 显示。正式验收不要设置
`ALLOW_DIAGNOSTIC_CALIBRATION=1`。

```bash
cd /opt/DREAM
export DREAM_HOST_IP=192.168.0.185
export G1_ODOM_UDP_PORT=56032
export SIM_MAP_CALIBRATION=/ABS/PATH/to/surveyed_sim_T_map.json
export MAP_REFERENCE_ALIGNMENT=/ABS/PATH/to/map_T_odom.json
export OBJECT_ESTIMATE_ENDPOINT=tcp://127.0.0.1:56124
export OBJECT_POOL_SIZE=3
export ADD_TABLE_PROXY=1
export TABLE_CENTER_X_M=0.8
export TABLE_CENTER_Y_M=0.0
export TABLE_CENTER_Z_M=0.70

bash tools/run_g1_live_twin_display.sh
```

终端 B：启动真实操作期 RGB-D 与多实例 FoundationPose。

```bash
cd /opt/DREAM
export DREAM_HOST_IP=192.168.0.185
export TARGET_CONFIG=/ABS/PATH/to/g1_coke_targets.json
export ROBOT_CAMERA_CONFIG=/ABS/PATH/to/validated_g1_camera_extrinsic.yaml
export MAP_REFERENCE_ALIGNMENT=/ABS/PATH/to/map_T_odom.json
export FOUNDATIONPOSE_ESTIMATE_ENDPOINT=tcp://127.0.0.1:56123
export FOUNDATIONPOSE_STATE_ENDPOINT=tcp://127.0.0.1:56124
export MAX_FRAMES=600
export OPERATION_TIMEOUT_SEC=90

bash tools/run_g1_operation_rgbd_validation.sh
```

##### 8.4 启用 ATTACH/DETACH

> 2026-08-07 更新：本节命令是旧诊断接口。当前正式入口见
> `docs/G1对象级数字孪生与nvblox整合文档.md`。

Attachment tracker 必须接收控制器确认的 `GRASP_SUCCESS` 和
`RELEASE_SUCCESS`，不能仅用距离阈值猜抓取成功。连续 `map_T_hand`
现已由真实 G1 关节状态的左右手 FK 自动提供；旧 `HAND_POSE` 矩阵只保留为无
FK 时的显式诊断兼容接口。

先启动 tracker：

```bash
conda run --no-capture-output -n dream python tools/run_attachment_tracker.py \
  --input-state-endpoint tcp://127.0.0.1:56124 \
  --manipulation-endpoint tcp://127.0.0.1:56126 \
  --manipulation-transport pull \
  --output-state-endpoint tcp://127.0.0.1:56125 \
  --output-event-endpoint tcp://127.0.0.1:56127 \
  --output-dir debug/g1_coke_attachment_$(date +%Y%m%d_%H%M%S)
```

此时把显示端改为：

```bash
export OBJECT_ESTIMATE_ENDPOINT=tcp://127.0.0.1:56125
```

FoundationPose 仍发布到 56124。抓取后，即使罐离开相机视野，状态由确认的手部
FK 和 attach 相对变换继续更新；释放后再回到视觉跟踪/重新初始化流程。

#### 9. 实机验收门槛与尚未完成项

实机开启后必须实测并记录，不能引用本文件中的合成结果：

- 真实 640×360@10 Hz RGB-D 收包率、带宽、丢帧和解码耗时；
- 三个真实罐的 FoundationPose 注册成功率和稳态更新率；
- 相机时间戳与基座里程计时间差；
- `base_T_camera`、`map_T_odom`、`T_sim_map` 的标定残差；
- 与人工/标记真值比较的平移误差、对称感知 ADD-S 和轴向姿态误差；
- sensor→estimate、estimate→OmniGibson、sensor→OmniGibson 延迟；
- 遮挡、出视野、抓取、释放后的身份保持和恢复；
- OmniGibson 同时显示 G1、桌子和 2～3 个可乐罐时的 Viewer FPS；
- 左右手真实 FK/link 命名与控制器抓取事件协议；
- 远端 G1 上的操作期 sender 是否为本版本，并确实携带同步
  `base_pose_matrix/base_pose_stamp_sec/base_pose_frame_id`。

正式通过建议至少要求：全过程无坐标帧拒绝、无对象池拒绝、无 ID 互换，三窗口
肉眼同步；具体精度、帧率和延迟阈值需要项目方在实机基线测量后冻结。本轮没有
把方案目标值写成已完成结果。


---

## 来源：G1 实机模型、操作期 RGB-D 与 FoundationPose 接入验收（2026-08-05）

> 原文件：`G1实机模型与操作期RGBD_FoundationPose接入验收_20260805.md`


#### 1. 结论与口径

本批次完成了两条互相独立、可同时运行的只读链路：

```text
G1 /lowstate + /dog_odom + Dex3(有数据时)
  -> 50 Hz 状态流 -> 官方 G1 29DOF + 双 Dex3 USD
  -> OmniGibson / Isaac Sim 关节与根节点镜像
  -> 左右手掌 FK -> Rerun

G1 D435i RGB-D + CameraInfo + /dog_odom
  -> G1 端同步、640x360 压缩与关键帧/操作帧分流
  -> WiFi TCP -> 主机 ROS 2 操作话题 + 本机 ZMQ
  -> FoundationPose register/track 服务入口
```

资产模型匹配、可乐/纸巾资产包按要求跳过。当前状态必须按下表理解：

| 能力 | 状态 | 证据或限制 |
|---|---|---|
| 官方 G1 29DOF + 双 Dex3 USD 导入 | 已实现并实测 | 43 DOF、55 rigid bodies；按 DOF 名称映射，不假定数组顺序 |
| G1 根节点同步 | 里程计链路已接通并实测 | `/dog_odom` 经 UDP 输入；148/148 帧使用 `dog_odom_udp`。代码现已支持显式 `map_T_odom`，但正式实机对齐数据仍待采集 |
| 腰部与双臂同步 | 已接通并实测 | 3 个腰关节、左右各 7 个手臂关节来自实机 `rt/lowstate` |
| 双 Dex3 夹爪同步 | 接口完成，当前实机数据缺失 | 四个候选 hand state topic 本次均无样本；不会用零值伪装实机数据 |
| 左右手 FK | 已实现并实测 | 由已加载 USD 的 articulation 对 `left/right_hand_palm_link` 做 FK；缺手指状态时仍是手臂到手掌 FK |
| OmniGibson 与 Rerun 同步显示 | 已实现并实测 | 143 个 FK 全部与状态序号精确匹配；RRD 校验通过 |
| 原关键帧链路保留 | 已实现 | 操作流之外继续按运动/超时条件发布 mapping keyframe |
| 640x360 @ 10 Hz 操作期 RGB-D | 已实现并实测 | 100 帧基线 10.024 Hz；修复位姿配对后的 30 帧复测 10.019 Hz |
| G1 RGB-D 直接进入 FoundationPose 代码边界 | 已实现 | 可切换 decode-profile 或真实 `register/track_one` |
| G1 实物 FoundationPose 推理/精度 | 未完成，未宣称 | 用户暂缓的米制 Mesh 和正确首帧 mask 尚未提供，实机估计数为 0 |
| 相机到 map 的正式坐标变换 | 未完成 | 当前外参仅是“离线验证、未应用”候选；RGB-D 位姿参考帧当前为 `odom`，不是 `map` |
| 正式场景绝对对齐 | 未完成 | 当前 G1 显示验收使用 diagnostic identity `T_sim_map`，只验证链路，不验证绝对位置 |

#### 2. G1 模型与状态映射

##### 2.1 模型来源

- 官方集成仓库 commit：`e30c25b1dffdf92ada1d6c8c1fe9a47bdde0fecc`
- 官方资产仓库 commit：`394cf2448f8a9ed815c77c701a761f3d1ff1c8fb`
- USD：`g1_29dof_with_dex3_rev_1_0.usd`
- USD SHA256：`01677e6ab1d321e72533dc42393500c17655584d7f272b328857ab5080ef7c98`
- 资产仓库声明许可证：Apache-2.0
- 本地清单：`configs/twin/g1_29dof_dex3_official.json`

`deploy/fetch_unitree_g1_dex3_usd.sh` 只写入专用 cache，固定 commit 和 SHA256，解压使用 `unzip -n`，不会覆盖已有资产。

##### 2.2 状态来源与映射

- 身体：Unitree SDK2 `rt/lowstate` 的前 29 个电机状态；唯一数组到名称的映射位于 `src/dream/twin/g1_state.py`。
- 根节点：`/dog_odom` 的完整位置和四元数经 `tools/g1_odom_udp_sender.py` 转发。诊断运行允许显示 `odom_T_root`；surveyed `sim_T_map` 接受 map-frame root，或通过显式、已验证的 `map_T_odom` 转换 odom-frame root。两者都没有时会拒绝而不是直接相乘。
- 腰部：`waist_yaw/roll/pitch_joint`。
- 左右臂：肩 3 + 肘 1 + 腕 3，各 7 DOF。
- Dex3：左右各 7 个电机；同时监听 direct 与 `lf` 两种固件 topic。只有收到新鲜样本才写入仿真。
- FK：仿真 articulation 更新后读取 `left_hand_palm_link` 和 `right_hand_palm_link` 的世界位姿，并携带原始 `state_seq` 发布。

镜像使用关节名解析 USD 索引。官方 USD 的 DOF 顺序与 Unitree 29 电机数组顺序不同，因此禁止按相同下标直接写入。

这是状态镜像，不是机器人控制器或 PhysX 驱动跟踪实验。报告中的关节 readback 为 0，表示一次 kinematic set 后按同一 articulation 读回一致，不能解释为真实执行器误差为 0。

#### 3. RGB-D、关键帧与 FoundationPose

##### 3.1 共存策略

G1 相机物理采集使用 RGB/Depth `640x480 @ 15 Hz`，操作帧输出为 `640x360 @ 10 Hz`：

- mapping keyframe 继续发布到 `/g1_relay_operation/color/image_raw`、`depth/image_rect_raw` 和 `color/camera_info`；
- 操作帧发布到 `/g1_operation/...`；
- 同一个压缩包通过本机 ZMQ fanout 送 FoundationPose，避免 WiFi 上再复制一份原始 RGB-D；
- `start/stop/status/shutdown` 控制的是相机 relay 进程和有时限的操作流，不发布 G1 运动命令；
- 操作流默认 120 秒安全超时，验收脚本结束后会关闭远端 sender 和相机节点。

当前 D435i 实际连接是 USB 2.1。此前 1280x720 源只能得到约 7.49 Hz，因此 10 Hz 模式显式选择相机支持的 `640x480x15` 物理 profile，再同步缩放到 640x360；没有把重复帧伪装成 10 Hz。

##### 3.2 RGB 与机器人位姿时间对齐

初版使用“发送时最新 odom”，图像管线本身存在约 0.1 秒滞后，导致多数帧未通过 100 ms 门禁。现在 G1 端缓存 `/dog_odom`，按每一帧 RGB 的 ROS 时间戳选取最近样本。

修复后 30 帧实测：

| 指标 | 实测 |
|---|---:|
| 通过同步门禁 | 30 / 30 |
| RGB-odom 时间差 median | 0.249 ms |
| RGB-odom 时间差 P95 | 0.491 ms |
| RGB-odom 时间差 max | 0.871 ms |

##### 3.3 FoundationPose 输入与输出

`tools/run_g1_foundationpose_operation_service.py` 在无 `TARGET_CONFIG` 时只做真实传输与解码计时；提供目标配置后加载 NVlabs FoundationPose 研究运行时并执行一次 `register`、随后逐帧 `track_one`。输入只包含：

- 对齐后的 RGB；
- 毫米深度转米；
- 随 resize 同步缩放的相机内参 K；
- 用户提供的米制 registration Mesh；
- 对应这个物理实例的首帧二值 mask，或仅用于诊断的手工 ROI。

输出 `dream/foundationpose-g1-estimate/v1` 明确包含 `camera_T_object`、运行时、初始化来源和 `ground_truth_consumed=false`。若同时存在时间同步的底座位姿与明确批准的 `base_T_camera`，还输出 `reference_T_camera/reference_T_object`。只有输入参考帧 ID **严格等于** `map` 时才额外发布 `map_T_camera/map_T_object`；`odom` 不会被改名成 `map`。

当前候选外参 `status=offline_validated_candidate_not_applied`、`physically_validated_complete_6dof=false`，默认会被拒绝。只有诊断运行可显式设置 `ALLOW_UNVALIDATED_CAMERA_EXTRINSIC=1`。

#### 4. 实测结果

##### 4.1 单元与回归

```text
PYTHONPATH=src conda run -n isaacsim51 python -m pytest -q tests/test_twin*.py
60 passed
```

覆盖 G1 状态 schema、29DOF/Dex3 名称映射、外参门禁、刚体变换、缺失根位姿拒绝以及既有对象孪生测试。

##### 4.2 实机 G1 -> OmniGibson -> FK -> Rerun

主要证据：`debug/g1_live_twin_display_odom_validation_20260805_v4/`。

| 指标 | 实测 |
|---|---:|
| OmniGibson 状态 | PASS |
| 实机状态应用 | 148 |
| 拒绝 | 0 |
| 根来源 `dog_odom_udp` | 148 / 148 |
| 根参考帧 | `odom`（诊断显示，不是正式 map） |
| apply median / P95 | 0.847 / 1.179 ms |
| 主机收到状态到 apply median / P95 | 1.858 / 2.537 ms |
| 请求的渲染频率实测 | 14.998 fps |
| Rerun FK / 精确 seq 匹配 | 143 / 143 |
| RRD | 584 KiB，`rerun rrd verify` 通过 |
| 左/右 Dex3 实机状态缺失 | 148 / 148 |

`host_source_clock_sync_verified=false`，所以上表不宣称 G1 采样到主机应用的真实单向端到端延迟。

##### 4.3 实机操作期 RGB-D

100 帧传输基线证据：`debug/g1_rgbd_operation_live_validation_20260805_v4/profile/report.json`。

| 指标 | 实测 |
|---|---:|
| 处理帧 | 100 |
| 分辨率 | 640x360 |
| 处理频率 | 10.024 Hz |
| 压缩 payload 带宽 | 7.699 Mbit/s |
| payload median / P95 | 96,124 / 97,161 bytes |
| 服务解码 median / P95 | 7.119 / 9.027 ms |
| host fanout 排队 median / P95 | 0.731 / 1.091 ms |
| 解码或形状失败 | 0 |

修复 odom 配对后的 30 帧证据：`debug/g1_rgbd_operation_live_validation_20260805_v7/profile/report.json`。

- `10.019 Hz`，payload `7.913 Mbit/s`；
- 服务解码 median/P95 `4.985/9.875 ms`；
- host fanout median/P95 `0.555/1.066 ms`；
- 30/30 帧得到 `odom_T_camera`，没有同步拒绝。

报告保留 `raw_source_to_host_wall_clock_ms`，但两机时钟尚未被验证同步，严禁把它当成单向网络延迟。

本次真实 G1 FoundationPose 估计为 0，`foundationpose_inference_ms` 为空。这是资产输入被明确暂缓的结果，不是推理失败，也不能写成已经取得真实位姿精度或实时推理帧率。

#### 5. 验收指令

以下命令均在 `/opt/DREAM` 执行。

##### 5.1 获取并校验官方 G1 USD

```bash
bash deploy/fetch_unitree_g1_dex3_usd.sh
```

验收：输出路径、SHA256 和声明许可证应与第 2.1 节一致。

##### 5.2 单元回归

```bash
PYTHONPATH=src conda run -n isaacsim51 \
  python -m pytest -q tests/test_twin*.py
```

##### 5.3 同时打开 OmniGibson 和 Rerun，显示真实 G1

当前只有诊断 `T_sim_map` 时：

```bash
export DREAM_HOST_IP=192.168.0.185
export G1_ODOM_UDP_PORT=56032
export ALLOW_DIAGNOSTIC_CALIBRATION=1
bash tools/run_g1_live_twin_display.sh
```

脚本自动启动只读 `/lowstate` relay 和 `/dog_odom` relay。OmniGibson 显示官方 G1，默认同步 LowState 中的 29 个本体关节（包含双腿、腰部和双臂）；Rerun 显示根、左右手掌/双足 FK 和各关节标量。仿真只保留 OmniGibson 自带的 `/World/ground_plane`，不再创建重复立方体地板。各链接的 PhysX FK 会显式写入 Viewer 使用的 Fabric world transform；报告只在全部 55 个刚体链接的 Fabric/PhysX 平移误差不超过 `1e-5 m`、旋转误差不超过 `1e-5 rad` 时标记 PASS。诊断标定默认在仿真 Z 轴加 `0.13 m` 的显式临时高度补偿，可用 `DIAGNOSTIC_ROOT_Z_OFFSET_M` 微调；该值会写入 FK 和验收报告，且 surveyed 标定下禁用。例如：

```bash
export DIAGNOSTIC_ROOT_Z_OFFSET_M=0.13
```

按 `Ctrl+C` 后检查最新输出目录：

- `omnigibson/report.json`：`status=PASS`、`live_g1_state_consumed=true`、`root_source_counts.dog_odom_udp>0`、`selected_joint_count_counts["29"]>0`、`viewer_sync_verified=true`、`fabric_verified_body_count=55`；
- `rerun/report.json`：`fk_received>0` 且 `state_fk_exact_seq_matches` 接近或等于 `fk_received`；
- `g1_odom_sender.log` 和 `g1_state_sender.log`：不得出现机器人命令发布器。

正式验收必须同时提供 surveyed `T_sim_map` 和 `map_T_odom`（或直接发布 map-frame 根位姿），并去掉 diagnostic 解锁。当前代码已经实现显式 map/odom 桥接，但仍会拒绝没有标定的 `odom_T_root`；因此在实机 `map_T_odom` 数据采集完成前，以下命令仍是后续验收模板而不是当前可通过结果：

```bash
export SIM_MAP_CALIBRATION=/absolute/path/to/surveyed_sim_map_calibration.json
unset ALLOW_DIAGNOSTIC_CALIBRATION
bash tools/run_g1_live_twin_display.sh
```

验证 RRD：

```bash
conda run -n dream rerun rrd verify \
  /absolute/path/to/output/rerun/g1_live_fk.rrd
```

##### 5.4 一键验收 640x360 @ 10 Hz 实机操作流

不提供目标资产时，运行 100 帧 decode-profile：

```bash
export DREAM_HOST_IP=192.168.0.185
export MAX_FRAMES=100
bash tools/run_g1_operation_rgbd_validation.sh
```

验收 `profile/report.json`：

- `operation_frames=100`；
- `measured_processed_hz` 接近 10；
- `shape_mismatch_frames=0`、`failed_frames=0`；
- `foundationpose_estimates=0` 且 `asset_blocker` 明确存在；
- 退出后 56120--56123 不应有残留监听，G1 上不应残留此次相机/sender 进程。

诊断性检查当前外参和 odom 时间配对：

```bash
export ROBOT_CAMERA_CONFIG=/opt/DREAM/debug/g1_live_mapping/g1_head_recalib_20260801_132758/calibration/g1_head_mapping_strict_20260801_133620/g1_ground_extrinsic_candidate.yaml
export ALLOW_UNVALIDATED_CAMERA_EXTRINSIC=1
bash tools/run_g1_operation_rgbd_validation.sh
```

该命令只证明 `odom_T_camera` 链路，不能作为正式 map 坐标或外参验收。

##### 5.5 后续提供 Mesh 和 mask 后运行真实 FoundationPose

复制并填写 `configs/twin/g1_foundationpose_target.example.json`：

- `object_id`：场景图中这个物理实例的持久 ID；
- `asset_id`：资产注册表 ID；
- `mesh_path`：米制 registration OBJ，模型坐标系必须与 twin 资产坐标系一致；
- `initial_mask_path`：目标第一次注册帧对应的 640x360 单通道二值 PNG。

然后执行：

```bash
export DREAM_HOST_IP=192.168.0.185
export TARGET_CONFIG=/absolute/path/to/g1_foundationpose_target.json
export ROBOT_CAMERA_CONFIG=/absolute/path/to/physically_validated_g1_camera.yaml
export MAX_FRAMES=300
bash tools/run_g1_operation_rgbd_validation.sh
```

真实推理验收必须看到 `mode=foundationpose`、`foundationpose_estimates>0` 和非空 `foundationpose_inference_ms`。精度还必须使用独立标定板或 mocap ground truth 另行统计；仅看两个仿真窗口相似不能作为精度结论。

#### 6. 本批次修改文件

- `src/dream/twin/g1_state.py`：G1/Dex3 schema 与名称映射。
- `src/dream/twin/g1_camera.py`：相机外参门禁、RGB/odom 时间检查和参考坐标变换。
- `tools/g1_joint_state_sender.py`：只读 Unitree SDK2 状态 relay。
- `tools/run_g1_omnigibson_mirror.py`：官方 USD、根/腰/双臂/夹爪镜像和双手 FK。
- `tools/run_g1_state_rerun.py`：Rerun 实时显示与 RRD 记录。
- `tools/run_g1_live_twin_display.sh`：G1 状态、odom、OmniGibson、Rerun 联合启动。
- `tools/g1_rgbd_compressed_sender.py`：关键帧与操作流共存、odom 缓存配对、有限时控制。
- `tools/g1_rgbd_compressed_receiver.py`：mapping/operation ROS 话题分流与 ZMQ fanout。
- `tools/run_g1_foundationpose_operation_service.py`：G1 RGB-D FoundationPose/decode-profile 服务。
- `tools/run_g1_operation_rgbd_validation.sh`：操作流一键实机验收与完整清理。
- `tools/control_g1_rgbd_stream.py`：操作流控制。
- `tools/run_g1_highres_rgbd_relay.sh`：USB2/高分辨率 profile 选择与相机进程组清理。
- `configs/twin/g1_29dof_dex3_official.json`、`configs/twin/g1_foundationpose_target.example.json`。
- `deploy/fetch_unitree_g1_dex3_usd.sh`。
- `tests/test_twin_g1_state.py`、`tests/test_twin_g1_camera.py`。

#### 7. 仍需完成

1. 用户提供对象 registration Mesh、仿真 USD 和实例首帧 mask 后，完成 G1 实物 FoundationPose 推理、精度和遮挡恢复实测。
2. 对 G1 头部相机完成可观测的 6DOF 外参标定；当前地面法只能约束 roll/pitch/z，不能观测 yaw/x/y。
3. 现场测量正式 `T_sim_map`，把 `odom`/定位地图与目标 OmniGibson 场景对齐。
4. 恢复或确认 Dex3 state topic 发布；之后复测左右各 7 个手指关节。当前不能宣称夹爪实机同步完成。
5. 校准两机时钟后再报告真正的网络单向延迟和采样到孪生端到端延迟。


---

## 来源：对象级数字孪生资产制作流程

> 原文件：`对象级数字孪生资产制作流程_20260804.md`


#### 1. 混元 3D 的定位

可以使用混元 3D 生成操作物体的**视觉 Mesh 候选**。混元 3D 官方代码支持单图和多视图图像到几何，并将生成结果作为 `trimesh` 导出为 GLB、OBJ 等格式；纹理模型可对生成 Mesh 或手工 Mesh 生成纹理。

但生成结果没有可信的物理尺度，也不能保证罐体直径、底面、壁厚、隐藏面和质心准确。因此本项目采用：

- `visual_mesh`：可以来自混元 3D，负责外观和演示画面；
- `registration_mesh`：可乐罐优先使用实测尺寸生成的米制圆柱，负责 FoundationPose 配准；
- `collision_mesh`：使用实测尺寸的简化 cylinder / convex，负责 PhysX 和规划；
- 不把混元 3D 原始输出直接同时承担三种职责。

#### 2. 需要准备的输入

##### 2.1 图像输入

优先使用多视图：

- `front.png`：正面或主要标签面；
- `left.png`：左侧约 90°；
- `back.png`：背面；
- 单图测试只使用一张清晰的正面或 3/4 视图。

混元 3D 官方多视图示例以 `front / left / back` 字典输入，并将图像转成 RGBA。项目侧建议保存两套文件：

1. 未裁剪、未抠图的原始实拍照片，作为审计源；
2. 提交模型的 PNG RGBA 文件，背景透明、主体完整居中。

拍摄与处理要求：

- 同一件实物、同一摆放姿态和一致光照；
- 相机高度和俯仰尽量固定，避免广角畸变；
- 物体不能被手、支架或桌边遮挡；
- 不镜像图片，不在不同视图中改变物体比例；
- 保留顶部和底部信息；若多视图模型只接收三个命名视图，额外照片仍保留供人工修模；
- 抠图后检查拉环、罐底和细边缘的 alpha mask，避免背景残留成为浮空几何；
- 不让公司屏幕、人脸或敏感信息进入纹理源。

##### 2.2 必须另外测量的数据

混元 3D 不替代实物测量。每个操作物体还需记录：

- 长、宽、高或直径、高度，单位为米；
- 空载/满载质量；
- 规范原点，本项目使用底面中心；
- 上轴 `+Z`、正面轴 `+X`；
- 对称性，例如可乐罐为绕 `+Z` 连续轴对称；
- 资产来源、拍摄日期、生成模型版本、随机种子和许可证状态。

#### 3. 中间与最终文件格式

| 阶段 | 推荐格式 | 用途 |
|---|---|---|
| 原始照片 | JPEG/PNG + 拍摄清单 JSON | 保留原始证据，不直接发布 |
| 模型输入 | PNG RGBA | 单图/多视图几何与纹理生成 |
| 混元原始输出 | GLB | 优先保留材质、纹理和单文件资产 |
| 人工修模交换 | OBJ + MTL + PNG，或 GLB | Blender/MeshLab 清理、缩放和减面 |
| Registration Mesh | OBJ（米制） | FoundationPose 输入；几何准确、适度减面 |
| Collision Mesh | OBJ/STL 或参数化 cylinder/box | 简化碰撞，不使用高面数视觉网格 |
| Isaac 视觉资产 | USD/USDA/USDC + 纹理 | Isaac/OmniGibson 运行时加载 |
| 资产元数据 | `configs/twin/assets.json` | 尺度、原点、轴、对称性、质量、来源 |

GLB/OBJ 是混元 3D 的生成产物，不是本项目最终的坐标和尺度证明。进入 USD 前必须完成米制缩放、轴向、原点和法线检查。

#### 4. 后处理流水线

1. 用固定随机种子生成 2–4 个候选，保存模型版本、参数和输入文件哈希。
2. 选择轮廓和纹理最接近实物的候选，不按“看起来漂亮”单独决策。
3. 删除背景残留、浮空碎片和内部错误面；修复法线、孔洞和非流形区域。
4. 依据实测尺寸做统一米制缩放，禁止用猜测尺寸。
5. 设置底面中心为对象原点，`+Z` 向上，`+X` 指向规范正面。
6. 将视觉 Mesh 适度减面并保留 UV/PBR 纹理。
7. 独立生成准确的 registration cylinder/box；不从视觉 Mesh 的不规则表面反推实物尺寸。
8. 独立生成低面数 collision Mesh，并检查 convex/cylinder 近似是否覆盖实物。
9. 转换为 USD，验证 stage 单位、包围盒、材质路径和纹理可移植性。
10. 在 Rerun/Isaac 投影实拍 RGB-D，检查轮廓、深度、轴向和底面接触。
11. 通过后将注册表从 `pending_geometry` 改为 `production_ready`；未通过不得绕过 readiness gate。

#### 5. 本轮链路打通方式

当前 `coke_can_v1` 保持 `pending_geometry`，所有 Mesh 路径和真实尺寸为空。离线回放、状态契约、坐标转换和 Isaac 命令 dry-run 只依赖 `asset_id` 与 `object_T_asset`，因此可以先验证数据流。任何使用诊断静态位姿生成的输出都会标记：

```text
source=diagnostic_fixture_not_measurement
quality=0
tracking_state=INITIALIZING
```

这类输出只能证明协议和坐标代码可运行，不能证明 6D 位姿精度、刷新率、遮挡恢复或 Isaac 实时同步性能。

#### 6. 官方资料与许可提醒

- Hunyuan3D-2 官方仓库：<https://github.com/Tencent-Hunyuan/Hunyuan3D-2>
- 官方多视图几何示例：<https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/main/examples/shape_gen_multiview.py>
- 官方多视图纹理示例：<https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/main/examples/textured_shape_gen_multiview.py>
- 社区许可证：<https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/main/LICENSE>

官方许可证包含地域、分发、月活规模和不得用输出改进其他 AI 模型等限制；腾讯声明不主张用户生成输出的权利，但输出使用责任由用户承担。公司 Demo 应记录具体模型版本和资产来源，并在产品化或对外分发前由法务确认。本说明不是法律意见。


---

## 来源：对象级实时数字孪生：场景初始化与增量更新验收说明

> 原文件：`对象级实时数字孪生_场景初始化与增量更新验收说明_20260804.md`


> 本文记录此前的离线场景初始化批次。在线同步、FoundationPose 接口、
> `T_sim_map`、ATTACH/DETACH、指标采集和 PhysX 验收入口已在后续批次实现；
> 最新状态与命令请以
> `对象级实时数字孪生_在线同步开发与验收说明_20260804.md` 为准。

**日期：** 2026-08-04  
**本批次范围：** 不等待正式 Mesh/USD，使用现有非脚本化 PBD 场景图和 OBB/AABB 代理，打通离线场景初始化、增量事件、对象池命令及 Rerun 可视化。  
**当前结论：** 离线代理闭环已通过自动验收；Isaac Sim / OmniGibson 实时写入、真实 Mesh、实时 6D 位姿和性能指标未在本批次验收。

#### 1. 仿真器边界

项目继续采用 **Isaac Sim 5.1 + OmniGibson 3.8**：Isaac 提供 USD、渲染和物理运行时，OmniGibson 负责 BEHAVIOR/任务语义。对象状态以 DREAM/PBD-AG 感知结果为权威，首版是 `real → sim` 单向数字影子。

本批次先生成与仿真器解耦的对象池命令。这样可以在没有正式资产时验证 ID、坐标、生命周期和 Prim 映射，也不会让 PhysX 或占位几何反向覆盖感知状态。

#### 2. 已实现内容

##### 2.1 `SceneTwinSnapshot`

- 从 PBD 场景图导出版本化、严格校验的场景快照；
- 根节点 `floor_0` 只作为场景元数据，不生成零体积 Prim；
- 优先使用 `persistent_id`，当前历史图缺少该字段时使用图节点键，并标记 `identity_source=graph_node_key_fallback`；
- 优先使用 `oriented_bbox_xy`，缺失时回退 AABB；
- 每个代理都固定标记 `metric_status=observed_proxy_not_asset`；
- OBB/AABB 尺寸、位置、四元数必须有限且尺寸严格为正；
- 缺失父对象的子节点不会被静默重挂载，而是进入 `exclusions`；
- 发现 `scripted_demo.enabled=true` 或节点来源包含 scripted/fixed fixture 时硬失败，无绕过参数。

##### 2.2 增量事件

- 新对象：`SPAWN`；
- 位姿、朝向或代理尺寸超过阈值：`MOVE`；
- 支撑父节点变化：`REPARENT`；
- 新场景图暂时缺少对象：`LOST`，不推断为 `REMOVE`；
- 默认阈值：平移 `0.05 m`、旋转 `5°`、代理尺寸变化 `0.05 m`；
- 事件明确标记为 scene-graph delta，不能解释成物体真实运动或 6D 精度证据。

##### 2.3 对象池与仿真命令

- 对象 ID 确定性映射到 `/World/TwinObjects/<token>_<hash>`；
- 初始对象和新对象生成 `ACTIVATE`；
- 变化对象生成 `UPDATE_POSE`；
- 丢失对象生成 `MARK_LOST` 并保留最后位姿和槽位；
- 占位对象固定为 `kinematic_proxy`、`collision_enabled=false`；
- 干运行执行器检查命令严格递增、对象生命周期以及未知对象更新；
- 已提供 Isaac USD 代理 Prim 应用工具，但本轮未启动 Kit。

##### 2.4 Rerun 与自动验收

- 三个场景快照写入同一 Rerun 时间轴；
- 自动验收器重新计算快照、事件和命令，检查确定性、源文件 SHA-256、脚本数据拒绝、非破坏性事件、Prim 映射和对象池最终状态；
- 所有写出工具默认拒绝覆盖已存在输出。

#### 3. 本轮使用的数据

验收数据来自未包含 `scripted_demo` 元数据的历史 G1 场景图：

```text
debug/g1_live_mapping/g1_manual_20260801_155525/relation_graph/auto_0159/scene_graph.json
debug/g1_live_mapping/g1_manual_20260801_155525/relation_graph/auto_0179/scene_graph.json
debug/g1_live_mapping/g1_manual_20260801_155525/relation_graph/auto_0199/scene_graph.json
```

以下图仅作为负例，验收器确认它会被拒绝：

```text
debug/g1_live_mapping/g1_manual_20260801_182300/relation_graph/auto_0039/scene_graph.json
```

负例包含 `scripted_demo.enabled=true`。同一记录的 `total_scene_graph_latest.json` 中还存在 `source=scripted_supplementary_video_fixture` 的固定桌子，因此也不得作为真实检测证据。

#### 4. 已取得的离线实测结果

权威结果文件：`debug/object_twin_scene_bootstrap_20260804/acceptance_report_full.json`。

| 项目 | 本次实际结果 |
|---|---:|
| 场景图序号 | 159 → 179 → 199 |
| 各快照代理对象数 | 8 → 9 → 8 |
| 增量事件 | 5 |
| 事件分类 | SPAWN 1、MOVE 3、LOST 1 |
| 对象池命令 | 13 |
| 命令分类 | ACTIVATE 9、UPDATE_POSE 3、MARK_LOST 1 |
| 最终对象池 | active 8、lost 1、总槽位 9 |
| Rerun 文件校验 | 1 个文件通过 `rrd verify` |
| 本轮相关 twin 单元测试 | 25/25 通过 |

上述数字是指定历史文件的对象/事件/命令计数，不是刷新率、延迟或准确率。`MOVE` 表示两份上游场景图的估计发生变化，不证明物体在物理世界中真实移动。

#### 5. 自动验收方法

以下命令均从仓库根目录执行：

```bash
cd /opt/DREAM
```

##### 5.1 运行单元测试

```bash
conda run -n dream python -m unittest \
  tests.test_twin_schemas \
  tests.test_twin_frame_conventions \
  tests.test_twin_asset_registry \
  tests.test_twin_recording_replay \
  tests.test_twin_scene_snapshot \
  tests.test_twin_scene_diff \
  tests.test_twin_object_pool -v
```

验收条件：命令退出码为 0，显示 `Ran 25 tests` 和 `OK`。

##### 5.2 复核已有闭环产物

`--output` 必须使用一个尚不存在的新文件，验收器不会覆盖旧报告：

```bash
conda run -n dream python tools/validate_scene_twin_pipeline.py \
  --snapshot debug/object_twin_scene_bootstrap_20260804/scene_0159.json \
  --snapshot debug/object_twin_scene_bootstrap_20260804/scene_0179.json \
  --snapshot debug/object_twin_scene_bootstrap_20260804/scene_0199.json \
  --events debug/object_twin_scene_bootstrap_20260804/events_0159_to_0179_v2.jsonl \
  --events debug/object_twin_scene_bootstrap_20260804/events_0179_to_0199.jsonl \
  --commands debug/object_twin_scene_bootstrap_20260804/object_pool_commands_full.jsonl \
  --rerun debug/object_twin_scene_bootstrap_20260804/scene_twin_proxy_timeline_full.rrd \
  --forbidden-scene-graph debug/g1_live_mapping/g1_manual_20260801_182300/relation_graph/auto_0039/scene_graph.json \
  --output /tmp/dream_scene_twin_acceptance_manual.json
```

验收条件：

- 退出码为 0；
- 顶层 `status` 为 `PASS`；
- `checks` 中所有值均为 `true`；
- `live_isaac_verified`、`live_omnigibson_verified`、`mesh_usd_verified` 和 `pose_accuracy_verified` 仍应为 `false`，不能手工改成已完成。

##### 5.3 校验和查看 Rerun

```bash
conda run -n dream rerun rrd verify \
  debug/object_twin_scene_bootstrap_20260804/scene_twin_proxy_timeline_full.rrd

conda run -n dream rerun \
  debug/object_twin_scene_bootstrap_20260804/scene_twin_proxy_timeline_full.rrd
```

在 Rerun 中切换 `scene_graph_seq=159/179/199`，应看到 8/9/8 个 OBB 代理。Rerun 展示的是每个场景图当时的对象集合；对象池中的 `LOST` 槽位保留状态应以 `object_pool_report_full.json` 为准。

##### 5.4 人工抽查关键安全字段

```bash
python -m json.tool \
  debug/object_twin_scene_bootstrap_20260804/acceptance_report_full.json

sed -n '1,5p' \
  debug/object_twin_scene_bootstrap_20260804/events_0179_to_0199.jsonl

tail -n 3 \
  debug/object_twin_scene_bootstrap_20260804/object_pool_commands_full.jsonl
```

应能确认 `table_3` 收到 `LOST`/`MARK_LOST`，命令保留 `retain_last_pose=true`，没有 `REMOVE` 或 `RETIRE`。

#### 6. 从原始图重新生成的验收步骤

请选择一个全新的空目录，例如：

```bash
TWIN_ACCEPT_DIR=/tmp/dream_scene_twin_rebuild_20260804_01
mkdir -p "$TWIN_ACCEPT_DIR"
```

依次运行：

```bash
conda run -n dream python tools/export_scene_twin_snapshot.py \
  --scene-graph debug/g1_live_mapping/g1_manual_20260801_155525/relation_graph/auto_0159/scene_graph.json \
  --seq 159 --output "$TWIN_ACCEPT_DIR/scene_0159.json"

conda run -n dream python tools/export_scene_twin_snapshot.py \
  --scene-graph debug/g1_live_mapping/g1_manual_20260801_155525/relation_graph/auto_0179/scene_graph.json \
  --seq 179 --output "$TWIN_ACCEPT_DIR/scene_0179.json"

conda run -n dream python tools/export_scene_twin_snapshot.py \
  --scene-graph debug/g1_live_mapping/g1_manual_20260801_155525/relation_graph/auto_0199/scene_graph.json \
  --seq 199 --output "$TWIN_ACCEPT_DIR/scene_0199.json"

conda run -n dream python tools/diff_scene_twin_snapshots.py \
  --previous "$TWIN_ACCEPT_DIR/scene_0159.json" \
  --current "$TWIN_ACCEPT_DIR/scene_0179.json" \
  --start-event-seq 0 \
  --output "$TWIN_ACCEPT_DIR/events_0159_to_0179.jsonl"

conda run -n dream python tools/diff_scene_twin_snapshots.py \
  --previous "$TWIN_ACCEPT_DIR/scene_0179.json" \
  --current "$TWIN_ACCEPT_DIR/scene_0199.json" \
  --start-event-seq 3 \
  --output "$TWIN_ACCEPT_DIR/events_0179_to_0199.jsonl"

conda run -n dream python tools/run_twin_object_pool_dry_run.py \
  --snapshot "$TWIN_ACCEPT_DIR/scene_0159.json" \
  --events "$TWIN_ACCEPT_DIR/events_0159_to_0179.jsonl" \
  --events "$TWIN_ACCEPT_DIR/events_0179_to_0199.jsonl" \
  --output "$TWIN_ACCEPT_DIR/object_pool_commands.jsonl" \
  --report-output "$TWIN_ACCEPT_DIR/object_pool_report.json"

conda run -n dream python tools/visualize_scene_twin_snapshots.py \
  --snapshot "$TWIN_ACCEPT_DIR/scene_0159.json" \
  --snapshot "$TWIN_ACCEPT_DIR/scene_0179.json" \
  --snapshot "$TWIN_ACCEPT_DIR/scene_0199.json" \
  --output "$TWIN_ACCEPT_DIR/scene_twin_proxy_timeline.rrd"
```

然后用 5.2 的验收器，将路径替换为 `$TWIN_ACCEPT_DIR` 中的新产物。原始输入和参数一致时，JSON/JSONL 应与权威产物具有相同 SHA-256；Rerun 容器字节是否完全一致不作为跨版本要求，内容必须能通过 `rrd verify`。

#### 7. Isaac / OmniGibson 可选验收（当前未执行）

当前机器首次启动 Isaac Kit 仍要求操作者显式接受 NVIDIA Omniverse EULA。本批次没有替用户接受，也没有将这一项写成 PASS。

操作者完成许可确认后，可在 `isaacsim51` 环境运行：

```bash
conda run -n isaacsim51 python tools/apply_twin_object_pool_to_isaac.py \
  --commands debug/object_twin_scene_bootstrap_20260804/object_pool_commands_full.jsonl \
  --output-usd /tmp/dream_scene_twin_proxy.usda \
  --report-output /tmp/dream_scene_twin_proxy_isaac_report.json
```

该工具只创建米制、Z-up、无碰撞的 Cube 代理并回放对象池命令。即使成功，也只能新增“Isaac 代理 stage 写入通过”结论，不能据此宣称：

- OmniGibson 在线 ZMQ 对象池已接通；
- PhysX 碰撞或动力学已验收；
- 正式视觉 USD 已加载；
- G1 实时流刷新率或端到端延迟达标。

#### 8. 未完成项与下一步

1. 生成并验收正式 `visual_mesh / registration_mesh / collision_mesh / USD`；
2. 实测物体尺寸、质量、规范轴和原点，并把资产注册表改为 `production_ready`；
3. 部署获准使用的 FoundationPose 运行时，接入真实 mask 和 RGB-D；
4. 标定 `T_sim_map`；
5. 将对象池命令接入现有 OmniGibson ZMQ 服务，并实测 Isaac/OG 在线同步；
6. 接入 G1 手部 TF、`grasp_success / release_success` 和 ATTACH/DETACH；
7. 用专用拿起—遮挡—放下记录实测位姿精度、刷新率、延迟和恢复时间。

混元 3D 的输入、文件格式、实测尺寸、后处理和 USD 转换要求见 `docs/G1对象级数字孪生与nvblox整合文档.md`。混元 3D 输出只能作为视觉 Mesh 候选，不能直接替代米制 registration/collision 资产。


---

## 来源：对象级实时数字孪生：在线同步开发与验收说明

> 原文件：`对象级实时数字孪生_在线同步开发与验收说明_20260804.md`


> 后续 Gates DatasetObject 真实 Mesh 动态演示扩展见
> `docs/G1对象级数字孪生与nvblox整合文档.md`。
> 本文其余内容保留 2026-08-04 前一批代理链路的历史验收口径。

**日期：** 2026-08-04  
**运行基线：** DREAM/PBD-AG、G1、Rerun、Isaac Sim 5.1、OmniGibson 3.8  
**本批次范围：** 除正式 Mesh/USD 生成外，完成实时场景监听、6D 位姿输入边界、`T_sim_map`、在线对象池、ATTACH/DETACH、指标采集与 PhysX 验收入口。  
**结论口径：** 软件链路已实现并通过离线、单元和 localhost 进程级验收；真实 FoundationPose、现场 `T_sim_map`、OmniGibson/PhysX 运行以及实机性能数据仍需现场输入，未写成已完成结果。

#### 1. 最终运行架构

项目采用 **Isaac Sim 5.1 运行时 + OmniGibson 3.8 场景/任务层**。DREAM/PBD-AG 感知是对象状态权威源，仿真端只做 `real → sim` 单向镜像，不反向修改真实世界状态。

```text
G1 RGB-D/里程计
        │
        ▼
live_g1_dream_mapping.py
  ├─ frames.jsonl + camera_pose/<obs_id>.npy
  └─ auto_scene_graph_latest.json ───────────────┐
                                                 │ 低频：对象增删、粗位姿、尺寸、父子关系
FoundationPose 部署运行时                       │
  └─ camera_T_object PUB                         │
        │                                        │
        ▼                                        ▼
run_foundationpose_stream_bridge.py      run_live_scene_twin.py
  └─ map-frame ObjectTwinState PUB               │
        │                                        ├─ Rerun 独立对象代理
        ▼                                        ├─ JSONL 审计记录/指标
run_attachment_tracker.py                       └─ T_sim_map 后的 ZMQ REQ
  ├─ Controller PUSH: grasp/hand/release                 │
  ├─ ATTACH/CARRIED/RELEASE_PENDING 状态 PUB              ▼
  └─ ATTACH/DETACH 事件 PUB                OmniGibson 主线程对象池
                                              └─ Isaac/USD/PhysX
```

更新分为两条频率不同的路径：

- 场景图路径随 `--auto-scene-graph-every N` 产生新图，负责大物体、新物体、丢失对象、代理尺寸和支撑关系；
- FoundationPose/手部运动学路径负责活动小物体的高频 6D 位姿。场景图必须先初始化同一 `object_id`，后续状态流才允许更新该对象；
- Rerun 中每个对象是独立的 `Transform3D + proxy`，位姿消息会移动代理本体，不再只移动坐标轴；
- 正式 Mesh/USD 缺失时使用 PBD OBB/AABB 代理，始终标记 `observed_proxy_not_asset`，默认无碰撞。

#### 2. 本批次实现内容

##### 2.1 实时场景监听与增量对象池

- `tools/run_live_scene_twin.py` 持续监听 mapping run 下的最新非脚本化场景图；
- 只向前消费新内容 SHA-256，不会在无新图时倒放历史 `auto_*`；
- 首图生成 `ACTIVATE`，后续生成 `SPAWN/MOVE/REPARENT/LOST` 及对应对象池命令；
- `LOST/OCCLUDED` 保留对象槽位和最后位姿，不据单次漏检删除对象；
- 同时接收高频 `ObjectTwinState` 和 `ATTACH/DETACH` 事件；
- 输出快照、map/sim 两套命令、ACK、错误、对象状态及实时指标。

主要代码：

- `src/dream/twin/live_pipeline.py`
- `src/dream/twin/scene_snapshot.py`
- `src/dream/twin/scene_diff.py`
- `src/dream/twin/object_pool.py`
- `tools/run_live_scene_twin.py`

##### 2.2 FoundationPose 真实流接入边界

`src/dream/twin/foundationpose_stream.py` 和 `tools/run_foundationpose_stream_bridge.py` 实现了部署结果到 `ObjectTwinState` 的严格转换：

- 输入必须是 `camera_T_object`，矩阵为米制、刚体、右手系；
- `map_T_camera` 可随消息发送，也可按 `obs_id` 从 mapping run 的 `camera_pose/<obs_id>.npy` 读取；
- 检查 RGB-D/相机位姿时间戳差、消息新鲜度、对象内序号去重；
- 只接受 `foundationpose_ngc`、`isaac_ros_foundationpose`、`foundationpose_tensorrt_deployment` 三种部署来源；
- 必须在资产注册表中为 `production_ready`，且视觉、注册和碰撞资产文件存在；缺资产时硬失败；
- 可乐罐连续轴对称性转换为 `axial_z`，精度评估时不错误惩罚绕罐轴旋转。

消息格式模板位于 `configs/twin/foundationpose_measurement.example.json`。其中占位 source 会被程序故意拒绝，不能直接作为测量发布。

当前没有生成米制 registration Mesh，也没有已批准的 FoundationPose 运行时和真实 mask，因此本批次没有伪造 FoundationPose 位姿结果。

##### 2.3 `T_sim_map` 标定

`src/dream/twin/sim_map_calibration.py` 和 `tools/calibrate_sim_map_alignment.py` 支持：

- 三个以上非共线同名地标；推荐四个以上、覆盖工作空间并包含高度差；
- `rigid_kabsch_se3` 或受约束的 `yaw_xy_plus_z`；
- 固定比例为 1，只允许米制刚体变换，不允许用缩放掩盖地图误差；
- 输出 RMSE、中位误差、最大误差、输入哈希和 `sim_T_map.npy/json`；
- 只有输入显式设置 `surveyed=true` 才能生成 `readiness=surveyed`；示例文件固定为 `surveyed=false`；
- 在线仿真默认拒绝 `diagnostic_fixture` 标定。

示例格式：`configs/twin/sim_map_correspondences.example.json`。其中的 identity 坐标只是格式示例，不是当前场地标定结果。

##### 2.4 OmniGibson ZMQ 在线对象池

现有 `tools/simulated_omnigibson_zmq_server.py` 新增独立 `--twin-port`：

- JSON REQ/REP，每条命令返回 `APPLIED/REJECTED/TIMEOUT`、接收/应用时间和仿真读回位姿；
- ZMQ 接收运行在线程中，USD/PhysX 对象创建和位姿更新只在仿真主线程 `tick()` 中执行；
- 运行时动态创建 `PrimitiveObject` 代理，不要求正式 Mesh；
- 默认 visual-only、kinematic、无碰撞；`--twin-proxy-collision` 仅用于显式碰撞代理试验；
- `ACTIVATE/UPDATE_POSE/MARK_LOST/ATTACH/DETACH` 均已接入；
- `T_sim_map` 后的命令必须是 `frame_id=sim` 且带 `calibration_id`；
- 高延迟的首次 Prim 创建使用可配置超时，默认 60 秒。

`src/dream/twin/omnigibson_pool.py` 在模块导入时不启动 Kit，方便 DREAM 环境做协议测试。实际 OmniGibson 对象操作仍必须在 `isaacsim51` 环境中运行。

##### 2.5 ATTACH/DETACH

`src/dream/twin/attachment_manager.py` 和 `tools/run_attachment_tracker.py` 实现：

- `GRASP_SUCCESS` 时冻结 `hand_T_object = inverse(map_T_hand) @ map_T_object`；
- 视觉遮挡后用 `map_T_hand @ hand_T_object` 产生 `ATTACHED/CARRIED` 位姿；
- `RELEASE_SUCCESS` 产生 `DETACH` 与 `RELEASE_PENDING`，释放位姿是手部运动学临时结果；
- 释放后必须等待视觉重定位确认，不能把临时位姿当最终测量；
- 控制器输入默认使用可靠排队的 ZMQ `PUSH → PULL`，避免单发抓取事件受到 PUB/SUB 慢加入影响；
- ATTACH 事件和随动状态从不同通道乱序到达时，对象池仍能保持 attached/release_pending 状态。

控制器消息 schema 为 `dream/grasp-lifecycle/v1`，类型为：

```json
{
  "schema_version": "dream/grasp-lifecycle/v1",
  "type": "GRASP_SUCCESS",
  "stamp_ns": 0,
  "object_id": "cola_can_001",
  "attachment_link": "right_gripper",
  "map_T_hand": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
}
```

`HAND_POSE` 使用同样字段；`RELEASE_SUCCESS` 可增加 `provisional_parent_id`。

##### 2.6 指标采集和 PhysX 验收入口

- `src/dream/twin/metrics.py`：对象位姿刷新率、ZMQ RTT、服务端处理耗时、共享 Unix 时钟下的 sensor→sim ACK 延迟、遮挡恢复时间；
- `tools/evaluate_twin_pose_stream.py`：与独立 mocap/标定板 ground truth 按对象和最近时间戳匹配，报告平移/旋转误差；
- `tools/validate_omnigibson_twin_physx.py`：启动真实 OmniGibson，执行重力落体、地面接触/穿透检查，并对在线对象池 adapter 做更新后读回；
- 所有报告都保留输入来源，fixture/diagnostic 数据不会被标记为真实性能结果。

PhysX 工具使用生成的 PrimitiveObject，不验证正式对象 Mesh，也不验证 G1 实机抓取。它不会代替操作者接受 NVIDIA EULA。

#### 3. 本批次已经实测的结果

##### 3.1 单元测试

在 `dream` 环境运行 `test_twin*.py`：**38/38 通过**。覆盖 schema、坐标链、资产门禁、记录回放、场景导出/增量、持续监听、标定、FoundationPose 投影、对象池、ATTACH/DETACH、指标和主线程 ZMQ 执行。

##### 3.2 localhost ZMQ 进程级对象池

结果目录：`debug/object_twin_zmq_process_test_20260804_v3/`。

| 项目 | 实测结果 |
|---|---:|
| 输入场景代理对象 | 9 |
| 发送/接收/应用命令 | 9 / 9 / 9 |
| rejected / timeout | 0 / 0 |
| localhost RTT median / p95 / max | 2.005 / 2.114 / 2.150 ms |
| mock executor processing median / p95 / max | 0.007 / 0.014 / 0.017 ms |

这是同机 Python 进程和 dry-run 对象池的协议测量，使用 diagnostic identity `T_sim_map`。它不包含 Kit、USD 创建、渲染或 PhysX，不能当作 OmniGibson 性能。

##### 3.3 ATTACH/DETACH 进程级诊断

结果目录：`debug/object_twin_attachment_process_test_20260804_v5/`。

- 输入 4 条：1 个对象状态 + `GRASP_SUCCESS/HAND_POSE/RELEASE_SUCCESS`；
- 输出状态：`TRACKING → ATTACHED → CARRIED → RELEASE_PENDING`；
- 输出事件：`ATTACH → DETACH`；
- 随手部平移时对象 x 为 `0.1 → 0.3 → 0.4 m`，保留初始 `hand_T_object` 偏移；
- 结束时 attachment 记录为空。

该数据来自 `diagnostic_attachment_fixture`，只证明协议和运动学状态机，不是实机抓取结果。

##### 3.4 Rerun 独立代理与高频位姿

结果目录：`debug/object_twin_live_dynamic_rerun_test_20260804_v3/`。

- 初始化 9 个独立代理；
- 收到 3 条 `table_1` 诊断位姿并生成 3 条增量命令；
- fixture 时间戳间隔对应 10.0 Hz；
- `live_dynamic_proxy.rrd` 已通过 `rerun rrd verify`。

10.0 Hz 是人工构造消息时间戳，只用于验证计数和可视化时间轴，不是 FoundationPose 或 G1 实测刷新率。

##### 3.5 已验证但未启动的运行时边界

- `isaacsim51` 中 `omnigibson`、pyzmq 可导入；
- 本机 OmniGibson `PrimitiveObject` API 与 adapter 参数匹配；
- OmniGibson 服务器和 PhysX 验收脚本均通过编译和 `--help` 参数解析；
- 本批次没有启动 Kit/PhysX，因为操作者尚未在本对话中明确接受 NVIDIA Omniverse EULA。

#### 4. 尚未实测、不得宣称完成的项目

| 项目 | 当前状态 | 现场完成条件 |
|---|---|---|
| FoundationPose 真实 6D 流 | 接口和门禁完成，真实输出未取得 | 米制 registration mesh、真实 mask/RGB-D、获准运行时 |
| `T_sim_map` | 求解与验收工具完成，现场矩阵未标定 | 同名非共线实测地标和验收阈值 |
| OmniGibson 在线对象池 | 代码和 mock 协议通过，真实 Kit 未启动 | 操作者接受 EULA 后运行并检查 ACK/readback |
| PhysX | 验收脚本完成，未执行 | 启动 Kit，保存 PASS/FAIL 报告 |
| G1 ATTACH/DETACH | 状态机/协议通过，控制器未接线 | G1 发布确认抓取、手部 TF、确认释放 |
| 位姿精度/真实刷新率/延迟/恢复 | 采集器完成，无真实样本 | mocap/标定板 GT、实机流、共享时钟、遮挡序列 |
| Mesh/USD | 按要求跳过 | 见资产制作文档 |

#### 5. 验收命令

以下命令从仓库根目录运行：

```bash
cd /opt/DREAM
```

##### 5.1 全量 twin 单元测试

```bash
conda run -n dream python -m unittest discover \
  -s tests -p 'test_twin*.py' -v
```

通过条件：退出码 0，当前应显示 `Ran 38 tests` 和 `OK`。

##### 5.2 Rerun 动态代理产物

```bash
conda run -n dream rerun rrd verify \
  debug/object_twin_live_dynamic_rerun_test_20260804_v3/live_dynamic_proxy.rrd

conda run -n dream rerun \
  debug/object_twin_live_dynamic_rerun_test_20260804_v3/live_dynamic_proxy.rrd
```

通过条件：verify 无错误；在 `object_state_seq` 时间轴中切换 1/2/3，`/world/objects/table_1/proxy` 应随 Transform 移动。该数据为 diagnostic fixture。

##### 5.3 `T_sim_map` 现场标定

先复制示例到现场文件，替换所有坐标，并在确认确为实测后把 `surveyed` 改成 `true`。阈值必须由现场验收要求给出：

```bash
conda run -n dream python tools/calibrate_sim_map_alignment.py \
  --correspondences /path/to/sim_map_correspondences.surveyed.json \
  --method rigid_kabsch_se3 \
  --max-rmse-m 0.03 \
  --max-error-m 0.06 \
  --output-json /path/to/sim_map_calibration.json \
  --output-npy /path/to/sim_T_map.npy
```

这里的 `0.03/0.06 m` 是命令示例阈值，不是已达到结果。通过条件是退出码 0、`acceptance.accepted=true`，并人工核对地标 ID 和坐标来源。

##### 5.4 FoundationPose 前置检查

```bash
conda run -n dream python tools/check_foundationpose_readiness.py \
  --recording /path/to/g1_mapping_run \
  --asset-registry /path/to/assets.production.json \
  --asset-id coke_can_v1 \
  --mask-dir /path/to/initial_masks
```

通过条件：`ready=true`。当前示例注册表是 `pending_geometry`，预期应失败，不能用 `--allow` 绕过真实流门禁。

##### 5.5 启动真实在线链路

启动顺序建议为：OmniGibson → live twin → attachment tracker → FoundationPose bridge → FoundationPose producer / G1 controller。

1. 操作者审阅并显式接受 NVIDIA EULA 后，在终端 A 启动 OmniGibson：

```bash
conda run -n isaacsim51 python tools/simulated_omnigibson_zmq_server.py \
  --scene hotel_suite_large \
  --robot-model fetch \
  --headless --quick-load --local-only \
  --twin-port 4450 \
  --twin-render-after-command \
  --output-dir /path/to/og_twin_server_run
```

默认代理 visual-only。只有需要代理碰撞试验时才增加 `--twin-proxy-collision`。

2. 终端 B 启动实时 twin：

```bash
conda run -n dream python tools/run_live_scene_twin.py \
  --mapping-run-dir /path/to/current_g1_mapping_run \
  --output-dir /path/to/live_twin_run \
  --calibration /path/to/sim_map_calibration.json \
  --sim-endpoint tcp://127.0.0.1:4450 \
  --state-subscribe-endpoint tcp://127.0.0.1:4463 \
  --event-subscribe-endpoint tcp://127.0.0.1:4464 \
  --shared-clock-domain \
  --rerun-mode connect \
  --rerun-connect-url rerun+http://127.0.0.1:9876/proxy
```

只有 G1、FoundationPose 主机和仿真主机已做 PTP/NTP 同步并确认使用 Unix epoch 纳秒时，才使用 `--shared-clock-domain`。否则删掉该参数，端到端延迟会明确标记为未计算。

3. 终端 C 启动 attachment tracker：

```bash
conda run -n dream python tools/run_attachment_tracker.py \
  --input-state-endpoint tcp://127.0.0.1:4461 \
  --manipulation-endpoint tcp://127.0.0.1:4462 \
  --manipulation-transport pull \
  --output-state-endpoint tcp://*:4463 \
  --output-event-endpoint tcp://*:4464 \
  --output-dir /path/to/attachment_run
```

G1 控制器使用 ZMQ PUSH 连接 `tcp://<tracker-host>:4462`。

4. 终端 D 启动 FoundationPose bridge：

```bash
conda run -n dream python tools/run_foundationpose_stream_bridge.py \
  --measurement-endpoint tcp://127.0.0.1:4460 \
  --state-publish-endpoint tcp://*:4461 \
  --asset-registry /path/to/assets.production.json \
  --mapping-run-dir /path/to/current_g1_mapping_run \
  --parent cola_can_001=table_1 \
  --output-jsonl /path/to/foundationpose_states.jsonl
```

FoundationPose producer 使用 PUB bind `tcp://*:4460`。`object_id` 必须与当前场景图中的持久 ID 一致。

5. mapping 本身必须启用周期场景图，例如增加：

```text
--auto-scene-graph-every 10
```

`10` 只是推荐起点；实际场景图频率取决于上游推理耗时并必须实测。不要为了追求显示帧率而阻塞主建图循环。

##### 5.6 OmniGibson / PhysX 验收

操作者接受 EULA 后运行：

```bash
conda run -n isaacsim51 python tools/validate_omnigibson_twin_physx.py \
  --headless \
  --physics-steps 240 \
  --contact-tolerance-m 0.02 \
  --output /path/to/omnigibson_twin_physx_report.json
```

通过条件：退出码 0、顶层 `status=PASS`，且：

- `physics.fell_under_gravity=true`；
- `physics.resting_contact=true`；
- `physics.not_tunneled=true`；
- `twin_sync.passed=true`。

它只证明 PrimitiveObject、PhysX 和 adapter 读回，不证明正式 Mesh 碰撞质量。

##### 5.7 位姿精度

准备独立来源的 ground truth `ObjectTwinState` JSONL，`object_id` 和时间域必须对应：

```bash
conda run -n dream python tools/evaluate_twin_pose_stream.py \
  --predicted /path/to/foundationpose_states.jsonl \
  --ground-truth /path/to/mocap_ground_truth.jsonl \
  --max-stamp-delta-ms 20 \
  --output /path/to/pose_accuracy_report.json
```

通过条件不能预设为本方案目标；应由项目验收人给出阈值。报告中的 `real_measurement_claim_allowed` 还必须为 `true`，fixture 数据即使误差为零也不能作为结果。

##### 5.8 刷新率、延迟和遮挡恢复

真实在线运行结束后查看：

```bash
python -m json.tool /path/to/live_twin_run/run_report.json
python -m json.tool /path/to/live_twin_run/metrics_latest.json
wc -l /path/to/live_twin_run/object_states.jsonl \
  /path/to/live_twin_run/acks.jsonl \
  /path/to/live_twin_run/errors.jsonl
```

重点字段：

- `pose_update_rate_hz_by_object`：每个对象基于传感器时间戳的实际有效更新率；
- `round_trip_ms`：客户端发送到 ACK 的 RTT；
- `server_processing_ms`：仿真 adapter 执行段耗时；
- `end_to_end_ms`：仅共享 Unix 时钟时计算；
- `occlusion_recovery_ms`：`OCCLUDED/LOST → TRACKING` 的时间；
- `command_rejected` 和 `errors.jsonl`：必须为 0/空，或逐条有可解释原因。

#### 6. Mesh/USD 后续接入点

本批次没有生成 Mesh。对象池现阶段用代理跑通生命周期。正式资产完成后只需：

1. 把资产注册表条目改为 `production_ready`；
2. 填入 `visual_usd`、`registration_mesh`、`collision_mesh`、米制 `canonical_size_m`、质量和 `object_T_asset`；
3. 将 OmniGibson adapter 的代理创建替换/扩展为 USD 引用，保持对象 ID、ZMQ 命令和状态机不变；
4. 分别复测 FoundationPose 注册、仿真视觉、碰撞和惯量。

混元 3D 输入、输出格式和后处理要求见 `docs/G1对象级数字孪生与nvblox整合文档.md`。混元输出适合作为 visual mesh 候选，不能未经米制对齐、简化和碰撞重建直接充当 registration/collision 资产。


---

## 来源：Gates 对象级实时数字孪生：DatasetObject 动态演示与验收

> 原文件：`Gates对象级实时数字孪生_DatasetObject动态演示与验收_20260804.md`


**日期：** 2026-08-04  
**场景：** `gates_bedroom`  
**运行架构：** DREAM/PBD-AG → ObjectTwinState → ZMQ 对象池 → OmniGibson 3.8 / Isaac Sim 5.1  
**显示口径：** OmniGibson 是最终仿真展示端；Rerun 是可选的感知输入和协议审计视图。

#### 1. 本批次完成内容

##### 1.1 Gates 结构空场景

`tools/simulated_omnigibson_zmq_server.py --quick-load` 只加载
OmniGibson 的结构类别，保留 Gates 的墙、地板、天花板和门窗，不加载原场景家具与小物体。
无需复制或删除原始 USD，也不会修改冻结实验。

##### 1.2 真实 B1K Mesh 在线对象池

`src/dream/twin/omnigibson_pool.py` 现在支持三种模式：

- `proxy`：保持原来的 `PrimitiveObject` 方框；
- `dataset_preferred`：有绑定时使用 `DatasetObject`，否则显式退回代理；
- `dataset_required`：没有绑定就拒绝命令，演示时不会悄悄显示方框。

Gates 演示使用 `dataset_required`。资产目录
`configs/twin/gates_bedroom_dataset_assets.json` 为冻结 seed007 场景图的 8 个粗粒度对象绑定了原实验 B1K 模型：

| 感知对象 | OmniGibson category / model |
|---|---|
| `bed_1` | `bed / jpuihb` |
| `desk_1` | `desk / zlyqcq` |
| `nightstand_1` | `nightstand / uudzva` |
| `shelf_1`, `shelf_2` | `bookcase / qpylqf` |
| `sofa_1` | `sofa / rdmsoc` |
| `table_1` | `coffee_table / fhqimf` |
| `table_2` | `breakfast_table / nvoqyl` |

每个绑定还保存 `object_T_asset`，将 PBD OBB 对象坐标系转换到原始
DatasetObject 根坐标系，避免 Mesh 因原点和朝向定义不同而漂浮、下沉或旋转错误。
这些绑定只说明仿真资产复用关系，**不等同于真实物体的 FoundationPose registration Mesh**。

##### 1.3 冻结 Gates 实验作为初始感知结果

`tools/run_live_scene_twin.py` 新增 `--initial-scene-graph`，可以先加载一次冻结的、非脚本化
PBD 场景图，再继续监听实时 mapping run。`--bootstrap-spawn-interval-sec` 可让 8 个对象依次出现，
直观看到“空房间 → 感知到家具 → Mesh 加入仿真”的过程。

##### 1.4 合成粗粒度动态感知流

`configs/twin/gates_bedroom_synthetic_motion_demo.json` 和
`tools/publish_gates_synthetic_twin_motion.py` 产生标准 `ObjectTwinState`：

- 总时间轴为 36 s，配置时间戳频率为 15 Hz，共 1577 条状态；
- `table_1`、`sofa_1`、`table_2`、`nightstand_1` 四个对象同时分阶段运动；
- 每个对象使用 5～7 个相对关键帧，包含大幅平移、正反转向、往返和整周旋转；
- `table_1` 最大平面位移超过 1.4 m，并在中途发送一次 1.2 s 的 `OCCLUDED`；
- 所有对象最终返回初始位姿，便于循环演示和检查状态漂移；
- `source=synthetic_gates_perception_fixture`、`quality=0`；
- 所有报告均设置 `real_perception_tested=false`、`performance_claim=false`。

该数据只验证动态孪生链路和可视效果，不用于 FoundationPose 精度、真实刷新率或真实遮挡恢复结论。

##### 1.5 Mesh/PhysX 验收入口

`tools/validate_omnigibson_twin_physx.py` 新增 DatasetObject 模式：真实启动 OmniGibson 后，
加载 Gates Mesh、执行在线位姿更新和读回，同时保留重力落体、接触间隙和穿透检查。
程序不会代表操作者接受 NVIDIA EULA。2026-08-04 操作者已在对话中明确确认接受，
因此本批次随后使用仅对启动进程生效的 `OMNI_KIT_ACCEPT_EULA=YES` 完成了实际运行。

#### 2. 已执行验证

##### 2.1 单元测试

```text
Ran 43 tests
OK
```

包括新增的资产目录解析、严格缺资产失败、`object_T_asset` 转换、DatasetObject adapter
读回和双对象移动/遮挡序列测试。DatasetObject adapter 单测使用无 Kit 的测试替身，不是实际渲染结果。

##### 2.2 本机资产存在性

已只读确认以下加密 USD 存在于本机 B1K 资产目录：

```text
bed/jpuihb
desk/zlyqcq
nightstand/uudzva
bookcase/qpylqf
sofa/rdmsoc
coffee_table/fhqimf
breakfast_table/nvoqyl
```

##### 2.3 localhost 进程级闭环

结果目录：`debug/gates_dataset_twin_process_test_20260804_v3/`。

| 项目 | 实测结果 |
|---|---:|
| 初始粗粒度对象 | 8 |
| 合成状态 | 147 |
| 命令 / ACK | 155 / 155 |
| rejected / timeout | 0 / 0 |
| 配置的合成时间戳频率 | 12 Hz |
| sofa 有效状态时间戳频率 | 12.0 Hz |
| table 有效状态时间戳频率（含 1 s 观测缺口） | 10.43 Hz |
| 合成遮挡时间戳间隔 | 1000 ms |
| localhost mock RTT median / p95 / max | 1.432 / 2.380 / 2.627 ms |

这些 RTT 只覆盖同机 Python ZMQ 和 dry-run 对象池，不包含 Kit、USD 加载、渲染或 PhysX，
不是 OmniGibson 性能。

##### 2.4 Rerun 输入审计记录

结果目录：`debug/gates_synthetic_motion_rerun_test_20260804_v1/`。

- 记录 8 个初始代理和 147 条动态状态；
- `gates_synthetic_motion.rrd` 已通过 `rerun rrd verify`；
- Rerun 仍显示感知 OBB 代理，用于和 OmniGibson 的真实 Mesh 运动对照。

##### 2.5 真实 OmniGibson GUI / DatasetObject 动态闭环

已在本机真实启动 **OmniGibson 3.8 / Isaac Sim 5.1** 非 headless GUI，加载
`gates_bedroom` 结构空场景，并以 `dataset_required` 模式加入 8 个真实 B1K DatasetObject。
本次运行结果位于 `debug/gates_dataset_twin_gui_validation_20260804_v1/`：

- [Mesh 加载后截图](../debug/gates_dataset_twin_gui_validation_20260804_v1/omnigibson_after_mesh_spawn.png)
- [动态序列结束截图](../debug/gates_dataset_twin_gui_validation_20260804_v1/omnigibson_after_motion.png)
- [13 秒动态演示视频](../debug/gates_dataset_twin_gui_validation_20260804_v1/omnigibson_dynamic_demo.mp4)
- [在线同步运行报告](../debug/gates_dataset_twin_gui_validation_20260804_v1/live_twin/run_report.json)

视频编码为 H.264，分辨率 `1850×1016`、15 FPS、195 帧。实际命令和回读如下：

| 项目 | 实测结果 |
|---|---:|
| 初始 `ACTIVATE` | 8 |
| 动态输入状态 / 动态命令 | 147 / 147 |
| `UPDATE_POSE` / `MARK_LOST` | 146 / 1 |
| 总命令 / `APPLIED` ACK | 155 / 155 |
| `REJECTED` / `TIMEOUT` | 0 / 0 |
| `dataset_object` 回读 | 155 / 155 |
| 持续动态流 Kit RTT median / p95 / max | 25.984 / 31.431 / 78.464 ms |
| 持续动态流服务端处理 median / p95 / max | 18.635 / 22.776 / 67.997 ms |
| 首次 8 个资产创建 RTT median / p95 / max | 327.905 / 596.012 / 657.572 ms |
| 154 条带位姿命令的平移回读误差 p95 / max | `6.83e-8 / 1.21e-7 m` |
| 154 条带位姿命令的旋转回读误差 p95 / max | `3.56e-6 / 4.83e-6 deg` |

动态流统计排除了 8 个 DatasetObject 首次创建命令；本次服务器对每条命令都执行了
`--twin-render-after-command`。RTT 是本机 DREAM 客户端经 localhost ZMQ 到真实 Kit、更新 Mesh、
渲染并收到 ACK 的测量值。平移/旋转回读误差只衡量“发给仿真的位姿”和“仿真对象坐标系回读”
的一致性，**不是 FoundationPose 精度**。输入仍是带明确 synthetic 标识的 12 Hz 脚本轨迹，
所以这些结果也不是 G1 感知端到端延迟或真实刷新率结论。

`MARK_LOST` 时对象池把 `table_1` 标为 `lost` 并保持最后位姿；约 1 s 后新的跟踪状态恢复更新。
仿真端保持 Mesh 可见是权威数字孪生的预期策略，不把传感器瞬时遮挡误当作物体消失。

##### 2.6 真实 DatasetObject / PhysX 验收

已用 collision-enabled `table_1` DatasetObject 执行真实激活、位姿更新和回读，并用独立的
primitive probe 验证同一 OmniGibson 运行时中的 PhysX 重力、接触和防穿透。报告为
[PASS](../debug/gates_dataset_twin_physx_20260804_v1/report.json)：

| 项目 | 实测结果 |
|---|---:|
| OmniGibson runtime / Mesh 加载 | true / true |
| DatasetObject collision | true |
| DatasetObject 位姿同步回读误差 | `2.12e-8 m` |
| PhysX 步数 | 240 |
| probe 初始 / 最终高度 | 0.583650 / 0.050002 m |
| 重力落体 / 静止接触 / 未穿透 | true / true / true |
| 接触间隙 | `1.46e-6 m` |

这里的重力与接触结论针对 primitive probe；DatasetObject 本身在该检查中用于验证 Mesh、碰撞启用、
对象池同步和回读，不能把 probe 结果表述为 DatasetObject 自由落体结果。

##### 2.7 流畅渲染与 OmniGibson/Rerun 双窗口验收

针对“Kit 窗口长时间无响应”和“只能分别查看两个可视化端”的问题，已完成以下修改：

- Kit 主线程按固定频率持续 `render()`，不再只在对象命令到达时刷新 GUI；
- 位姿 ACK 不再强制包含一次完整渲染，Mesh 更新与 viewer 帧循环解耦；
- 主线程轮询从 10 ms 缩短到演示模式的 2 ms；
- 初始 8 个 DatasetObject 全部预加载后才开始 NVENC 录屏；
- 场景图文件扫描、状态队列排空、JSONL flush 和指标落盘使用独立频率；
- Rerun 接收 HWM 提升到 10000，避免多物体突发状态排队时丢包；
- 一键启动器自动打开并平铺 OmniGibson 与 Rerun，锁定室内展示相机并隐藏遮挡画面的 Fetch；
- 录制为整屏双窗口 1920×1080 H.264，而不是只录 OmniGibson 单窗口。

最终有效验收目录为 `debug/gates_dual_view_optimized_validation_20260804_v4/`：

- [OmniGibson/Rerun 双窗口动态视频](../debug/gates_dual_view_optimized_validation_20260804_v4/omnigibson_rerun_dual_view.mp4)
- [录制开始帧](../debug/gates_dual_view_optimized_validation_20260804_v4/frame_02s.png)
- [多物体运动中间帧](../debug/gates_dual_view_optimized_validation_20260804_v4/frame_18s.png)
- [往返阶段帧](../debug/gates_dual_view_optimized_validation_20260804_v4/frame_34s.png)
- [Kit viewer 实测报告](../debug/gates_dual_view_optimized_validation_20260804_v4/og_server/runtime_report.json)
- [在线同步实测报告](../debug/gates_dual_view_optimized_validation_20260804_v4/live_twin/run_report.json)

| 项目 | v4 实测结果 |
|---|---:|
| 视频 | 41.10 s，1920×1080，20 FPS，822 帧 |
| 合成状态 / 总命令 | 1577 / 1585 |
| `APPLIED` / `REJECTED` / `TIMEOUT` | 1585 / 0 / 0 |
| `dataset_object` 回读 | 1585 / 1585 |
| Kit 全运行期 viewer FPS | 27.35 |
| 8 个 Mesh 加载后 viewer FPS | 28.67 |
| 加载后 render median / p95 | 13.67 / 16.54 ms |
| 动态流 Kit RTT median / p95 / max | 2.549 / 16.489 / 46.386 ms |
| 动态流服务端处理 median / p95 / max | 1.238 / 1.905 / 6.647 ms |
| 首次 8 个资产创建 RTT median / p95 / max | 301.663 / 572.948 / 647.136 ms |

viewer FPS 和 RTT 是本机 RTX 4090、localhost、RaytracedLighting performance 配置下的真实
Kit/GUI 结果。录屏为 20 FPS，但 Kit 内部加载后帧循环实测约 28.67 FPS。首次资产创建仍然较慢，
所以启动器明确把它排除在录制阶段之外；该冷启动数字不能当作持续动态同步延迟。

#### 3. OmniGibson GUI 动态演示

以下命令都从仓库根目录运行：

```bash
cd /opt/DREAM
```

##### 3.1 终端 A：启动 Gates 空场景和 DatasetObject 对象池

操作者先审阅并显式接受 NVIDIA Omniverse EULA。确认接受后，使用进程级变量把该确认传给 Kit：

```bash
OMNI_KIT_ACCEPT_EULA=YES conda run -n isaacsim51 \
  python tools/simulated_omnigibson_zmq_server.py \
  --scene gates_bedroom \
  --robot-model fetch \
  --quick-load --local-only \
  --twin-port 4450 \
  --twin-asset-catalog configs/twin/gates_bedroom_dataset_assets.json \
  --twin-asset-mode dataset_required \
  --viewer-render-hz 30 \
  --main-loop-sleep-sec 0.002 \
  --viewer-performance-mode \
  --viewer-hide-robot \
  --viewer-camera-lock \
  --viewer-width 960 --viewer-height 540 \
  --viewer-camera-position 0.5 -1.5 2.2 \
  --viewer-camera-target 1.5 1.0 0.5 \
  --settle-steps 5 --render-steps 1 \
  --output-dir debug/gates_dataset_twin_gui_run_20260804/og_server
```

不要增加 `--headless`，否则没有 OmniGibson GUI。服务器就绪后应先看到只有结构的 Gates 房间。

若要让动态 Mesh 带有 kinematic PhysX 碰撞，再增加：

```text
--twin-dataset-collision
```

默认演示为 visual-only 权威镜像，避免合成位姿更新影响原场景物理状态。

##### 3.2 终端 B：加载冻结感知图并连接仿真

```bash
conda run -n dream python tools/run_live_scene_twin.py \
  --mapping-run-dir 'simulated experiments/gates_bedroom/gates_bedroom_ours_seed007_aaai27_frozen_v11_600cap_full_vlm/03_scene_graph' \
  --initial-scene-graph 'simulated experiments/gates_bedroom/gates_bedroom_ours_seed007_aaai27_frozen_v11_600cap_full_vlm/03_scene_graph/scene_graph.json' \
  --output-dir debug/gates_dataset_twin_gui_run_20260804/live_twin \
  --calibration configs/twin/gates_bedroom_sim_world_identity.synthetic.json \
  --allow-diagnostic-calibration \
  --sim-endpoint tcp://127.0.0.1:4450 \
  --sim-timeout-sec 120 \
  --state-subscribe-endpoint tcp://127.0.0.1:4463 \
  --poll-sec 0.005 \
  --snapshot-poll-sec 0.5 \
  --metrics-write-sec 0.5 \
  --log-flush-sec 0.1 \
  --state-receive-hwm 10000 \
  --max-state-messages-per-tick 64 \
  --rerun-mode spawn
```

这里允许 diagnostic identity 仅因为输入来自同一个 Gates 仿真世界。该矩阵严禁用于 G1 实机。
约 0.35 s 间隔加入 Mesh 后，OmniGibson 中应出现 8 个真实 B1K 家具，不应出现彩色方框。

##### 3.3 终端 C：发布移动和遮挡序列

```bash
conda run -n dream python tools/publish_gates_synthetic_twin_motion.py \
  --bind-endpoint tcp://127.0.0.1:4463 \
  --subscriber-warmup-sec 1 \
  --time-scale 1 \
  --output-jsonl debug/gates_dataset_twin_gui_run_20260804/synthetic_states.jsonl
```

期望现象：四个粗粒度对象沿不同多段轨迹移动和旋转；咖啡桌中途保持最后位姿约 1.2 s 后恢复。
一次完整时间轴为 36 s。要重新演示，应同时重启终端 A、B，避免旧对象槽位和状态序号与新序列冲突。

##### 3.4 推荐：一条指令同时显示并可选录制

该入口会管理 Rerun、OmniGibson、live twin 和 publisher 四个进程；等待 8 个 Mesh 预加载完成后，
自动平铺双窗口，再启动录制和长运动序列。输出目录默认带当前时间，不覆盖已有结果。

```bash
OMNI_KIT_ACCEPT_EULA=YES conda run -n dream \
  python tools/run_gates_twin_dual_view_demo.py \
  --record-video --keep-open
```

不需要录屏时删除 `--record-video`；不希望演示结束后保留窗口时删除 `--keep-open`。
若降低 GPU 占用，可增加 `--viewer-render-hz 20 --record-framerate 15`。

#### 4. 验收方法

##### 4.1 自动化测试

```bash
conda run -n dream python -m unittest discover \
  -s tests -p 'test_twin*.py' -v
```

通过条件：退出码 0，显示 `Ran 43 tests` 和 `OK`。

##### 4.2 GUI 运行后的 Mesh ACK

停止终端 B 后检查：

```bash
wc -l debug/gates_dataset_twin_gui_run_20260804/live_twin/acks.jsonl

rg -c '"representation":"dataset_object"' \
  debug/gates_dataset_twin_gui_run_20260804/live_twin/acks.jsonl

rg '"status":"REJECTED"|"status":"TIMEOUT"' \
  debug/gates_dataset_twin_gui_run_20260804/live_twin/acks.jsonl
```

当前长序列完整运行的期望值是 1585 条 ACK 和 1585 条 `dataset_object` 读回；最后一条
`rg` 不应有输出。历史短序列目录仍是 155 条。首次 DatasetObject 加载速度取决于本机
Kit/资产缓存，因此命令数量不是性能指标。

检查最终报告：

```bash
sed -n '1,240p' \
  debug/gates_dataset_twin_gui_run_20260804/live_twin/run_report.json
```

通过条件：

- `simulator_connected=true`；
- `mesh_status=omnigibson_dataset_object_readback`；
- `simulator_readback_representations.dataset_object=1585`；
- `command_rejected=0`。

##### 4.3 独立 Mesh/PhysX 验收

操作者接受 EULA 后运行：

```bash
OMNI_KIT_ACCEPT_EULA=YES conda run -n isaacsim51 \
  python tools/validate_omnigibson_twin_physx.py \
  --headless \
  --asset-catalog configs/twin/gates_bedroom_dataset_assets.json \
  --dataset-object-id table_1 \
  --dataset-collision \
  --physics-steps 240 \
  --output debug/gates_dataset_twin_physx_20260804_v1/report.json
```

通过条件：退出码 0、`status=PASS`、`mesh_loaded=true`、`twin_sync.passed=true`，并且
`physics.fell_under_gravity/resting_contact/not_tunneled` 均为 `true`。

##### 4.4 Rerun 诊断记录

```bash
conda run -n dream rerun rrd verify \
  debug/gates_synthetic_motion_rerun_test_20260804_v1/gates_synthetic_motion.rrd

conda run -n dream rerun \
  debug/gates_synthetic_motion_rerun_test_20260804_v1/gates_synthetic_motion.rrd
```

Rerun 中选择对象状态时间轴，可以核对 `table_1` 和 `sofa_1` 的输入轨迹及遮挡状态。
该视图不是最终 Mesh 展示。

#### 5. 当前边界与后续实机验收项

本批次已经完成真实 OmniGibson GUI、真实 B1K DatasetObject 动态更新、Kit ACK 回读以及
独立 PhysX 验收；Rerun 不再是唯一可视化端。以下项目仍未产生真实实机结论：

- G1 现场外参标定得到的真实 `T_sim_map`；
- FoundationPose 对真实物体的 6D 位姿精度、刷新率和端到端延迟；
- 实机遮挡后的恢复时间；
- G1 抓取触发的真实 ATTACH/DETACH 以及 OmniGibson 末端跟随；
- 新实物的 Hunyuan3D Mesh、碰撞体、尺度校正与 FoundationPose registration 资产。

因此当前可验收的是“合成标准位姿流 → DREAM 对象池 → 真实 OmniGibson DatasetObject 动态更新
→ Kit 回读”和“同运行时 PhysX probe”。不能把 15 Hz 合成时间戳、1.2 s 脚本遮挡或仿真回读误差
写成真实 G1/FoundationPose 性能。下一阶段接入真实感知时无需改动 ZMQ/对象池协议，只需替换
`ObjectTwinState` 来源、导入实测 `T_sim_map`，并为细粒度实物补齐 registration Mesh/USD。


---

## 来源：FoundationPose 同外观三瓶无身份提示数字孪生验收

> 原文件：`FoundationPose同外观三瓶无身份提示数字孪生验收_20260804.md`


日期：2026-08-04  
验收运行：`debug/foundationpose_identical_triple_view_demo_20260804_v2`

#### 1. 本次完成范围

本次实现并实测了三个外观完全相同的临时瓶状物体从 OmniGibson RGB-D 输入，到真实 NVlabs FoundationPose 运行时，再到 Rerun 和独立 OmniGibson 数字孪生场景的在线闭环。

三个源物体使用同一套几何、颜色、语义类别和注册 Mesh。RGB-D 传输不包含源物体 ID、活动物体 ID、实例掩码或物体位姿。隐藏真值单独记录，只由运行结束后的离线评测器读取。

这仍是 OmniGibson 合成 RGB-D 和临时度量代理资产上的验证，不是 G1 实机测量，也不是生产部署结果。

#### 2. 数据链路与身份保持方法

```text
OmniGibson 源场景
  ├─ 4490: RGB + metric depth + K + T_world_camera（无 ID/掩码/物体位姿）
  │          ↓
  │   深度高于已标定桌面的连通域提议
  │          ↓
  │   3 个共享同一 Mesh 的 FoundationPose 跟踪器
  │          ↓
  │   预测 6D 位姿 ↔ 无标签深度连通域的 Hungarian 关联
  │          ↓ 4492
  │       ┌───────────────┴────────────────┐
  │       ↓                                ↓
  │   Rerun 同色估计框             独立 OmniGibson 对象池
  │                                        ↓ 4493 ACK
  └─ 4491: 隔离真值日志/端口 ──────→ 运行后离线评测器
```

首次出现三个连通域时，只按世界坐标 X 从左到右建立 `bottle_track_001..003`，之后使用三个独立跟踪器的上一时刻位姿维持时间连续性，并用 Hungarian 关联检查其对应的无标签深度连通域。服务不知道 `truth_instance_a..c`，也没有真值订阅参数。

离线评测在首个完整估计帧只锁定一次“track ID → truth ID”映射。后续误差和 ID switch 均使用这份固定映射，不逐帧重新匹配来美化结果。

#### 3. 反作弊审计证据

本轮运行报告给出：

- 三个源实例：同几何、同颜色、同语义类别，均为 `true`；
- RGB-D 帧包含对象 ID、实例掩码、对象位姿，均为 `false`；
- FoundationPose 服务实际观察到的禁用字段为空列表；
- 服务健康信息：`object_identity_input=false`、`instance_mask_input=false`、`ground_truth_input=false`；
- 每条估计：`object_identity_received_from_source=false`、`instance_mask_received_from_source=false`、`ground_truth_consumed=false`；
- 独立 OmniGibson twin：`ground_truth_consumed=false`；
- 1815 个估计中，与真值矩阵逐元素完全相等的数量为 0；
- 综合 `identity_oracle_audit_passed=true`。

源仿真器确实通过脚本改变瓶子位姿，这是为了生成可控的 RGB-D 运动刺激和隔离真值。该位姿不会发送给 FoundationPose、Rerun 或 twin；右侧 twin 只应用 4492 上的估计结果。

#### 4. 本轮实测结果

输入与处理：

| 项目 | 实测值 |
|---|---:|
| 源 RGB-D 帧 | 630 |
| 源采集频率中位数 | 10.010 Hz |
| FoundationPose 已处理帧 | 605 |
| 每个 track 输出数 | 605 |
| 总估计数 | 1815 |
| 过期输入主动丢弃 | 25 帧 |
| 每 track 源帧覆盖率 | 96.03% |
| 失败处理帧 | 0 |
| 深度提议少于 3 个 | 4 帧 |
| 重新初始化 | 0 次 |
| twin 应用/拒绝 | 1815 / 0 |
| Rerun 可视化估计 | 1815 |

身份：

| 项目 | 实测值 |
|---|---:|
| 固定身份映射后的关联事件 | 1815 |
| 固定映射不一致 | 0 |
| ID mismatch rate | 0.0% |
| 映射变化事件 | 0 |

位姿误差：

| 指标 | 中位数 | P95 | 最大值 |
|---|---:|---:|---:|
| 平移误差 | 1.045 mm | 25.060 mm | 49.598 mm |
| 旋转误差 | 3.209° | 15.045° | 65.214° |
| ADD | 2.618 mm | 27.571 mm | 46.112 mm |
| ADD-S | 1.701 mm | 18.135 mm | 30.235 mm |

实时性：

| 指标 | 中位数 | P95 | 最大值 |
|---|---:|---:|---:|
| 深度实例提议 | 13.229 ms | 16.609 ms | 21.653 ms |
| FoundationPose 单对象跟踪 | 18.461 ms | 28.035 ms | 70.229 ms |
| 传感器到估计 | 71.808 ms | 105.307 ms | 2664.487 ms |
| 估计到 twin 应用 | 16.667 ms | 27.770 ms | 37.446 ms |
| 传感器到 twin 应用 | 92.472 ms | 125.192 ms | 2692.660 ms |
| 每 track 有效更新率 | 9.620 Hz | — | — |
| OmniGibson viewer 实际 FPS | 19.848 FPS | — | — |
| OmniGibson render | 7.622 ms | 11.584 ms | 496.682 ms |

约 2.66 秒的端到端最大值来自首次三对象注册的启动长尾。三个注册分别为 778.302、795.923、1015.522 ms；稳态中位数和 P95 如表所示。

#### 5. 视频验收

视频：

`debug/foundationpose_identical_triple_view_demo_20260804_v2/foundationpose_identical_omnigibson_rerun_triple_view.mp4`

视频属性实测：

- H.264，1920×1080；
- 20 FPS，1286 帧；
- 64.3 秒；
- 4,667,659 bytes；
- 抽检第 3、18、34、50、62 秒帧的 SHA-256 均不同；
- 人工抽检可见三个窗口同步：左侧 RGB/深度源、中间 Rerun 估计、右侧 OmniGibson 估计驱动对象。

第一次完整运行 `..._v1` 的计算结果有效，但录到的是已存在的 GNOME 锁屏画面，因此未作为视频验收结果。启动器已增加当前用户活动图形会话解锁，并保留空闲抑制器；`v2` 为有效视频。

#### 6. 验收指令

在 `/opt/DREAM` 执行。

##### 6.1 单元测试

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 conda run -n isaacsim51 \
  pytest -q \
  tests/test_twin_identical_pose_validation.py \
  tests/test_twin_pose_validation_demo.py
```

预期：`9 passed`。

##### 6.2 检查已完成运行的综合报告

```bash
python -m json.tool \
  debug/foundationpose_identical_triple_view_demo_20260804_v2/evaluation.json

python -m json.tool \
  debug/foundationpose_identical_triple_view_demo_20260804_v2/triple_view_report.json
```

重点检查：

- `identity_oracle_audit_passed` 为 `true`；
- `identity_switch_audit.assignment_mismatches` 为 `0`；
- `matched_estimates=1815`、`unmatched_estimates=0`；
- `acknowledged_estimates=1815`、`missing_acknowledgements=0`；
- `video_exists=true`。

##### 6.3 检查视频编码信息并播放

```bash
ffprobe -v error \
  -show_entries format=duration,size,bit_rate:stream=codec_name,avg_frame_rate,nb_frames,width,height \
  -of json \
  debug/foundationpose_identical_triple_view_demo_20260804_v2/foundationpose_identical_omnigibson_rerun_triple_view.mp4

xdg-open \
  debug/foundationpose_identical_triple_view_demo_20260804_v2/foundationpose_identical_omnigibson_rerun_triple_view.mp4
```

##### 6.4 完整复现实验

用户已经接受 NVIDIA Omniverse EULA 后执行：

```bash
OMNI_KIT_ACCEPT_EULA=YES conda run -n dream python \
  tools/run_foundationpose_identical_triple_view_demo.py \
  --rate-hz 10 \
  --pre-sequence-hold-sec 12 \
  --viewer-render-hz 20 \
  --record-framerate 20
```

启动器默认创建带时间戳的新目录，不覆盖已有运行。短测可添加：

```bash
--max-source-frames 40 --rate-hz 5 --no-record-video --no-arrange-windows
```

#### 7. 主要实现文件

- `src/dream/twin/identical_pose_validation_demo.py`：同外观资产、无身份 RGB-D 协议、深度实例提议、初始 ID 和 Hungarian 关联；
- `tools/run_identical_bottle_rgbd_source.py`：独立 RGB-D 源与隔离真值；
- `tools/run_foundationpose_identical_multiobject_service.py`：三个真实 FoundationPose 跟踪器；
- `tools/run_identical_bottle_rerun.py`：Rerun 同色 track 可视化；
- `tools/run_identical_bottle_omnigibson_twin.py`：估计驱动的独立 OmniGibson 对象池；
- `tools/evaluate_foundationpose_identical_run.py`：固定映射的 ID、位姿、延迟及反作弊评测；
- `tools/run_foundationpose_identical_triple_view_demo.py`：三窗口启动、排布、录制与综合报告；
- `tests/test_twin_identical_pose_validation.py`：协议、同外观配置、无标签深度提议和关联测试。

#### 8. 已知边界

1. 当前使用临时非对称度量代理瓶，不是最终可乐 Mesh/USD；最终资产替换时三个实例必须继续引用同一 Mesh 和相同外观材质。
2. 当前实例发现依赖已标定桌面平面、已知物体数量和相机外参，不是开放世界检测器。
3. 四个已处理帧只得到两个深度连通域；FoundationPose 依靠时间连续性继续跟踪，但这不能等同于已经完成严格的长时完全遮挡恢复。
4. 对完全相同且无可辨纹理的物体，如果长时间完全遮挡后发生交叉/交换，仅凭单目 RGB-D 在信息论上可能无法保持物理身份。生产方案需结合机器人抓取 ATTACH 约束、多相机、交互轨迹或可辨识标签/纹理。
5. 本轮 ID switch 为 0 只对本次“每次一个瓶子运动、无身份交叉”的受控轨迹成立，不能外推为所有遮挡和交互场景的结果。


---

## 来源：FoundationPose 仿真 RGB-D 三窗口对象级数字孪生验收

> 原文件：`FoundationPose仿真RGBD三窗口对象级数字孪生验收_20260804.md`


日期：2026-08-04  
主验收运行：`foundationpose_triple_view_demo_20260804_202955`

#### 1. 验收结论

本次已打通以下在线闭环：

```text
OmniGibson 源场景
  ├─ RGB + metric depth + 活动物体语义掩码 ─→ FoundationPose
  │                                            ├─ 6D 估计 ─→ Rerun 立方体
  │                                            └─ 6D 估计 ─→ 独立 OmniGibson 孪生物体
  └─ 隐藏仿真真值 ─────────────────────────────────────────→ 离线评测器
```

源场景包含一张桌子和三个临时非对称瓶状物体，固定 RGB-D 相机约向下 30°观察桌面。红、绿、蓝三个瓶子按顺序运动，每次只移动一个，均包含抬升、大范围平移和多轴翻转，运动完成后回到桌面，再切换到下一个物体。

主运行共采集 590 帧 RGB-D，FoundationPose 输出 571 个有效估计，19 帧在三个物体首次注册的阻塞期间被“只保留最新帧”策略主动丢弃；571 个估计全部进入 Rerun，并全部被独立 OmniGibson 孪生应用，拒绝数为 0，推理异常数为 0。

#### 2. 能证明什么、不能证明什么

本次能证明：

- 官方 NVlabs FoundationPose 研究代码确实对 OmniGibson 渲染的 RGB-D 做了 `register` / `track_one` 推理，不是把仿真真值伪装成估计值。
- Rerun 和右侧 OmniGibson 仅订阅 FoundationPose 的估计流；二者都没有隐藏真值输入。
- 三个物体能依次完成较大平移、抬升和翻转，两个下游视图随估计结果实时变化。
- 在本机 RTX 4090、本次 640×480 合成 RGB-D、精确匹配临时 CAD 代理和 oracle 语义掩码条件下，可以实测精度、速率和端到端延迟。

本次不能证明：

- 不能证明真实 G1、真实 D435i 或真实可乐瓶上的精度与性能。
- oracle 语义掩码意味着本次只验 6D 位姿，不验检测、分割或实例关联。
- 临时瓶体 mesh 与渲染几何精确匹配；真实扫描 mesh 的尺度误差、材质差异和 CAD 不一致尚未覆盖。
- 相机外参和 `world_T_camera` 来自仿真真值，未覆盖真实 `T_sim_map` 标定误差。
- 右侧物体采用估计位姿直接驱动的 visual-only 代理，本次不等同于接触、碰撞或抓取过程的 PhysX 动力学验收。
- FoundationPose 大翻转时的尾部旋转误差较大，本次结果不支持“已达到生产精度”的结论。

#### 3. 主运行实测结果

所有数字来自主运行目录中的 JSONL 和报告文件，不是方案目标值。

| 指标 | 实测值 |
|---|---:|
| 源 RGB-D 帧 | 590 |
| 有效 6D 估计 / 主动丢弃 / 推理异常 | 571 / 19 / 0 |
| OmniGibson 应用 / 拒绝 | 571 / 0 |
| 红 / 绿 / 蓝有效更新率 | 9.71 / 9.56 / 9.79 Hz |
| 跟踪推理耗时，中位 / p95 / 最大 | 20.93 / 34.07 / 79.14 ms |
| 首次注册耗时，中位 / 最大 | 797.45 / 1043.77 ms |
| 传感器到估计，中位 / p95 | 30.58 / 48.92 ms |
| 估计完成到孪生应用，中位 / p95 | 9.97 / 14.53 ms |
| 传感器到孪生应用，中位 / p95 | 42.61 / 58.94 ms |
| 平移误差，中位 / p95 / 最大 | 9.53 / 36.65 / 49.16 mm |
| 旋转误差，中位 / p95 / 最大 | 5.59 / 47.73 / 60.81° |
| ADD，中位 / p95 | 11.14 / 38.21 mm |
| ADD-S，中位 / p95 | 7.03 / 24.13 mm |
| 右侧 OmniGibson 查看器实测帧率 | 19.87 FPS（配置 20 FPS） |
| 右侧渲染耗时，中位 / p95 / 最大 | 7.19 / 10.83 / 433.73 ms |

说明：三个首次注册帧约需 0.8–1.04 秒，因此端到端最大延迟约 1.18 秒；正常跟踪阶段应看中位与 p95，而不能用注册最大值代表稳态延迟。相反，旋转误差 p95 47.73° 是快速、大角度翻转下真实出现的尾部误差，不能省略。

#### 4. 视频与证据文件

推荐验收视频：

```text
/opt/DREAM/debug/foundationpose_triple_view_demo_20260804_202955/foundationpose_omnigibson_rerun_triple_view_FINAL.mp4
```

视频参数：H.264、1920×1080、20 FPS、57.2 秒、1144 帧、4,318,494 bytes。  
SHA-256：`30190006bb6438af777609eef255ffcb2ba92c5bc232d41eac9dfe22d80e2a9e`

建议重点查看：

- 约 4 秒：三瓶静止、红瓶初始化，三窗口坐标关系是否一致。
- 约 16 秒：红瓶大幅抬升与翻转。
- 约 32 秒：绿瓶运动，红瓶已回到桌面。
- 约 48 秒：蓝瓶运动，红/绿瓶保持静止。
- 约 56 秒：三个瓶子全部回到桌面，三窗口最终状态一致。

主要机器可读证据：

- `acceptance_manifest.json`：视频哈希、计数、关键实测值和真实性边界。
- `evaluation.json`：逐帧真值匹配后的汇总精度和延迟。
- `source/ground_truth.jsonl`：独立隐藏真值，仅供离线评测。
- `pose/estimates.jsonl`：FoundationPose 估计流。
- `pose/errors.jsonl`：本次为空，表示推理异常为 0。
- `twin/acks.jsonl`：独立 OmniGibson 的每帧应用 ACK。
- `source/source_report.json`、`pose/service_report.json`、`twin/twin_report.json`、`rerun/rerun_report.json`：各进程实测报告。

#### 5. 实现内容

- `src/dream/twin/pose_validation_demo.py`：相机坐标、桌面与瓶体定义、非对称临时 mesh、顺序 6D 轨迹、RGB-D ZMQ 编解码。
- `tools/run_pose_validation_rgbd_source.py`：隔离 OmniGibson 源场景、RGB/metric-depth/semantic-mask 采集、隐藏真值输出和源窗口。
- `tools/run_foundationpose_rgbd_validation_service.py`：官方 FoundationPose 注册与跟踪、相机系到世界系变换、估计状态发布及推理计时。
- `tools/run_pose_validation_rerun.py`：仅根据估计状态显示有方向的立方体和推理/链路延迟曲线。
- `tools/run_pose_validation_omnigibson_twin.py`：仅根据估计状态更新独立 OmniGibson 瓶体并回传 ACK。
- `tools/evaluate_foundationpose_sim_twin_run.py`：隐藏真值离线匹配，计算平移、旋转、ADD、ADD-S、更新率和端到端延迟。
- `tools/run_foundationpose_twin_triple_view_demo.py`：环境健康检查、双 OmniGibson appdata 隔离、进程编排、窗口平铺、锁屏抑制、NVENC 录屏、退出清理和离线评测。
- `tools/prepare_foundationpose_sim_validation_assets.py`：生成本次临时公制 OBJ 注册 mesh。
- `tests/test_twin_pose_validation_demo.py`：相机、运动互斥、mesh 非对称性和 RGB-D 传输测试。

#### 6. 一键复现

前提：操作者已经阅读并接受 NVIDIA Omniverse EULA；桌面会话处于未锁定状态，`DISPLAY` 可用；本机已有 `dream`、`foundationpose` 和 `isaacsim51` 三个 Conda 环境。

```bash
cd /opt/DREAM
conda activate dream
OMNI_KIT_ACCEPT_EULA=YES python tools/run_foundationpose_twin_triple_view_demo.py \
  --startup-timeout-sec 300 \
  --viewer-render-hz 20
```

脚本会创建新的 `debug/foundationpose_triple_view_demo_YYYYMMDD_HHMMSS`，不会复用非空目录。默认使用 4470–4474 和 9879 端口；如果被占用，应先关闭旧进程或使用 `--base-port` / `--rerun-port` 改端口。

只跑算法与双消费者、不录桌面视频时：

```bash
OMNI_KIT_ACCEPT_EULA=YES python tools/run_foundationpose_twin_triple_view_demo.py \
  --no-record-video \
  --no-arrange-windows \
  --viewer-render-hz 20
```

#### 7. 验收指令

检查 FoundationPose 环境和权重：

```bash
CUDA_HOME=/usr/local/cuda-12.1 \
LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:${LD_LIBRARY_PATH:-} \
conda run --no-capture-output -n foundationpose \
  python /home/dream/.cache/dream_pose_validation/FoundationPose/check_env.py
```

运行 twin 回归测试：

```bash
cd /opt/DREAM
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
conda run -n isaacsim51 python -m pytest -q tests/test_twin*.py
```

本次结果：`47 passed in 0.54s`。

检查主运行数据完整性：

```bash
RUN=/opt/DREAM/debug/foundationpose_triple_view_demo_20260804_202955
wc -l "$RUN/source/ground_truth.jsonl" \
      "$RUN/pose/estimates.jsonl" \
      "$RUN/pose/errors.jsonl" \
      "$RUN/twin/acks.jsonl"
python -m json.tool "$RUN/evaluation.json"
python -m json.tool "$RUN/acceptance_manifest.json"
sha256sum "$RUN/foundationpose_omnigibson_rerun_triple_view_FINAL.mp4"
ffprobe -v error -show_entries format=duration,size:stream=codec_name,width,height,avg_frame_rate,nb_frames \
  -of json "$RUN/foundationpose_omnigibson_rerun_triple_view_FINAL.mp4"
```

预期计数依次为 590、571、0、571；视频 SHA-256 应为本文第 4 节给出的值。

播放视频：

```bash
ffplay -autoexit \
  /opt/DREAM/debug/foundationpose_triple_view_demo_20260804_202955/foundationpose_omnigibson_rerun_triple_view_FINAL.mp4
```

#### 8. 后续建议

下一阶段不应继续美化代理，而应替换三项理想条件并逐项复测：

1. 用正式可乐瓶 mesh、真实尺度和纹理替换精确匹配的临时代理。
2. 用真实检测/分割掩码替换 oracle 语义掩码，并加入实例关联失败统计。
3. 接入 G1 RGB-D 和实测 `T_sim_map`，在遮挡、运动模糊、镜面材质和重定位后重新统计精度、丢帧率与端到端延迟。

快速翻转的旋转尾部误差是当前首要算法问题。可优先尝试更高跟踪迭代数、运动速度门控、失败检测后重注册、时序滤波，以及真实瓶体非对称纹理/几何特征；每项改动都应沿用本验收脚本重新实测，不能把预期改善写成结果。
