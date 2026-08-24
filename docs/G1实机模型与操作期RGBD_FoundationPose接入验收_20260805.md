# G1 实机模型、操作期 RGB-D 与 FoundationPose 接入验收（2026-08-05）

## 1. 结论与口径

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

## 2. G1 模型与状态映射

### 2.1 模型来源

- 官方集成仓库 commit：`e30c25b1dffdf92ada1d6c8c1fe9a47bdde0fecc`
- 官方资产仓库 commit：`394cf2448f8a9ed815c77c701a761f3d1ff1c8fb`
- USD：`g1_29dof_with_dex3_rev_1_0.usd`
- USD SHA256：`01677e6ab1d321e72533dc42393500c17655584d7f272b328857ab5080ef7c98`
- 资产仓库声明许可证：Apache-2.0
- 本地清单：`configs/twin/g1_29dof_dex3_official.json`

`deploy/fetch_unitree_g1_dex3_usd.sh` 只写入专用 cache，固定 commit 和 SHA256，解压使用 `unzip -n`，不会覆盖已有资产。

### 2.2 状态来源与映射

- 身体：Unitree SDK2 `rt/lowstate` 的前 29 个电机状态；唯一数组到名称的映射位于 `src/dream/twin/g1_state.py`。
- 根节点：`/dog_odom` 的完整位置和四元数经 `tools/g1_odom_udp_sender.py` 转发。诊断运行允许显示 `odom_T_root`；surveyed `sim_T_map` 接受 map-frame root，或通过显式、已验证的 `map_T_odom` 转换 odom-frame root。两者都没有时会拒绝而不是直接相乘。
- 腰部：`waist_yaw/roll/pitch_joint`。
- 左右臂：肩 3 + 肘 1 + 腕 3，各 7 DOF。
- Dex3：左右各 7 个电机；同时监听 direct 与 `lf` 两种固件 topic。只有收到新鲜样本才写入仿真。
- FK：仿真 articulation 更新后读取 `left_hand_palm_link` 和 `right_hand_palm_link` 的世界位姿，并携带原始 `state_seq` 发布。

镜像使用关节名解析 USD 索引。官方 USD 的 DOF 顺序与 Unitree 29 电机数组顺序不同，因此禁止按相同下标直接写入。

这是状态镜像，不是机器人控制器或 PhysX 驱动跟踪实验。报告中的关节 readback 为 0，表示一次 kinematic set 后按同一 articulation 读回一致，不能解释为真实执行器误差为 0。

## 3. RGB-D、关键帧与 FoundationPose

### 3.1 共存策略

G1 相机物理采集使用 RGB/Depth `640x480 @ 15 Hz`，操作帧输出为 `640x360 @ 10 Hz`：

- mapping keyframe 继续发布到 `/g1_relay_operation/color/image_raw`、`depth/image_rect_raw` 和 `color/camera_info`；
- 操作帧发布到 `/g1_operation/...`；
- 同一个压缩包通过本机 ZMQ fanout 送 FoundationPose，避免 WiFi 上再复制一份原始 RGB-D；
- `start/stop/status/shutdown` 控制的是相机 relay 进程和有时限的操作流，不发布 G1 运动命令；
- 操作流默认 120 秒安全超时，验收脚本结束后会关闭远端 sender 和相机节点。

当前 D435i 实际连接是 USB 2.1。此前 1280x720 源只能得到约 7.49 Hz，因此 10 Hz 模式显式选择相机支持的 `640x480x15` 物理 profile，再同步缩放到 640x360；没有把重复帧伪装成 10 Hz。

### 3.2 RGB 与机器人位姿时间对齐

初版使用“发送时最新 odom”，图像管线本身存在约 0.1 秒滞后，导致多数帧未通过 100 ms 门禁。现在 G1 端缓存 `/dog_odom`，按每一帧 RGB 的 ROS 时间戳选取最近样本。

修复后 30 帧实测：

| 指标 | 实测 |
|---|---:|
| 通过同步门禁 | 30 / 30 |
| RGB-odom 时间差 median | 0.249 ms |
| RGB-odom 时间差 P95 | 0.491 ms |
| RGB-odom 时间差 max | 0.871 ms |

### 3.3 FoundationPose 输入与输出

`tools/run_g1_foundationpose_operation_service.py` 在无 `TARGET_CONFIG` 时只做真实传输与解码计时；提供目标配置后加载 NVlabs FoundationPose 研究运行时并执行一次 `register`、随后逐帧 `track_one`。输入只包含：

- 对齐后的 RGB；
- 毫米深度转米；
- 随 resize 同步缩放的相机内参 K；
- 用户提供的米制 registration Mesh；
- 对应这个物理实例的首帧二值 mask，或仅用于诊断的手工 ROI。

输出 `dream/foundationpose-g1-estimate/v1` 明确包含 `camera_T_object`、运行时、初始化来源和 `ground_truth_consumed=false`。若同时存在时间同步的底座位姿与明确批准的 `base_T_camera`，还输出 `reference_T_camera/reference_T_object`。只有输入参考帧 ID **严格等于** `map` 时才额外发布 `map_T_camera/map_T_object`；`odom` 不会被改名成 `map`。

当前候选外参 `status=offline_validated_candidate_not_applied`、`physically_validated_complete_6dof=false`，默认会被拒绝。只有诊断运行可显式设置 `ALLOW_UNVALIDATED_CAMERA_EXTRINSIC=1`。

## 4. 实测结果

### 4.1 单元与回归

```text
PYTHONPATH=src conda run -n isaacsim51 python -m pytest -q tests/test_twin*.py
60 passed
```

覆盖 G1 状态 schema、29DOF/Dex3 名称映射、外参门禁、刚体变换、缺失根位姿拒绝以及既有对象孪生测试。

### 4.2 实机 G1 -> OmniGibson -> FK -> Rerun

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

### 4.3 实机操作期 RGB-D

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

## 5. 验收指令

以下命令均在 `/opt/DREAM` 执行。

### 5.1 获取并校验官方 G1 USD

```bash
bash deploy/fetch_unitree_g1_dex3_usd.sh
```

验收：输出路径、SHA256 和声明许可证应与第 2.1 节一致。

### 5.2 单元回归

```bash
PYTHONPATH=src conda run -n isaacsim51 \
  python -m pytest -q tests/test_twin*.py
```

### 5.3 同时打开 OmniGibson 和 Rerun，显示真实 G1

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

### 5.4 一键验收 640x360 @ 10 Hz 实机操作流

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

### 5.5 后续提供 Mesh 和 mask 后运行真实 FoundationPose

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

## 6. 本批次修改文件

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

## 7. 仍需完成

1. 用户提供对象 registration Mesh、仿真 USD 和实例首帧 mask 后，完成 G1 实物 FoundationPose 推理、精度和遮挡恢复实测。
2. 对 G1 头部相机完成可观测的 6DOF 外参标定；当前地面法只能约束 roll/pitch/z，不能观测 yaw/x/y。
3. 现场测量正式 `T_sim_map`，把 `odom`/定位地图与目标 OmniGibson 场景对齐。
4. 恢复或确认 Dex3 state topic 发布；之后复测左右各 7 个手指关节。当前不能宣称夹爪实机同步完成。
5. 校准两机时钟后再报告真正的网络单向延迟和采样到孪生端到端延迟。
