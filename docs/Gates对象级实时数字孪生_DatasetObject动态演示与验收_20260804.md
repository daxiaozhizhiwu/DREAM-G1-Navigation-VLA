# Gates 对象级实时数字孪生：DatasetObject 动态演示与验收

**日期：** 2026-08-04  
**场景：** `gates_bedroom`  
**运行架构：** DREAM/PBD-AG → ObjectTwinState → ZMQ 对象池 → OmniGibson 3.8 / Isaac Sim 5.1  
**显示口径：** OmniGibson 是最终仿真展示端；Rerun 是可选的感知输入和协议审计视图。

## 1. 本批次完成内容

### 1.1 Gates 结构空场景

`tools/simulated_omnigibson_zmq_server.py --quick-load` 只加载
OmniGibson 的结构类别，保留 Gates 的墙、地板、天花板和门窗，不加载原场景家具与小物体。
无需复制或删除原始 USD，也不会修改冻结实验。

### 1.2 真实 B1K Mesh 在线对象池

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

### 1.3 冻结 Gates 实验作为初始感知结果

`tools/run_live_scene_twin.py` 新增 `--initial-scene-graph`，可以先加载一次冻结的、非脚本化
PBD 场景图，再继续监听实时 mapping run。`--bootstrap-spawn-interval-sec` 可让 8 个对象依次出现，
直观看到“空房间 → 感知到家具 → Mesh 加入仿真”的过程。

### 1.4 合成粗粒度动态感知流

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

### 1.5 Mesh/PhysX 验收入口

`tools/validate_omnigibson_twin_physx.py` 新增 DatasetObject 模式：真实启动 OmniGibson 后，
加载 Gates Mesh、执行在线位姿更新和读回，同时保留重力落体、接触间隙和穿透检查。
程序不会代表操作者接受 NVIDIA EULA。2026-08-04 操作者已在对话中明确确认接受，
因此本批次随后使用仅对启动进程生效的 `OMNI_KIT_ACCEPT_EULA=YES` 完成了实际运行。

## 2. 已执行验证

### 2.1 单元测试

```text
Ran 43 tests
OK
```

包括新增的资产目录解析、严格缺资产失败、`object_T_asset` 转换、DatasetObject adapter
读回和双对象移动/遮挡序列测试。DatasetObject adapter 单测使用无 Kit 的测试替身，不是实际渲染结果。

### 2.2 本机资产存在性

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

### 2.3 localhost 进程级闭环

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

### 2.4 Rerun 输入审计记录

结果目录：`debug/gates_synthetic_motion_rerun_test_20260804_v1/`。

- 记录 8 个初始代理和 147 条动态状态；
- `gates_synthetic_motion.rrd` 已通过 `rerun rrd verify`；
- Rerun 仍显示感知 OBB 代理，用于和 OmniGibson 的真实 Mesh 运动对照。

### 2.5 真实 OmniGibson GUI / DatasetObject 动态闭环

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

### 2.6 真实 DatasetObject / PhysX 验收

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

### 2.7 流畅渲染与 OmniGibson/Rerun 双窗口验收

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

## 3. OmniGibson GUI 动态演示

以下命令都从仓库根目录运行：

```bash
cd /opt/DREAM
```

### 3.1 终端 A：启动 Gates 空场景和 DatasetObject 对象池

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

### 3.2 终端 B：加载冻结感知图并连接仿真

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

### 3.3 终端 C：发布移动和遮挡序列

```bash
conda run -n dream python tools/publish_gates_synthetic_twin_motion.py \
  --bind-endpoint tcp://127.0.0.1:4463 \
  --subscriber-warmup-sec 1 \
  --time-scale 1 \
  --output-jsonl debug/gates_dataset_twin_gui_run_20260804/synthetic_states.jsonl
```

期望现象：四个粗粒度对象沿不同多段轨迹移动和旋转；咖啡桌中途保持最后位姿约 1.2 s 后恢复。
一次完整时间轴为 36 s。要重新演示，应同时重启终端 A、B，避免旧对象槽位和状态序号与新序列冲突。

### 3.4 推荐：一条指令同时显示并可选录制

该入口会管理 Rerun、OmniGibson、live twin 和 publisher 四个进程；等待 8 个 Mesh 预加载完成后，
自动平铺双窗口，再启动录制和长运动序列。输出目录默认带当前时间，不覆盖已有结果。

```bash
OMNI_KIT_ACCEPT_EULA=YES conda run -n dream \
  python tools/run_gates_twin_dual_view_demo.py \
  --record-video --keep-open
```

不需要录屏时删除 `--record-video`；不希望演示结束后保留窗口时删除 `--keep-open`。
若降低 GPU 占用，可增加 `--viewer-render-hz 20 --record-framerate 15`。

## 4. 验收方法

### 4.1 自动化测试

```bash
conda run -n dream python -m unittest discover \
  -s tests -p 'test_twin*.py' -v
```

通过条件：退出码 0，显示 `Ran 43 tests` 和 `OK`。

### 4.2 GUI 运行后的 Mesh ACK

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

### 4.3 独立 Mesh/PhysX 验收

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

### 4.4 Rerun 诊断记录

```bash
conda run -n dream rerun rrd verify \
  debug/gates_synthetic_motion_rerun_test_20260804_v1/gates_synthetic_motion.rrd

conda run -n dream rerun \
  debug/gates_synthetic_motion_rerun_test_20260804_v1/gates_synthetic_motion.rrd
```

Rerun 中选择对象状态时间轴，可以核对 `table_1` 和 `sofa_1` 的输入轨迹及遮挡状态。
该视图不是最终 Mesh 展示。

## 5. 当前边界与后续实机验收项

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
