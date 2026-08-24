# FoundationPose 仿真 RGB-D 三窗口对象级数字孪生验收

日期：2026-08-04  
主验收运行：`foundationpose_triple_view_demo_20260804_202955`

## 1. 验收结论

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

## 2. 能证明什么、不能证明什么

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

## 3. 主运行实测结果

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

## 4. 视频与证据文件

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

## 5. 实现内容

- `src/dream/twin/pose_validation_demo.py`：相机坐标、桌面与瓶体定义、非对称临时 mesh、顺序 6D 轨迹、RGB-D ZMQ 编解码。
- `tools/run_pose_validation_rgbd_source.py`：隔离 OmniGibson 源场景、RGB/metric-depth/semantic-mask 采集、隐藏真值输出和源窗口。
- `tools/run_foundationpose_rgbd_validation_service.py`：官方 FoundationPose 注册与跟踪、相机系到世界系变换、估计状态发布及推理计时。
- `tools/run_pose_validation_rerun.py`：仅根据估计状态显示有方向的立方体和推理/链路延迟曲线。
- `tools/run_pose_validation_omnigibson_twin.py`：仅根据估计状态更新独立 OmniGibson 瓶体并回传 ACK。
- `tools/evaluate_foundationpose_sim_twin_run.py`：隐藏真值离线匹配，计算平移、旋转、ADD、ADD-S、更新率和端到端延迟。
- `tools/run_foundationpose_twin_triple_view_demo.py`：环境健康检查、双 OmniGibson appdata 隔离、进程编排、窗口平铺、锁屏抑制、NVENC 录屏、退出清理和离线评测。
- `tools/prepare_foundationpose_sim_validation_assets.py`：生成本次临时公制 OBJ 注册 mesh。
- `tests/test_twin_pose_validation_demo.py`：相机、运动互斥、mesh 非对称性和 RGB-D 传输测试。

## 6. 一键复现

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

## 7. 验收指令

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

## 8. 后续建议

下一阶段不应继续美化代理，而应替换三项理想条件并逐项复测：

1. 用正式可乐瓶 mesh、真实尺度和纹理替换精确匹配的临时代理。
2. 用真实检测/分割掩码替换 oracle 语义掩码，并加入实例关联失败统计。
3. 接入 G1 RGB-D 和实测 `T_sim_map`，在遮挡、运动模糊、镜面材质和重定位后重新统计精度、丢帧率与端到端延迟。

快速翻转的旋转尾部误差是当前首要算法问题。可优先尝试更高跟踪迭代数、运动速度门控、失败检测后重注册、时序滤波，以及真实瓶体非对称纹理/几何特征；每项改动都应沿用本验收脚本重新实测，不能把预期改善写成结果。
