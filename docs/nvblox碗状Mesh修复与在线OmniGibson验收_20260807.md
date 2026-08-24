# nvblox 碗状 Mesh 修复与在线 OmniGibson 验收

日期：2026-08-07

## 1. 结论

本轮没有隐藏 nvblox Mesh，也没有用预制 PLY 代替在线重建。验收链路为：

`OmniGibson RGB-D + 同帧 map_T_camera -> ROS -> NVIDIA nvblox -> 增量 Mesh ZMQ -> OmniGibson / Rerun`

最终运行目录：

`debug/full_scene_object_twin_online_nvblox_20260807_v7_map_growth`

最终录像：

`debug/full_scene_object_twin_online_nvblox_20260807_v7_map_growth/full_scene_g1_foundationpose_twin.mp4`

录像约第 1 秒显示 nvblox 环境为空；随后同源 RGB-D/TF 开始发布，约第 4–8 秒形成水平地面和桌面；之后三罐依次运动，FoundationPose 输出驱动 Rerun 和 OmniGibson 中的可乐罐，同时 G1 mock 关节流继续同步。这里的 G1 明确是离线仿真 mock，不是实机数据。

## 2. 原“碗状”问题根因

旧 PLY 的弯曲不是 OmniGibson 把正确 Mesh 变弯，而是实机 RGB-D 的相机外参与地面不一致后被 nvblox 累积：

- 旧输入中，深度地面经当时的 `map_T_camera` 投影后相对世界水平面约有 31.2° 倾斜；
- 配置同时标记 `physically_validated_complete_6dof: false`；
- 平稳片段还存在接近 1 m 的里程计漂移证据；
- 旧 PLY 的低表面无法由一个连贯水平面解释，因此呈环形/碗状。

本轮改为每一帧同时发布模拟传感器的 RGB、米制深度、内参和同时间戳 `map_T_camera`，杜绝把不同坐标或不同时刻的数据混合进 nvblox。

## 3. 本轮代码调整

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

## 4. 本轮实测结果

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

## 5. 复验命令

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

## 6. 边界

- 本轮证明了离线仿真同源 RGB-D/TF 到官方 nvblox、OmniGibson 和 Rerun 的完整在线链路，并解决了这条链路中的碗状 Mesh 问题。
- 本轮不能替代实机外参验收。实机重新接入时仍必须先通过 RGB-D 地面一致性门禁；不合格外参不能进入 nvblox。
- G1 状态源在本轮录像中为 `synthetic_mock`，不能作为实机机器人同步性能结果。
- nvblox 环境 Mesh 当前为视觉层，碰撞关闭。桌子/可乐罐的规划碰撞仍应使用独立、干净的代理几何，不能直接使用噪声重建 Mesh。
