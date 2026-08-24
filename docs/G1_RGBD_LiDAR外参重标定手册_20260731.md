# G1 RGB-D / LiDAR 外参重标定手册（2026-07-31）

## 1. 结论与当前安全状态

相机重新安装后，必须重新标定相机相对机器人基座或 LiDAR 的刚性外参。
这类误差会直接把 RGB-D 地面和物体投到错误的三维高度与方向，不能通过
Rerun 显示设置、语义阈值或继续累计体素来修复。

当前错误外参下的在线建图已经停止，目录
`debug/g1_live_mapping/g1_manual_20260731_155941` 已标记为不可用于实验。
正式配置尚未被自动修改。

主机建图当前使用

```text
map_T_camera = map_T_robot_center × robot_center_T_camera_optical
```

其中第二项来自 `configs/robots/g1_d435i.yaml`。该文件仍是旧安装位置的
近似值。完整跨传感器融合更适合统一为

```text
map_T_camera =
map_T_mid360_real_frame × mid360_real_frame_T_camera_optical
```

并由已知的 LiDAR / 基座变换按需换算。

## 2. 当前数据给出的诊断

对最新 30 帧 RGB-D 地面进行平面拟合与留出验证，得到：

- 相机世界坐标离地高度约 `1.2872 m`；
- `robot_center_T_camera` 的 z 分量候选约 `0.5611 m`，旧值为 `1.10 m`；
- 相对旧姿态需要约 `59.40 deg` 的重力方向修正；
- 10/10 留出帧的地面几何检查通过；
- 法向误差 P95 为 `0.148 deg`；
- 高度误差 P95 为 `1.22 mm`；
- 地面 world-z RMS 中位数为 `10.95 mm`。

这批数据只有一个独立机器人位姿，因此候选被安全门标记为
`rejected_candidate_not_applied`。它可以确认错误来源并给出初值，但不能
作为完整外参直接投入正式实验。

随后确认 `g1_manual_20260731_153900` 和
`g1_manual_20260731_155941` 均来自同一次相机安装。联合标定按运行等权
聚合，并在每个运行中单独保留验证帧；不同运行的地图原点没有被用于计算
虚假的位姿跨度。联合候选为：

```text
[[ 0.005794, -0.852254,  0.523096, 0.250000],
 [-0.999813, -0.014576, -0.012674, 0.000000],
 [ 0.018426, -0.522925, -0.852180, 0.557805],
 [ 0.000000,  0.000000,  0.000000, 1.000000]]
```

联合留出验证结果：

- 法向误差 P95：`1.604 deg`；
- 高度误差 P95：`4.82 mm`；
- 地面 world-z RMS 中位数：`14.10 mm`；
- 两个运行的独立留出检查均通过；
- 跨运行姿态半差约 `1.335 deg`，z 半差约 `3.28 mm`。

联合候选已保存到
`configs/robots/g1_d435i_remount_20260731_floor_candidate.yaml`。该文件
仍明确保留 x/y/yaw 不可观的边界，只允许首先用于全新空地图的静止验收。

新的空地图静止验收 `g1_extrinsic_smoke_20260731_164452` 已完成，未发送
任何机器人运动指令。11/11 帧通过地面几何检查：法向误差 P95 为
`3.495 deg`、地面 z 中位数为 `-3.4 mm`、地面 z RMS 中位数为
`13.11 mm`。因此 roll/pitch/z 修正已经通过新采集数据的在线链路验收；
x/y/yaw 的不可观边界不变。

## 3. 两级标定方案

### 3.1 快速地面标定：先修正漂浮

平整地面能够自动估计：

- 相机相对重力方向的 roll / pitch；
- 相机离地高度；
- 在完整 `map_T_robot_center` 已知时的
  `robot_center_T_camera.z`。

仅凭一个无标记平面不能唯一估计：

- 绕重力轴的 yaw；
- 相机相对基座的 x；
- 相机相对基座的 y。

因此快速标定适合先消除地面漂浮，并把结果作为完整 6DoF 标定的初值。

### 3.2 相机–LiDAR 目标板标定：正式实验推荐

准备约 `0.6 × 0.8 m` 的刚性平板，贴 ChArUco 或 AprilTag，边缘可贴
LiDAR 易识别的反光材料。机器人和两传感器保持静止，只移动目标板：

1. 在约 `0.8–2.5 m` 距离内采集 10–15 个目标板姿态；
2. 姿态应覆盖正对、左右倾斜、上下倾斜，至少三组非平行平面法向；
3. Domain 0 记录 RGB、aligned depth、CameraInfo；
4. Domain 50 记录 `/lidar_points` 或 `/cloud_registered_body`；
5. 相机侧由标记角点与深度拟合平面，LiDAR 侧由强度和 RANSAC 拟合平面；
6. 多平面联合优化 `mid360_T_camera_optical`，再以 point-to-plane ICP 精修；
7. 使用未参与拟合的板姿态进行验证。

建议验收阈值：

- 平面法向误差 `< 1.5 deg`；
- 平面距离误差 `< 0.03 m`；
- 融合点云 RMSE `< 0.05 m`；
- 地面高度误差 `< 0.05 m`。

## 4. 快速地面标定的数据采集

相机安装完成后不得再移动。选择一块平整、无遮挡、深度纹理正常的地面。
只启动 RGB-D、里程计和主机建图记录，不启动自动导航、细检和旧地图续接。

在主机创建一个明确标记为 calibration-only 的新目录：

```bash
cd /opt/DREAM
RUN_ID="g1_extrinsic_calib_$(date +%Y%m%d_%H%M%S)" \
  ./tools/prepare_g1_manual_mapping_session.sh
source /tmp/g1_dream_last_run.env
printf 'OUT=%s\n' "$OUT"
```

按 `docs/G1_DREAM人工遥控全链路运行手册_20260731.md` 启动 RGB-D 接收、
G1 里程计和 G1 RGB-D 发送。随后在主机启动记录：

```bash
cd /opt/DREAM
./tools/run_g1_mapping_demo.sh
```

由人工低速遥控或安全挪动机器人完成至少 3–5 个静止位姿：

- 每个位姿停稳 3–5 秒；
- 累计平移至少 `0.20 m`，或累计旋转至少 `15 deg`；
- 位姿之间最好同时存在平移和转向；
- 每个位置都要让画面下半部分看见足够地面；
- 不要改变相机支架、机器人站高或相机俯仰角。

停止记录后执行：

```bash
cd /opt/DREAM
source /opt/miniforge3/etc/profile.d/conda.sh
conda activate dream_det
source /tmp/g1_dream_last_run.env

python tools/calibrate_g1_rgbd_ground_extrinsic.py \
  --out "$OUT" \
  --source mapping \
  --max-frames 60
```

如果需要联合同一次安装下的多个运行，必须显式确认相机期间没有移动：

```bash
python tools/calibrate_g1_rgbd_ground_extrinsic.py \
  --out /path/to/primary_run \
  --additional-out /path/to/second_run \
  --confirm-same-camera-installation \
  --source mapping \
  --max-frames 60
```

工具只会在 `OUT/calibration/<timestamp>/` 中生成：

- `g1_ground_extrinsic_audit.json`；
- `g1_ground_extrinsic_candidate.yaml`。

工具没有自动应用选项，不会覆盖机器人配置。只有以下条件全部满足后，才
可人工审查并保存为新的机器人配置：

- `decision` 为通过状态；
- 至少 3 个独立位姿簇；
- 留出帧全部或绝大多数通过；
- 相机物理离地高度与估计值一致；
- x、y、yaw 已由量尺/安装约束确认，或由目标板联合标定求得。

## 5. 应用后的强制验收

1. 将通过审查的矩阵写入一个新的配置文件，不覆盖旧文件；
2. 新建空白地图，不加载错误外参生成的体素或语义图；
3. 机器人静止，采集 20–30 帧；
4. 检查地面 world-z 中位数接近 0，RMS 小于 `0.03–0.05 m`；
5. 检查墙面竖直、桌面水平，相机点云与 LiDAR 点云边缘一致；
6. 人工移动约 1 m 并转向，确认同一静态物体不会生成明显重影；
7. 通过后再启动粗粒度识别、导航建议和细粒度检查。

旧地图中的错误体素不会因为更换外参而可靠地自行消失，因此不得把标定后
的数据继续融合到旧地图中。
