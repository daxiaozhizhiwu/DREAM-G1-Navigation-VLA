# G1 混合二维定位算法交接说明

交付版本：1.0.0  
交付日期：2026-08-14  
适用环境：Ubuntu 22.04、ROS 2 Humble、Python 3.10

## 1. 交付目标

本包把项目中的定位算法从原工程拆分为独立 ROS 2 包 `g1_hybrid_localization`。它不包含运控、路径规划和动作发布，可在纯感知模式下独立验证。

算法以 FAST-LIO 三维激光里程计作为高频局部运动估计，以保存的二维 OccupancyGrid 作为全局参考，通过相关性扫描匹配估计 `map -> odom`，输出机器人全局位姿与定位置信度。

## 2. 算法结构

数据流如下：

```text
NX FAST-LIO odometry ----> g1_sensor_bridge ----> local odometry ----+
NX registered cloud -----> height/range slice ---> corrected cloud --+--> hybrid_2d_localizer
saved 2-D map --------------------------------------------------------+        |
/initialpose ---------------------------------------------------------+        +--> map->odom TF
                                                                             +--> global pose
                                                                             +--> confidence/status
                                                                             +--> matching cloud
```

核心能力：

- 点云按时间戳插值到对应 FAST-LIO 位姿，拒绝时间偏差超过 0.15 s 的帧。
- 在里程计坐标系累积 Livox 非重复扫描，再转换回当前机器人坐标系，降低稀疏采样影响。
- 极坐标角度分箱，每个方向保留最近回波，避免长墙密集点对目标函数产生偏置。
- 初次定位使用 ±3 m、±60° 分层粗到细搜索；跟踪阶段使用小窗口。
- 联合使用距离场得分、内点率、覆盖率、自由空间冲突和候选目标间隔。
- 初次定位要求连续 3 次候选一致，避免在重复走廊中锁定错误区域。
- 跟踪阶段对 `map -> odom` 做中值滤波、低通更新和单次修正限幅。

## 3. 坐标约定（必须遵守）

- `map`：保存的二维静态地图坐标系。
- `test_odom`：FAST-LIO 当前会话局部坐标系。
- `base_footprint`：机器人基座，正 X 必须指向真机胸口/实际前进方向。
- `base_scan`：定位点云坐标系。

当前真机标定参数：

```yaml
body_yaw_offset: 3.141592653589793
cloud_yaw_offset: 0.0
```

注意：NX body-cloud 已处于物理基座约定，不能再次旋转 π。把 `cloud_yaw_offset` 设为 π 会出现“点云似乎能配准，但机器人朝向与真机相反”的问题。

移植到不同雷达安装或固件版本时，必须重新做外参标定，不能直接沿用上述值。最小验收是：真机向前移动时 `base_footprint` 下 `linear.x > 0`，且 RViz 箭头指向真实前方。

## 4. 目录说明

```text
src/g1_hybrid_localization/
├── g1_hybrid_localization/
│   ├── scan_matcher.py       # 距离场与分层相关性扫描匹配
│   ├── hybrid_localizer.py   # ROS 节点、时间同步、初始化和跟踪
│   ├── g1_sensor_bridge.py   # 真机里程计/点云适配
│   └── frame_utils.py        # 平面坐标工具
├── config/                   # 参数
├── launch/                   # 纯感知真机测试启动文件
├── rviz/                     # 可视化配置
├── test/                     # 扫描匹配单元测试
└── scripts/build_and_test.sh
```

## 5. 编译

将压缩包解压后，在交付目录执行：

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select g1_hybrid_localization
source install/setup.bash
python3 -m pytest -q src/g1_hybrid_localization/test/test_scan_matcher.py
```

独立包内预期扫描匹配测试为 `7 passed`；原工程完整回归为扫描匹配/验证 `14 passed`、坐标与传感器桥 `10 passed`。

## 6. 输入输出接口

默认测试启动文件使用以下输入：

| 方向 | 话题 | 类型 | 说明 |
|---|---|---|---|
| 输入 | `/localization/odom_nav` | `nav_msgs/Odometry` | NX FAST-LIO 里程计 |
| 输入 | `/cloud_registered_body_nav` | `sensor_msgs/PointCloud2` | NX 配准后的 body 点云 |
| 输入 | `/localization/test_static_map` | `nav_msgs/OccupancyGrid` | 静态二维地图 |
| 输入 | `/initialpose` | `PoseWithCovarianceStamped` | RViz 初始位姿 |
| 输出 | `/localization/test_global_pose` | `PoseWithCovarianceStamped` | 全局位姿 |
| 输出 | `/localization/test_confidence` | `std_msgs/Float32` | 置信度 |
| 输出 | `/localization/test_status` | `std_msgs/String` | JSON 诊断状态 |
| 输出 | `/localization/matching_cloud` | `PointCloud2` | 已接受的绿色配准点云 |
| 输出 | `/localization/candidate0_cloud` | `PointCloud2` | 被拒绝的青色候选点云 |
| 输出 | `/tf` | `tf2_msgs/TFMessage` | `map -> test_odom` |

状态 JSON 重点字段：`initialized`、`score`、`inlier_ratio`、`coverage`、`free_space_violation`、`coarse_objective_margin`、`cloud_odom_skew_sec`、`reason`。

## 7. 运行步骤

先由现场系统以纯感知方式提供三个 NX 输入话题，不要启动运控。加载静态地图：

```bash
ros2 run nav2_map_server map_server --ros-args \
  -r __node:=handoff_map_server \
  -r map:=/localization/test_static_map \
  -p yaml_filename:=/absolute/path/to/map.yaml
ros2 lifecycle set /handoff_map_server configure
ros2 lifecycle set /handoff_map_server activate
```

启动定位：

```bash
source install/setup.bash
ROS_DOMAIN_ID=50 ros2 launch g1_hybrid_localization \
  hybrid_2d_sensor_test.launch.py \
  map_topic:=/localization/test_static_map use_rviz:=true
```

在 RViz 点击 `2D Pose Estimate`，箭头指向机器人实际前方。初始估计只需位于真实位置 ±3 m、真实朝向 ±60° 范围内。

## 8. 验收标准

建议静止采集至少 10 秒，满足：

- `initialized=true` 且 `reason=tracking static 2-D map`。
- 点云/里程计时间差 `< 0.15 s`，正常网络下建议 `< 0.03 s`。
- `score >= 0.50`、`inlier_ratio >= 0.45`、`coverage >= 0.65`。
- 初始候选间隔 `coarse_objective_margin >= 0.025`。
- 绿色点云与墙体轮廓一致，RViz 机器人箭头与真机朝向一致。
- 静止时位姿不发生持续单向漂移；行走测试需保持急停可用并由运控负责人单独批准。

2026-08-14 的真机静止测试参考值：匹配分数中位数 0.656、内点率 0.733、覆盖率 1.0、候选间隔 0.165、时间偏差 0.0125 s。

## 9. 常见问题

1. 看不到点云：先检查是否已设置 `/initialpose`。未初始化时不会建立 `map -> odom`；青色候选仅用于诊断，绿色表示正式接受。
2. 点云对齐但箭头反向：检查 `cloud_yaw_offset` 是否被错误设为 π，并做直线前进轴向验证。
3. 高分但不初始化：通常是重复区域导致 `coarse_objective_margin` 不足，应提供更准确初始位姿或移动到特征更丰富区域，不建议直接关闭歧义门。
4. 点云跳动：检查 `cloud_odom_skew_sec`、网络 DDS 丢包和 FAST-LIO 时间戳，不要用最新里程计替代点云采集时刻。
5. 地图不同区域误匹配：缩小初始位姿误差、保留自由空间惩罚，并避免在长直重复走廊初始化。

## 10. 已知限制与后续工作

- 当前二维高度切片对玻璃、低矮障碍和大面积动态人群仍敏感。
- 全局定位依赖人工初始位姿，不是无先验全地图重定位。
- 对称环境中仍可能因信息不足拒绝初始化，这是预期的安全行为。
- 建议后续加入 IMU 重力/航向约束、语义静态特征、回环候选验证、录包回放回归和自动外参标定。
- 接入导航控制前，应增加独立的置信度超时安全门；本交付包本身不授权或发布机器人动作。

## 11. 变更说明

- 宽域分层向量化搜索与精细重打分。
- 加入自由空间冲突和几何独立候选间隔。
- 点云/里程计按时间戳插值，最大偏差门限 0.15 s。
- 初始连续一致性确认与跟踪修正限幅。
- 修复 RViz `/initialpose` 话题。
- 增加拒绝候选和正式匹配点云的分色诊断。
- 修复真机点云重复旋转 π 导致的朝向反转。
