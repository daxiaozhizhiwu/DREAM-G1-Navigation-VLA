# S2 Stage-1 PBD-AG 只读世界模型

日期：2026-07-30  
状态：核心、离线回放与实时只读记录适配层已实现；等待外参物理复核后首录  
安全边界：不发布 ROS 话题，不生成导航目标，不发布 TF，不控制底盘

## 1. 本阶段范围

Stage-1 用于验证 S2 低机位相机下的粗粒度自主建图。输入来自 GPU 侧隔离
ROS 域中的标准化只读镜像：

```text
/s2_relay/color/image_raw
/s2_relay/depth/image_rect_raw
/s2_relay/color/camera_info
/s2_relay/camera_audit
/s2_relay/global_odom
/s2_relay/capture_odom（同包位姿可用时优先）
/s2_relay/map
/s2_relay/session_state（session、map revision 与 checksum）
```

核心入口位于：

```text
src/dream/scene_graph/s2_stage1_world_model.py
```

离线标准化捕获回放入口位于：

```text
tools/s2_stage1_world_model.py
```

实时 ROS 只读同步与 manifest 记录入口位于：

```text
tools/s2_stage1_observation_recorder.py
docs/S2_Stage1实时只读观测记录器_20260730.md
```

该入口不直接实现 S2 驱动或 Nav2，也不修改同事的 `/home/dream/nav2`。实时 ROS
适配器只需完成消息同步、单位转换和 `T_map_camera` 计算，然后构造
`S2Stage1Observation`；世界模型本身保持与传输方式无关。

核心已提供 `observation_from_standardized_inputs(...)`：它支持 GPU relay
冻结的 RGB8/32FC1，也兼容离线 16UC1-mm 回放；两种编码中的 0/NaN 都统一
恢复为 unknown，并使用
`T_map_camera=T_map_base*T_base_camera`。map session 与 revision 只从共享
`decode_session_state(...)` 严格解析。

## 2. 与现有 PBD-AG 模块的复用关系

实现直接调用并保留以下已有实现，不另写一套“近似长期记忆”：

- `online_fixture_verifier.py`
  - 三次跨帧稳定、高置信且类别间隔充分的候选可
    `sensor_accepted`；
  - 边界候选可由外部注入的一次缓存 VLM client 复核；
  - 只有 `accepted` 或 `sensor_accepted` 才能通过语义权威门。
- `online_memory.py`
  - 维护 `p_exist` 对应的 log-odds、类别/父节点证据、位置不确定性；
  - 产生 `add/update/confirm/pin/move/reparent` 等可审计事件；
  - `memory_candidates` 负责长期状态物化。

权威粗粒度节点必须同时通过：

```text
online_fixture_verifier authority gate
                AND
online_memory confirmed/persistent gate
```

因此，仅跨帧出现但语义仍冲突的候选不会进入关系图。

## 3. 稀疏深度的 fail-closed 策略

S2 相机点云投影后的有效像素覆盖率约为 0.83%。这些点可以作为候选几何的
正证据，但不能证明一个记忆物体的完整投影区域当前可见、未遮挡。

Stage-1 因此固定执行：

```python
update_online_memory(
    ...,
    observed_track_ids=本帧正检测集合,
    observable_track_ids_set=set(),
)
```

并把 memory 配置中的可见漏检和 VLM 负 log-odds 置零，删除阈值关闭。
运行时还会断言事件流中不存在 `negative_observation` 或 `remove`。这不是把
“未检测”解释为“存在”，而是在当前传感器不能证明可见性时拒绝采纳负证据。

## 4. 候选适配层

`S2CoarseFixtureProposalAdapter` 是标准化 RGB-D 到粗粒度候选的显式边界：

```python
class S2CoarseFixtureProposalAdapter(Protocol):
    def propose(
        self,
        observation: S2Stage1Observation,
    ) -> Sequence[dict[str, Any]]:
        ...
```

每个 proposal 必须已经在 `map` 坐标系中，并至少包含：

```json
{
  "class_name": "table",
  "center": [1.2, -0.4, 0.7],
  "bbox_min": [0.6, -0.9, 0.0],
  "bbox_max": [1.8, 0.1, 1.1],
  "confidence": 0.14,
  "mean_score_margin": 0.02,
  "num_points": 120
}
```

正式在线适配器应复用 DREAM 的 SigLIP 语义体素和聚类候选生成器，而不使用
GT、仿真对象句柄或场景专用实例 ID。Stage-1 核心会执行一对一的同类空间
关联并创建稳定内部 ID；外部 `object_id` 只作为来源审计字段，不能直接
成为权威 persistent ID。

## 5. 离线回放记录

JSONL 每行代表一个已同步捕获：

```json
{
  "frame": 1,
  "capture_stamp": 1785390000.25,
  "map_session_id": "s2_20260730_001",
  "map_revision": 3,
  "map_available": true,
  "rgb_path": "captures/000001_rgb.png",
  "sparse_depth_path": "captures/000001_depth.npy",
  "intrinsics_path": "captures/000001_K.npy",
  "camera_pose_path": "captures/000001_T_map_camera.npy",
  "proposals": [],
  "map_metadata": {
    "map_content_sha256": "64-character lowercase SHA-256",
    "relay_session_state": {
      "schema_version": "dream_s2_relay_session_state/v1",
      "session_id": "s2_20260730_001",
      "status_sequence": 8,
      "map_revision": 3,
      "map_content_sha256": "64-character lowercase SHA-256",
      "last_pose_sequence": 126,
      "map_source_topic": "/s2_lidar_slam/map",
      "global_odom_source_topic": "/s2_lidar_slam/odom",
      "global_frame": "map",
      "base_frame": "base_link",
      "published_wall_time": 1785390000.2
    }
  },
  "source": {
    "rgb_topic": "/s2_relay/color/image_raw",
    "depth_topic": "/s2_relay/depth/image_rect_raw",
    "odom_topic": "/s2_relay/capture_odom"
  }
}
```

运行示例：

```bash
conda run -n dream python tools/s2_stage1_world_model.py \
  --input-jsonl /path/to/s2_stage1_captures.jsonl \
  --output-dir /path/to/s2_stage1_world_model \
  --fixture-classes "bed,table,desk,cabinet,shelf,sofa"
```

`--allow-candidate-only-replay` 只用于离线状态机单测；相应记录会明确标记为
`candidate_only_replay`，不能当作实机传感器结果。

## 6. 可审计输出

每次更新原子写入：

```text
state_latest.json
online_memory_latest.json
relation_graph_latest.json
suggested_inspection_queue_latest.json
events.jsonl
frames/frame_XXXXXX.json
```

- `relation_graph_latest.json` 只含 floor 和双门控通过的权威 coarse fixture；
- `suggested_inspection_queue_latest.json` 只含尚未权威确认的候选；
- 建议队列明确写入 `advisory_only=true`、`navigation_goal=null`、
  `motion_authorized=false`；
- `events.jsonl` 保存 persistent ID 的状态与发布事件；
- 所有产物均写入 `ground_truth_used=false`。

地图 session 一旦变化，核心会停止并要求新建 world-model 实例，避免把不同
SLAM 坐标系静默混合。地图 revision 回退同样会被拒绝。

## 7. 仍需现场验证

在接入实机前后还需逐项确认：

1. 笔记本相机标准化器先生成米制稀疏深度；跨 Wi-Fi PNG 线路包可以
   `16UC1` 毫米、用 0 编码缺失，但 GPU ROS 输出冻结为 RGB8 与 `32FC1`
   米制。receiver 必须在发布前把线路 0 恢复为 NaN；world-model 适配层
   同时把 0 和 NaN 都视为 unknown，不能做深度补全；
2. 同一捕获的 RGB、稀疏深度、CameraInfo 和 capture odom 使用同一时间戳；
3. `T_map_camera=T_map_base*T_base_camera` 的外参经过静态实测复核；
4. map relay 的 transient-local `/s2_relay/session_state` 能向适配器提供
   冻结的 `map_session_id`、单调 revision 与 map checksum；不得从时间戳
   猜测这些字段；
5. 约 2,130 点/帧在多帧融合后是否足以形成稳定的大物体候选；
6. 实机场景冻结 taxonomy、SigLIP 阈值和聚类参数后，再开始正式记录；
7. 在任何运动测试之前，仍须独立解决 CollisionMonitor 命令链旁路问题。
