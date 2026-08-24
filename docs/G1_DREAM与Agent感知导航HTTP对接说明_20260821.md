# G1 DREAM 与 Agent 感知导航 HTTP 对接说明

日期：2026-08-21  
接口版本：`dream/g1-agent-*/v1`

## 1. 本轮范围与不变项

本轮新增 Agent 模式，用于：

```text
Agent读取固定2D图和当前关系图
→ Agent下发任意map坐标/朝向
→ DREAM安全导航并返回结果
→ Agent读取同一D435i的只读RGB-D快照进行可见性判断
→ Agent下发细检
→ DREAM完成VLM细检、关系图更新和物体6D同步
→ Agent下发门口普通移动、穿门侧移、table1普通移动三段任务
→ DREAM逐段返回结果
```

以下既有功能保持不变：

- VLA Topic 交接脚本、`/nav_done`、`/grasp_done`和端口归还合同未删除、未改名；
- 原固定队列 `table2 → relay1 → relay2 → relay3 → table1`仍用于非 Agent 模式；
- Agent 和 VLA 每次运行互斥，避免两个任务层控制源同时拥有流程；
- 9882 的人工初始位姿、定位审核、定位恢复、Gateway/Token门禁不变；
- Agent服务不连接SONIC、不连接5556、不直接发布ROS运动Topic，只调用9882受控接口；
- 冻结审核粗图不被修改，`door_1`只叠加到提供给Agent的关系图。

## 2. 主机与端口

| 服务 | 地址 | 说明 |
|---|---|---|
| DREAM 9882 | `http://192.168.0.185:9882` | 人工定位审核和现场安全状态 |
| Agent HTTP | `http://192.168.0.185:8001` | 世界状态、相机快照、导航、细检 |
| Rerun Web | `http://192.168.0.185:9876` | 多面板感知/关系图界面 |
| Rerun gRPC | `rerun+http://192.168.0.185:9877/proxy` | Rerun数据源 |

Agent组只调用8001，不直接调用9882，不连接5556。

## 3. 启动模式隔离

Agent模式使用：

```bash
export G1_ENABLE_AGENT_HTTP=1
export G1_AGENT_REAL_CONTROL_ACK=AGENT_HTTP_NAVIGATION_AUTHORIZED
unset G1_ENABLE_VLA_HANDOFF
```

VLA模式继续使用原来的：

```bash
export G1_ENABLE_VLA_HANDOFF=1
unset G1_ENABLE_AGENT_HTTP
```

如果两个开关同时为1，工作流启动会拒绝。此互斥只限制“一次运行的任务所有者”，不破坏VLA代码。

## 4. 启动指令（DREAM主机）

先确认物理急停人员、肩带和现场扶持条件满足原实机安全手册。若有旧本机会话：

```bash
cd /opt/DREAM
bash tools/g1_fixed_map_relocalize_navigation_workflow.sh stop
```

读取DashScope Key并启动Agent模式：

```bash
cd /opt/DREAM

read -rsp 'DashScope API Key（隐藏输入，仅本shell）: ' DASHSCOPE_API_KEY
printf '\n'
export DASHSCOPE_API_KEY

export SONIC_REAL_CONTROL_ACK=PHYSICAL_ESTOP_READY
export G1_AGENT_REAL_CONTROL_ACK=AGENT_HTTP_NAVIGATION_AUTHORIZED
export G1_ENABLE_AGENT_HTTP=1
unset G1_ENABLE_AGENT_HANDOFF
unset G1_ENABLE_VLA_HANDOFF
unset G1_VLA_SEQUENTIAL_ACTION_HANDOFF
unset G1_REVIEWED_QUEUE_START_AT

# 仅当确认当前NX SONIC就是本次已验证的站立控制器时设置；否则保持unset。
export G1_REUSE_EXISTING_NX_SONIC_ACK=EXISTING_CONTROLLER_OWNERSHIP_AND_STAND_VERIFIED

bash tools/g1_fixed_map_relocalize_navigation_workflow.sh start
```

注意：每条`export`必须独占一行。不要在反斜杠续行中插入空行，也不要把长确认字符串换行。

启动后仍按既有安全顺序完成两次Enter、POSE稳定、肩带确认、初始位姿选择和`Approve localization`。Agent可在Approve之前提交命令，命令会停留在`waiting_operator_approval`；首次人工Approve后服务自动完成Plan、Arm、Gateway/Token等待和Execute，不要求现场人工抢时间点击Arm。Agent模式不自动加载固定审核队列。

## 5. 正确的Rerun界面

本轮启动的Application ID是：

```text
DREAM_G1_live_mapping
```

9876中应出现：

- `DREAM semantic map`三维窗；
- `rgb`；
- `DREAM RGB-D semantic occupancy + NEXT GOAL`；
- `LiDAR occupancy`；
- `hierarchical relation graph`；
- `navigation queue`；
- `status`。

该界面复用用户给出的布局。它不恢复旧关键帧粗建图；冻结审核语义图保持不变，只刷新实时RGB、9882地图/目标、导航状态和细检后的关系图。

## 6. HTTP通用规则

- 坐标系固定为`map`；
- `goal_xyt=[x_m,y_m,yaw_rad]`，角度单位是弧度；
- POST响应为HTTP 202，表示命令已接收，不表示任务完成；
- 命令允许在运动门为false时提交并排队；HTTP通信不依赖Arm；
- 通过`GET /v1/commands/{command_id}`轮询；
- 终态为`succeeded`、`failed`或`cancelled`；
- `command_id`具有幂等性。同一ID重复POST返回旧事务；失败后重试要换新ID；
- 同时只允许一个活动命令；
- 新导航在执行前会先关闭上一轮物体6D向OmniGibson的同步会话；
- 正常事务状态为`accepted → waiting_operator_approval（必要时）→ planning → arming → waiting_safety_ready → navigating → succeeded/failed`；
- 取消导航会调用9882软件锁定，同时撤销定位批准；再次运行前需现场重新审核定位。

## 7. 获取2D图和关系图

### 7.1 世界清单

```bash
curl -fsS http://192.168.0.185:8001/v1/world | jq
```

返回关键URL：

```json
{
  "frame_id": "map",
  "map_yaml_url": "/map.yaml",
  "map_image_url": "/map.pgm",
  "relation_graph_url": "/total_scene_graph_latest.json",
  "door_object_id": "door_1",
  "camera_status_url": "/v1/camera/status"
}
```

### 7.2 下载

```bash
curl -fsS http://192.168.0.185:8001/map.yaml -o dream_map.yaml
curl -fsS http://192.168.0.185:8001/map.pgm -o dream_map.pgm
curl -fsS http://192.168.0.185:8001/total_scene_graph_latest.json \
  -o dream_relation_graph.json
```

`map.yaml`的`origin`、`resolution`和PGM图必须一起使用。关系图最初是冻结粗图加`door_1`；细检完成后同一URL返回最新细粒度关系图加`door_1`。

## 8. `door_1`语义和穿门SOP

`door_1`是人工审核的“可通行窄门”导航语义，不是VLM测得的精确门Mesh。其`evidence.navigation_contract`提供：

1. `door_approach`：普通移动到门外并完成侧身朝向；
2. `door_lateral_exit`：保持身体侧向，使用`lateral_path_aligned`横移过门；
3. 出门后Agent另发普通移动到table1。

当前审核合同：

```json
{
  "door_approach": {
    "goal_xyt": [3.653832809989912, 6.334157606471382, 2.7083544235256447],
    "motion_mode": "forward_path",
    "require_final_orientation": true
  },
  "door_lateral_exit": {
    "goal_xyt": [4.18386295816721, 7.799881831115017, 2.7083544235256447],
    "motion_mode": "lateral_path_aligned",
    "require_final_orientation": true
  }
}
```

Agent必须等待第一段`succeeded`后才下发第二段，等待第二段`succeeded`后才下发table1段。不能把三点拼成一个普通折线路径，否则横移模式无法只作用在门段。

接口也会强制这一合同：`lateral_path_aligned`只接受`target_id=door_1`、审核门出口附近的目标，并要求同一`task_id`已有成功的门外普通移动事务。任意地点的侧移或跳过门外接近都会被拒绝。

## 9. 下发导航

兼容入口`POST /nav`和正式入口`POST /v1/navigation/goals`等价。

### 9.1 table2附近的Agent决策点

```bash
curl -fsS -X POST http://192.168.0.185:8001/v1/navigation/goals \
  -H 'Content-Type: application/json' \
  -d '{
    "command_id":"nav-table2-001",
    "task_id":"agent-task-001",
    "target_id":"table_2",
    "leg_index":1,
    "frame_id":"map",
    "goal_xyt":[0.9948137550501258,1.402057782965935,-0.3193204258080712],
    "motion_mode":"forward_path",
    "require_final_orientation":true
  }' | jq
```

上例是当前人工审核的table2观测点，可作为保守回退；Agent也可根据2D图、关系图、SOP和可见性生成新的安全点位。

### 9.2 查询结果

```bash
watch -n 0.5 \
  'curl -fsS http://192.168.0.185:8001/v1/commands/nav-table2-001 | jq'
```

成功示例：

```json
{
  "state": "succeeded",
  "result": {
    "success": true,
    "accepted_pose": [1.58, 1.22, 1.56],
    "navigation_task_state": "reached"
  }
}
```

只有`state=succeeded`且`result.success=true`才算到达。HTTP 202、`accepted`、`waiting_safety_ready`或`navigating`均不能当作成功。

### 9.3 取消

```bash
curl -fsS -X POST http://192.168.0.185:8001/v1/navigation/cancel \
  -H 'Content-Type: application/json' \
  -d '{"command_id":"nav-table2-001"}' | jq
```

取消是安全锁定，不是“暂停后自动续跑”。如需继续，现场重新审核定位，并使用新的`command_id`重发目标。

## 10. 相机共享与可见性检查

### 10.1 架构

```text
单一D435i采集进程
 ├─ 细检worker / FoundationPose（本机帧扇出）
 ├─ Rerun rgb窗（只读最新帧）
 └─ Agent HTTP快照（只读文件）
```

Agent不启动RealSense驱动，不占用相机，不订阅并重编码第二套高带宽流。

### 10.2 先检查新鲜度

```bash
curl -fsS http://192.168.0.185:8001/v1/camera/status | jq
```

只有`rgb/depth/intrinsics.available=true`且`age_sec`满足Agent SOP时才用于判断。建议现场决策要求RGB年龄小于1秒；超时或缺帧时不下发细检，可下发一个新观察点导航。

### 10.3 获取同一组快照

```bash
curl -fsS http://192.168.0.185:8001/v1/camera/rgb -o rgb_latest.png
curl -fsS http://192.168.0.185:8001/v1/camera/depth -o depth_latest.png
curl -fsS http://192.168.0.185:8001/v1/camera/intrinsics \
  -o intrinsics_latest.npy
```

- RGB为PNG；
- 深度为16位PNG，单位毫米；
- 内参是NumPy `3×3`矩阵；
- 三个文件是最新快照，Agent读取前后应检查`camera/status`时间戳，避免跨帧混用。

## 11. 下发细检并获取新关系图

导航成功、Agent确认桌面可见后：

```bash
curl -fsS -X POST http://192.168.0.185:8001/v1/inspection \
  -H 'Content-Type: application/json' \
  -d '{
    "command_id":"inspect-table2-001",
    "navigation_command_id":"nav-table2-001",
    "target_object_id":"table_2"
  }' | jq
```

轮询：

```bash
watch -n 1 \
  'curl -fsS http://192.168.0.185:8001/v1/commands/inspect-table2-001 | jq'
```

成功后：

- `state=succeeded`；
- `result.relation_graph_url=/total_scene_graph_latest.json`；
- `result.six_d_sync_active=true`；
- 细检后的可乐罐等节点已经合并进关系图；
- OmniGibson开始接收这一细检会话的物体6D更新。

这里的“成功”不是单帧初始化：FoundationPose必须为每个新对象累计至少10个地图状态，且最新状态为`TRACKING`并连续保持至少5个TRACKING样本；否则细检继续HOLD或明确失败，不会提前向Agent声称6D可用。

Agent随后重新GET关系图：

```bash
curl -fsS http://192.168.0.185:8001/total_scene_graph_latest.json \
  -o dream_relation_graph_after_table2.json
```

细检期间9882的HOLD继续生效。Agent不能通过新导航绕过HOLD。收到下一条合法导航时，物体状态会话门控立即变为inactive，OmniGibson中的物体保持最后一次可信姿态；相机和FoundationPose进程保持热启动，但不再向OmniGibson转发物体更新。

## 12. table2到table1完整下发顺序

### 12.1 门外接近（普通移动）

```bash
curl -fsS -X POST http://192.168.0.185:8001/v1/navigation/goals \
  -H 'Content-Type: application/json' \
  -d '{
    "command_id":"nav-door-approach-001",
    "task_id":"agent-task-001",
    "target_id":"door_1",
    "route_phase":"door_approach",
    "leg_index":2,
    "frame_id":"map",
    "goal_xyt":[3.653832809989912,6.334157606471382,2.7083544235256447],
    "motion_mode":"forward_path",
    "require_final_orientation":true
  }' | jq
```

等待`succeeded`。

### 12.2 横移穿门

```bash
curl -fsS -X POST http://192.168.0.185:8001/v1/navigation/goals \
  -H 'Content-Type: application/json' \
  -d '{
    "command_id":"nav-door-lateral-001",
    "task_id":"agent-task-001",
    "target_id":"door_1",
    "route_phase":"door_lateral_exit",
    "leg_index":3,
    "frame_id":"map",
    "goal_xyt":[4.18386295816721,7.799881831115017,2.7083544235256447],
    "motion_mode":"lateral_path_aligned",
    "require_final_orientation":true
  }' | jq
```

等待`succeeded`。侧移模式只允许用于这段经人工验证的窄门路径，不应用于任意Agent目标。

### 12.3 table1（普通移动）

```bash
curl -fsS -X POST http://192.168.0.185:8001/v1/navigation/goals \
  -H 'Content-Type: application/json' \
  -d '{
    "command_id":"nav-table1-001",
    "task_id":"agent-task-001",
    "target_id":"table_1",
    "route_phase":"table1_approach",
    "leg_index":4,
    "frame_id":"map",
    "goal_xyt":[3.0873798986272165,8.279995338440145,1.175238157458919],
    "motion_mode":"forward_path",
    "require_final_orientation":true
  }' | jq
```

等待`succeeded`后，DREAM只返回到达；后续操作由Agent决定，本轮暂时结束，不触发VLA。

三段导航必须复用同一个`task_id`。Agent执行器对DREAM采用严格失败短路：
任一前置段返回`failed/cancelled/timeout`时，后续段全部标记为被前置失败阻止，
不得继续调度。DREAM接口还有独立安全背书：机器人仍在审核门出口外时，如果同一
`task_id`没有成功记录`door_approach → door_lateral_exit`，则直接下发table1会被拒绝。

上例是当前人工审核的table1观测点，可作为回退；Agent生成新点时仍必须逐段POST并等待前一段成功。

## 13. 状态与故障处理

总状态：

```bash
curl -fsS http://192.168.0.185:8001/v1/status | jq
```

重要字段：

- `localization_initialized`：重定位算法当前接受；
- `localization_approved`：现场人工已批准；
- `gateway_ready`、`token_ready`：实际执行链就绪；
- `active_command_id`：当前事务；
- `commands`：本轮内存事务历史；
- `six_d_session.active`：OmniGibson物体更新是否正在放行；
- `camera.*.age_sec`：相机快照年龄。
- `interface_online`、`world_state_available`：Agent通信和世界信息是否可用；不依赖运动安全门。
- `motion_ready`：仅表示当前是否可下发运动，不代表HTTP接口是否在线。
- `motion_blockers`：当`motion_ready=false`时的实时阻塞原因。

Agent必须在`interface_online=true`时持续接收地图、关系图、相机和任务状态，不能把`localization_approved/gateway_ready/token_ready=false`解释成接口断开。这三项是运动安全门，目标到达、HOLD、取消或真实故障时允许变为false。

故障约定：

- `waiting_safety_ready`：等待定位批准/Gateway/Token，默认最多60秒；
- `failed`且原因包含`9882 rejected`：目标越界、落在膨胀障碍、无可行路线、定位未批准或检查HOLD；
- `stalled`/`timed_out`/`aborted`：DREAM保留真实失败，不伪造成到达；Agent必须等待现场处理并使用新ID重发；
- 定位退化时仍由9882现有自动恢复逻辑锁定运动；Agent不能降低门限或绕过Approve；
- 相机过期：不要下发细检，先检查`twin`窗口和RGB-D状态；
- 细检失败：关系图不声称已更新，6D门控不激活。

## 14. 输出与验收文件

当前任务目录：

```bash
MISSION_OUT="$(cat /tmp/g1_prebuilt_relocalize_reviewed_queue_current)"
printf '%s\n' "$MISSION_OUT"
```

关键文件：

```text
$MISSION_OUT/web/latest_status.json
$MISSION_OUT/web/shadow_navigation_plan_latest.json
$MISSION_OUT/agent_interface/state_latest.json
$MISSION_OUT/agent_interface/command_events.jsonl
$MISSION_OUT/agent_interface/agent_scene_graph_latest.json
$MISSION_OUT/agent_interface/six_d_sync_control.json
$MISSION_OUT/full_twin/active_object/object_state_session_gate.json
$MISSION_OUT/full_twin/active_object/rgbd_frames/rgb_latest.png
$MISSION_OUT/full_twin/active_object/rgbd_frames/depth_latest.png
$MISSION_OUT/full_twin/active_object/rgbd_frames/intrinsics_latest.npy
$MISSION_OUT/fine_inspection/fine_grained_inspection_history.jsonl
$MISSION_OUT/fine_inspection/total_scene_graph_latest.json
$MISSION_OUT/reviewed_relation_rerun/report.json
$MISSION_OUT/reviewed_relation_rerun/reviewed_relation_updates.rrd
```

一次Agent链路验收至少需要：

1. 每个导航命令均有`accepted → waiting_safety_ready → navigating → succeeded`事件；
2. table2细检命令为`succeeded`；
3. 新关系图含细粒度对象和`door_1`；
4. 细检后`six_d_sync_control.active=true`；
5. 下一导航接收后该字段变为false；
6. 三段穿门命令分别成功，且仅中间段是`lateral_path_aligned`；
7. table1命令成功；
8. 本轮没有VLA Topic交接状态。

## 15. 正常退出与紧急处理

正常退出：

```bash
cd /opt/DREAM
bash tools/g1_fixed_map_relocalize_navigation_workflow.sh stop
```

软件紧急锁定：

```bash
curl -fsS -X POST -H 'Content-Type: application/json' -d '{}' \
  http://127.0.0.1:9882/lock-navigation
```

真实危险优先按物理急停。软件锁定的语义仍是停止导航并请求受控站立/停止，不替代现场物理急停和扶持。

## 16. Agent组最小实现清单

Agent组只需实现：

1. GET世界清单、地图和关系图；
2. 生成`map`帧目标；
3. POST导航并轮询到终态；
4. 到达后读取相机状态和RGB-D快照，必要时重新选观察点；
5. POST细检并轮询到终态；
6. 重新获取关系图；
7. 从`door_1.navigation_contract`读取两段门任务；
8. 依次完成门外普通移动、横移穿门、table1普通移动；
9. 所有门段使用同一个`task_id`并显式携带`route_phase`；任一段失败立即停止整个串行链；
10. 不连接5556、不直接发布ROS goal/cmd_vel/Token、不启动第二个相机驱动。
