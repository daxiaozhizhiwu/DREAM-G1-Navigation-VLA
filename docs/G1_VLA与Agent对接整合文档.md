# G1_VLA与Agent对接整合文档

> 本文由同主题阶段文档合并而成。各来源按文件名中的日期从新到旧排列；内容冲突或重复时，以靠前（更新）的来源为准。旧阶段内容仅用于追溯当时的实现、验证和故障背景。

## 来源与优先级

1. `G1_VLA_Demo快速恢复说明_20260822.md`
2. `G1_DREAM与Agent感知导航HTTP对接说明_20260821.md`
3. `DREAM导航细检双孪生与VLA合并进程问题交接_20260820.md`
4. `DREAM与VLA顺序交接_无相机联调操作说明_20260820.md`
5. `G1导航与VLA抓取_Topic快速对接说明_20260819.md`

---

## 来源：G1 VLA Demo 快速启动与安全恢复

> 原文件：`G1_VLA_Demo快速恢复说明_20260822.md`


日期：2026-08-22

#### 1. 一段式启动

```bash
cd /opt/DREAM

export SONIC_REAL_CONTROL_ACK=PHYSICAL_ESTOP_READY
export G1_REUSE_EXISTING_NX_SONIC_ACK=EXISTING_CONTROLLER_OWNERSHIP_AND_STAND_VERIFIED

export G1_ENABLE_VLA_HANDOFF=1
export G1_VLA_SEQUENTIAL_ACTION_HANDOFF=1
export G1_VLA_CAMERA_PIPELINE=disabled
export G1_VLA_HOST=192.168.0.194
export G1_VLA_USER=lgj_4090
export G1_VLA_SSH_IDENTITY=/home/dream/.ssh/id_ed25519

unset G1_REVIEWED_QUEUE_START_AT
unset DASHSCOPE_API_KEY

bash tools/g1_fixed_map_relocalize_navigation_workflow.sh start
```

仍须按现场流程完成两次Enter、POSE稳定、肩带/扶持确认、初始定位选择和定位审核。

#### 2. 正常Demo顺序

```text
Approve localization
→ Load table2 → table1 queue
→ Arm current leg
→ Execute current leg
→ table2到达并向VLA发送/nav_done
→ 等待VLA完成、/grasp_done和/navigation_port_ready
→ relay1 → relay2 → relay3横移 → table1自动串行
```

table2首次执行仍保留独立Arm和Execute。中继链正常情况下自动续航。

#### 3. 新增的安全恢复按钮

9882安全区新增：

```text
安全恢复当前段（保持SONIC站立）
```

适用状态：

- `stalled`；
- `timed_out`；
- `aborted`或Token/NX瞬断已经恢复；
- `ready_timeout`；
- `automatic_transition_blocked`；
- 到点后仅最终朝向没有完成；
- 重定位完成、操作者已经核对当前固定图姿态。

点击后系统按以下顺序处理：

1. 保持软件急停并取消失效旧目标；
2. 不停止SONIC、不结束NX控制器、不关闭5556控制链；
3. 从验收记录找出第一个尚未完成的审核队列段；
4. 使用当前可信固定图姿态重新规划该段；
5. 自动Arm；
6. 最多等待45秒Gateway和Token恢复；
7. 安全门通过后自动Execute。

按钮不会把失败伪造成到达，也不会跳过未完成点位。

#### 4. 按钮使用前必须确认

- 机器人处于稳定站立或NX本地看门狗站立保持；
- 现场扶持人员和物理急停人员就位；
- 9882固定图位置与真实位置一致；
- 当前路径方向无人员或临时障碍；
- VLA已经归还导航控制权。

如果页面显示以下任一VLA状态，不要点击恢复导航：

```text
waiting_nav_done_subscriber
waiting_vla_grasp_done
grasp_done_received
waiting_vla_navigation_port_ready
```

恢复接口会主动拒绝这些状态，防止导航和VLA同时控制。

#### 5. 软件急停语义

9882的`LOCK / CANCEL`和导航故障锁定只会：

- 撤销当前导航目标；
- 停止运动Token；
- 请求验证过的站立保持；
- 撤销Arm。

它不会主动关闭SONIC或断开NX站立控制，因此正常情况下不会因为软件锁定直接瘫倒。真实失稳、碰撞风险或控制异常仍必须优先使用物理急停并人工扶持。

#### 6. 本次Demo专项门限

- Web定位pose/odom/cloud新鲜度：`0.60 s`；
- Gateway全局姿态超时：`0.60 s`；
- NX `g1_debug`反馈超时：`1.75 s`；
- Gateway/Token自动续航等待：`45 s`；
- 普通导航停滞：`18 s`，但原地转向误差持续改善会被计为有效进展；
- 横移停滞：`45 s`；
- 到点最终姿态微调：`35 s`。

这些修改只覆盖现场实测通信抖动和转向/横移动作周期，不改变地图碰撞检查、定位置信度门限、VLA所有权仲裁和物理急停要求。

#### 7. 横移专项修正

relay2到relay3不再只循环侧移素材的中间权重转移片段，而是重复执行完整的：

```text
站立标记 → 进入侧步 → 侧步周期 → 退出 → 站立标记
```

停止命令仍会立即进入有界混合站立，不会等待整段素材播放完。

#### 8. 仍需重启的真实故障

只有以下情况才考虑停止流程并重启SONIC/G1：

- NX `g1_debug`持续不可用而不是偶发抖动；
- 5556实际被未知进程占用且无法确认所有权；
- NX控制器进程退出；
- 机器人无法保持稳定站立；
- 物理急停已触发且现场安全流程要求重新初始化。

普通停滞、规划超时、一次定位输入过期、一次Token反馈瞬断，不再要求先关闭全部进程或重启G1。

#### 9. 正常退出

```bash
cd /opt/DREAM
bash tools/g1_fixed_map_relocalize_navigation_workflow.sh stop
```

该命令锁定导航并关闭本机Token流，但保留NX验证过的站立看门狗。只有确认机器人已被可靠扶持且确实需要结束SONIC时，再执行：

```bash
bash tools/g1_fixed_map_relocalize_navigation_workflow.sh shutdown-sonic
```


---

## 来源：G1 DREAM 与 Agent 感知导航 HTTP 对接说明

> 原文件：`G1_DREAM与Agent感知导航HTTP对接说明_20260821.md`


日期：2026-08-21  
接口版本：`dream/g1-agent-*/v1`

#### 1. 本轮范围与不变项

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

#### 2. 主机与端口

| 服务 | 地址 | 说明 |
|---|---|---|
| DREAM 9882 | `http://192.168.0.185:9882` | 人工定位审核和现场安全状态 |
| Agent HTTP | `http://192.168.0.185:8001` | 世界状态、相机快照、导航、细检 |
| Rerun Web | `http://192.168.0.185:9876` | 多面板感知/关系图界面 |
| Rerun gRPC | `rerun+http://192.168.0.185:9877/proxy` | Rerun数据源 |

Agent组只调用8001，不直接调用9882，不连接5556。

#### 3. 启动模式隔离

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

#### 4. 启动指令（DREAM主机）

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

### 仅当确认当前NX SONIC就是本次已验证的站立控制器时设置；否则保持unset。
export G1_REUSE_EXISTING_NX_SONIC_ACK=EXISTING_CONTROLLER_OWNERSHIP_AND_STAND_VERIFIED

bash tools/g1_fixed_map_relocalize_navigation_workflow.sh start
```

注意：每条`export`必须独占一行。不要在反斜杠续行中插入空行，也不要把长确认字符串换行。

启动后仍按既有安全顺序完成两次Enter、POSE稳定、肩带确认、初始位姿选择和`Approve localization`。Agent可在Approve之前提交命令，命令会停留在`waiting_operator_approval`；首次人工Approve后服务自动完成Plan、Arm、Gateway/Token等待和Execute，不要求现场人工抢时间点击Arm。Agent模式不自动加载固定审核队列。

#### 5. 正确的Rerun界面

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

#### 6. HTTP通用规则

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

#### 7. 获取2D图和关系图

##### 7.1 世界清单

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

##### 7.2 下载

```bash
curl -fsS http://192.168.0.185:8001/map.yaml -o dream_map.yaml
curl -fsS http://192.168.0.185:8001/map.pgm -o dream_map.pgm
curl -fsS http://192.168.0.185:8001/total_scene_graph_latest.json \
  -o dream_relation_graph.json
```

`map.yaml`的`origin`、`resolution`和PGM图必须一起使用。关系图最初是冻结粗图加`door_1`；细检完成后同一URL返回最新细粒度关系图加`door_1`。

#### 8. `door_1`语义和穿门SOP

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

#### 9. 下发导航

兼容入口`POST /nav`和正式入口`POST /v1/navigation/goals`等价。

##### 9.1 table2附近的Agent决策点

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

##### 9.2 查询结果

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

##### 9.3 取消

```bash
curl -fsS -X POST http://192.168.0.185:8001/v1/navigation/cancel \
  -H 'Content-Type: application/json' \
  -d '{"command_id":"nav-table2-001"}' | jq
```

取消是安全锁定，不是“暂停后自动续跑”。如需继续，现场重新审核定位，并使用新的`command_id`重发目标。

#### 10. 相机共享与可见性检查

##### 10.1 架构

```text
单一D435i采集进程
 ├─ 细检worker / FoundationPose（本机帧扇出）
 ├─ Rerun rgb窗（只读最新帧）
 └─ Agent HTTP快照（只读文件）
```

Agent不启动RealSense驱动，不占用相机，不订阅并重编码第二套高带宽流。

##### 10.2 先检查新鲜度

```bash
curl -fsS http://192.168.0.185:8001/v1/camera/status | jq
```

只有`rgb/depth/intrinsics.available=true`且`age_sec`满足Agent SOP时才用于判断。建议现场决策要求RGB年龄小于1秒；超时或缺帧时不下发细检，可下发一个新观察点导航。

##### 10.3 获取同一组快照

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

#### 11. 下发细检并获取新关系图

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

#### 12. table2到table1完整下发顺序

##### 12.1 门外接近（普通移动）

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

##### 12.2 横移穿门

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

##### 12.3 table1（普通移动）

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

#### 13. 状态与故障处理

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

#### 14. 输出与验收文件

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

#### 15. 正常退出与紧急处理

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

#### 16. Agent组最小实现清单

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


---

## 来源：DREAM 导航—细检—双孪生与 VLA 合并进程问题交接

> 原文件：`DREAM导航细检双孪生与VLA合并进程问题交接_20260820.md`


日期：2026-08-20  
交接对象：VLA 组、DREAM 导航/细检/数字孪生组  
当前结论：ROS 2 交接协议兼容，但实机动作源、顶部相机和 VLA 实际状态适配尚未完成统一所有权设计；目前只证明了双方进程可并存，尚不能证明机器人能够安全地按阶段交接控制。

#### 1. 三台设备与当前职责

| 设备 | 地址 | 当前预期职责 |
|---|---|---|
| DREAM 本机 | `192.168.0.185` | 固定图重定位、规划导航、9882审核、细粒度识别、FoundationPose、Rerun、OmniGibson |
| VLA 主机 | `192.168.0.194`，用户 `lgj_4090` | GR00T/VLA策略推理、抓取、VLA完成证据和停止适配 |
| G1 NX | `192.168.0.240`，用户 `dev` | SONIC/WBC、机器人状态、顶部和左腕相机、灵巧手适配 |

固定图导航已经迁移到 DREAM 本机。VLA 主机不再承担全局规划、Dijkstra、nav2point或导航目标发布。

#### 2. 已核对的接口版本

VLA 组交付说明：

```text
/opt/sonic_wbc/g1_navigation_vla_bridge/使用说明.md
SHA256 61fa2166d8219fbbe2274c47873a063872acffb81f62ef0dfac48e046d987e97
```

DREAM 本机收到的说明：

```text
/opt/dream-workspace/使用说明.md
SHA256 61fa2166d8219fbbe2274c47873a063872acffb81f62ef0dfac48e046d987e97
```

两份说明内容一致。远端桥代码：

```text
/opt/sonic_wbc/g1_navigation_vla_bridge/vla_topic_bridge.py
SHA256 8549f759498f9e47453a00bfd554549a8081a20af1e27cd796fb16ca08978b72
```

远端自检已通过：

```text
VLA_BRIDGE_CHECK_OK
PROCESS_ISOLATION_OK
```

#### 3. 已经兼容、无需重做的 ROS 2 交接

DREAM 侧现有主流程已实现可选的：

```text
table2导航到达
→ 导航锁定
→ 细检完成
→ FoundationPose首个6D状态就绪
→ 确认远端订阅者存在
→ 连续三次发布 /nav_done=true
→ 保持导航锁定并等待 /grasp_done=true
→ 收到本轮有效成功事件后自动进入中继点链
```

双方以下接口一致：

| Topic | 类型 | 方向 |
|---|---|---|
| `/nav_done` | `std_msgs/msg/Bool` | DREAM → VLA桥 |
| `/grasp_done` | `std_msgs/msg/Bool` | VLA桥 → DREAM |

QoS均为：

```text
reliable + volatile + keep_last depth 10
```

DREAM侧具有以下保护：

- 只有table2真实导航到达、细检完成、6D初始化完成后才进入VLA事务；
- 发布`/nav_done`时导航处于锁定、未Arm、无在途目标；
- `/grasp_done`到达顺序不正确或不属于当前事务时会被忽略；
- VLA超时不会自动进入下一段；
- 保留一次人工放行方式，但人工放行会使迟到的VLA成功失效；
- VLA等待期间FoundationPose和双孪生保持运行。

因此Topic名称和基本完成事务无需重新设计。真正的阻塞位于Topic以下的机器人动作和相机数据层。

#### 4. 2026-08-20现场只读审计结果

##### 4.1 双方动作发布进程同时存在

DREAM 本机：

```text
192.168.0.185:5556 LISTEN
sonic_token_navigation_controller.py
```

VLA 主机：

```text
192.168.0.194:5556 LISTEN
rtc_inference.py
```

双方端口不发生操作系统级冲突，因为绑定在不同主机IP上。因此“两个进程可以同时启动”成立。

##### 4.2 NX 当前只消费 VLA 主机动作

NX现场连接全部指向：

```text
192.168.0.240 → 192.168.0.194:5556 ESTABLISHED
```

没有发现NX连接：

```text
192.168.0.240 → 192.168.0.185:5556
```

因此当前实际动作权属于VLA主机。此时DREAM导航即使正常Arm/Execute并生成Token，NX也不会消费本机185的动作流。

##### 4.3 VLA 当前状态

现场进程包括：

- RTC Policy Server，`127.0.0.1:5551`；
- `rtc_inference.py`，绑定`192.168.0.194:5556`；
- NX SONIC/WBC；
- NX顶部+左腕双相机服务器；
- NX LinkerHand VLA适配器，动作源为`tcp://192.168.0.194:5556`。

VLA日志显示：

```text
ZMQ action socket bound to tcp://192.168.0.194:5556
Starting C++ control loop in PLANNER mode...
Policy loop is paused - press 'p' to resume
```

这说明VLA策略当前暂停，但NX SONIC控制循环已由VLA主机启动并连接194。

##### 4.4 ROS 2 发现正常，但VLA事务Topic尚未出现

VLA主机能够看到DREAM本机Domain 50节点，跨机DDS发现正常。但现场未发现：

```text
/nav_done
/grasp_done
/vla/object_grasped
/vla/object_removed
/vla/arm_lowered
/vla/left_arm_joints
/vla/task_stop_requested
/vla/task_stopped
```

现场也未运行`vla_topic_bridge.py`。

#### 5. 合并阻塞一：SONIC动作源没有仲裁

##### 5.1 “NX能连接多台主机”需要分层理解

NX当然可以同时与多台主机进行SSH、ROS 2、TCP和ZMQ通信。但当前SONIC动作输入实例在启动参数中只配置一个`zmq_host:zmq_port`动作源。当前实例配置到194，因此不会自动接收185。

停止185发布端不会让NX自动改连194；停止194也不会让它自动回退185。靠重启NX SONIC并更换`--zmq-host`进行阶段切换可能中断站立控制，不应作为正式合并方案。

即使修改NX代码同时连接两个动作PUB，如果不做仲裁，两个64D Token流会交错进入WBC，同样不可接受。

##### 5.2 推荐架构

```text
DREAM导航Token ──→ 导航内部输入 ─┐
                                  ├→ 单一动作仲裁器 → 固定SONIC 5556端点 → NX
VLA策略Token ────→ VLA内部输入 ──┘
```

要求：

1. NX SONIC整个任务只连接一个固定动作端点；
2. 导航和VLA使用不同的内部输入端口；
3. 任意时刻只转发一个源；
4. table2/table1到达不等于立即切换，必须满足导航锁定、零速度、Token安全退出和目标源ready；
5. 切换间隙持续提供已验证的POSE/安全保持；
6. 两源同时声明active时fail closed；
7. VLA完成门通过后先停止VLA策略输出、收到`task_stopped`，再把动作权交回导航；
8. 仲裁器自身退出时不能停止SONIC，必须进入安全保持；
9. 每次切换写入带事务ID、源、时间和原因的审计日志。

不推荐方案：到点后停止/重启NX SONIC、改变`--zmq-host`，VLA结束后再重启回本机。

#### 6. 合并阻塞二：顶部D435i不是共享Topic链路

如果相机由一个ROS 2驱动发布Topic，两台主机确实可以同时订阅而不冲突。但当前实际链路不是这样。

VLA侧当前：

```text
NX nx_top_camera_server.py --camera-mode dual
顶部D435i 401622070679：/dev/video4 RGB
左腕D435：pyrealsense2
输出：NX tcp://0.0.0.0:5555 ZMQ相机服务
```

DREAM侧当前：

```text
NX RealSense RGB-D采集
直接打开顶部D435i 401622070679
输出彩色、注册深度、内参、相机时间戳到DREAM RGB-D relay
```

两边会尝试打开同一物理顶部D435i。VLA当前5555主要提供策略RGB，不能直接替代FoundationPose所需的注册深度与内参。

##### 推荐相机架构

NX只保留一个顶部D435i所有者，并同时扇出：

1. VLA需要的640×480、30 Hz顶部RGB；
2. DREAM需要的彩色、注册深度、内参和传感器时间戳；
3. 可使用ROS 2 Image/CameraInfo Topic，或一个源同时输出VLA ZMQ协议与DREAM RGB-D协议；
4. 两个消费者不得再次直接打开设备；
5. 相机服务退出或时间戳异常时，VLA和6D都必须fail closed。

仅让DREAM停止相机可避免设备冲突，但会破坏“VLA抓取期间继续6D同步”的目标，不作为完整方案。

#### 7. 合并阻塞三：VLA实际状态/停止适配器未在现场出现

交付桥要求以下真实证据：

| Topic | 所需真实来源 |
|---|---|
| `/vla/object_grasped` | 夹爪/抓取状态机确认已可靠夹住 |
| `/vla/object_removed` | 抓住后确认物体已离开原位置 |
| `/vla/arm_lowered` | 机械臂已回到下垂安全姿态 |
| `/vla/left_arm_joints` | 实测左臂关节`JointState` |
| `/vla/task_stopped` | 本轮策略已停止输出的真实回执 |

桥会发布：

```text
/vla/task_stop_requested=true
```

但当前远端代码审计只发现桥、说明和桥单元测试；没有在实际VLA源码中发现上述Topic发布者或停止请求消费者。VLA推理进程启动后，Topic仍未出现，说明这不是单纯“VLA没启动”的问题。

请VLA组提供以下信息之一：

1. 实际适配器的源码路径和启动命令；或
2. 若尚未部署，请补充一个只管理本轮VLA状态机、不停止SONIC的适配器。

桥本身不启动VLA，也不会解除当前`Policy loop is paused`。完整自动流程还需要：

- 实际VLA适配器订阅`/nav_done`并安全启动/恢复本轮策略；或
- 新增明确的`/vla/task_start_requested`事务事件。

#### 8. table2与table1是否都需要VLA操作

当前Topic合同和DREAM实现只定义一轮：

```text
table2完成 → /nav_done → VLA抓取 → /grasp_done → 导航到table1
```

如果table1只进行细检，不需要第二轮VLA，当前一次性合同足够。

如果table1也需要VLA操作，则必须扩展为两轮事务。建议至少包含：

```text
transaction_id
target_id = table_2 | table_1
event sequence
```

继续只用`Bool`且复用同一常驻桥，会有第一轮迟到消息释放第二轮的风险。可选方案：

- 每个目标重启一次一次性桥，并严格等待旧DDS实体消失；或
- 使用带事务ID的标准字符串/JSON事件；或
- 双方共同定义一个很小的自定义消息。

#### 9. 双方建议分工

##### VLA组

1. 明确是否只在table2操作，还是table1也操作；
2. 提供实际VLA状态/停止适配器路径和启动命令；
3. 实现`nav_done`后的本轮策略启动/解除pause；
4. 与DREAM组共同确定单一SONIC动作仲裁端及内部端口；
5. 将顶部D435i改为单一所有者和双消费者fanout；
6. 提供动作停止、相机、夹爪和关节状态的真实日志。

##### DREAM组

1. 保持固定图导航、细检和6D同步入口；
2. 保持VLA交接默认关闭；
3. 在动作仲裁完成后，把导航Token接入仲裁器内部导航端口；
4. 接入共享RGB-D输出，VLA阶段继续FoundationPose；
5. 保留9882人工放行作为VLA失败后的显式人工恢复，不伪造VLA成功；
6. 完成无运动、支架和完整实机分级测试。

#### 10. 分阶段验收计划

##### A. 离线静态验收

- 双方脚本静态检查与单元测试通过；
- 动作仲裁器证明只有一个外部5556；
- VLA适配器没有`kill SONIC`、重启SONIC或直接切换NX动作主机的路径；
- 相机只有一个设备打开者。

##### B. G1断电的跨机Topic验收

- Domain 50双向发现；
- `/nav_done`只能开启当前事务；
- 顺序错误、缺条件和超时均不发布`/grasp_done`；
- `task_stopped`缺失时拒绝成功；
- 旧事务消息不能释放新事务。

##### C. 无机器人动作的仲裁器测试

- 使用合成Token源，不连接5556运动端；
- 验证导航→保持→VLA→保持→导航的切换顺序；
- 双源并发时输出保持并报警；
- 源断流、仲裁器重启和网络抖动均fail closed。

##### D. 相机共享测试

- NX只有一个D435i持有者；
- VLA RGB连续率满足模型要求；
- DREAM RGB-D、深度、内参与时间戳连续；
- 同时运行时无USB占用、无第二驱动、无帧时间倒退；
- FoundationPose在VLA运行期间持续更新。

##### E. 支架/肩带实机测试

- 现场急停人员就位；
- 导航和VLA分别获得动作权，但不允许自动跨阶段；
- 验证动作权切换时持续站立；
- 验证VLA停止回执后无残留策略Token；
- 验证返回导航后第一条命令不会复活旧目标。

##### F. 完整流程

```text
本机导航到table2
→ 导航锁定
→ 细检和6D ready
→ /nav_done
→ 仲裁到VLA
→ VLA抓取
→ 手臂下垂且稳定4秒
→ task_stop_requested/task_stopped
→ /grasp_done
→ 仲裁回导航
→ relay1 → relay2 → relay3 → table1
→ table1细检/可选第二轮VLA
```

#### 11. 当前禁止事项

在上述阻塞解决和分级验收通过前：

- DREAM侧不要设置`G1_ENABLE_VLA_HANDOFF=1`进行真实自动运动；
- NX连接194时不要从DREAM 9882执行导航；
- NX连接185时不要恢复VLA策略；
- 不要通过停止/重启SONIC切换动作主机；
- 不要同时启动两套顶部D435i驱动；
- 不要用手工发布五个VLA证据Topic冒充真实抓取成功。

#### 12. VLA组回复清单

请VLA组回复以下信息后继续合并：

1. table1是否也需要VLA操作；
2. 实际状态/停止适配器源码路径；
3. 实际适配器启动命令；
4. `/nav_done`如何启动或解除pause；
5. 单一SONIC动作仲裁器部署在哪台设备；
6. 仲裁器外部固定端点和两个内部输入端点；
7. 顶部D435i共享方案以及DREAM深度输出接口；
8. 一轮真实任务所有Topic和动作权切换日志；
9. 失败、超时和急停时各组件的确切行为。

收到以上信息后，DREAM组可继续完成代码串联、跨机无运动测试、支架测试和最终双主机运行手册。


---

## 来源：DREAM 与 VLA 顺序交接：无相机联调操作说明

> 原文件：`DREAM与VLA顺序交接_无相机联调操作说明_20260820.md`


日期：2026-08-20

#### 1. 本轮范围

本轮用于验证：

```text
DREAM导航到table2
→ 194释放导航转发端口
→ VLA接管并完成任务
→ VLA操作者确认完成并停止VLA client
→ 194恢复导航转发
→ DREAM自动经过relay1、relay2、relay3到table1
```

本轮显式关闭DREAM顶部D435i、细检、FoundationPose和物体6D。VLA可以继续使用其NX顶部/左腕相机。OmniGibson只显示G1和静态审核环境，不显示实时可乐罐6D。

本轮只在table2进行一次VLA交接；table1到达后结束导航队列。

#### 2. 成功合同

DREAM不订阅VLA内部夹取判据，只接受：

```text
/grasp_done=true
```

但恢复导航还必须同时观察到当前事务中的：

```text
/vla/navigation_port_ready=true
```

缺少端口归还事件时，即使收到`/grasp_done`，DREAM也保持导航锁定。

当前VLA核心桥仍要求细分证据。本轮由VLA现场操作者作为任务完成权威：确认任务完成后，显式请求VLA停止；确认端口已归还后再发布`/grasp_done=true`。

#### 3. 启动前共同检查

- 物理急停人员到位；
- 肩带在初始POSE和控制权切换验证完成前保持连接；
- NX SONIC只运行一个实例，固定连接`192.168.0.194:5556`；
- VLA旧会话`groot_g1_real`已经退出；
- 不同时运行两套D435i驱动；
- DREAM旧工作流会话已正常停止；
- 不设置`G1_REVIEWED_QUEUE_START_AT`，从table2开始完整测试。

#### 4. VLA主机操作

以下命令在`lgj_4090@192.168.0.194`执行。

##### 4.1 环境

```bash
cd /opt/sonic_wbc

export ROS_DOMAIN_ID=50
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
set -Eeuo pipefail
```

##### 4.2 确认NX SONIC固定连接194

```bash
cd /opt/sonic_wbc/GR00T-WholeBodyControl

NX_HOST=192.168.0.240 NX_USER=dev \
  bash G1-Nav-master/scripts/run_nx_sonic_navigation.sh status
```

若SONIC已经运行，不要重复启动。若本轮由VLA组按其安全流程新启动，必须使用：

```bash
WORKSTATION_HOST=192.168.0.194
```

并等待`Init Done`和NX-local watchdog就绪。

##### 4.3 预加载VLA，不占用5556

```bash
cd /opt/sonic_wbc/g1_navigation_vla_bridge

export INFERENCE_MODE=rtc
export INFERENCE_PROFILE=dual
export MODEL_PATH=/opt/sonic_wbc/ckpt/checkpoint-15000
export PROMPT='Pick up the Coke can from the table.'

./run_staged_vla_stack.sh prepare
```

预期：

```text
STAGED_VLA_PREPARED
VLA action client is NOT running
```

##### 4.4 启动导航动作转发器

终端A：

```bash
cd /opt/sonic_wbc
g1_navigation_vla_bridge/run_sequential_navigation_action_relay.sh
```

预期：

```text
navigation_relay_opened
source=tcp://192.168.0.185:5556
output=tcp://192.168.0.194:5556
```

##### 4.5 启动VLA自动启停适配器

终端B：

```bash
cd /opt/sonic_wbc
g1_navigation_vla_bridge/run_vla_keyboard_task_adapter.sh
```

预期：

```text
VLA_KEYBOARD_ADAPTER_READY
Waiting for /vla/task_start_requested
```

##### 4.6 启动核心桥

终端C：

```bash
cd /opt/sonic_wbc
g1_navigation_vla_bridge/run_vla_handoff_bridge.sh
```

该桥负责`nav_done → port_released → task_start_requested`。本轮完成时不依赖其四个细分证据，由操作者执行第7节的完成确认。

##### 4.7 VLA侧只读状态检查

终端D：

```bash
cd /opt/sonic_wbc

./g1_navigation_vla_bridge/run_staged_vla_stack.sh status
ss -ltnp | grep ':5556'
```

导航阶段，5556必须属于`sequential_navigation_action_relay.py`，不得属于`rtc_inference.py`。

#### 5. DREAM本机启动

若存在旧会话，先在确认机器人被安全保护后执行：

```bash
cd /opt/DREAM
bash tools/g1_fixed_map_relocalize_navigation_workflow.sh stop
```

这不会主动停止NX SONIC。

随后执行：

```bash
cd /opt/DREAM

export SONIC_REAL_CONTROL_ACK=PHYSICAL_ESTOP_READY
export G1_REUSE_EXISTING_NX_SONIC_ACK=EXISTING_CONTROLLER_OWNERSHIP_AND_STAND_VERIFIED

export G1_ENABLE_VLA_HANDOFF=1
export G1_VLA_SEQUENTIAL_ACTION_HANDOFF=1
export G1_VLA_CAMERA_PIPELINE=disabled
export G1_VLA_HOST=192.168.0.194
export G1_VLA_USER=lgj_4090
export G1_VLA_SSH_IDENTITY=/home/dream/.ssh/id_ed25519

unset G1_REVIEWED_QUEUE_START_AT
unset DASHSCOPE_API_KEY

bash tools/g1_fixed_map_relocalize_navigation_workflow.sh start
```

启动器必须先显示：

```text
Sequential VLA ownership precheck PASS
```

若提示NX未连接194、VLA顺序进程不完整或仍有旧`rtc_inference.py`，不要绕过门禁。

本机适配器窗口仍按原流程：

1. 第一次Enter：初始接管/PLANNER稳定；
2. 保持肩带；
3. 第二次Enter：进入POSE；
4. 人工确认稳定承重后才移除肩带并确认strap-check。

无相机模式不会要求DashScope API Key，也不会启动DREAM D435i、细检、FoundationPose或物体6D。

#### 6. DREAM导航到table2

1. 打开`http://127.0.0.1:9882`；
2. 在2D图点击粗初始位置，再点身体前方；
3. 等定位绿色且稳定；
4. 点击`Approve localization`；
5. 确认当前目标是table2；
6. 点击`Arm current leg`并确认；
7. 点击`Execute current leg`并确认。

table2真实到达后：

- DREAM立即锁定导航、软件急停并取消旧目标；
- 不进入细检和6D；
- 9882显示VLA等待；
- DREAM发布`/nav_done=true`；
- 194转发器释放5556；
- 核心桥请求VLA开始；
- 键盘适配器执行`activate → k → i → p`；
- VLA client接管194:5556。

此时不要在9882点击Arm或Execute。

#### 7. VLA完成后的人工权威确认

VLA操作者必须先从VLA画面和机器人实际状态确认任务完成、机械臂已进入可安全停止策略的状态。

然后在VLA主机新终端执行整段命令：

```bash
cd /opt/sonic_wbc

set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID=50
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
set -Eeuo pipefail

task_stopped_log="/tmp/vla_task_stopped_$$.log"
port_ready_log="/tmp/vla_navigation_port_ready_$$.log"

timeout 30 ros2 topic echo --once \
  /vla/task_stopped std_msgs/msg/Bool >"$task_stopped_log" &
task_wait_pid=$!

timeout 30 ros2 topic echo --once \
  /vla/navigation_port_ready std_msgs/msg/Bool >"$port_ready_log" &
port_wait_pid=$!

sleep 1
ros2 topic pub --once \
  /vla/task_stop_requested std_msgs/msg/Bool '{data: true}'

wait "$task_wait_pid"
wait "$port_wait_pid"

grep -Fq 'data: true' "$task_stopped_log"
grep -Fq 'data: true' "$port_ready_log"

ros2 topic pub --once \
  /grasp_done std_msgs/msg/Bool '{data: true}'
```

任何`timeout`、`wait`或`grep`失败都会立即停止该段脚本，不得发布`/grasp_done`。

完成顺序应为：

```text
task_stop_requested
→ Policy loop paused
→ VLA client退出并释放194:5556
→ task_stopped
→ 导航转发器重新绑定194:5556并收到185安全帧
→ navigation_port_ready
→ grasp_done
```

#### 8. 自动恢复导航

DREAM只有同时收到本轮：

```text
/vla/navigation_port_ready=true
/grasp_done=true
```

才自动执行：

```text
relay1 → relay2 → relay3 → table1
```

中继点无需人工Arm/Execute。table1到达后队列完成；本轮不进行table1细检或第二轮VLA。

#### 9. 状态判断

9882关键状态：

- `waiting_vla_grasp_done`：VLA任务进行中；
- `waiting_vla_navigation_port_ready`：对方报告完成，但导航端口尚未归还；
- `navigation_released`：两个成功条件齐全，准备进入中继链；
- `port_ready_timeout_manual_available`：端口归还超时，禁止自动导航。

VLA关键状态：

- 导航阶段：194:5556由转发器占用；
- VLA阶段：194:5556由`rtc_inference.py`占用；
- VLA完成后：转发器重新占用194:5556；
- 任意时刻不允许两个发布者同时拥有194:5556。

#### 10. 急停边界

- 导航阶段：9882 `LOCK / CANCEL`有效；
- VLA阶段：导航转发器已经关闭，9882不能停止VLA动作；
- VLA阶段异常必须使用现场物理急停，并由VLA操作者暂停策略；
- 不得通过停止NX SONIC实现动作源切换；
- 不得在端口未归还时手工Arm下一段导航。

#### 11. 正常结束

机器人安全停稳并受保护后，本机：

```bash
cd /opt/DREAM
bash tools/g1_fixed_map_relocalize_navigation_workflow.sh stop
```

VLA主机由VLA操作者依次结束桥、适配器、转发器，然后：

```bash
cd /opt/sonic_wbc/g1_navigation_vla_bridge
./run_staged_vla_stack.sh stop
```

以上不会主动停止NX SONIC。NX SONIC只按原项目独立安全流程处理。

#### 12. 输出与日志

DREAM：

```text
/opt/DREAM/debug/g1_prebuilt_relocalize_reviewed_queue_<时间>/
  web/vla_handoff_events.jsonl
  web/latest_status.json
  web/reviewed_queue_progress.jsonl
  full_twin/active_object/twin/live/
```

VLA：

```text
/opt/sonic_wbc/project_logs/navigation_vla_bridge/
/opt/sonic_wbc/project_logs/groot_n17_handoff/
```


---

## 来源：G1 导航与 VLA 抓取快速对接说明

> 原文件：`G1导航与VLA抓取_Topic快速对接说明_20260819.md`


日期：2026-08-19
目标：最快完成“桌前导航 → VLA 抓可乐 → 会议室导航”Demo 联调。只用 ROS 2 Topic、外层 wrapper 和进程退出码，不改成 Action/Service，不引入自定义消息或复杂状态机。

#### 1. 最小流程

```text
VLA 机先启动 wrapper，等待 /nav_done
              ↓
我方导航到桌前固定目标点
              ↓ 成功到达（包括要求的最终朝向）
我方启动并确认 6D 位姿同步可用
              ↓
我方发布 /nav_done = true
              ↓
VLA wrapper 启动现有可乐抓取命令
              ↓ 抓取成功，VLA 命令以退出码 0 结束
VLA wrapper 发布 /grasp_done = true，然后退出 0
              ↓
我方停止 6D 同步，启动第二段导航
              ↓
到达会议室固定目标点；我方总控退出 0，任务结束
```

若任一步失败，只退出非零码，不发布对应的成功 Topic，也不自动执行后续步骤。

#### 2. Topic 协议

两台电脑只需安装 ROS 2 标准包 `std_msgs`，不需要同步自定义接口仓库。

| Topic | 类型 | 发布方 | 含义 |
|---|---|---|---|
| `/nav_done` | `std_msgs/msg/Bool` | 我方 | `data: true`：第一段导航完整成功，G1 已在桌前稳定停住，6D 位姿同步已启动并可用，VLA 可以开始抓取 |
| `/grasp_done` | `std_msgs/msg/Bool` | VLA 方 | `data: true`：可乐已抓取成功，机械臂已进入可安全结束 VLA 进程的稳定状态，我方可以启动第二段导航 |

约定：

- 只发送 `true`；不发送 `false` 表示失败或复位。
- 两个 Topic 都是一次性“成功事件”，不是持续状态。QoS 使用 ROS 2 默认的 reliable + volatile + depth 10。
- 一次 wrapper 进程只处理一次事件；重复的 `true` 必须忽略。
- 不使用 transient-local，避免上一次 Demo 的旧消息在重启后误触发。
- 失败通过进程非零退出码和日志表达，失败时禁止发布成功 Topic。
- 当前协议只支持同一时间运行一个 Demo。失败后双方 wrapper 都重启，不做中途续跑。

#### 3. 双方需要做什么

##### 我方（导航/G1）

1. 保留现有两个写死的导航目标：桌前、会议室。
2. 第一段导航仅在现有 `/g1pilot/goal_reached` 为 `true` 且最终朝向也满足条件后，认定成功。
3. 第一段成功后启动现有 6D 同步入口，并确认其 ready，再发布 `/nav_done=true`。当前可复用：

   ```bash
   cd /opt/DREAM
   G1_TWO_COKE_POSE_MODE=fixed_map \
     bash tools/run_g1_two_coke_pose_sync_fast.sh
   ```

4. 发布 `/nav_done` 后等待 `/grasp_done=true`；等待期间禁止派发第二个导航目标。
5. 收到 `/grasp_done` 后停止 6D 同步，再执行会议室导航。若第二段仍需显示已抓可乐的 6D 位姿，则将停止动作推迟到整项任务结束即可，Topic 协议不变。
6. 第二段成功后总控进程退出 0；任一导航失败、超时或定位丢失则退出非零并保持第二段不启动。

##### VLA 方

1. 提供一条可由 shell 启动的现有抓取命令，例如：

   ```bash
   bash run_coke_grasp.sh
   ```

2. 现有 VLA 代码无需接 ROS 2 Topic；只需保证：

   - 真正抓取成功且机械臂稳定后，任务进程退出 0；
   - 抓取失败、超时、感知失败或被中断时，退出非零；
   - 成功后不再进入常驻主循环。如果当前成功分支会一直循环，只在该分支末尾增加正常 `return`/`sys.exit(0)`。

3. 使用下面的薄 wrapper：先等待 `/nav_done=true`，再启动现有 VLA 命令；VLA 命令退出 0 后发布 `/grasp_done=true`，随后 wrapper 自身退出 0。
4. 如果 VLA 进程负责维持机械臂力控/夹持，不能直接退出；应先切换到底层稳定保持模式，再返回 0。不得为了满足退出要求直接撤掉必要控制。

#### 4. 两台电脑统一 ROS 2 环境

当前我方正式导航环境为 ROS 2 Humble、Domain 50、Fast DDS。双方每个联调终端都执行：

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=50
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_LOCALHOST_ONLY=0
```

若终端之前使用过其他 Domain/RMW，可先执行一次 `ros2 daemon stop`，然后重新打开终端或重新导出以上变量。

#### 5. VLA 端最简 Python wrapper

保存为 `vla_topic_wrapper.py`。它不修改 VLA 代码，只根据退出码做串联。

```python
#!/usr/bin/env python3
import argparse
import subprocess
import sys
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("vla_command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    vla_command = list(args.vla_command)
    if vla_command[:1] == ["--"]:
        vla_command = vla_command[1:]
    if not vla_command:
        parser.error("usage: vla_topic_wrapper.py -- <VLA command ...>")

    rclpy.init()
    node = Node("vla_demo_wrapper")
    nav_ready = False

    def on_nav_done(msg):
        nonlocal nav_ready
        if msg.data:
            nav_ready = True

    # 默认 QoS：reliable、volatile、depth=10
    subscription = node.create_subscription(
        Bool, "/nav_done", on_nav_done, 10
    )
    grasp_pub = node.create_publisher(Bool, "/grasp_done", 10)

    node.get_logger().info("waiting for /nav_done=true")
    try:
        while rclpy.ok() and not nav_ready:
            rclpy.spin_once(node, timeout_sec=0.2)
        if not nav_ready:
            node.get_logger().warning("ROS shutdown before /nav_done")
            return 130

        node.get_logger().info("nav done; starting VLA task")
        result = subprocess.run(vla_command, check=False)
        if result.returncode != 0:
            node.get_logger().error(
                f"VLA failed with exit code {result.returncode}; "
                "not publishing /grasp_done"
            )
            return result.returncode or 1

        # 等待我方 /grasp_done 订阅者被 DDS 发现，最多 10 秒。
        deadline = time.monotonic() + 10.0
        while grasp_pub.get_subscription_count() == 0 and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        if grasp_pub.get_subscription_count() == 0:
            node.get_logger().error(
                "no /grasp_done subscriber; refusing to report success"
            )
            return 3

        # 连发 3 次只用于抗首次发现抖动；我方按一次性事件去重。
        for _ in range(3):
            grasp_pub.publish(Bool(data=True))
            rclpy.spin_once(node, timeout_sec=0.1)
            time.sleep(0.2)
        node.get_logger().info("published /grasp_done=true; exiting")
        return 0
    except KeyboardInterrupt:
        node.get_logger().warning("interrupted; not publishing /grasp_done")
        return 130
    finally:
        # 保留局部变量，避免订阅对象在运行期间被回收。
        _ = subscription
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
```

启动示例：

```bash
chmod +x vla_topic_wrapper.py
./vla_topic_wrapper.py -- bash run_coke_grasp.sh
```

若 VLA 是 Python 入口：

```bash
./vla_topic_wrapper.py -- python3 run_vla.py --task grasp_coke
```

#### 6. 我方最简 Shell 串联示意

下面只展示串联关系。`run_nav_to_table.sh` 和 `run_nav_to_meeting_room.sh` 代表我方现有固定点导航入口，必须做到“成功到达返回 0，失败返回非零”。真实运动仍按我方既有定位审批、Arm、Execute 和急停流程执行。

```bash
#!/usr/bin/env bash
set -Eeuo pipefail

source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=50
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_LOCALHOST_ONLY=0

cd /opt/DREAM
pose_sync_pid=""

cleanup() {
  if [[ -n "$pose_sync_pid" ]] && kill -0 "$pose_sync_pid" 2>/dev/null; then
    kill -INT "$pose_sync_pid" 2>/dev/null || true
    wait "$pose_sync_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

### 第一段：只有完整到达才返回 0。
bash ./run_nav_to_table.sh

### 到桌前后开启 6D；固定图模式复用当前定位结果。
G1_TWO_COKE_POSE_MODE=fixed_map \
  bash tools/run_g1_two_coke_pose_sync_fast.sh &
pose_sync_pid=$!

### 等待 FoundationPose 健康端点；失败则整个脚本退出，不触发 VLA。
/opt/miniforge3/envs/dream/bin/python \
  tools/wait_for_zmq_health.py \
  --endpoint tcp://127.0.0.1:26128 \
  --timeout-sec 180 \
  --process-pid "$pose_sync_pid"

### VLA wrapper 应已先启动。最多等 30 秒建立订阅关系并发送一次事件。
timeout 30s ros2 topic pub --once \
  /nav_done std_msgs/msg/Bool '{data: true}'

### 最长等待 10 分钟。超时返回 124，set -e 会阻止第二段导航。
timeout 600s ros2 topic echo --once \
  /grasp_done std_msgs/msg/Bool

### VLA 已结束，停止仅为抓取阶段开启的 6D 同步。
cleanup
pose_sync_pid=""

### 第二段。
bash ./run_nav_to_meeting_room.sh
echo "whole demo completed"
```

说明：`ros2 topic echo --once` 会在收到第一条消息后退出；按本协议没人发送 `false`，因此无需额外解析。第一轮现场联调建议在发布 `/nav_done` 前人工看一眼 6D 跟踪画面确已刷新；确认启动时间稳定后再完全无人值守。

#### 7. 双方启动顺序

严格按以下顺序：

1. 双方设置相同 ROS 环境，确认 IP 可达。
2. 我方先启动 G1 底层、定位和导航所需现有进程，但暂不派发桌前目标。
3. **VLA 方先启动 `vla_topic_wrapper.py`**，日志停在 `waiting for /nav_done=true`。
4. 我方用 `ros2 topic info -v /nav_done` 确认能看到 VLA 订阅者。
5. 我方启动总控/第一段导航。
6. 第一段到达后，我方启动 6D，同步 ready 后发布 `/nav_done`。
7. VLA 自动抓取；成功后发布 `/grasp_done` 并退出。
8. 我方收到事件后停止 6D、执行会议室导航；到达后我方总控退出。

#### 8. 联调步骤

##### A. 先只测跨机 Topic，不运行机器人和 VLA

VLA 机：

```bash
ros2 topic echo /nav_done std_msgs/msg/Bool
```

我方：

```bash
ros2 topic pub --once /nav_done std_msgs/msg/Bool '{data: true}'
```

应在 VLA 机看到 `data: true`。然后反向测试：

我方：

```bash
ros2 topic echo /grasp_done std_msgs/msg/Bool
```

VLA 机：

```bash
ros2 topic pub --once /grasp_done std_msgs/msg/Bool '{data: true}'
```

##### B. 用假 VLA 命令测试退出码

成功路径：

```bash
./vla_topic_wrapper.py -- bash -c 'echo mock-grasp; sleep 2; exit 0'
```

失败路径：

```bash
./vla_topic_wrapper.py -- bash -c 'echo mock-failure; sleep 2; exit 7'
```

成功路径必须发布 `/grasp_done` 并退出 0；失败路径必须不发布，且 wrapper 退出 7。

##### C. 接真实 VLA，但先不走第二段导航

1. 我方将会议室导航命令临时替换成 `echo mock-nav2`。
2. 完成一次桌前导航和真实抓取。
3. 核对 VLA 只启动一次、6D 在抓取全过程更新、`/grasp_done` 后 VLA 退出。
4. 最后恢复真实会议室固定点导航，执行完整 Demo。

#### 9. 现场注意事项

- 两端 `ROS_DOMAIN_ID`、`RMW_IMPLEMENTATION`、`ROS_LOCALHOST_ONLY` 必须一致；网络互通不等于 DDS 一定可发现。看不到 Topic 时先查防火墙、组播和多网卡绑定。
- 用 `ros2 topic info -v /nav_done`、`ros2 topic info -v /grasp_done` 检查跨机发布者/订阅者，不要只看本机 `topic list`。
- 必须先启动 VLA 订阅端，再允许我方发布 `/nav_done`。volatile 一次性消息不会补发给迟到的订阅者。
- 两边不要同时启动两个同名 wrapper。重复消息由 wrapper 去重，但重复进程仍可能启动两份 VLA。
- `/nav_done` 只代表第一段成功，不代表第二段；`/grasp_done` 只代表抓取成功，不表示“VLA 正在运行”。
- 我方在等待 `/grasp_done` 时必须保持导航锁定。VLA 失败、超时、Ctrl-C 或断网都不能触发第二段。
- 发布 `/grasp_done` 前，VLA 必须确认物体已夹稳、机械臂处于可退出的稳定状态；“检测到可乐”不等于“抓取成功”。
- Topic 只是流程触发，不替代双方原有安全门禁、急停、碰撞保护和人工监护。
- 首轮完整实机联调保留双方终端日志，并分别记录第一段到达、`nav_done`、VLA 退出码、`grasp_done` 和第二段到达的时间。

#### 10. 最终验收条件

- VLA wrapper 在 `/nav_done` 前不会启动抓取。
- 第一段导航失败时，不出现 `/nav_done`。
- 6D 同步覆盖从 `/nav_done` 到 `/grasp_done` 的整个 VLA 执行区间。
- VLA 退出码 0 时才发布 `/grasp_done`；非零时不发布。
- 我方只在收到 `/grasp_done=true` 后启动会议室导航。
- 第二段到达后所有任务 wrapper 正常退出，不残留 VLA 任务进程。

#### 11. 2026-08-19 我方已实现的统一主流程接口

已实现，默认关闭，不会在未显式启用时发现或连接 VLA 主机。

我方接口位于：

```text
tools/g1_hybrid_localization_web_view.py
tools/g1_fixed_map_relocalize_navigation_workflow.sh
```

VLA 主机可直接使用的薄 wrapper：

```text
tools/g1_vla_topic_wrapper.py
```

显式启用我方握手：

```bash
export G1_ENABLE_VLA_HANDOFF=1
export G1_VLA_NAV_DONE_TOPIC=/nav_done
export G1_VLA_GRASP_DONE_TOPIC=/grasp_done
export G1_VLA_SUBSCRIBER_WAIT_TIMEOUT_SEC=30
export G1_VLA_GRASP_TIMEOUT_SEC=600
```

不设置 `G1_ENABLE_VLA_HANDOFF=1` 时，保持本地人工测试路径：table2 细检完成后，
在 9882 点击一次 `Operator continue to next point`，系统自动进入
`relay1 -> relay2 -> table1`，两个中继点不需要 Arm/Execute。

启用 VLA 时的严格时序：

1. table2 必须完成位置和最终朝向到达；
2. 导航清 Path、软件急停并锁定；
3. VLM/SAM2/FoundationPose 完成当前可乐初始化，细检 HOLD 已释放；
4. 发现 `/nav_done` 订阅者后，我方连发三次 `true`；
5. 在本轮 `nav_done` 之前到达的 `grasp_done` 一律忽略；
6. 等待 `grasp_done` 期间导航锁定，6D 位姿同步持续运行；
7. 只有首个匹配的 `grasp_done=true` 可放行 relay1；重复成功消息忽略；
8. relay1、relay2 自动续航，table1 仍保留最终朝向和细检。

安全限制：一旦 `nav_done` 已发布，表示 VLA 可能正在控制手臂，9882 不允许
人工强行放行导航。VLA 失败、超时或断网均保持导航锁定，需要确认 VLA
已退出后重启本轮流程，不把超时伪造为抓取成功。

相机共享约定：我方不在 table2 到达时再启动第二个相机进程。统一主流程已有
唯一 RGB-D relay，并发布标准 ROS 图像 Topic：

```text
/g1_operation/color/image_raw
/g1_operation/depth/image_rect_raw
/g1_operation/color/camera_info
/g1_operation/depth/camera_info
```

VLA 如需同一 D435i 画面，应订阅这些 Topic，不得再独占打开相机设备。若 VLA 方的
实际图像 Topic 名称或 QoS 不同，双方联调前只增加可配置的订阅适配层，不启动
第二个 RealSense owner。

每轮审计记录：

```text
<mission>/web/vla_handoff_events.jsonl
<mission>/web/latest_status.json
<mission>/full_twin/active_object/foundationpose/report.json
<mission>/full_twin/active_object/twin/live/omnigibson/report.json
```
