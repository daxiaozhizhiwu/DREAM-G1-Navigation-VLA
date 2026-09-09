# G1 DREAM 导航与 Agent 统一任务编排对接说明

日期：2026-08-27  
面向：Agent组、VLA组、DREAM感知导航组  
接口基线：`dream/g1-agent-*/v1`

## 1. 最新架构结论

接入Agent后，Agent是唯一的任务级流程所有者。

```text
Agent决定下一步做什么
├─ 调用DREAM执行安全导航
├─ 调用VLA执行抓取/操作
├─ 根据各服务的真实结果决定是否继续
└─ 任一阶段失败则停止后续调度
```

DREAM导航不得再因为“到达table2”而自动触发VLA。VLA也不得在没有Agent任务请求时，因为监听到旧的`/nav_done`锁存消息而自行执行。

“控制权交给大脑”指任务编排权，不表示大脑直接控制电机：

- Agent不连接5556；
- Agent不发布ROS goal、cmd_vel或Token；
- Agent不解除软件急停；
- Agent不绕过9882定位审核、Gateway、Token和碰撞门；
- Agent通过DREAM导航HTTP和VLA任务HTTP请求能力；
- 底层动作源切换继续由经过验证的动作端口仲裁器完成。

## 2. 三方职责

| 模块 | 负责 | 不负责 |
|---|---|---|
| Agent | 理解SOP、读取世界状态、拆解任务、依次调用导航/VLA、失败短路、维护task_id | 5556、cmd_vel、Token、SONIC启停、定位批准 |
| DREAM | 固定图、关系图、重定位、9882审核、路径规划、导航执行、导航结果 | 自动触发VLA、决定抓取时机、决定失败后跳过哪一步 |
| VLA | 相机/策略、抓取或操作、抓取结果、释放动作端口 | 全局导航、Dijkstra、门段规划、自动决定下一导航目标 |
| 动作仲裁层 | 保证导航与VLA不能同时占用SONIC动作入口 | 任务语义决策 |
| 现场操作者 | 初始定位审核、实体急停、肩带/扶持、危险处置 | 自动任务规划 |

## 3. 当前已存在与待修改的能力

### 3.1 DREAM当前已存在

- Agent HTTP：`http://192.168.0.185:8001`；
- 9882安全控制页：`http://192.168.0.185:9882`；
- Rerun：`http://192.168.0.185:9876`；
- 地图YAML/PGM和关系图读取；
- Agent导航命令事务；
- 通过9882完成Plan、Arm、Gateway/Token等待和Execute；
- 导航真实成功、失败和取消返回；
- 门外接近、横移穿门、table1顺序安全合同；
- 细检和6D会话门接口基础。

### 3.2 DREAM需要更新

1. `door_1`合同必须从最新审核relay YAML动态加载，不能继续硬编码旧坐标；
2. Agent模式不得启用固定审核自动队列；
3. Agent模式不得启用“导航到table2后发布nav_done并自动触发VLA”；
4. Agent启动前应校验SONIC动作通路是可用的导航通路；
5. 如果SONIC固定连接`.194:5556`，应保留纯导航透明转发，但关闭自动VLA接管；
6. Agent模式启动前应检查VLA相机是否会与DREAM细检相机冲突。

### 3.3 VLA侧需要提供或修改

当前VLA桥是：

```text
/nav_done
→ 自动释放导航端口
→ 自动启动VLA
→ 自动抓取
→ /grasp_done
→ 自动恢复导航
```

最新Agent架构要求改为：

```text
Agent显式提交VLA任务
→ VLA仲裁器安全释放导航端口
→ VLA执行
→ VLA停止策略并归还导航端口
→ 向Agent返回终态
```

VLA不得仅依赖`/nav_done`自动开始。

### 3.4 Agent组需要实现

- 调用DREAM 8001读取世界信息；
- 生成或选择安全导航目标；
- 每段导航POST后轮询到终态；
- 导航成功后按SOP显式调用VLA；
- 等待VLA终态和导航端口归还；
- 再调用DREAM执行下一导航段；
- 维护统一`task_id`和不同`command_id`；
- 任一前置阶段失败，后续阶段不得调度。

## 4. 网络与服务边界

| 服务 | 推荐地址 | 调用方 |
|---|---|---|
| DREAM Agent HTTP | `http://192.168.0.185:8001` | Agent |
| DREAM人工审核 | `http://192.168.0.185:9882` | 现场操作者，不开放给Agent控制 |
| DREAM Rerun | `http://192.168.0.185:9876` | 现场观察 |
| Agent自身服务 | 由Agent组维护，例如其现有8888 | 外部任务入口，不是DREAM依赖 |
| VLA任务服务 | 由VLA组提供，地址待确认 | Agent |
| SONIC动作端口 | `.194:5556`或经审核后的统一入口 | 仅动作仲裁层，不开放给Agent |

DREAM当前不会主动调用Agent主机的8888。正确方向是：

```text
Agent主机主动调用DREAM:8001
Agent主机主动调用VLA任务服务
```

## 5. 最新导航审核点

坐标系：`map`；位置单位：米；yaw单位：弧度。

### 5.1 table2保守观测点

```json
[0.9948137550501258, 1.402057782965935, -0.3193204258080712]
```

### 5.2 门外侧移起点relay2

```json
[3.733075988421528, 6.215369909530748, 2.718279944258407]
```

### 5.3 侧移进门结束点relay3

```json
[4.185939449618811, 7.560143924693016, 2.7689146673931306]
```

### 5.4 table1观测点

```json
[3.0873798986272165, 8.279995338440145, 1.175238157458919]
```

### 5.5 门段几何合同

```text
relay2 → relay3
path_heading_deg = 71.3886338891
body_yaw_deg = 158.6471242735
sideways_alignment_error_deg = 2.7415096157
motion_mode = lateral_path_aligned
```

Agent必须从DREAM返回的`door_1.evidence.navigation_contract`读取最新点位，不应在Agent代码中复制常量。

## 6. DREAM 8001读取接口

### 6.1 健康和总状态

```http
GET /health
GET /v1/status
```

关键字段：

- `interface_online`：HTTP接口在线；
- `world_state_available`：世界状态可读取；
- `motion_ready`：当前是否满足运动条件；
- `motion_blockers`：运动被阻止的原因；
- `localization_initialized`；
- `localization_approved`；
- `gateway_ready`；
- `token_ready`；
- `active_command_id`；
- `commands`。

`localization_approved/gateway_ready/token_ready=false`不表示HTTP掉线。目标到达、急停、取消或等待人工审核时，这些运动门可以为false。

### 6.2 世界清单

```http
GET /v1/world
```

返回：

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

### 6.3 地图和关系图

```http
GET /map.yaml
GET /map.pgm
GET /total_scene_graph_latest.json
```

PGM必须与YAML中的`resolution`、`origin`和纵轴翻转规则一起使用。

### 6.4 相机快照

只有共享相机合同启用时使用：

```http
GET /v1/camera/status
GET /v1/camera/rgb
GET /v1/camera/depth
GET /v1/camera/intrinsics
```

Agent不得启动第二个RealSense驱动。

## 7. DREAM导航写接口

### 7.1 下发导航

```http
POST /v1/navigation/goals
```

兼容入口：

```http
POST /nav
```

请求：

```json
{
  "command_id": "nav-table2-001",
  "task_id": "task-fetch-coke-001",
  "target_id": "table_2",
  "route_phase": "",
  "leg_index": 1,
  "frame_id": "map",
  "goal_xyt": [0.9948137550501258, 1.402057782965935, -0.3193204258080712],
  "motion_mode": "forward_path",
  "require_final_orientation": true
}
```

HTTP 202只表示已接收，不表示到达。

### 7.2 查询命令

```http
GET /v1/commands/{command_id}
```

状态：

```text
accepted
→ waiting_operator_approval
→ planning
→ arming
→ waiting_safety_ready
→ navigating
→ succeeded / failed / cancelled
```

只有：

```json
{
  "state": "succeeded",
  "result": {"success": true}
}
```

才表示真实到达。

### 7.3 取消导航

```http
POST /v1/navigation/cancel
```

取消会锁定9882并撤销本轮Arm。取消后需要现场重新审核定位，并使用新`command_id`提交任务。

## 8. VLA显式任务接口要求

以下是Agent编排所需的接口合同。接口由VLA组提供，当前DREAM 8001不实现这些路径。

建议VLA服务提供：

```http
POST /v1/vla/tasks
GET /v1/vla/tasks/{command_id}
POST /v1/vla/tasks/{command_id}/cancel
GET /v1/vla/control/status
```

### 8.1 提交VLA任务

```json
{
  "command_id": "vla-grasp-001",
  "task_id": "task-fetch-coke-001",
  "operation": "pick",
  "target_description": "Coke can on table_2",
  "navigation_proof": {
    "dream_command_id": "nav-table2-001",
    "target_id": "table_2",
    "state": "succeeded"
  }
}
```

VLA服务必须自行验证：

- 导航已停止；
- 导航命令确实成功；
- 当前动作端口可以安全切换；
- 相机可用；
- SONIC健康；
- 没有另一个VLA任务运行。

### 8.2 VLA任务状态

建议状态：

```text
accepted
→ waiting_navigation_release
→ acquiring_action_port
→ running
→ stopping_policy
→ restoring_navigation
→ succeeded / failed / cancelled
```

建议终态返回：

```json
{
  "command_id": "vla-grasp-001",
  "task_id": "task-fetch-coke-001",
  "state": "succeeded",
  "result": {
    "success": true,
    "navigation_port_ready": true,
    "object_grasped": true,
    "object_removed": true,
    "message": "policy stopped and navigation transport restored"
  }
}
```

Agent只有在以下条件同时成立时才能下发下一段导航：

```text
VLA state == succeeded
result.success == true
result.navigation_port_ready == true
```

`object_grasped`在没有触觉传感器时仍是间接证据。Agent不得把单次闭手输出直接当作真实抓取成功。

## 9. Agent统一状态机

```text
FETCH_WORLD
→ PLAN_TABLE2_VIEW
→ NAVIGATE_TABLE2
→ VERIFY_TABLE2_REACHED
→ OPTIONAL_VISIBILITY_CHECK
→ REQUEST_VLA_PICK
→ WAIT_VLA_TERMINAL
→ VERIFY_NAVIGATION_PORT_READY
→ NAVIGATE_DOOR_APPROACH
→ NAVIGATE_DOOR_LATERAL_EXIT
→ NAVIGATE_TABLE1
→ FINISH
```

失败短路：

```text
任意NAV失败/取消/超时
→ 不调用后续VLA或导航

VLA失败/取消/端口未归还
→ 不调用任何后续导航

定位退化
→ 等待现场9882审核
→ 使用新command_id重发当前阶段
```

## 10. 完整任务调用顺序

### 10.1 获取最新世界

```bash
curl -fsS http://192.168.0.185:8001/v1/world
curl -fsS http://192.168.0.185:8001/total_scene_graph_latest.json
```

### 10.2 导航到table2

Agent调用DREAM：

```text
POST /v1/navigation/goals
target_id=table_2
motion_mode=forward_path
```

等待DREAM命令`succeeded`。

### 10.3 Agent请求VLA抓取

Agent调用VLA任务服务，不调用DREAM导航接口来触发VLA。

```text
POST VLA_BASE_URL/v1/vla/tasks
```

等待VLA任务成功且`navigation_port_ready=true`。

### 10.4 门外接近

```json
{
  "command_id": "nav-door-approach-001",
  "task_id": "task-fetch-coke-001",
  "target_id": "door_1",
  "route_phase": "door_approach",
  "leg_index": 2,
  "frame_id": "map",
  "goal_xyt": [3.733075988421528, 6.215369909530748, 2.718279944258407],
  "motion_mode": "forward_path",
  "require_final_orientation": true
}
```

等待`succeeded`。

### 10.5 横移进门

```json
{
  "command_id": "nav-door-lateral-001",
  "task_id": "task-fetch-coke-001",
  "target_id": "door_1",
  "route_phase": "door_lateral_exit",
  "leg_index": 3,
  "frame_id": "map",
  "goal_xyt": [4.185939449618811, 7.560143924693016, 2.7689146673931306],
  "motion_mode": "lateral_path_aligned",
  "require_final_orientation": true
}
```

等待`succeeded`。

### 10.6 前往table1

```json
{
  "command_id": "nav-table1-001",
  "task_id": "task-fetch-coke-001",
  "target_id": "table_1",
  "route_phase": "table1_approach",
  "leg_index": 4,
  "frame_id": "map",
  "goal_xyt": [3.0873798986272165, 8.279995338440145, 1.175238157458919],
  "motion_mode": "forward_path",
  "require_final_orientation": true
}
```

等待`succeeded`，本轮结束或由Agent继续编排放置任务。

## 11. 细检、关系图与相机策略

### 11.1 第一阶段联合测试建议

第一阶段先验证：

```text
Agent→DREAM导航
→ Agent→VLA抓取
→ Agent→DREAM穿门导航
```

此阶段建议不要同时启动DREAM和VLA两套相机采集。关系图使用冻结审核图加`door_1`，VLA独占其训练所需相机。

### 11.2 需要细检和6D时

必须先完成共享相机合同，二选一：

1. VLA提供统一RGB-D帧扇出，DREAM细检和Agent只读订阅；
2. Agent在VLA前先请求DREAM细检，细检完成并停止相机独占后，再调用VLA。

在共享合同完成前，不得让DREAM和VLA分别打开同一RealSense设备。

当前DREAM已有：

```http
POST /v1/inspection
```

但Agent+VLA第一阶段是否启用该接口，必须由现场相机所有权方案决定。

## 12. 幂等、重试和超时规则

- 一个任务全程使用同一个`task_id`；
- 每次HTTP操作使用唯一`command_id`；
- 同一`command_id`重试返回原事务，不重复执行；
- 失败后重试必须使用新`command_id`；
- 同一服务同时只能存在一个活动命令；
- Agent必须轮询到终态，不能把HTTP 202当作成功；
- Agent请求取消后必须等待服务确认终态；
- Agent进程重启后应从DREAM/VLA查询现有任务，不能盲目重发；
- Agent不得因为超时直接启动下一阶段。

推荐超时：

| 阶段 | 建议上限 |
|---|---:|
| 等待现场定位Approve | 30分钟 |
| DREAM自动Arm/Gateway/Token | 5分钟 |
| 普通导航 | 15分钟 |
| VLA抓取 | 10分钟或由VLA组提供 |
| 横移门段 | 5分钟 |
| VLA归还导航端口 | 30秒 |

## 13. 安全规则

Agent必须遵守：

1. 不连接5556；
2. 不直接发Token/cmd_vel/ROS goal；
3. 不点击或模拟9882定位Approve；
4. 不伪造导航到达；
5. 不伪造VLA抓取成功；
6. 不在VLA占有动作端口时请求导航；
7. 不在DREAM细检HOLD期间请求导航；
8. 不降低地图膨胀或定位门限；
9. 不因为HTTP断线默认任务成功；
10. 不在前置阶段失败后继续执行SOP。

真实危险始终优先使用物理急停和人工扶持。

## 14. Agent组需要完成的修改清单

### 必须完成

1. 将固定脚本顺序改为基于状态的任务编排器；
2. 实现DREAM 8001客户端；
3. 实现VLA任务服务客户端；
4. table2导航成功后显式调用VLA；
5. 等待VLA成功和`navigation_port_ready=true`；
6. 使用同一个`task_id`执行门外、横移、table1；
7. 每段只在前一段成功后调度；
8. 从关系图动态读取门合同；
9. 持久化Agent任务状态和command_id；
10. 进程重启后执行状态恢复，不盲目补发动作。

### 不应实现

- 直接5556客户端；
- 直接cmd_vel/Token发布；
- 自动定位批准；
- 导航/VLA并发执行；
- 把闭手动作等同于抓取成功；
- 任意地点侧移；
- 跳过门外接近直接横移。

## 15. DREAM/VLA组待办

### DREAM组

- Agent门合同改为动态读取最新relay YAML；
- Agent模式动作通路启动前检；
- 关闭Agent模式下的固定队列自动续航；
- 确认Agent模式不发布自动VLA触发；
- 明确细检相机是否启用。

### VLA组

- 提供Agent可调用的显式任务接口；
- 禁止仅凭`/nav_done`自动开始；
- 任务终态包含导航端口归还状态；
- 失败/取消也必须停止策略并安全归还端口；
- 提供相机和抓取证据状态；
- 保持动作端口互斥。

## 16. 联调验收顺序

### 阶段A：零运动接口

- Agent读取DREAM世界清单；
- 获取地图和关系图；
- 解析最新door合同；
- DREAM/VLA状态接口均可查询；
- 不发送运动命令。

### 阶段B：单段导航

- Agent下发table2导航；
- 现场人工Approve；
- Agent轮询到真实`succeeded`。

### 阶段C：单独VLA

- Agent用table2导航成功凭证请求VLA；
- VLA执行并返回终态；
- 导航端口恢复。

### 阶段D：门段

- Agent下发最新relay2；
- 成功后下发最新relay3横移；
- 任一失败时table1不得下发。

### 阶段E：完整闭环

```text
世界读取
→ table2导航成功
→ VLA抓取成功并归还端口
→ relay2成功
→ relay3横移成功
→ table1成功
```

验收文件应同时包含：

- Agent任务日志；
- DREAM `command_events.jsonl`；
- DREAM `latest_status.json`；
- VLA任务日志；
- 动作端口所有权事件；
- 每段真实终态；
- 现场视频。

## 17. 当前不能宣称已经完成的内容

在以下事项完成前，不得宣称Agent+导航+VLA全链路已接通：

1. VLA显式Agent任务API尚未交付；
2. DREAM Agent门点仍需改为动态读取最新relay YAML；
3. Agent模式SONIC动作通路需重新验收；
4. Agent/VLA相机所有权方案尚未统一；
5. Agent组尚未提交完整状态机实现和端到端验收日志。

当前可以确认的是：DREAM 8001安全导航执行器已经实现并真实跑过导航事务；VLA顺序接管已经单独跑通；把两者统一为Agent任务编排仍需按本文完成改造。
