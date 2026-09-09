# Agent 大脑端对接 DREAM 导航端实施说明

日期：2026-08-27  
双方契约版本：`fq/reception-lan/v1`  
DREAM 地址：`http://192.168.0.185:8001`

> 本文是当前实现的对接依据。它取代旧的“DREAM 到达后发布 `/nav_done` 并自动调用 VLA”流程。大脑是唯一任务编排者；DREAM 只提供世界信息和安全导航。

## 1. 三方最终职责

### Agent/Master 大脑端

- 创建并持久化整条任务的 `task_id`；
- 为每个导航和 VLA 动作创建不同的 `command_id`；
- 读取 DREAM 地图、关系图和导航状态；
- 按固定顺序调用 DREAM 的四段导航；
- 在 table2 到达后显式调用 VLA 抓取；
- 在 table1 到达后显式调用 VLA 放置；
- 从 VLA 唯一相机服务取得动作后的新图片并完成视觉判真；
- 任一步失败立即终止后续调度。

### DREAM 导航端

- 提供固定地图、关系图和 `door_1` 门段合同；
- 提供重定位、9882 人工审核、Gateway、Token 和碰撞安全链；
- 执行 table2、relay2、relay3、table1 四段导航；
- 保存并返回真实导航事务状态；
- 不调用 VLA，不发布 `/nav_done`，不自动续航到下一段；
- 不打开 RealSense，不执行本轮细检、FoundationPose 或 6D。

### VLA 端

- 由大脑显式调用抓取或放置；
- 独占本轮 RealSense 驱动；
- 返回真实动作终态和动作完成时间；
- 动作结束后停止策略，把动作通路归还导航；
- 不监听旧 `/nav_done` 自动启动。

## 2. 总体执行顺序

```text
Agent 创建 task_id
→ 读取 DREAM 世界、关系图和状态
→ DREAM 导航到 table2
→ Agent 调用 VLA 抓取
→ Agent 校验 VLA 成功 + 新图片判真 + 导航通路已归还
→ DREAM 导航到 relay2
→ DREAM 横移到 relay3
→ DREAM 导航到 table1
→ Agent 调用 VLA 放置
→ Agent 校验 VLA 成功 + 新图片判真
→ Agent 将整条任务标记为 succeeded
```

relay2、relay3 是两个独立 DREAM 导航事务。DREAM 不会因为到达 relay2 自动横移，大脑必须提交新的 relay3 `command_id`。

## 3. 网络和端口

| 能力 | 地址 | 调用者 |
|---|---|---|
| DREAM Agent HTTP | `192.168.0.185:8001` | Agent；VLA只读导航凭证 |
| DREAM人工审核页 | `192.168.0.185:9882` | 仅现场操作者 |
| DREAM关系图Rerun | `192.168.0.185:9876` | 现场观察 |
| VLA任务服务 | 由VLA组提供 | 仅Agent调用 |
| VLA相机服务 | 由VLA组提供 | Agent只读新图片 |
| SONIC动作入口/仲裁 | 当前外部仲裁主机 `.194` | 动作仲裁层 |

大脑不得：

- 连接 5556；
- 发布 Token、`cmd_vel` 或底层 ROS goal；
- 调用 9882 的 Arm、Execute 或 Approve 接口绕过现场操作者；
- SSH 登录 DREAM/NX 启停 SONIC；
- 启动第二个 RealSense 驱动。

## 4. DREAM HTTP 接口

### 4.1 健康检查

```http
GET /health
```

示例：

```json
{
  "contract_version": "fq/reception-lan/v1",
  "service": "dream-agent-http",
  "status": "ok",
  "interface_online": true,
  "time": "2026-08-27T12:32:53.896+08:00"
}
```

`/health` 正常只表示 HTTP 服务在线，不表示机器人允许运动。

### 4.2 总状态

```http
GET /v1/status
```

大脑必须读取：

```json
{
  "contract_version": "fq/reception-lan/v1",
  "interface_online": true,
  "world_state_available": true,
  "motion_ready": false,
  "motion_blockers": ["WAITING_OPERATOR_APPROVAL"],
  "localization_initialized": true,
  "localization_approved": false,
  "gateway_ready": false,
  "token_ready": false,
  "navigation_transport_ready": true,
  "active_command_id": "",
  "active_command_state": null,
  "agent_mode": {
    "enabled": true,
    "navigation_only": true,
    "auto_queue_enabled": false,
    "publish_nav_done_for_vla": false
  },
  "camera": {
    "driver_enabled": false,
    "external_owner": "vla"
  }
}
```

重要语义：

- `motion_ready=false` 不是 HTTP 故障；
- 初始人工定位未审核时，`WAITING_OPERATOR_APPROVAL` 是正常等待；
- VLA 占用动作通路时，`navigation_transport_ready=false`，并出现 `VLA_ACTION_PORT_OWNED`；
- 大脑提交下一段导航前，必须确认 `navigation_transport_ready=true`；
- Gateway/Token 在任务结束后变为 false 不会推翻已经保存的 `succeeded` 终态。

### 4.3 世界资源

```http
GET /v1/world
```

示例：

```json
{
  "contract_version": "fq/reception-lan/v1",
  "frame_id": "map",
  "map_yaml_url": "/map.yaml",
  "map_image_url": "/map.pgm",
  "relation_graph_url": "/total_scene_graph_latest.json",
  "door_object_id": "door_1"
}
```

资源地址：

```http
GET /map.yaml
GET /map.pgm
GET /total_scene_graph_latest.json
```

关系图同时保留原 `nodes/edges`，并提供：

- `frame_id=map`；
- `contract_version=fq/reception-lan/v1`；
- 简化的 `objects`；
- `agent_navigation_contract`；
- `door_1.evidence.navigation_contract`。

大脑启动时应读取关系图中的最新合同，并核对下面四个审核点，不能静默使用旧 relay 坐标。

### 4.4 不支持的旧接口

本轮大脑不得调用：

```http
POST /v1/inspection
GET /v1/camera/rgb
GET /v1/camera/depth
GET /v1/camera/intrinsics
```

DREAM navigation-only 模式会拒绝这些请求。图片必须从 VLA 唯一相机服务获取。

## 5. 四段固定导航合同

坐标系固定为 `map`，yaw 单位为弧度。

| leg | target_id | route_phase | goal_xyt | motion_mode |
|---:|---|---|---|---|
| 1 | `table_2` | `""` | `[0.9948137550501258, 1.402057782965935, -0.3193204258080712]` | `forward_path` |
| 2 | `door_1` | `door_approach` | `[3.733075988421528, 6.215369909530748, 2.718279944258407]` | `forward_path` |
| 3 | `door_1` | `door_lateral_exit` | `[4.185939449618811, 7.560143924693016, 2.7689146673931306]` | `lateral_path_aligned` |
| 4 | `table_1` | `table1_approach` | `[3.0873798986272165, 8.279995338440145, 1.175238157458919]` | `forward_path` |

规则：

1. 四段必须使用同一 `task_id`；
2. 每段使用不同 `command_id`；
3. `require_final_orientation` 固定为 `true`；
4. DREAM只接受上述目标、阶段、坐标、动作模式组合；
5. leg2只能在同一task的leg1成功后提交；
6. leg3只能在同一task的leg2成功后提交；
7. leg4只能在同一task的leg3成功后提交；
8. 任一失败或取消，不得提交后续leg。

Agent应发送表中的精确审核值。DREAM内部仅保留最多 `0.05 m / 5°` 的序列化和数值误差容差，该容差不是让大脑自行修改观测点的授权。

## 6. 提交导航

```http
POST /v1/navigation/goals
Content-Type: application/json
```

### leg1：table2

```json
{
  "contract_version": "fq/reception-lan/v1",
  "command_id": "nav-table2-001",
  "task_id": "reception-001",
  "target_id": "table_2",
  "route_phase": "",
  "leg_index": 1,
  "frame_id": "map",
  "goal_xyt": [0.9948137550501258, 1.402057782965935, -0.3193204258080712],
  "motion_mode": "forward_path",
  "require_final_orientation": true
}
```

### leg2：门外 relay2

```json
{
  "contract_version": "fq/reception-lan/v1",
  "command_id": "nav-relay2-001",
  "task_id": "reception-001",
  "target_id": "door_1",
  "route_phase": "door_approach",
  "leg_index": 2,
  "frame_id": "map",
  "goal_xyt": [3.733075988421528, 6.215369909530748, 2.718279944258407],
  "motion_mode": "forward_path",
  "require_final_orientation": true
}
```

### leg3：横移进门 relay3

```json
{
  "contract_version": "fq/reception-lan/v1",
  "command_id": "nav-relay3-001",
  "task_id": "reception-001",
  "target_id": "door_1",
  "route_phase": "door_lateral_exit",
  "leg_index": 3,
  "frame_id": "map",
  "goal_xyt": [4.185939449618811, 7.560143924693016, 2.7689146673931306],
  "motion_mode": "lateral_path_aligned",
  "require_final_orientation": true
}
```

### leg4：table1

```json
{
  "contract_version": "fq/reception-lan/v1",
  "command_id": "nav-table1-001",
  "task_id": "reception-001",
  "target_id": "table_1",
  "route_phase": "table1_approach",
  "leg_index": 4,
  "frame_id": "map",
  "goal_xyt": [3.0873798986272165, 8.279995338440145, 1.175238157458919],
  "motion_mode": "forward_path",
  "require_final_orientation": true
}
```

HTTP 202 只代表 DREAM 接收了事务，不代表机器人到达。

接收响应示例：

```json
{
  "contract_version": "fq/reception-lan/v1",
  "accepted": true,
  "task_id": "reception-001",
  "command_id": "nav-table2-001",
  "target_id": "table_2",
  "state": "accepted",
  "status_url": "/v1/commands/nav-table2-001",
  "accepted_at": "2026-08-27T14:22:00.000+08:00"
}
```

## 7. 查询事务和成功判定

```http
GET /v1/commands/{command_id}
```

可能状态：

```text
accepted
→ waiting_operator_approval
→ planning
→ arming
→ waiting_safety_ready
→ navigating
→ succeeded / failed / cancelled
```

只有下面四项同时成立，才算真实到达：

```json
{
  "state": "succeeded",
  "result": {
    "success": true,
    "reached": true,
    "navigation_stopped": true
  }
}
```

大脑不得使用以下信号代替成功：

- HTTP 202；
- `goal accepted`；
- 9882显示“导航中”；
- 位置看起来接近目标；
- Gateway/Token瞬时在线；
- 固定等待若干秒。

终态至少保留一小时。VLA如需验证“确实到达table2/table1”，只能只读查询同一个 `command_id`，不得向 DREAM 提交导航。

## 8. 幂等、超时和恢复

### 8.1 幂等

- 相同 `command_id` + 完全相同请求：返回原事务，不重复运动；
- 相同 `command_id` + 不同请求：`COMMAND_ID_CONFLICT`；
- 当前已有活动导航：`NAVIGATION_BUSY`。

大脑必须在发出 HTTP POST 前，将 `task_id`、`command_id` 和完整请求体原子写入本地任务快照。

### 8.2 POST后HTTP断线

正确处理：

```text
POST连接异常
→ 不创建新command_id
→ GET /v1/commands/{原command_id}
→ 如果已存在，继续轮询原事务
→ 如果暂时404，进行有界重查
→ 仍不确定时进入RECOVERY_REQUIRED，等待人工处理
```

不得用新 `command_id` 盲目重发真实运动。

### 8.3 DREAM进程重启

本轮不做无人值守断点续跑。大脑发现 DREAM 服务实例重启、原任务状态不可确认时，必须进入 `RECOVERY_REQUIRED`，展示已有 DREAM/VLA 凭证，由现场人员决定是否从头开始。不得自动补发动作。

### 8.4 取消

```http
POST /v1/navigation/cancel
Content-Type: application/json
```

```json
{
  "task_id": "reception-001",
  "command_id": "nav-table2-001",
  "reason": "operator_cancelled"
}
```

取消后继续轮询原 `command_id`，直到 `cancelled`。如果 `result.navigation_stopped=false`，必须按现场未知运动状态处理，不能继续任务。

## 9. 错误格式和处理策略

统一错误：

```json
{
  "success": false,
  "error": {
    "code": "NAVIGATION_BUSY",
    "message": "command ... is still active",
    "retryable": false,
    "details": {}
  }
}
```

常见错误：

| code | 大脑处理 |
|---|---|
| `INVALID_REQUEST` | 修正Schema；不得自动换目标 |
| `UNSUPPORTED_CONTRACT_VERSION` | 停止联调，统一版本 |
| `INVALID_FRAME_ID` | 固定改为 `map` |
| `INVALID_GOAL_XYT` | 重新读取 DREAM 世界合同 |
| `INVALID_ROUTE_PHASE` | 修正leg/target/phase组合 |
| `INVALID_MOTION_MODE` | relay3使用横移，其余使用forward |
| `INVALID_LEG_ORDER` | 查询前一leg真实终态，不得跳段 |
| `COMMAND_ID_CONFLICT` | 严重幂等错误，进入人工恢复 |
| `NAVIGATION_BUSY` | 查询 `active_command_id`，不得并发提交 |
| `SAFETY_NOT_READY` | 查看 `details.motion_blocker`；有界等待，不伪造成功 |
| `NAVIGATION_EXECUTION_FAILED` | 停止整条任务，现场处理 |

## 10. 大脑端推荐状态机

```text
FETCHING_WORLD
→ WAITING_DREAM_INTERFACE
→ REQUEST_NAV_TABLE2
→ WAIT_NAV_TABLE2
→ REQUEST_VLA_PICK
→ WAIT_VLA_PICK
→ VERIFY_PICK_IMAGE
→ WAIT_NAVIGATION_PORT_RETURN
→ REQUEST_NAV_RELAY2
→ WAIT_NAV_RELAY2
→ REQUEST_NAV_RELAY3
→ WAIT_NAV_RELAY3
→ REQUEST_NAV_TABLE1
→ WAIT_NAV_TABLE1
→ REQUEST_VLA_PLACE
→ WAIT_VLA_PLACE
→ VERIFY_PLACE_IMAGE
→ SUCCEEDED
```

任一阶段只允许转移到下一个明确阶段、`FAILED`、`CANCELLED` 或 `RECOVERY_REQUIRED`。

建议区分：

```text
runtime_phase   # 当前正在做什么，仅用于进度显示
verified_state  # 已由真实终态/图片确认的业务事实
```

例如 VLA 报告抓取成功但图片尚未判真：

```json
{
  "runtime_phase": "VERIFY_PICK_IMAGE",
  "verified_state": "AT_TABLE2",
  "holding": null
}
```

只有 VLA 终态、业务字段和动作后新图片共同通过后，才能更新：

```json
{
  "runtime_phase": "WAIT_NAVIGATION_PORT_RETURN",
  "verified_state": "GRASP_VERIFIED",
  "holding": "cola_can_1"
}
```

## 11. 推荐客户端伪代码

```python
def run_dream_leg(task_id, command_id, leg_payload):
    persist_request_before_send(task_id, command_id, leg_payload)

    while not dream_status()["navigation_transport_ready"]:
        bounded_wait_or_fail("navigation transport not returned")

    response = post_json(
        DREAM + "/v1/navigation/goals",
        leg_payload,
    )
    assert response.status_code == 202

    while True:
        command = get_json(DREAM + f"/v1/commands/{command_id}")
        persist_command_snapshot(command)

        if command["state"] == "succeeded":
            result = command.get("result") or {}
            if not (
                result.get("success") is True
                and result.get("reached") is True
                and result.get("navigation_stopped") is True
            ):
                raise PipelineFailure("invalid navigation success proof")
            return command

        if command["state"] in {"failed", "cancelled"}:
            raise PipelineFailure(command)

        sleep(0.5)
```

大脑不能在 `run_dream_leg()` 内调用 VLA。VLA调用属于相邻的独立业务阶段。

## 12. 大脑端联调步骤

### 阶段A：只读联通，不运动

```bash
curl -fsS http://192.168.0.185:8001/health | python3 -m json.tool
curl -fsS http://192.168.0.185:8001/v1/status | python3 -m json.tool
curl -fsS http://192.168.0.185:8001/v1/world | python3 -m json.tool
curl -fsS http://192.168.0.185:8001/total_scene_graph_latest.json \
  -o /tmp/dream_scene_graph.json
curl -fsS http://192.168.0.185:8001/map.yaml -o /tmp/dream_map.yaml
curl -fsS http://192.168.0.185:8001/map.pgm -o /tmp/dream_map.pgm
```

验收：版本、地图、关系图、四个点和 `door_1` 合同一致；DREAM相机关闭。

### 阶段B：负例接口测试，不运动

在未提交真实目标前验证：

- 错误contract version返回 `UNSUPPORTED_CONTRACT_VERSION`；
- 非map frame返回 `INVALID_FRAME_ID`；
- 直接提交leg3返回 `INVALID_LEG_ORDER`；
- 错误relay3 motion mode返回 `INVALID_MOTION_MODE`。

负例必须使用不会通过合同校验的请求，确认没有产生运动事务。

### 阶段C：单段table2真机测试

1. 现场完成9882定位和人工批准；
2. 动作仲裁器把导航通路交给DREAM；
3. Agent提交leg1；
4. 轮询到真实 `succeeded`；
5. 暂不调用VLA，现场安全退出。

### 阶段D：table2 + VLA抓取

1. 重复leg1；
2. Agent显式调用VLA pick；
3. 验证VLA真实成功；
4. 获取动作后新图片并判真；
5. 验证 `navigation_transport_ready=true`；
6. 暂不继续门段，现场安全退出。

### 阶段E：完整单链路

严格运行：

```text
leg1 → pick+判真 → leg2 → leg3 → leg4 → place+判真
```

不得并发下发，不得自动跳过失败，不得把固定超时当作成功。

## 13. 最终验收清单

大脑组完成以下项目后才可宣称对接完成：

- [ ] 使用 `fq/reception-lan/v1`；
- [ ] 启动时读取 DREAM 世界和关系图；
- [ ] 一个任务使用一个 `task_id`；
- [ ] 四段导航使用四个不同 `command_id`；
- [ ] 每段都轮询真实终态；
- [ ] 不使用 HTTP 202 代表成功；
- [ ] 不调用 DREAM `/v1/inspection` 和 `/v1/camera/*`；
- [ ] 不依赖 `/nav_done` 或 `/grasp_done` 旧自动流程；
- [ ] VLA抓取/放置由Agent显式调用；
- [ ] VLA动作后执行新图片判真；
- [ ] VLA归还动作通路后才提交下一导航；
- [ ] relay2、relay3分别提交；
- [ ] 任一失败立即短路；
- [ ] HTTP不确定时按原 `command_id` 查询；
- [ ] 进程重启后进入 `RECOVERY_REQUIRED`，不自动补发真实动作；
- [ ] 任务快照使用临时文件写入后原子替换；
- [ ] 现场始终保留9882审核、实体急停和支撑保护。

## 14. DREAM侧对应实现

- HTTP服务：`/home/fq/BJHYZJ_FQ/DREAM/tools/g1_agent_navigation_service.py`
- 一键工作流：`/home/fq/BJHYZJ_FQ/DREAM/tools/g1_fixed_map_relocalize_navigation_workflow.sh`
- 审核观测点：`/home/fq/BJHYZJ_FQ/DREAM/configs/navigation/g1_reviewed_inspection_viewpoints.yaml`
- 审核门中继点：`/home/fq/BJHYZJ_FQ/DREAM/configs/navigation/g1_reviewed_navigation_relays.yaml`
- DREAM现场操作：`/home/fq/BJHYZJ_FQ/DREAM/docs/G1_DREAM导航端单链路联调操作说明_20260827.md`

DREAM侧当前离线结果：单元测试12项通过、Python/Bash静态检查通过、隔离HTTP冒烟通过、完整preflight通过。真机三方全链路仍需由Agent、VLA和现场安全人员共同验证。
