# Agent 与 DREAM 导航链路统一联调测试流程

日期：2026-08-27  
契约版本：`fq/reception-lan/v1`  
DREAM地址：`http://192.168.0.185:8001`  
适用范围：先验证 Agent↔DREAM，再扩展到 Agent↔DREAM↔VLA

## 1. 对齐状态

双方当前已经对齐：

- Agent 是唯一任务编排者；
- DREAM 不调用 VLA、不发布 `/nav_done`、不自动续航；
- 四段使用同一 `task_id`、不同 `command_id`；
- 每段只以 DREAM 真实终态作为成功证据；
- VLA/导航动作通路互斥；
- RealSense 由 VLA 唯一打开；
- HTTP不确定事务不盲目补发；
- 进程重启后进入 `RECOVERY_REQUIRED`。

大脑回执提出的唯一导航侧结构差异已经修复：DREAM关系图现在同时提供：

```text
root.contract_version = fq/reception-lan/v1
root.frame_id = map
agent_navigation_contract.contract_version = fq/reception-lan/v1
agent_navigation_contract.frame_id = map
agent_navigation_contract.legs = [leg1, leg2, leg3, leg4]
```

每个leg均包含：

```text
target_id
route_phase
leg_index
frame_id
goal_xyt
motion_mode
require_final_orientation
```

## 2. 当前能否直接测试

### 可以立即进行

- 双方离线代码/Schema核对；
- DREAM本机单元测试和preflight；
- DREAM启动后，Agent主机到8001的零运动GET联通；
- 关系图四段合同核对；
- 不可能通过合同校验的负例POST测试。

### 满足现场条件后可以进行

- Agent→DREAM单段table2真机导航；
- Agent→DREAM四段纯导航测试；
- Agent真实接待流程运行到table2后停在VLA边界。

### 当前不能直接宣称已具备

- Agent+DREAM+VLA完整接待任务真机验收。

原因不是接口不一致，而是仍需现场确认：

1. 当前DREAM的8001、9882、9876均未启动；
2. Agent最近对8001的GET为5秒超时，需要启动后重新验证局域网；
3. Agent组尚未在回执中给出其真实服务启动命令和真实DREAM客户端测试入口；
4. 真机测试需要G1支撑、肩带、实体急停、定位审核和动作通路所有权；
5. 三方测试还需要VLA任务API、相机服务和动作仲裁器同时就绪。

## 3. 两种动作通路模式

### 模式A：Agent + DREAM两方纯导航测试

不启动VLA，NX SONIC直接连接DREAM Token adapter：

```bash
export G1_ACTION_ARBITER_HOST=192.168.0.185
```

该模式只允许在VLA完全未运行、不会接管动作入口时使用。

### 模式B：Agent + DREAM + VLA完整三方测试

使用外部动作仲裁器：

```bash
export G1_ACTION_ARBITER_HOST=192.168.0.194
```

此时大脑必须在每段导航前等待：

```text
navigation_transport_ready == true
```

VLA执行期间该字段为false属于正常互斥状态。

不得在SONIC仍连接旧地址时仅修改环境变量后继续测试。切换模式需要安全停止当前导航工作站进程，并在机器人重新悬挂、肩带连接后按确认流程重启对应SONIC链路。

## 4. 测试分层

```text
L0  双方离线测试
→ L1  局域网零运动GET
→ L2  合同负例POST（必须被拒绝）
→ L3  单段table2真机导航
→ L4  四段纯导航
→ L5  完整Agent+DREAM+VLA单链路
```

任何一层失败，都停止在当前层，不进入下一层。

## 5. L0：双方离线验证

### DREAM组执行

以下命令不会启动机器人或发布运动：

```bash
cd /home/fq/BJHYZJ_FQ/DREAM

bash -n tools/g1_fixed_map_relocalize_navigation_workflow.sh
/usr/bin/python3 -m py_compile tools/g1_agent_navigation_service.py

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  /home/fq/miniforge3/envs/dream/bin/python -m pytest -q \
  tests/test_g1_agent_navigation_service.py

bash tools/g1_fixed_map_relocalize_navigation_workflow.sh preflight
```

DREAM验收：

```text
12 passed
FIXED_MAP_RELOCALIZE_NAVIGATION_PREFLIGHT_PASS
No controller, perception process or motion command was started.
```

### Agent组执行

```text
运行 master/tests/test_reception_real.py
运行 dream_client 契约回归
确认 master/config.yaml 的 DREAM base URL 为 http://192.168.0.185:8001
确认真机测试不使用 mock backend
```

Agent组需要在联调前把以下两条命令原样回传DREAM组：

1. Agent真实服务启动命令；
2. 只调用真实DREAM、到指定leg停止且不调用VLA的测试入口命令。

如果第2条尚不存在，可先完成L1/L2；L3/L4不能宣称测试了Agent实际代码路径，只能算HTTP人工测试。

## 6. L1：局域网零运动GET

### DREAM侧前置

可以使用完整导航工作流启动8001；此阶段不提交任何导航命令。机器人必须保持支撑保护，现场急停人员就位。

### Agent主机执行

```bash
curl --connect-timeout 3 --max-time 5 -fsS \
  http://192.168.0.185:8001/health | python3 -m json.tool

curl --connect-timeout 3 --max-time 5 -fsS \
  http://192.168.0.185:8001/v1/status | python3 -m json.tool

curl --connect-timeout 3 --max-time 5 -fsS \
  http://192.168.0.185:8001/v1/world | python3 -m json.tool

curl --connect-timeout 3 --max-time 10 -fsS \
  http://192.168.0.185:8001/total_scene_graph_latest.json \
  -o /tmp/dream_scene_graph_latest.json

curl --connect-timeout 3 --max-time 10 -fsS \
  http://192.168.0.185:8001/map.yaml \
  -o /tmp/dream_map.yaml

curl --connect-timeout 3 --max-time 10 -fsS \
  http://192.168.0.185:8001/map.pgm \
  -o /tmp/dream_map.pgm
```

### Agent关系图自动核对

Agent应使用其正式 `reception_real.py` 校验器。也可先用以下独立脚本交叉检查结构：

```bash
python3 - <<'PY'
import json
from pathlib import Path

path = Path('/tmp/dream_scene_graph_latest.json')
graph = json.loads(path.read_text(encoding='utf-8'))
assert graph['contract_version'] == 'fq/reception-lan/v1'
assert graph['frame_id'] == 'map'
contract = graph['agent_navigation_contract']
assert contract['contract_version'] == 'fq/reception-lan/v1'
assert contract['frame_id'] == 'map'
legs = contract['legs']
assert [x['leg_index'] for x in legs] == [1, 2, 3, 4]
assert [x['target_id'] for x in legs] == ['table_2', 'door_1', 'door_1', 'table_1']
assert all(x['frame_id'] == 'map' for x in legs)
assert all(x['require_final_orientation'] is True for x in legs)
print('AGENT_DREAM_WORLD_CONTRACT_PASS')
PY
```

### L1验收

- Agent主机连续3次访问均成功；
- `/health`版本正确；
- `/v1/status.navigation_transport_ready`始终为布尔值；
- 关系图输出 `AGENT_DREAM_WORLD_CONTRACT_PASS`；
- `camera.driver_enabled=false`；
- 没有导航命令、VLA调用或机器人运动。

## 7. L2：合同负例POST

只有DREAM确认当前无活动导航后才执行。以下请求在创建运动线程前就必须被拒绝，因此不会运动。

### 错误版本

```bash
curl -sS -o /tmp/dream_negative_version.json -w '%{http_code}\n' \
  -X POST http://192.168.0.185:8001/v1/navigation/goals \
  -H 'Content-Type: application/json' \
  -d '{
    "contract_version":"wrong/version",
    "command_id":"negative-version-001",
    "task_id":"negative-test-001",
    "target_id":"table_2",
    "route_phase":"",
    "leg_index":1,
    "frame_id":"map",
    "goal_xyt":[0.9948137550501258,1.402057782965935,-0.3193204258080712],
    "motion_mode":"forward_path",
    "require_final_orientation":true
  }'
python3 -m json.tool /tmp/dream_negative_version.json
```

期望：HTTP 409，`UNSUPPORTED_CONTRACT_VERSION`。

### 跳过前序直接提交leg3

```bash
curl -sS -o /tmp/dream_negative_leg3.json -w '%{http_code}\n' \
  -X POST http://192.168.0.185:8001/v1/navigation/goals \
  -H 'Content-Type: application/json' \
  -d '{
    "contract_version":"fq/reception-lan/v1",
    "command_id":"negative-leg3-001",
    "task_id":"negative-test-002",
    "target_id":"door_1",
    "route_phase":"door_lateral_exit",
    "leg_index":3,
    "frame_id":"map",
    "goal_xyt":[4.185939449618811,7.560143924693016,2.7689146673931306],
    "motion_mode":"lateral_path_aligned",
    "require_final_orientation":true
  }'
python3 -m json.tool /tmp/dream_negative_leg3.json
```

期望：HTTP 409，`INVALID_LEG_ORDER`，没有活动导航。

### L2验收

```text
两个请求均被拒绝
GET /v1/status active_command_id为空
9882没有新shadow goal
机器人没有运动
```

## 8. L3：Agent→DREAM单段table2真机测试

### 现场安全条件

- G1悬挂，两侧肩带连接；
- 实体急停人员就位；
- SONIC动作通路归属已确认；
- 两方测试使用模式A，三方测试使用模式B；
- 两次Enter和POSE转换完成；
- 机器人稳定承重后才卸下肩带；
- 9882重定位稳定并由现场点击Approve；
- 场地清空，table2路径有人实时监护。

### DREAM两方测试启动命令

仅在VLA完全未运行时：

```bash
cd /home/fq/BJHYZJ_FQ/DREAM

export SONIC_REAL_CONTROL_ACK=PHYSICAL_ESTOP_READY
unset G1_REUSE_EXISTING_NX_SONIC_ACK

export G1_ENABLE_AGENT_HTTP=1
export G1_AGENT_NAVIGATION_ONLY=1
export G1_AGENT_REAL_CONTROL_ACK=AGENT_HTTP_NAVIGATION_AUTHORIZED
export G1_ACTION_ARBITER_HOST=192.168.0.185

unset G1_ENABLE_AGENT_HANDOFF
unset G1_ENABLE_VLA_HANDOFF
unset G1_VLA_SEQUENTIAL_ACTION_HANDOFF
unset G1_REVIEWED_QUEUE_START_AT
unset DASHSCOPE_API_KEY

bash tools/g1_fixed_map_relocalize_navigation_workflow.sh start
```

若NX SONIC已经运行，只有在确认属于本次同一操作者、同一模式、同一动作目标地址后，才能改为：

```bash
export G1_REUSE_EXISTING_NX_SONIC_ACK=EXISTING_CONTROLLER_OWNERSHIP_AND_STAND_VERIFIED
```

### Agent侧执行

必须使用Agent组回传的“真实DREAM单leg测试入口”，调用其 `master/integrations/dream_client.py`，不能用假DREAM或mock backend。

测试参数：

```text
task_id = agent-dream-l3-YYYYMMDD-HHMMSS
stop_after_leg = 1
call_vla = false
```

Agent下发leg1后轮询，只有以下条件全部成立才报告通过：

```text
state == succeeded
result.success == true
result.reached == true
result.navigation_stopped == true
```

### L3验收

- Agent事件日志保存POST前原子快照；
- DREAM返回HTTP 202；
- 9882显示同一 `command_id` 的规划和执行；
- 机器人真实到达table2并停止；
- Agent没有调用VLA；
- DREAM没有自动提交relay2；
- DREAM没有发布 `/nav_done`；
- `GET /v1/commands/{command_id}` 保存成功凭证。

## 9. L4：Agent→DREAM四段纯导航测试

该测试不运行VLA，仅验证大脑的四段拆分和DREAM门段导航。它不是完整接待业务验收。

Agent真实测试入口按顺序执行：

```text
leg1 table2
→ 等待真实成功
→ leg2 relay2
→ 等待真实成功
→ leg3 relay3 lateral_path_aligned
→ 等待真实成功
→ leg4 table1
→ 等待真实成功
→ 停止
```

要求：

- 同一 `task_id`；
- 四个不同 `command_id`；
- 不调用VLA；
- 不做视觉判真；
- 每段POST前读取 `navigation_transport_ready`；
- 任一失败立即停止；
- 不点击9882本地“下一点”来代替Agent命令。

### L4验收文件

Agent组提交：

```text
current_task.json
events.jsonl
四个DREAM command JSON快照
Agent控制台日志
```

DREAM组提交：

```text
本次mission输出目录
agent_interface/state_latest.json
agent_interface/command_events.jsonl
web/latest_status.json
9882/Rerun现场截图或录屏
```

## 10. L5：完整三方单链路

切换为模式B并从头创建新任务，不复用L4的 `task_id`：

```text
Agent读取DREAM世界
→ leg1 table2 succeeded
→ Agent显式调用VLA pick
→ VLA succeeded + 策略停止 + navigation_port_ready=true
→ Agent读取VLA动作后新图片
→ VLM+LLM抓取判真通过
→ DREAM navigation_transport_ready=true
→ leg2 relay2 succeeded
→ leg3 relay3 succeeded
→ leg4 table1 succeeded
→ Agent显式调用VLA place
→ VLA succeeded + 策略停止
→ Agent读取动作后新图片
→ VLM+LLM放置判真通过
→ 整体任务 succeeded
```

完整三方测试的DREAM启动地址：

```bash
export G1_ACTION_ARBITER_HOST=192.168.0.194
```

其余安全确认与L3相同。

## 11. 运行中判定

### 正常等待

以下状态不等于失败：

- `waiting_operator_approval`；
- `waiting_safety_ready`；
- `WAITING_OPERATOR_APPROVAL`；
- Gateway/Token短时未就绪；
- VLA阶段的 `VLA_ACTION_PORT_OWNED`。

### 必须停止

- DREAM command进入 `failed/cancelled`；
- `navigation_stopped=false`；
- Agent连续无法确认原command；
- 定位明显退化；
- 动作通路归属不明；
- VLA动作失败或图片判真失败；
- 现场人员触发实体急停。

Agent不得因超时生成新command并补发。进入 `RECOVERY_REQUIRED` 后等待现场决定。

## 12. 正常退出与紧急处理

正常退出前，Agent停止提交新命令，VLA停止策略，机器人稳定站立。DREAM执行：

```bash
cd /home/fq/BJHYZJ_FQ/DREAM
bash tools/g1_fixed_map_relocalize_navigation_workflow.sh stop
```

该命令锁定导航并关闭DREAM工作站进程，保留NX SONIC站立看门狗。

紧急情况优先由现场人员按实体急停。软件侧辅助锁定：

```bash
cd /home/fq/BJHYZJ_FQ/DREAM
bash tools/g1_fixed_map_relocalize_navigation_workflow.sh estop
```

不得在机器人无支撑时直接杀死站立控制器。需要关闭SONIC时，必须先重新悬挂并连接两侧肩带，再按所有权确认流程执行 `shutdown-sonic`。

## 13. 双方联调前最终确认表

### DREAM组

- [x] `fq/reception-lan/v1`已实现；
- [x] 关系图完整legs 1～4已补齐；
- [x] 四段审核坐标一致；
- [x] `navigation_transport_ready`为布尔值；
- [x] 成功终态含三项证据；
- [x] 自动队列、`/nav_done`、RealSense均在Agent模式关闭；
- [x] 单测、静态检查和离线合同生成通过；
- [ ] 现场启动8001/9882/9876；
- [ ] Agent主机局域网GET通过；
- [ ] G1和动作通路现场确认。

### Agent组

- [x] 四段合同和同task规则已实现；
- [x] 真实终态轮询已实现；
- [x] 幂等和RECOVERY_REQUIRED已实现；
- [x] VLA显式调用、相机唯一所有权已设计；
- [ ] 回传Agent真实服务启动命令；
- [ ] 回传真实DREAM单leg/四leg测试入口；
- [ ] 确认测试时不是mock backend；
- [ ] 从Agent主机完成L1/L2；
- [ ] 与现场共同完成L3后再进入L4/L5。

## 14. 统一测试结论格式

每一层测试后双方共同记录：

```json
{
  "contract_version": "fq/reception-lan/v1",
  "test_level": "L1|L2|L3|L4|L5",
  "task_id": "",
  "dream_command_ids": [],
  "vla_command_ids": [],
  "started_at": "",
  "completed_at": "",
  "result": "passed|failed|recovery_required",
  "failure_stage": "",
  "navigation_stopped": true,
  "artifacts": [],
  "dream_operator": "",
  "agent_operator": "",
  "vla_operator": ""
}
```

只有L5通过，才能宣称Agent、DREAM导航和VLA完整Pipeline真机贯通。L1/L2通过只代表接口合同与局域网对齐；L3/L4通过代表Agent与DREAM导航链路对齐。
