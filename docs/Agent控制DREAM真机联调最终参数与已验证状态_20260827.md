# Agent 控制 DREAM 真机联调最终参数与已验证状态

日期：2026-08-27  
契约：`fq/reception-lan/v1`

## 1. 当前主机和服务参数

### DREAM导航主机

```text
hostname: fq-System-Product-Name
LAN interface: wlxfc221c100c12
IPv4: 192.168.0.185/24
default gateway: 192.168.0.1
address source: DHCP
```

对外接口：

```text
Agent HTTP: http://192.168.0.185:8001
人工审核:   http://192.168.0.185:9882
Rerun:     http://192.168.0.185:9876
Token:     192.168.0.185:5556（不开放给Agent）
```

当前IP来自DHCP。正式演示前应在路由器中绑定 `.185`，或至少在每次启动前执行 `ip -br -4 addr show` 确认地址没有变化。

### Agent大脑主机

```text
IPv4: 192.168.0.108
Web: http://192.168.0.108:8888/
OS: Windows
project: C:\Program Files (x86)\brain
```

已确认：

- 8888端口在线；
- FQPlanner网页可访问；
- SSH管理员访问可用；
- `deploy/run.py`、`master/run.py`、`slaver/run.py`、`serve_dream/main.py`正在运行；
- Agent已配置 `dream_base_url=http://192.168.0.185:8001`。

### 其他主机

```text
VLA/动作仲裁主机: 192.168.0.194
NX:              192.168.0.240
```

检查时 `.194:5556` 可连接；NX `.240` 当前不可达，说明G1尚未开机或NX网络尚未恢复。

## 2. 已完成的真实跨主机测试

测试使用DREAM本机启动的“无运动权限、无ROS、无NX、无5556”隔离8001服务。测试完成后该临时服务已关闭。

### Agent现有测试

```text
master.tests.test_reception_real: 1 passed
serve_dream/test_agent_http.py: 7 passed
合计: 8 passed
```

### Agent→DREAM真实局域网请求

Agent主机使用其实际代码：

```text
master/integrations/dream_client.py
master/sop/reception_real.py::_validate_graph_contract
```

通过局域网访问真实DREAM实现，结果：

```text
AGENT_REAL_DREAM_READONLY_PASS
contract_version=fq/reception-lan/v1
world_state_available=true
legs=[1,2,3,4]
```

Agent自带网络预检结果：

```text
TCP 192.168.0.185:8001 OK
GET /v1/world OK
GET /v1/status OK
GET relation graph OK
nodes=9, table_2=True, door_1=True
只读网络预检通过；未发送任何导航命令。
```

### 安全拒绝验证

Agent使用真实 `DreamClient.submit_navigation()` 向无运动权限的隔离DREAM提交合法table2请求，DREAM返回：

```text
HTTP 409
SAFETY_NOT_READY
Agent motion is disabled by workflow startup policy
```

没有创建导航、ROS、Token或运动进程。说明Agent真实客户端能够收到并保留DREAM结构化安全拒绝。

### 已部署的固定测试入口

Agent主机新增：

```text
C:\Program Files (x86)\brain\master\tests\live_dream_navigation.py
```

默认只读联通：

```cmd
cd /d "C:\Program Files (x86)\brain"
".venv\Scripts\python.exe" master\tests\live_dream_navigation.py ^
  --mode readonly ^
  --base-url http://192.168.0.185:8001
```

已实际运行并输出：

```text
AGENT_REAL_DREAM_READONLY_PASS fq/reception-lan/v1 [1, 2, 3, 4]
```

脚本的 `table2` 和 `four-leg` 模式默认拒绝运动，只有显式提供下面的完整确认串才会提交DREAM事务：

```text
AGENT_DREAM_REAL_MOTION_AUTHORIZED
```

即使输入确认串，运动仍必须经过DREAM 8001、9882定位批准、Gateway、Token和碰撞门。脚本不连接5556、不调用VLA。每个请求在POST前写入原子状态和JSONL事件；任何不确定状态进入 `RECOVERY_REQUIRED`。

## 3. Agent当前代码结论

已远程核对：

- 使用固定 `reception_real`，不是让LLM临时决定门段；
- 四段同一个 `task_id`，不同 `command_id`；
- POST前原子保存命令；
- HTTP不确定时查询原命令，不盲目补发；
- 只接受 `success/reached/navigation_stopped=true`；
- table2后由Agent显式调用VLA；
- VLA完成和图片判真后才继续relay2；
- relay2、relay3、table1依次执行；
- 任一失败停止；
- Master重启后未完成任务进入 `RECOVERY_REQUIRED`。

因此Agent↔DREAM的世界读取、合同解析和客户端语义已经离线调通，不需要继续来回修改Schema。

## 4. 真机前仍需处理的两个配置

Agent当前配置：

```yaml
reception_real:
  enabled: false
  dream_base_url: "http://192.168.0.185:8001"
  vla_base_url: ""
```

这意味着当前点击“开始接待”仍不会进入完整真机接待流程。真机前必须由现场确定：

1. `RECEPTION_MODE=real`，或将 `reception_real.enabled` 改为true后重启Master；
2. 设置实际 `VLA_BASE_URL`。

在VLA HTTP任务地址没有确定前，不应强行开启完整real模式，否则会在DREAM导航前置检查阶段失败。

Agent当前还保存一个旧的失败任务状态。新真机测试前由Agent组按其恢复规则清空/归档旧终态，创建全新的 `task_id`，不得复用旧命令。

## 5. 真机启动模式

### 完整Agent+DREAM+VLA模式

使用外部动作仲裁器：

```bash
export G1_ACTION_ARBITER_HOST=192.168.0.194
```

### 仅Agent+DREAM纯导航测试

只有VLA完全不运行时才可使用：

```bash
export G1_ACTION_ARBITER_HOST=192.168.0.185
```

两种模式不能热切换。切换前必须安全停止当前导航进程、重新悬挂G1并确认SONIC动作目标地址。

## 6. DREAM真机启动命令

G1开机、悬挂、两侧肩带连接、实体急停人员就位后执行：

```bash
cd /home/fq/BJHYZJ_FQ/DREAM

export SONIC_REAL_CONTROL_ACK=PHYSICAL_ESTOP_READY
unset G1_REUSE_EXISTING_NX_SONIC_ACK

export G1_ENABLE_AGENT_HTTP=1
export G1_AGENT_NAVIGATION_ONLY=1
export G1_AGENT_REAL_CONTROL_ACK=AGENT_HTTP_NAVIGATION_AUTHORIZED
export G1_ACTION_ARBITER_HOST=192.168.0.194

unset G1_ENABLE_AGENT_HANDOFF
unset G1_ENABLE_VLA_HANDOFF
unset G1_VLA_SEQUENTIAL_ACTION_HANDOFF
unset G1_REVIEWED_QUEUE_START_AT
unset DASHSCOPE_API_KEY

bash tools/g1_fixed_map_relocalize_navigation_workflow.sh start
```

如果NX SONIC已运行，只有确认属于本次同一操作者、同一动作仲裁模式后，才设置：

```bash
export G1_REUSE_EXISTING_NX_SONIC_ACK=EXISTING_CONTROLLER_OWNERSHIP_AND_STAND_VERIFIED
```

## 7. 现场操作

1. NX新启动时在 `nx` 窗口输入NX密码，等待 `Init Done`；
2. `adapter`窗口第一次Enter，肩带保持连接；
3. 第二次Enter进入POSE，肩带仍保持连接；
4. 确认机器人稳定承重、实体急停就位；
5. 卸下肩带并清空MID-360视野；
6. `strap-check`窗口第三次Enter；
7. 打开 `http://192.168.0.185:9882`；
8. 设置粗初始位姿，等待定位稳定；
9. 现场点击Approve；
10. Agent访问 `/api/robot_status`，确认不再出现8001连接拒绝；
11. Agent确认旧失败任务已归档，启动新的real任务。

Agent不需要也不得远程点击9882的Approve，不连接5556，不直接发布Token。

## 8. 最终Pipeline

```text
现场完成DREAM启动和定位Approve
→ Agent读取DREAM世界/关系图
→ Agent提交leg1 table2
→ DREAM真实到达并停止
→ Agent调用VLA pick
→ VLA成功、策略停止、相机新图判真
→ 动作仲裁归还DREAM
→ Agent提交leg2 relay2
→ Agent提交leg3 relay3横移
→ Agent提交leg4 table1
→ Agent调用VLA place
→ VLA成功、相机新图判真
→ Agent整体任务succeeded
```

## 9. 当前是否可以上真机

Agent↔DREAM接口已经可以上真机验证，不需要继续改双方HTTP合同。

真正开始前只剩现场状态和VLA配置：

- G1/NX开机并恢复 `.240` 网络；
- 明确VLA HTTP任务地址并设置 `VLA_BASE_URL`；
- 启用Agent real模式并重启Master；
- 清理Agent旧失败任务；
- 启动DREAM并完成三次Enter和9882定位Approve；
- 保持实体急停和现场保护。

上述条件满足后，可以直接从Agent网页发起一次新的“开始接待”真机任务。

若先只测Agent→DREAM导航，不接VLA，可从Agent SSH终端执行：

```cmd
cd /d "C:\Program Files (x86)\brain"
".venv\Scripts\python.exe" master\tests\live_dream_navigation.py ^
  --mode table2 ^
  --base-url http://192.168.0.185:8001 ^
  --real-motion-ack AGENT_DREAM_REAL_MOTION_AUTHORIZED
```

table2通过后，完整四段纯导航命令为：

```cmd
".venv\Scripts\python.exe" master\tests\live_dream_navigation.py ^
  --mode four-leg ^
  --base-url http://192.168.0.185:8001 ^
  --real-motion-ack AGENT_DREAM_REAL_MOTION_AUTHORIZED
```

每次真机测试必须创建全新任务；不能在已执行table2的同一现场状态下又立即启动一条新的four-leg测试。
