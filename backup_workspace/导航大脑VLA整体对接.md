# G1 DREAM、VLA 与 Agent 单链路联调方案

日期：2026-08-27  
范围：只按既定“开始接待” Pipeline 跑通一次单罐取放闭环，不考虑多用例、故障注入、自动重试和多罐循环。

## 1. 本轮目标

本轮只验证下面一条链路：

```text
网页点击“开始接待”
→ Master 创建接待任务
→ 获取 DREAM 世界信息和关系图
→ 导航到 table2
→ VLA 抓取可乐
→ 相机验证确实抓到可乐
→ 导航到门外 relay2
→ 横移到 relay3
→ 导航到 table1
→ VLA 放置可乐
→ 相机验证可乐已放到 table1
→ 任务成功
```

本轮不做：

- 多种测试用例；
- 多罐补货循环；
- 业务失败后的自动重试；
- 动态计算门坐标；
- DREAM 细检和 6D；
- LLM 临时改变步骤顺序。

## 2. 三方分工

### Master/Agent

- 是唯一流程编排者；
- 维护一个 `task_id` 和每一步的 `command_id`；
- 调用 DREAM 导航、VLA 抓放和相机判真；
- 只有上一步真正成功，才调用下一步；
- 任一步失败立即停止整条 Pipeline。

### DREAM

- 提供世界信息、关系图和导航状态；
- 执行 table2、relay2、relay3、table1 四段导航；
- 保留 9882、Gateway、Token、定位和碰撞等安全审核；
- 不在到达 table2 后自动触发 VLA。

### VLA

- 收到 Master 明确请求后执行抓取或放置；
- 返回动作是否成功、当前是否持有物体、动作完成时间；
- 动作完成后停止策略并把动作通路交回导航；
- 不监听旧 `/nav_done` 自动启动。

## 3. 关于 RealSense“所有权”

这里的“所有权”不是业务权限，而是：**哪一个进程负责打开 RealSense 设备和读取视频流**。

同一台 RealSense 如果同时被 DREAM 相机进程和 VLA 相机进程各自打开，常见结果是：

- 第二个进程打不开设备；
- 视频流中断或帧率异常；
- VLA 抓取过程中丢帧；
- Master 取到旧帧，导致判真错误。

本轮采用最简单方案：

```text
VLA 相机服务唯一打开 RealSense
→ VLA 抓取/放置时使用该视频流
→ 动作完成后提供一张带时间戳的新图片
→ Master 读取图片，先调用 VLM 看图
→ 再由 LLM 结合 VLA 状态和 VLM 结果作最终判真
→ DREAM 本轮不再单独启动 RealSense 驱动
```

Master 读取 VLA 提供的图片不算“重新占用相机”，因为 Master 只是读取已经生成的图片或 HTTP 视频帧，没有直接打开 USB 相机。

如果现场已经确定由 DREAM 唯一打开 RealSense，也可以反过来由 DREAM 提供图片、VLA 订阅该视频流。核心约束只有一条：**只能有一个驱动进程直接打开设备，其他模块通过接口读帧。**

本轮建议让 VLA 作为相机驱动所有者，因为抓取和放置本身依赖 VLA 相机；DREAM 细检本轮关闭。

### 判真和状态切换的固定顺序

抓取、放置都严格执行同一顺序：

```text
Master 提交 VLA 动作
→ 持续轮询 VLA command_id
→ VLA 返回 succeeded 终态
→ 校验 VLA 业务字段和 navigation_port_ready
→ 从 VLA 相机服务获取一张动作完成后的新图片
→ VLM 分析图片并输出结构化视觉事实
→ LLM 结合 VLA 终态和 VLM 视觉事实作最终判真
→ 两者都成功后，Master 原子更新真实业务状态
→ 进入下一步
```

在 VLA 轮询和图片判真过程中，只允许更新网页运行进度，例如“VLA抓取中”“正在判真”；不得提前更新以下真实业务状态：

- 抓取判真前不得写 `holding=cola_can_1`；
- 放置判真前不得写 `holding=null`；
- 放置判真前不得写 `object_location=table_1`；
- 判真结束前不得下发下一段导航。

状态建议分成两类：

```text
runtime_phase       # 仅用于显示当前正在做什么
verified_state      # 只记录已经由 VLA + 图片共同确认的真实结果
```

例如 VLA 已报告抓取成功、但图片尚未判真时：

```json
{
  "runtime_phase": "VERIFYING_GRASP",
  "verified_state": "AT_TABLE2",
  "holding": null
}
```

只有最终判真通过后才原子切换为：

```json
{
  "runtime_phase": "READY_FOR_RELAY2",
  "verified_state": "GRASP_VERIFIED",
  "holding": "cola_can_1"
}
```

VLA 如果不是成功终态，不取图片、不调用 VLM/LLM，直接停止 Pipeline。图片判真不能推翻 VLA 的明确失败。

## 4. 关于 mock 和真机编排

### mock 是什么

当前“开始接待”默认执行：

```python
run_reception_skill(..., backend="mock")
```

`mock` 是程序内的虚拟世界：

- “走到茶水间”只是修改内存状态；
- “抓到可乐”只是修改虚拟变量；
- “放到会议室”只是增加虚拟数量；
- 不会调用 DREAM，不会调用 VLA，也不会驱动真实机器人。

所以当前网页显示的接待成功只是流程演示成功，不是真机成功。

### 真机编排是什么意思

“真机编排”不是再启动一个独立服务，也不是另做一个新的 Agent。

它仍然放在当前 Master 的接待任务分支中，只是把 mock 的虚拟动作替换成明确的真实步骤：

```text
当前 Master 接待入口
├─ mock 模式：继续调用原 reception_loop，供离线演示
└─ real 模式：按本方案依次调用 DREAM、VLA、相机判真
```

代码上可以实现为：

```python
if reception_mode == "mock":
    run_reception_mock(...)
else:
    run_reception_real(...)
```

`run_reception_real()` 只是 Master 内部的一段固定状态流程，不是新的进程或服务。之所以不直接复用旧 mock 循环，是因为旧循环包含开灯、扫描数量、多罐补货、最多两次重试等逻辑，与本轮单罐真机 Pipeline 不一致。

## 5. 本轮固定导航点

坐标系统一为 `map`，yaw 单位为弧度。

### table2

```json
[0.9948137550501258, 1.402057782965935, -0.3193204258080712]
```

### 门外 relay2

```json
[3.733075988421528, 6.215369909530748, 2.718279944258407]
```

### 门内 relay3

```json
[4.185939449618811, 7.560143924693016, 2.7689146673931306]
```

### table1

```json
[3.0873798986272165, 8.279995338440145, 1.175238157458919]
```

动作方式：

| 导航段 | `leg_index` | `motion_mode` |
|---|---:|---|
| table2 | 1 | `forward_path` |
| relay2 | 2 | `forward_path` |
| relay3 | 3 | `lateral_path_aligned` |
| table1 | 4 | `forward_path` |

本轮直接按上述新文档坐标联调。Agent、DREAM 本地配置和现场审核文件必须在启动前统一成这一组坐标，不能继续使用旧 relay2/relay3。

## 6. 单链路详细流程

### 第 1 步：创建任务

网页点击“开始接待”后，Master 创建：

```json
{
  "task_id": "reception-xxx",
  "state": "RUNNING",
  "runtime_phase": "FETCHING_WORLD",
  "verified_state": "INITIALIZED",
  "holding": null
}
```

整条链路复用这个 `task_id`。

### 第 2 步：获取世界和关系图

Master 调用：

```http
GET DREAM:8001/v1/status
GET DREAM:8001/v1/world
GET DREAM:8001/total_scene_graph_latest.json
```

确认：

- DREAM 接口在线；
- 世界状态可以读取；
- 关系图包含 table2、door_1 和 table1；
- 当前没有冲突的导航命令。

关系图由 Master 主动 GET，不是导航完成后自动返回。

### 第 3 步：导航到 table2

Master 提交：

```json
{
  "command_id": "nav-table2-xxx",
  "task_id": "reception-xxx",
  "target_id": "table_2",
  "leg_index": 1,
  "frame_id": "map",
  "goal_xyt": [0.9948137550501258, 1.402057782965935, -0.3193204258080712],
  "motion_mode": "forward_path",
  "require_final_orientation": true
}
```

Master 轮询：

```http
GET DREAM:8001/v1/commands/nav-table2-xxx
```

只有下面条件成立才进入抓取：

```text
state == succeeded
AND result.success == true
```

HTTP 202 只表示收到命令，不表示已经到达。

### 第 4 步：VLA 抓取

Master 显式调用 VLA：

```json
{
  "task_id": "reception-xxx",
  "command_id": "vla-pick-xxx",
  "operation": "pick",
  "object_id": "cola_can_1",
  "target_area": "table_2",
  "navigation_command_id": "nav-table2-xxx"
}
```

Master 使用 `command_id` 持续轮询 VLA，直到终态。成功终态至少读取：

```json
{
  "state": "succeeded",
  "completed_at": "...",
  "result": {
    "success": true,
    "object_grasped": true,
    "holding": "cola_can_1",
    "navigation_port_ready": true
  }
}
```

只有 VLA 成功、确实持有目标、导航通路已经恢复，才获取图片并进入判真。此时仍不修改 `holding`，真实业务状态仍停留在 `AT_TABLE2`。

### 第 5 步：VLM + LLM 验证抓取

VLA 提供动作完成后的图片，并满足：

```text
camera_frame.captured_at > vla.completed_at
```

Master 先调用 VLM 看图，输出结构化视觉事实：

```json
{
  "target_visible": true,
  "target_in_gripper": true,
  "target_lifted_from_table": true,
  "confidence": 0.92,
  "reason": "目标位于夹爪中并已离开桌面"
}
```

然后调用 LLM。LLM 的输入只包含：

- VLA 成功终态 JSON；
- 图片时间和 VLA 完成时间；
- VLM 结构化视觉结果；
- 固定抓取成功规则。

LLM 严格返回：

```json
{
  "verified": true,
  "operation": "pick",
  "object_id": "cola_can_1",
  "reason": "VLA持有状态与动作后图像一致"
}
```

推进条件：

```text
VLA success=true
AND object_grasped=true
AND holding=cola_can_1
AND navigation_port_ready=true
AND camera_frame.captured_at > vla.completed_at
AND VLM target_in_gripper=true
AND LLM verified=true
```

所有条件通过后，Master 在一次状态写入中同时更新：

```json
{
  "runtime_phase": "READY_FOR_RELAY2",
  "verified_state": "GRASP_VERIFIED",
  "holding": "cola_can_1"
}
```

### 第 6 步：导航到 relay2

```json
{
  "command_id": "nav-door-approach-xxx",
  "task_id": "reception-xxx",
  "target_id": "door_1",
  "route_phase": "door_approach",
  "leg_index": 2,
  "frame_id": "map",
  "goal_xyt": [3.733075988421528, 6.215369909530748, 2.718279944258407],
  "motion_mode": "forward_path",
  "require_final_orientation": true
}
```

等待 DREAM 真实成功后才提交 relay3。

### 第 7 步：横移到 relay3

```json
{
  "command_id": "nav-door-lateral-xxx",
  "task_id": "reception-xxx",
  "target_id": "door_1",
  "route_phase": "door_lateral_exit",
  "leg_index": 3,
  "frame_id": "map",
  "goal_xyt": [4.185939449618811, 7.560143924693016, 2.7689146673931306],
  "motion_mode": "lateral_path_aligned",
  "require_final_orientation": true
}
```

等待 DREAM 真实成功后才提交 table1。

### 第 8 步：导航到 table1

```json
{
  "command_id": "nav-table1-xxx",
  "task_id": "reception-xxx",
  "target_id": "table_1",
  "route_phase": "table1_approach",
  "leg_index": 4,
  "frame_id": "map",
  "goal_xyt": [3.0873798986272165, 8.279995338440145, 1.175238157458919],
  "motion_mode": "forward_path",
  "require_final_orientation": true
}
```

到达 table1 仍不能把任务标为成功。

### 第 9 步：VLA 放置

Master 显式调用 VLA：

```json
{
  "task_id": "reception-xxx",
  "command_id": "vla-place-xxx",
  "operation": "place",
  "object_id": "cola_can_1",
  "target_area": "table_1",
  "navigation_command_id": "nav-table1-xxx"
}
```

Master 同样按 `command_id` 轮询 VLA 放置任务。获取图片前至少满足：

```text
VLA state=succeeded
AND result.success=true
AND result.released=true
AND result.holding=null
AND result.navigation_port_ready=true
```

VLA 成功终态只允许把 `runtime_phase` 更新为 `VERIFYING_PLACE`；在图片判真完成前，`verified_state` 仍为 `AT_TABLE1`，`holding` 仍保持 `cola_can_1`。

### 第 10 步：VLM + LLM 验证放置并完成

使用晚于 VLA 放置完成时间的一张新图片。VLM 先输出：

```json
{
  "target_visible": true,
  "target_on_table1": true,
  "target_in_gripper": false,
  "confidence": 0.91,
  "reason": "目标位于table1表面且不在夹爪中"
}
```

LLM 再结合 VLA 放置终态、图片时间和 VLM 结果，严格返回：

```json
{
  "verified": true,
  "operation": "place",
  "object_id": "cola_can_1",
  "target_id": "table_1",
  "reason": "VLA释放状态与动作后图像一致"
}
```

只有 VLA 放置终态、图片新鲜度、VLM 视觉结果和 LLM 最终结论全部成功，Master 才原子更新：

```json
{
  "state": "SUCCEEDED",
  "runtime_phase": "SUCCEEDED",
  "verified_state": "PLACE_VERIFIED",
  "holding": null,
  "object_location": "table_1"
}
```

## 7. 最小状态顺序

```text
INITIALIZING
→ FETCHING_WORLD
→ NAVIGATING_TO_TABLE2
→ VLA_PICKING
→ VERIFYING_GRASP
→ NAVIGATING_TO_RELAY2
→ LATERAL_TO_RELAY3
→ NAVIGATING_TO_TABLE1
→ VLA_PLACING
→ VERIFYING_PLACE
→ SUCCEEDED
```

任一步失败：

```text
→ FAILED
→ 停止，不调用后续步骤
```

## 8. 本轮不引入数据库

当前只有一个接待任务、固定一条 Pipeline，并且 Master 已用 `_reception_running` 防止重复接待，因此本轮不需要数据库。

采用下面三层即可：

```text
Master 内存对象
→ 保存当前运行状态，供网页实时查询

current_task.json
→ 保存最近一次原子快照，记录真实业务状态和各 command_id

events.jsonl
→ 追加记录每次请求、VLA/DREAM终态、图片和判真结果
```

建议目录：

```text
master/sop/runtime/reception/
  current_task.json
  events.jsonl
  images/
    pick_after.jpg
    place_after.jpg
  verification.jsonl
```

`current_task.json` 至少保存：

```json
{
  "task_id": "reception-xxx",
  "state": "RUNNING",
  "runtime_phase": "VERIFYING_GRASP",
  "verified_state": "AT_TABLE2",
  "holding": null,
  "object_location": "table_2",
  "command_ids": {
    "nav_table2": "nav-table2-xxx",
    "vla_pick": "vla-pick-xxx"
  },
  "updated_at": "..."
}
```

写文件时采用：

```text
写入 current_task.json.tmp
→ flush并关闭
→ 原子替换 current_task.json
```

每个 DREAM/VLA 请求必须在发出前先把 `command_id` 写入快照，防止 Master 异常退出后重复发送真实动作。

本轮不实现自动断点续跑。Master 如果重启后发现 `current_task.json` 不是终态，则显示 `RECOVERY_REQUIRED`，查询并展示已有 DREAM/VLA command 状态，由现场人员决定是否重新开始；不得自动补发动作。

只有以后需要同时运行多个任务、多进程共同写状态、长期检索历史或自动恢复时，才有必要引入 SQLite/PostgreSQL。

## 9. 当前代码需要的最小修改

1. 当前 Master 接待入口增加 `reception_mode=real`；
2. 在 Master 内新增 `run_reception_real()`，严格按第 6 节顺序执行；
3. mock 模式继续保留，但不用于本轮真机联调；
4. DREAM 客户端支持世界读取、四段导航提交和终态轮询；
5. VLA 客户端支持 pick、place 和终态查询；
6. 相机客户端从唯一 RealSense 服务读取动作后的新图片；
7. 新增抓取、放置两个固定 VLM 视觉分析和两个固定 LLM 综合判真；
8. 将本地旧 relay2/relay3 更新为本方案的新坐标；
9. 使用原子 JSON 快照和 JSONL 日志保存本轮状态，不引入数据库；
10. 网页只在第 10 步完成后显示任务成功。

## 10. 开始联调前只需确认的事项

- VLA 服务的 IP、端口和实际路径；
- VLA 是否能返回 `object_grasped`、`holding`、`released`、`completed_at`；
- VLA 是否能确认动作完成后导航通路已经恢复；
- RealSense 最终由 VLA 还是 DREAM 唯一打开；
- 唯一相机服务如何提供带时间戳的动作后图片；
- VLM 和 LLM 的实际模型、接口地址及固定 JSON Schema；
- DREAM、本地配置和现场审核文件已经统一使用新 relay2/relay3；
- DREAM 到达 table2 后不会自动触发 VLA。

以上确认后，按第 6 节从头到尾跑通一次，即为本轮联调完成。
