# PBD-AG G1固定图定位、导航、细检与安全恢复

## 1. 当前主链路

```text
活动固定地图
  → 9882选择粗初始位置与朝向
  → 固定图重定位与人工Approve
  → Agent或审核队列下发目标
  → table2
  → VLA/人工继续
  → relay1 → relay2 → 侧移relay3
  → table1
  → 细粒度检查与双孪生更新
```

统一入口：

```bash
cd /home/fq/BJHYZJ_FQ/DREAM
bash tools/g1_fixed_map_relocalize_navigation_workflow.sh start
```

真实运动前仍必须按现场流程设置物理急停确认、控制器所有权和相应环境变量。本手册不把这些确认写成永久默认值。

## 2. 活动资产合同

当前流程只认以下活动路径：

- `configs/navigation/g1_active_fixed_stack.env`；
- `configs/demo/g1_reviewed_coarse_active.json`；
- `configs/navigation/active_fixed_map/active_map.yaml`；
- `configs/navigation/g1_reviewed_navigation_alignment.json`；
- `configs/navigation/g1_reviewed_inspection_viewpoints.yaml`；
- `configs/navigation/g1_reviewed_navigation_relays.yaml`；
- `configs/navigation/g1_reviewed_session_keepouts.yaml`。

活动粗图为`g1_reviewed_coarse_20260814_mapnav153610_rev0004`。活动导航地图为`g1_map_nav_20260814_153610`的人工障碍修正版。不要把旧105931地图、旧门障碍版本或历史点位重新设为活动别名。

## 3. 9882操作顺序

1. 在二维图选择粗初始位置；
2. 通过拖动或第二次点击给出大致朝向；
3. 等待重定位进入`ACCEPTED`且传感器新鲜；
4. 核对轨迹、地图对齐、位置与朝向后点击Approve；
5. 仅在Gateway和Token实际就绪时Arm当前段；
6. Execute后观察任务段、停滞计时和运动反馈；
7. 普通目标段按位置加朝向验收；relay1/relay2放宽朝向；relay2→relay3使用专用侧移合同；
8. 到点后由VLA成功信号或人工Continue进入下一阶段。

Approve只代表接受定位结果；Arm是一次性授权当前任务段；Execute才创建本段执行事务。新的任务段必须使用新的事务，不能复活过期Arm。

## 4. 定位门限

- 初始重定位仍使用严格门限和人工审核；
- 初始定位成功后的持续跟踪门限为较低的恢复门限，用于玻璃门附近短时点云退化；
- 跟踪分数低于门限、传感器过期或位姿突变时必须暂停任务；
- 自动恢复后应重新创建当前导航段，不直接恢复旧Token；
- 页面显示绿色不等于可运动，还必须满足人工Approve、Gateway、Token和当前段Arm。

## 5. 窄门导航

后半程顺序固定为：

```text
relay1 → relay2 → 身体朝向对齐 → 完整侧步周期到relay3 → table1
```

- relay1、relay2只要求位置到达，避免为无意义朝向原地打转；
- relay2到relay3不使用普通全局路径跟踪；
- 侧移前先完成身体方向对齐；
- 侧移期间使用单独净空与进展合同，但仍保留急停、反馈超时和真实障碍停止；
- 侧移到达后重新切换普通导航，不能继续沿用侧移Token。

## 6. 停滞与恢复

页面必须区分：

- `waiting_gateway`：导航网关尚未就绪；
- `waiting_token`：控制适配器尚未反馈；
- `stalled`：存在任务但进展不足；
- `cancelled`：当前事务已撤销；
- `timeout`：超过本段预算；
- `HOLD_*`：安全锁定；
- `arrived`：位置/朝向合同已通过。

卡住后恢复步骤：

1. 先确认机器人保持站立、现场无碰撞；
2. 检查定位、Gateway、Token及SONIC反馈，不把陈旧布尔值强制固定为true；
3. 在9882重新Approve；
4. 重新Arm当前段；
5. Execute创建新事务；
6. 新事务从当前位置重新规划同一目标。

软件停止应保持控制链和站立控制，不等同于断开机器人电机。物理急停和人工扶持仍是最终安全措施。

## 7. 退出

正常退出：

```bash
bash tools/g1_fixed_map_relocalize_navigation_workflow.sh stop
```

退出后应确认本工作流创建的tmux会话、Token adapter和本地桥接进程已经结束。不得无条件杀死其他操作者拥有的NX SONIC进程。
