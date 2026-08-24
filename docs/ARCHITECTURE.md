# PBD-AG 软件架构

## 分层

| 层 | 主要目录 | 职责 |
|---|---|---|
| 感知 | `src/dream/perception` | 检测、编码、RGB-D和点云观测 |
| 地图 | `src/dream/mapping` | 栅格/体素地图、几何融合 |
| 语义记忆 | `src/dream/scene_graph` | 对象、关系、持久ID、增量图 |
| 定位与导航 | `src/dream/relocalization`, `src/dream/navigation` | 固定图重定位、路径规划、到达合同 |
| 孪生 | `src/dream/twin` | G1/对象状态、坐标约定、OmniGibson同步 |
| Agent | `src/dream/agent`, `src/dream/integration` | 任务接口、FQPlanner/HTTP集成 |
| ROS桥 | `src/dream_ros2_bridge` | 传感器、机器人和DREAM服务的ROS 2桥接 |
| 工具 | `tools` | 工作流、可视化、标定、回放和验收 |

## 关键数据合同

- **固定图坐标**：所有导航点、机器人定位和孪生根姿态使用同一`map`帧。
- **导航地图**：二维占据图是独立权威；语义图仅提供对象和关系信息。
- **对象状态**：对象ID、位姿、跟踪状态、支持面和时间戳一起传递。
- **动作端口**：导航和VLA通过显式Topic握手顺序拥有，禁止双发布者。
- **运动许可**：定位批准、Arm、Gateway、Token和检查HOLD共同决定。

## 进程边界

- RGB-D由单一采集进程拥有，其余组件只读扇出；
- 机器人底层控制器与高层导航生命周期分离；
- 软件急停停止运动事务但不主动杀死站立控制器；
- VLA和Agent模式在同一运行会话中互斥；
- Rerun/OmniGibson不拥有真实机器人动作权限。

## 典型状态序列

```text
waiting_localization
→ localization_approved
→ previewed
→ armed / waiting_safety_ready
→ navigating
→ reached
→ inspection_hold or VLA handoff
→ next reviewed leg
```

任何传感器过期、定位退化、Token反馈故障、障碍过近或无进展都会进入锁定状态。恢复操作重建事务，不直接复活旧目标。
