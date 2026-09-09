# DREAM 导航组：导航与 VLA 顺序交接说明

## 结论

联合任务改为串行占用动作通道，不再让导航和 VLA 同时运行并竞争 SONIC 输入。

NX SONIC 始终运行，固定连接导航工作站 `192.168.0.194:5556`。导航阶段由 `.194` 上的透明转发器转发 DREAM 主机 `.185:5556`；导航完成后转发器释放端口，VLA 才启动。VLA 完成并退出动作客户端后，导航转发器恢复，最后才发布 `/grasp_done=true`。

## 导航组需要保持的接口

1. DREAM 动作发布地址保持 `tcp://192.168.0.185:5556`；无需迁移导航源码。
2. 到达抓取位后先发布安全停止/站立动作并确认机器人停稳，再发布三次 `/nav_done=true`。
3. `/nav_done` 后不再假设 DREAM 动作能立即送达 NX；此阶段端口所有权交给 VLA。
4. 订阅 `/grasp_done`。只有收到 `true` 后才进入返航或第二段导航。
5. 不修改 NX 的动作订阅地址，不停止或重启 NX SONIC。

ROS 环境统一为：

```bash
export ROS_DOMAIN_ID=50
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
```

## 端口和所有权

| 阶段 | `.194:5556` 所有者 | NX收到的数据 |
|---|---|---|
| 第一段导航 | 顺序动作转发器 | `.185:5556` 的导航动作原样转发 |
| 导航/VLA切换 | 无发布者（短暂） | SONIC现有陈旧流安全保持逻辑 |
| VLA抓取 | VLA client | VLA动作 |
| VLA/导航切换 | 无发布者（短暂） | SONIC现有陈旧流安全保持逻辑 |
| 第二段导航 | 顺序动作转发器 | DREAM导航动作原样转发 |

任何阶段都不允许两个进程同时绑定 `.194:5556`。绑定失败时系统闭锁，不会强杀占用进程。

## 完整握手

```text
/nav_done=true
→ /vla/navigation_port_released=true
→ /vla/task_start_requested=true
→ /vla/task_started=true
→ VLA完成证据全部通过
→ /vla/task_stop_requested=true
→ /vla/task_stopped=true
→ /vla/navigation_port_ready=true
→ /grasp_done=true
```

导航组排查时重点检查：

```bash
ros2 topic echo /nav_done
ros2 topic echo /vla/navigation_port_released
ros2 topic echo /vla/task_started
ros2 topic echo /vla/task_stopped
ros2 topic echo /vla/navigation_port_ready
ros2 topic echo /grasp_done
```

## 联调边界

- 动作通路、顺序所有权和自动切换已由独立桥接层实现。
- VLA 原项目和导航原项目均未被侵入修改，单独运行方式不变。
- NX SONIC 生命周期不归桥接控制；VLA结束仅代表 VLA client退出。
- 真机联调前，VLA组还需提供夹住、拿离、手臂下垂和左臂关节状态 Topic。
- 相机若被两组同时使用，必须先统一为一个采集进程再分发数据。

实现与操作说明：

```text
/home/lgj_4090/文档/sonic_wbc/g1_navigation_vla_bridge/使用说明.md
```
