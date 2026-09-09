# S2_DREAM接入与自主探索整合文档

> 本文由同主题阶段文档合并而成。各来源按文件名中的日期从新到旧排列；内容冲突或重复时，以靠前（更新）的来源为准。旧阶段内容仅用于追溯当时的实现、验证和故障背景。

## 来源与优先级

1. `S2_自主探索全链路验收_20260731.md`
2. `S2_影子全链路Rerun可视化_20260730.md`
3. `S2_低速自主探索建图运行手册_20260730.md`
4. `S2_Stage1实时只读观测记录器_20260730.md`
5. `S2_Stage1_PBDAG只读世界模型_20260730.md`
6. `S2_DREAM高层导航影子链路_20260730.md`
7. `S2_DREAM选择性桥接最小设计_20260730.md`
8. `S2_DREAM粗粒度语义最小安全接入_20260730.md`
9. `S2_DREAM相机采集位姿与地图会话绑定_20260730.md`
10. `S2_DREAM相机标准化只读模块_20260730.md`
11. `S2_DREAM相机TCP只读桥接_20260730.md`
12. `S2_DREAM实机接入第一阶段_20260730.md`

---

## 来源：S2 自主探索全链路验收（2026-07-31）

> 原文件：`S2_自主探索全链路验收_20260731.md`


#### 本轮故障结论

上一轮终端中的“安全链验收通过”只证明 Collision Monitor 到底盘桥的速度
话题连接正确，不等于已经选出前沿目标。旧策略在最近一张真实 S2 地图上得到
2363 个前沿格，但 1071 个四连通碎片最终没有任何可用目标；同时旧入口没有
启动 GPU 侧导航/相机接收器和 Rerun，所以“底盘不动、Rerun 不出现”是两个
相互独立的问题。

修复后的选择器使用八连通仅做前沿分组，实际可达性、路径和净空仍在原始地图
上按四连通已知自由格检查。远处前沿会沿同一棵安全 BFS 树产生
0.60--1.50 m 的局部进度点，不会直接把远目标发送给 Nav2。用上述真实地图
离线复算得到 13 个候选，所选目标的已知自由路径为 1.50 m，完整 0.30 m
净空窗口均为自由格。

#### 运行前条件

- 笔记本保持唤醒、盖子打开、接电，并连接 `FangqiBot_5G`。
- GPU 地址为 `10.11.32.63`；笔记本 Wi-Fi 地址为 `10.11.32.179`。
- 笔记本有线口 `enp0s31f6` 为 `192.168.127.100/24`，S2 为
  `192.168.127.10`。
- 现场人员持续握持物理急停；Preview 阶段不向底盘发送运动。
- 每一条命令都在前台交互终端运行，禁止 `nohup`。

如笔记本合盖或空闲后掉线，先在笔记本本机终端执行：

```bash
nmcli -t -f DEVICE,STATE,CONNECTION device status
ping -c 3 10.11.32.63
sudo iw dev wlp2s0 set power_save off
sudo systemctl enable --now ssh
```

#### Terminal A：GPU 主机只读接收与 Rerun

```bash
cd /opt/DREAM
./tools/run_s2_gpu_readonly_rerun.sh
```

出现以下信息只表示五个端口与三个只读进程已就绪，还没有声称收到机器人数据：

```text
五个传输/显示端口已验收；尚未声称收到机器人数据
Rerun: http://127.0.0.1:9876
```

#### Terminal B：GPU 主机正向 SSH 后启动笔记本只读 sender

```bash
ssh -F /dev/null \
  -i /home/dream/.ssh/id_ed25519 \
  -o IdentitiesOnly=yes \
  -o StrictHostKeyChecking=yes \
  -o UserKnownHostsFile=/tmp/s2_laptop_known_hosts \
  fq@10.11.32.179

cd /home/dream/nav2
export S2_NETWORK_INTERFACE=enp0s31f6
./bin/s2_dream_readonly_relays
```

该终端会先启动导航状态 sender，然后等待首张地图获得 GPU ACK；这时继续打开
Terminal C。相机 sender 只会在地图 ACK 后启动，避免无地图时反复拉取原始
相机流。

#### Terminal C：GPU 主机正向 SSH 后运行 Preview

```bash
ssh -F /dev/null \
  -i /home/dream/.ssh/id_ed25519 \
  -o IdentitiesOnly=yes \
  -o StrictHostKeyChecking=yes \
  -o UserKnownHostsFile=/tmp/s2_laptop_known_hosts \
  fq@10.11.32.179

cd /home/dream/nav2
export S2_NETWORK_INTERFACE=enp0s31f6
export S2_NAV2_USE_RVIZ=false
export S2_AUTO_MAPPING_MAX_RUNTIME_SEC=180
export S2_AUTO_MAPPING_MAX_GOALS=1
unset S2_AUTONOMOUS_ARM
./bin/s2_autonomous_mapping preview
```

Preview 会建立真实地图、生成一个真实前沿目标并运行 Nav2/Collision Monitor，
但底盘桥只输出 `/s2_nav2/cmd_vel_preview`，不会连接厂商运动通道。
`frontier_explorer.log` 每五秒以内给出可核账的拒绝桶和所选目标；
`frontier_status.json` 记录目标请求、接受、结果与输入新鲜度。

#### Terminal D：GPU 主机数据闭环验收

在 Terminal B 已显示首个 RGB-D 关键帧发送后执行：

```bash
cd /opt/DREAM
./tools/check_s2_live_chain.sh
```

只有同时收到 session、地图、全局位姿、相机审计，并且相机接收器与 Rerun
各自落盘至少一帧时才会输出 `PASS`。

#### 单目标实机与 600 秒运行

Preview 的目标、规划、非零 preview 速度、Rerun 和数据闭环全部通过后，先
退出 Preview，重新建立新会话。由现场人员确认空旷区域和物理急停后，单目标
实机命令为：

```bash
cd /home/dream/nav2
export S2_NETWORK_INTERFACE=enp0s31f6
export S2_NAV2_USE_RVIZ=false
export S2_AUTO_MAPPING_MAX_RUNTIME_SEC=180
export S2_AUTO_MAPPING_MAX_GOALS=1
export S2_AUTONOMOUS_ARM=I_UNDERSTAND_S2_WILL_MOVE
./bin/s2_autonomous_mapping real
```

单目标成功且驻车正常后，600 秒运行只修改两个上限：

```bash
export S2_AUTO_MAPPING_MAX_RUNTIME_SEC=600
export S2_AUTO_MAPPING_MAX_GOALS=20
```

#### 停止顺序

1. 在 Terminal C 的建图/运动入口按 `Ctrl+C`，等待零速度与驻车收尾。
2. 在 Terminal B 按 `Ctrl+C`，停止相机 sender，再停止导航状态 sender。
3. 在 Terminal A 按 `Ctrl+C`，停止 Rerun、相机接收器和导航接收器。

任何步骤若没有明确 `PASS`，都不得跳到下一运动等级。


---

## 来源：S2 影子全链路 Rerun 可视化

> 原文件：`S2_影子全链路Rerun可视化_20260730.md`


日期：2026-07-30  
入口：`tools/s2_shadow_live_rerun.py`  
安全模式：只订阅、只显示、只写本地审计；不发布 ROS 话题，不调用 Nav2，
不发送导航点、速度或厂商底盘命令

#### 1. 显示内容

该入口复用仿真实验的三列 Rerun 布局：

- 左列：S2 稀疏 RGB-D 累积彩色点云、LiDAR 栅格层、底盘位姿和青色轨迹；
- 中列：RGB、稀疏深度着色图、LiDAR 导航栅格；
- 右列：分层关系图、影子导航队列和状态；
- 影子导航点使用紫色，且始终标注
  `SHADOW ONLY / NOT DISPATCHED`。

当前 S2 相机外参文件尚未物理复核。若使用
`--allow-unvalidated-display-extrinsic`，该外参只用于本次静止可视化对齐，
Rerun 状态栏会持续显示：

```text
UNVALIDATED DISPLAY ALIGNMENT ONLY
```

这种点云不得作为正式定量几何证据。相机位置调整后必须重新标定并更新唯一
的 `base_link -> camera_front_optical` 外参。

#### 2. 语义和关系图的真实性边界

可视化器自身不运行也不伪造语义：

- 未配置 `--world-model-dir` 时，关系图只显示 `floor_0`，并明确写
  `semantic_adapter_not_configured`；
- Stage-1 只有候选时，候选在琥珀色独立区域显示，并标注
  `CANDIDATE / NOT PUBLISHED`，不会冒充权威关系图节点；
- 只有同时满足 `ground_truth_used=false` 和
  `authoritative_only=true` 的 Stage-1 关系图节点才显示为蓝色权威节点；
- inspection queue 必须为
  `advisory_only=true`、`motion_authorized=false` 且
  `contains_navigation_commands=false`，否则拒绝载入。

#### 3. 影子导航文件契约

可选的 `--shadow-navigation-json` 是本地文件读取接口，不是控制接口。推荐
直接指向 `s2_shadow_goal_sender.py` 使用的同一份 queue spec：

```json
{
  "queue_sequence": 0,
  "goals": [
    {
      "goal_id": "frontier_003",
      "kind": "frontier",
      "priority": 10,
      "target": {"x": 1.2, "y": -0.4, "yaw": 0.25},
      "fixture_id": null,
      "reason": "highest reachable frontier"
    }
  ]
}
```

也可指向 map-bound shadow queue body 或 sender/sink JSONL 审计文件。原生
S2 shadow-goal 协议不存在真实执行字段；可视化器只读取其中目标。对于通用
JSON 格式，任意 `motion_authorized=true`、`dispatch_enabled=true` 或
`sent_to_robot=true` 文件都会被拒绝，且不会在图中显示。

#### 4. GPU 主机运行

先确保 nav relay、camera receiver 和笔记本 camera sender 已启动。GPU 主机：

```bash
cd /opt/DREAM
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=44
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DISABLE_DAEMON=1
export CYCLONEDDS_URI=file:///opt/DREAM/configs/robots/s2_gpu_wifi_cyclonedds.xml

conda run -n dream python tools/s2_shadow_live_rerun.py \
  --config configs/robots/s2_real_stage1.yaml \
  --extrinsic configs/robots/s2_base_camera_extrinsic.yaml \
  --allow-unvalidated-display-extrinsic \
  --viewer browser \
  --world-model-dir /tmp/s2_stage1_world_model \
  --shadow-navigation-json /tmp/dream_s2_shadow/navigation_state.json \
  --audit-jsonl audits/s2_live_20260730/s2_shadow_rerun_frames.jsonl
```

若粗粒度语义节点尚未接入，去掉 `--world-model-dir` 即可；界面会诚实显示空
关系图。若影子导航计算尚未启动，去掉 `--shadow-navigation-json` 即可。

每次运行应使用新的审计文件名；不要让两个 viewer 同写一个 JSONL。短时无
运动验收可增加：

```text
--max-frames 20 \
--audit-jsonl audits/s2_live_20260730/s2_shadow_rerun_frames_unique.jsonl
```

当前以浏览器实时流和 JSONL 为正式验收依据。`--save-rrd` 仅作为实验性选项，
在确认生成文件能够独立回放前，不应把它当作正式录制证据。

#### 5. 数据通路说明

目前控制器端 RGB 和点云原始流约接近百兆链路上限，因此正式相机 sender
使用已实测的 on-demand 模式：每约 0.5 秒临时订阅一组 RGB/点云，配对后
立即销毁订阅，再投影、压缩并传给 GPU。这样避免持续订阅把 100-Mbit
控制器链路压满。

当前硬件并没有可供我们改写的 S2 相机驱动侧“关键帧编码器”。因此 Stage-1
先把轻量筛选放在控制器侧的笔记本 sender 边界，而不是把全速 RGB-D 传到
GPU 后再筛选。后续若能修改控制器固件，最佳演进方向才是：

```text
S2 controller: motion/quality keyframe gate + hardware encoding
    -> laptop: session/pose binding + bounded relay
    -> GPU: semantic mapping + graph + shadow/high-level navigation
```

这不会改变 DREAM 与同事导航栈的权责边界。

#### 6. 安全验证

测试入口：

```bash
conda run -n dream python -m unittest tests.test_s2_shadow_rerun -v
```

测试覆盖稀疏深度不补全、坐标投影、点云内存上限、地图渲染、空关系图、
候选不晋升、GT/运动队列拒绝、影子导航契约，以及对 live 入口 AST 的
publisher/client/action/TF 禁止调用检查。


---

## 来源：S2 低速自主探索建图运行手册

> 原文件：`S2_低速自主探索建图运行手册_20260730.md`


更新日期：2026-07-31

#### 0. 能力边界

本文启用的是：

```text
S2 LiDAR + 里程计
  -> 在线二维栅格
  -> Nav2
  -> Collision Monitor
  -> 机器人连通自由空间内的几何 frontier
  -> 低速底盘运动
```

它不是 DREAM/PBD-AG 的完整语义运动闭环。RGB-D、粗粒度关系图、VLM 和
inspection queue 当前仍只允许 read-only/shadow 显示，不能声称已经自动驱动
S2。首次真实移动不要同时运行持续订阅的原始相机流；控制器到笔记本仅为
100 Mbps。

#### 1. 现场准备

必须同时满足：

- 平整、封闭、无台阶/楼梯/玻璃边缘的测试区域；
- 低于 LiDAR 高度的障碍物已经人工移走；
- 机器人四周至少 0.75 m 空旷，预计运动方向前方至少 1.5 m 空旷；
- 一名现场人员全程跟随，手持物理急停；
- 先人工验证物理急停能够立即阻止底盘运动；
- 不使用 `nohup`、`tmux`、`screen` 或后台运行；
- 不同时运行键盘控制、另一个 Nav2、速度桥或 explorer。

任何异常的首选动作都是物理急停。SSH 软件急停只是第二层。

#### 2. 从 GPU 主机正向连接笔记本

首先在 **GPU 主机终端 A** 部署并执行静态测试（该步骤不发送运动命令）：

```bash
cd /opt/dream-workspace
bash DREAM/deploy/s2_bridge/deploy_s2_autonomous_final_20260731.sh
```

看到 `deployment and static tests: PASS` 后，再从同一终端连接笔记本：

```bash
ssh -tt -F /dev/null \
  -i /home/dream/.ssh/id_ed25519 \
  -o IdentitiesOnly=yes \
  -o StrictHostKeyChecking=yes \
  -o UserKnownHostsFile=/tmp/s2_laptop_known_hosts \
  -o ConnectTimeout=5 \
  -o ServerAliveInterval=3 \
  -o ServerAliveCountMax=2 \
  fq@10.11.32.179
```

进入笔记本后执行：

```bash
cd /home/dream/nav2

ip -br addr show wlp2s0
ip -br addr show enp0s31f6
ping -c 3 -W 1 192.168.127.10

pgrep -af \
  's2_keyboard_mapping_control.py|s2_nav2_navigation.launch.py|teleop_twist_keyboard|s2_nav2_cmd_vel_bridge.py|s2_frontier_explorer.py|s2_registered_cloud_mapper.py|controller_server|planner_server|bt_navigator|collision_monitor|velocity_smoother' \
  || true

./bin/s2_estop
```

若 `pgrep` 显示旧控制进程，回到其原终端按 `Ctrl+C`，确认驻车后再继续。
不要盲目删除锁文件或强杀进程。

#### 3. 版本门槛

```bash
cd /home/dream/nav2

rg -n \
  'clearance_free_mask|reachable_free_mask|cancel_when_accepted' \
  tools/s2_frontier_explorer.py

rg -n \
  'goal-timeout-sec 75|Publisher count: 1|S2_AUTONOMOUS_ARM' \
  bin/s2_autonomous_mapping

rg -n \
  '"/s2_nav2/cmd_vel"' \
  tools/s2_nav2_navigation.launch.py
```

三个检查都必须命中。任一检查无输出时禁止运行 `real`，先同步并验证安全补丁。

#### 4. 必须先做无运动 Preview

```bash
cd /home/dream/nav2

export S2_NETWORK_INTERFACE=enp0s31f6
export S2_NAV2_USE_RVIZ=false
export S2_AUTO_MAPPING_MAX_RUNTIME_SEC=180
export S2_AUTO_MAPPING_MAX_GOALS=1
unset S2_AUTONOMOUS_ARM

./bin/s2_autonomous_mapping preview
```

Preview 必须满足：

- 日志明确显示 `PREVIEW`；
- 显示“安全链验收通过”；
- `/s2_nav2/cmd_vel` 只有一个发布者且为 `collision_monitor`；
- 地图、点云和里程计持续新鲜；
- 目标来自机器人连通的已知自由空间；
- Nav2 能够为目标生成路径，不能出现 `Failed to create plan` 或 `status=6`；
- 空旷情况下 `/s2_nav2/cmd_vel_preview` 出现受限非零速度；
- 线速度满足 `|vx| <= 0.04 m/s`、`|vy| <= 0.02 m/s`；
- 角速度满足 `|wz| <= 0.10 rad/s`；
- 物理底盘全程不动；
- 单目标结束后自动清理。

**GPU 主机终端 C** 可再 SSH 到笔记本并只读监视：

```bash
cd /home/dream/nav2
source tools/s2_nav2_source_env.sh

ros2 topic info -v /s2_nav2/cmd_vel
timeout 60 ros2 topic echo /s2_nav2/cmd_vel_preview
```

正式运行期间不得启动其他 teleop、Nav2 或速度发布节点。终端 C 可定期重复
`ros2 topic info -v /s2_nav2/cmd_vel`，其发布者必须始终只有
`collision_monitor`。

若 Preview 中底盘发生物理运动，立即按物理急停。若找不到连通 frontier、
规划失败或安全输出一直为零，不进入真实运动，也不要把最小 frontier
从 10 降到 5。

#### 5. 第一次真实移动：单目标验收

仅在 Preview 全部通过后执行：

```bash
cd /home/dream/nav2

export S2_NETWORK_INTERFACE=enp0s31f6
export S2_NAV2_USE_RVIZ=false
export S2_AUTONOMOUS_ARM=I_UNDERSTAND_S2_WILL_MOVE
export S2_AUTO_MAPPING_MAX_RUNTIME_SEC=180
export S2_AUTO_MAPPING_MAX_GOALS=1

./bin/s2_autonomous_mapping real
```

这一步只允许一个、最远 1.5 m 的前沿目标。现场人员必须全程跟随。方向异常、
定位跳变、靠近障碍、传感器失联、网络异常时立即按物理急停。

只有在目标正常到达、脚本自动驻车、地图连续且没有定位跳变后，才能进入下一步。

#### 6. 完整低速几何前沿建图

```bash
cd /home/dream/nav2

export S2_NETWORK_INTERFACE=enp0s31f6
export S2_NAV2_USE_RVIZ=false
export S2_AUTONOMOUS_ARM=I_UNDERSTAND_S2_WILL_MOVE
export S2_AUTO_MAPPING_MAX_RUNTIME_SEC=600
export S2_AUTO_MAPPING_MAX_GOALS=20

./bin/s2_autonomous_mapping real
```

冻结的首次运行约束为：

- `vx <= 0.04 m/s`；
- `vy <= 0.02 m/s`；
- `wz <= 0.10 rad/s`；
- 单目标最远 1.50 m；
- 单目标超时 75 s；
- frontier 目标安全间距 0.30 m；
- 总运行时间最多 600 s；
- 最多 20 个目标；
- 地图或里程计超过 3 s 不新鲜时取消当前目标；
- Collision Monitor 缺失时 fail-closed。

#### 7. 停止与急停

正常停止：在运行 `s2_autonomous_mapping` 的原终端按一次 `Ctrl+C`，等待
零速度、驻车和子进程清理完成。

正式运动前应在 **GPU 主机终端 B** 预先粘贴好以下软件急停命令，但暂不回车：

```bash
ssh -tt -F /dev/null \
  -i /home/dream/.ssh/id_ed25519 \
  -o IdentitiesOnly=yes \
  -o StrictHostKeyChecking=yes \
  -o UserKnownHostsFile=/tmp/s2_laptop_known_hosts \
  -o ConnectTimeout=3 \
  fq@10.11.32.179 \
  'cd /home/dream/nav2 && exec ./bin/s2_estop'
```

SSH 失联时不要等待软件命令，直接使用物理急停。

停止后确认没有控制进程残留：

```bash
pgrep -af \
  's2_keyboard_mapping_control.py|s2_nav2_navigation.launch.py|teleop_twist_keyboard|s2_nav2_cmd_vel_bridge.py|s2_frontier_explorer.py|s2_registered_cloud_mapper.py|controller_server|planner_server|bt_navigator|collision_monitor|velocity_smoother' \
  || echo 'control processes clean'
```

#### 8. 查看结果

```bash
latest="$(ls -dt /home/dream/nav2/output/autonomous_map_* | head -n 1)"
echo "${latest}"
ls -lh "${latest}"
```

每次 Preview/Real 使用独立时间戳目录，不覆盖历史结果。主要结果通常包括：

- `map.yaml`
- `map.pgm`
- `map.png`
- `map.json`

首次真实移动建议只运行几何建图链。单目标验收通过后，才可并行启动已经验证过
的按需 RGB-D 发送器和 GPU 端 read-only Rerun；不得改为连续原始相机订阅。


---

## 来源：S2 Stage-1 实时只读观测记录器

> 原文件：`S2_Stage1实时只读观测记录器_20260730.md`


日期：2026-07-30  
状态：实现与离线测试完成；等待 `T_base_camera` 实机复核后进行在线首录  
安全边界：只订阅 ROS；只写本地文件；不发布控制、导航、TF 或语义结果

#### 1. 为什么需要这一层

`s2_stage1_world_model.py` 的核心输入是一个已经同步且位于统一地图坐标系的
`S2Stage1Observation`。相机和导航 relay 分别解决了跨主机传输，但不能仅凭
“消息差不多同时到达”就把 RGB、深度、位姿和地图拼在一起。

本记录器将下列 GPU ROS domain 44 只读话题组成一个可审计观测：

```text
/s2_relay/color/image_raw
/s2_relay/depth/image_rect_raw
/s2_relay/color/camera_info
/s2_relay/camera_audit
/s2_relay/capture_odom
/s2_relay/session_state
/s2_relay/map
```

它输出 `observations.jsonl` 和每帧不可变资产，可直接交给现有
`tools/s2_stage1_world_model.py` 回放。

#### 2. 严格绑定规则

每条记录只有同时满足以下条件才会落盘：

1. RGB、32FC1 稀疏深度、CameraInfo、camera audit 和 capture odom 使用完全
   相同的 receiver capture stamp；不做最近邻时间配对；
2. audit 中的 camera transport session 固定，sequence 严格递增；
3. audit 中保留的控制器 RGB/点云源时间差不超过冻结的 20 ms；
4. audit `nav_context` 的 nav session、map revision、map checksum、
   `map/base_link` frame 与当前 `/s2_relay/session_state` 完全一致；
5. `capture_odom` 的 `map -> base_link` 位姿与 audit 中携带并经 receiver
   校验的 capture-time 位姿逐值一致；
6. TF 查询参考时间必须等于 RGB 到达笔记本的 host/ROS 时间；TF 返回时间与
   该参考时间之差不超过 0.10 s，且声明值和实际差值一致。RGB/点云的控制器
   时间仅用于二者之间的源时间配对，不与 host 时钟直接相减；
7. 对实际 `/s2_relay/map` 的 frame、尺寸、分辨率、origin 和每个 int8
   occupancy cell 重算与 nav relay 相同的 content SHA-256，并与 session
   state 精确一致；
8. CameraInfo 与冻结相机内参/畸变参数及 calibration SHA-256 一致；
9. 深度仍是未补全的米制稀疏观测：无效值为 NaN，有限像素数与 camera audit
   相同；
10. `T_base_camera` 必须来自物理复核过的独立外参文件。记录器计算
    `T_map_camera = T_map_base * T_base_camera`，不会从时间戳或临时 TF
    猜测相机位姿。

任一条件不满足时，该组消息被拒绝并计入日志，不会产生半可信 observation。
nav session 或 camera session 发生变化时，应新建输出目录，防止把不同坐标系
或不同 transport 运行混在一起。

#### 3. 不伪造语义结果

记录器不加载 SigLIP、Grounding DINO、SAM、VLM，也不生成 placeholder
detection。每条记录固定包含：

```json
{
  "proposals": [],
  "source": {
    "semantic_proposals_generated": false,
    "semantic_adapter_status": "not_run",
    "ground_truth_used": false
  }
}
```

这里的空数组只表示“语义适配器尚未运行”，不能解释成“本帧确认没有物体”。
后续可以用正式冻结的 coarse semantic adapter 为同一 manifest 生成 proposal，
但原始传感、位姿、地图和审计资产不需要重录。

#### 4. 输出结构

一次单 session 记录目录如下：

```text
recording_contract.json
observations.jsonl
captures/
  000000_rgb.png
  000000_depth.npy
  000000_K.npy
  000000_T_map_camera.npy
  000000_camera_audit.json
maps/
  <nav-session>_r000001_<content-sha-prefix>.npz
```

同一 map revision 只保存一次。manifest 每行包含 replay 所需的四个资产路径、
完整 `/s2_relay/session_state`、map snapshot 路径、capture odom、camera
audit 路径、各文件 SHA-256 和 record SHA-256。资产先原子写入，manifest
最后追加；进程中断不会把未完成的帧声明为有效记录。

#### 5. 外参的 fail-closed 前置条件

仓库中的：

```text
configs/robots/s2_base_camera_extrinsic.yaml
```

保留了控制器 service 返回的候选值，但当前明确写为：

```yaml
physically_validated: false
```

因此默认启动会主动失败。这不是软件故障，而是避免把未验证候选当成论文实机
位姿。完成刚体安装测量/标定和 RGB-点云-地图对齐复核后，应：

1. 更新 `translation_m` 和 `quaternion_xyzw`；
2. 将 `physically_validated` 改为 `true`；
3. 填写真实且非空的 `calibration_id`、`validated_at_utc` 和
   `validation_method`；
4. 保持 parent/child 为
   `base_link -> camera_front_optical`。

配置加载器要求四元数已经在 1% 范围内归一化，并对完整外参描述生成 SHA-256，
写入每一帧 manifest。

#### 6. GPU 端运行

先启动 nav relay receiver 和 camera receiver，确认以下话题存在且有数据：

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=44

ros2 topic list | grep '^/s2_relay/'
ros2 topic echo --once /s2_relay/session_state
ros2 topic echo --once /s2_relay/capture_odom
ros2 topic echo --once /s2_relay/camera_audit
ros2 topic echo --once /s2_relay/map
```

然后使用一个全新的输出目录：

```bash
cd /opt/DREAM
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=44

/usr/bin/python3 tools/s2_stage1_observation_recorder.py \
  --config configs/robots/s2_real_stage1.yaml \
  --extrinsic configs/robots/s2_base_camera_extrinsic.yaml \
  --output-dir "/opt/DREAM/real experiments/s2_stage1_$(date +%Y%m%d_%H%M%S)"
```

注意：在外参完成物理复核前，上述命令应以明确的 fail-closed 错误退出。不要为
了让程序启动而把未验证候选直接改成 `true`。

#### 7. 回放

记录完成后，使用现有 Stage-1 world model：

```bash
conda run -n dream python tools/s2_stage1_world_model.py \
  --input-jsonl "/path/to/recording/observations.jsonl" \
  --output-dir "/path/to/recording/world_model" \
  --fixture-classes "bed,table,desk,cabinet,shelf,sofa"
```

由于 recorder 没有运行语义适配器，直接回放时权威 fixture 数为零是正确结果，
而不是漏检指标。应先通过正式 coarse adapter 为这些冻结观测生成真实 proposals，
再进行世界模型语义评测。

#### 8. 文件与测试

新增文件：

```text
src/dream/s2_stage1_observation_recording.py
tools/s2_stage1_observation_recorder.py
configs/robots/s2_base_camera_extrinsic.yaml
tests/test_s2_stage1_observation_recording.py
```

离线测试：

```bash
cd /opt/DREAM
conda run -n dream python -m unittest -v \
  tests.test_s2_stage1_observation_recording
```

测试覆盖：外参 fail-closed、map content hash、相机/nav/map 交叉校验、时间戳与
位姿不一致拒绝、不伪造语义、camera/nav session 连续性、原子资产写入、现有
world-model 入口真实回放以及 ROS 工具没有 publisher/client/TF 接口。


---

## 来源：S2 Stage-1 PBD-AG 只读世界模型

> 原文件：`S2_Stage1_PBDAG只读世界模型_20260730.md`


日期：2026-07-30  
状态：核心、离线回放与实时只读记录适配层已实现；等待外参物理复核后首录  
安全边界：不发布 ROS 话题，不生成导航目标，不发布 TF，不控制底盘

#### 1. 本阶段范围

Stage-1 用于验证 S2 低机位相机下的粗粒度自主建图。输入来自 GPU 侧隔离
ROS 域中的标准化只读镜像：

```text
/s2_relay/color/image_raw
/s2_relay/depth/image_rect_raw
/s2_relay/color/camera_info
/s2_relay/camera_audit
/s2_relay/global_odom
/s2_relay/capture_odom（同包位姿可用时优先）
/s2_relay/map
/s2_relay/session_state（session、map revision 与 checksum）
```

核心入口位于：

```text
src/dream/scene_graph/s2_stage1_world_model.py
```

离线标准化捕获回放入口位于：

```text
tools/s2_stage1_world_model.py
```

实时 ROS 只读同步与 manifest 记录入口位于：

```text
tools/s2_stage1_observation_recorder.py
docs/S2_DREAM接入与自主探索整合文档.md
```

该入口不直接实现 S2 驱动或 Nav2，也不修改同事的 `/home/dream/nav2`。实时 ROS
适配器只需完成消息同步、单位转换和 `T_map_camera` 计算，然后构造
`S2Stage1Observation`；世界模型本身保持与传输方式无关。

核心已提供 `observation_from_standardized_inputs(...)`：它支持 GPU relay
冻结的 RGB8/32FC1，也兼容离线 16UC1-mm 回放；两种编码中的 0/NaN 都统一
恢复为 unknown，并使用
`T_map_camera=T_map_base*T_base_camera`。map session 与 revision 只从共享
`decode_session_state(...)` 严格解析。

#### 2. 与现有 PBD-AG 模块的复用关系

实现直接调用并保留以下已有实现，不另写一套“近似长期记忆”：

- `online_fixture_verifier.py`
  - 三次跨帧稳定、高置信且类别间隔充分的候选可
    `sensor_accepted`；
  - 边界候选可由外部注入的一次缓存 VLM client 复核；
  - 只有 `accepted` 或 `sensor_accepted` 才能通过语义权威门。
- `online_memory.py`
  - 维护 `p_exist` 对应的 log-odds、类别/父节点证据、位置不确定性；
  - 产生 `add/update/confirm/pin/move/reparent` 等可审计事件；
  - `memory_candidates` 负责长期状态物化。

权威粗粒度节点必须同时通过：

```text
online_fixture_verifier authority gate
                AND
online_memory confirmed/persistent gate
```

因此，仅跨帧出现但语义仍冲突的候选不会进入关系图。

#### 3. 稀疏深度的 fail-closed 策略

S2 相机点云投影后的有效像素覆盖率约为 0.83%。这些点可以作为候选几何的
正证据，但不能证明一个记忆物体的完整投影区域当前可见、未遮挡。

Stage-1 因此固定执行：

```python
update_online_memory(
    ...,
    observed_track_ids=本帧正检测集合,
    observable_track_ids_set=set(),
)
```

并把 memory 配置中的可见漏检和 VLM 负 log-odds 置零，删除阈值关闭。
运行时还会断言事件流中不存在 `negative_observation` 或 `remove`。这不是把
“未检测”解释为“存在”，而是在当前传感器不能证明可见性时拒绝采纳负证据。

#### 4. 候选适配层

`S2CoarseFixtureProposalAdapter` 是标准化 RGB-D 到粗粒度候选的显式边界：

```python
class S2CoarseFixtureProposalAdapter(Protocol):
    def propose(
        self,
        observation: S2Stage1Observation,
    ) -> Sequence[dict[str, Any]]:
        ...
```

每个 proposal 必须已经在 `map` 坐标系中，并至少包含：

```json
{
  "class_name": "table",
  "center": [1.2, -0.4, 0.7],
  "bbox_min": [0.6, -0.9, 0.0],
  "bbox_max": [1.8, 0.1, 1.1],
  "confidence": 0.14,
  "mean_score_margin": 0.02,
  "num_points": 120
}
```

正式在线适配器应复用 DREAM 的 SigLIP 语义体素和聚类候选生成器，而不使用
GT、仿真对象句柄或场景专用实例 ID。Stage-1 核心会执行一对一的同类空间
关联并创建稳定内部 ID；外部 `object_id` 只作为来源审计字段，不能直接
成为权威 persistent ID。

#### 5. 离线回放记录

JSONL 每行代表一个已同步捕获：

```json
{
  "frame": 1,
  "capture_stamp": 1785390000.25,
  "map_session_id": "s2_20260730_001",
  "map_revision": 3,
  "map_available": true,
  "rgb_path": "captures/000001_rgb.png",
  "sparse_depth_path": "captures/000001_depth.npy",
  "intrinsics_path": "captures/000001_K.npy",
  "camera_pose_path": "captures/000001_T_map_camera.npy",
  "proposals": [],
  "map_metadata": {
    "map_content_sha256": "64-character lowercase SHA-256",
    "relay_session_state": {
      "schema_version": "dream_s2_relay_session_state/v1",
      "session_id": "s2_20260730_001",
      "status_sequence": 8,
      "map_revision": 3,
      "map_content_sha256": "64-character lowercase SHA-256",
      "last_pose_sequence": 126,
      "map_source_topic": "/s2_lidar_slam/map",
      "global_odom_source_topic": "/s2_lidar_slam/odom",
      "global_frame": "map",
      "base_frame": "base_link",
      "published_wall_time": 1785390000.2
    }
  },
  "source": {
    "rgb_topic": "/s2_relay/color/image_raw",
    "depth_topic": "/s2_relay/depth/image_rect_raw",
    "odom_topic": "/s2_relay/capture_odom"
  }
}
```

运行示例：

```bash
conda run -n dream python tools/s2_stage1_world_model.py \
  --input-jsonl /path/to/s2_stage1_captures.jsonl \
  --output-dir /path/to/s2_stage1_world_model \
  --fixture-classes "bed,table,desk,cabinet,shelf,sofa"
```

`--allow-candidate-only-replay` 只用于离线状态机单测；相应记录会明确标记为
`candidate_only_replay`，不能当作实机传感器结果。

#### 6. 可审计输出

每次更新原子写入：

```text
state_latest.json
online_memory_latest.json
relation_graph_latest.json
suggested_inspection_queue_latest.json
events.jsonl
frames/frame_XXXXXX.json
```

- `relation_graph_latest.json` 只含 floor 和双门控通过的权威 coarse fixture；
- `suggested_inspection_queue_latest.json` 只含尚未权威确认的候选；
- 建议队列明确写入 `advisory_only=true`、`navigation_goal=null`、
  `motion_authorized=false`；
- `events.jsonl` 保存 persistent ID 的状态与发布事件；
- 所有产物均写入 `ground_truth_used=false`。

地图 session 一旦变化，核心会停止并要求新建 world-model 实例，避免把不同
SLAM 坐标系静默混合。地图 revision 回退同样会被拒绝。

#### 7. 仍需现场验证

在接入实机前后还需逐项确认：

1. 笔记本相机标准化器先生成米制稀疏深度；跨 Wi-Fi PNG 线路包可以
   `16UC1` 毫米、用 0 编码缺失，但 GPU ROS 输出冻结为 RGB8 与 `32FC1`
   米制。receiver 必须在发布前把线路 0 恢复为 NaN；world-model 适配层
   同时把 0 和 NaN 都视为 unknown，不能做深度补全；
2. 同一捕获的 RGB、稀疏深度、CameraInfo 和 capture odom 使用同一时间戳；
3. `T_map_camera=T_map_base*T_base_camera` 的外参经过静态实测复核；
4. map relay 的 transient-local `/s2_relay/session_state` 能向适配器提供
   冻结的 `map_session_id`、单调 revision 与 map checksum；不得从时间戳
   猜测这些字段；
5. 约 2,130 点/帧在多帧融合后是否足以形成稳定的大物体候选；
6. 实机场景冻结 taxonomy、SigLIP 阈值和聚类参数后，再开始正式记录；
7. 在任何运动测试之前，仍须独立解决 CollisionMonitor 命令链旁路问题。


---

## 来源：S2 DREAM 高层导航目标影子链路（严格无运动）

> 原文件：`S2_DREAM高层导航影子链路_20260730.md`


该链路仅用于验证“GPU 主机生成导航队列 → 笔记本接收并校验”的协议和
审计闭环。笔记本端只写入 `would_execute_navigation_goal` JSONL 记录，
不会创建 ROS 节点、Nav2 action client、`cmd_vel` publisher 或底盘接口。
代码中不存在切换到真实执行的命令行参数。

每条队列固定绑定以下导航状态：

- `nav_session_id`
- `map_revision`
- `map_content_sha256`
- `global_frame` 与 `base_frame`
- 单调 `queue_sequence`

规范化 JSON 同时使用 CRC32 与 SHA-256 校验，TCP sink 对来源 IP、地图绑定、
队列回退和同序号内容冲突进行拒绝；ACK 反向绑定原队列的完整 SHA-256。

#### 队列文件

```json
{
  "queue_sequence": 0,
  "goals": [
    {
      "goal_id": "frontier_003",
      "kind": "frontier",
      "priority": 10,
      "target": {"x": 1.2, "y": -0.4, "yaw": 0.25},
      "fixture_id": null,
      "reason": "highest reachable frontier"
    }
  ]
}
```

仓库示例为 `configs/robots/s2_shadow_goal_queue.example.json`。

允许的 `kind` 为 `frontier`、`fixture_inspection`、`coarse_revisit`、
`fine_inspection`、`return`。目标坐标均位于队列声明并经 manifest 冻结的
`global_frame`。

#### 笔记本端（只记录，不执行）

使用导航状态 relay sender 在 GPU ACK 后原子生成的 manifest：

```bash
python3 tools/s2_shadow_goal_sink.py \
  --bind 10.11.32.179 \
  --port 56030 \
  --allowed-peer 10.11.32.63 \
  --nav-session-state-file /tmp/dream_s2_nav_source_session_state.json \
  --audit-jsonl /tmp/s2_shadow_goal_sink.jsonl
```

#### GPU 主机端

GPU 端使用与当前 `/s2_relay/session_state` 内容完全相同的导出文件：

```bash
python3 tools/s2_shadow_goal_sender.py \
  --laptop-host 10.11.32.179 \
  --port 56030 \
  --queue-file /tmp/s2_shadow_queue.json \
  --nav-session-state-file /tmp/s2_gpu_nav_session_state.json \
  --audit-jsonl /tmp/s2_shadow_goal_sender.jsonl
```

成功时 sender 输出 `SHADOW-ONLY ACK`。sink 的“拟执行”记录不是机器人命令，
也不能被本工具转发。后续若要进入真实运动阶段，应另外实现经过人工授权、
Nav2 readiness、CollisionMonitor 真实命令链验证和急停测试的独立执行适配器；
不得修改或复用本影子 sink 作为执行器。


---

## 来源：S2 × DREAM 选择性桥接最小设计

> 原文件：`S2_DREAM选择性桥接最小设计_20260730.md`


日期：2026-07-30  
状态：设计冻结候选；尚未下发任何运动指令  
约束：不修改同事的 `/home/dream/nav2`，不让原始 S2 DDS 流量穿过 Wi-Fi

#### 1. 结论

S2 的建图、定位、规划、控制和恢复应以同事的 Nav 仓库为权威实现；DREAM
只消费其冻结输出并通过标准 `NavigateToPose` 提交高层目标。最终运行时不应
让双网卡笔记本把 ROS 2 domain 0 透明扩展到 GPU。正确的最小边界是：

```text
S2 控制器（192.168.127.10，ROS 2 domain 0）
        │ Ethernet
        ▼
随车笔记本（/home/dream/nav2，ROS 2 domain 0）
  ├─ 同事 Nav：SLAM / localization / map / TF / Nav2 / chassis command
  ├─ 导航 HTTP adapter：仅转发 NavigateToPose / cancel
  ├─ 导航状态 relay：仅转发 map、全局 base pose 和必要 TF
  └─ 相机 relay：仅转发低频 JPEG RGB、稀疏相机点云和同包全局位姿
        │ Wi-Fi，应用层白名单
        ▼
GPU 工作站（建议本机 ROS 2 domain 50）
  ├─ relay receiver：发布 /s2_relay/*
  ├─ DREAM 语义建图、场景图、长期记忆和 Rerun
  └─ DREAM orchestrator：HTTP 调用随车笔记本的导航 adapter
```

这样既采用了同事改进后的导航，又避免以下风险：

- 原始 RGB 约 150 Mbps、融合 LiDAR 约 28 Mbps，不能直接经 Wi-Fi DDS 传输；
- 双网卡 DDS 会发现并尝试传输所有匹配话题，不能形成真正的“选择性”边界；
- GPU 上的 DREAM 不会意外发布 `cmd_vel`、底盘厂商命令、`map -> odom`
  或第二套地图；
- Wi-Fi 暂时中断时，Nav2、底盘安全和状态机仍留在随车笔记本本地。

已有的
`configs/robots/s2_laptop_dual_nic_cyclonedds.xml` 和
`configs/robots/s2_gpu_wifi_cyclonedds.xml`
只适合做有限时长的 DDS 连通性诊断，不作为正式实机拓扑。

#### 2. 权威模块和禁止边界

##### 2.1 同事 Nav 的权威范围

以下接口只允许由 `/home/dream/nav2` 及其依赖发布或控制：

- S2 原始 LiDAR、IMU、雷达和底盘里程计；
- `map -> odom -> base_link`；
- `nav_msgs/OccupancyGrid`；
- 全局/局部规划、控制器、恢复行为和局部避障；
- Nav2 `NavigateToPose` action server；
- 最终底盘速度或 `/move/ManualMoveCmd`。

##### 2.2 DREAM 的权威范围

DREAM 负责：

- RGB/相机点云关键帧、语义体素和场景图；
- 粗粒度候选、跨帧确认、选择性 VLM 和检查队列；
- PBD-AG 长期记忆和可见性门控负证据；
- 根据已确认节点选择检查视点；
- 只向同事 Nav 提交 `map` 坐标系的高层目标并接收终态；
- Rerun 可视化。

DREAM 和本设计中的 relay **不得**发布：

```text
/cmd_vel
/s2_nav2/cmd_vel*
/move/ManualMoveCmd
/move/AutoMoveCmd
map -> odom
odom -> base_link（随车笔记本 domain 0 内）
```

GPU 的隔离 ROS 域中可为 DREAM 重建只读镜像 TF，但它不是底盘控制 TF 的
发布者，也不能桥回 S2 domain 0。

#### 3. 已确认的现场数据及其影响

| 输入 | 现场值 | 设计处理 |
|---|---:|---|
| RGB | 640×400 `bgr8`，约 24.5 Hz，frame=`camera_front` | 笔记本端 JPEG，常规 2 Hz；保持 640×400 |
| 相机点云 | 约 2,130 个 XYZ float32 点，约 25.8 Hz，frame=`camera_front` | 与 RGB 先按原始时钟配对，再压缩为低频关键帧 |
| 融合 LiDAR | 约 39,936 点/帧，约 3.6 Hz | 不传 GPU；由同事 Nav 本地消费 |
| 原始底盘 odom | 约 189 Hz，姿态字段存在厂商非标准约定 | 不直接传；只用同事适配后的标准 pose/TF |
| 控制器消息时间 | 比当前主机时间落后约 120.74 天 | 原始 RGB/点云先配对，再统一改为笔记本主机时间 |

相机服务返回的候选内参为：

```text
width=640, height=400
fx=393.21017456, fy=392.78759766
cx=318.47058105, cy=196.82644653
distortion=plumb_bob
D=[-0.0413818695, 0.0460656248, -0.0012548822, 0.0005590498, 0]
```

但该项来自 `depth_map_intrinsic`，服务中的 `rgb_image_intrinsic` 为空。因此
不能只因 RGB 与点云都叫 `camera_front` 就宣称二者已像素对齐。必须先做
第 9.2 节的投影叠加验收。未通过前，只能保存原始 RGB 和 XYZ 点云，不能
把投影得到的稀疏深度当作正式 RGB 对齐深度。

控制器返回的 `base_link -> camera_front` 候选外参为：

```text
translation = (0.3436000049, 0, 0.1990000010)
quaternion xyzw =
(-0.4984046677, -0.5022562209, -0.5041604517, -0.4951299978)
```

该外参应冻结到 S2 专用配置并通过静态实测复核，不能使用旧 S2 URDF 中的
零外参，也不能继续使用 G1/D435i 的近似外参。

#### 4. Wi-Fi 白名单接口

##### 4.1 GPU 到笔记本：唯一写接口

运行笔记本本地的 `tools/s2_nav2_http_adapter.py`：

| 接口 | 含义 |
|---|---|
| `GET /health` | 地图、定位、TF、planner/controller 和 action server 就绪 |
| `GET /status` | 当前 command、Nav2 反馈、终态历史 |
| `POST /nav` | 提交一个幂等的 `NavigateToPose` |
| `POST /cancel` | 取消当前 command |
| `POST /heartbeat` | 第一阶段运动测试时的控制租约；超时则请求 cancel |

正式目标合同：

```json
{
  "schema_version": "dream_navigation_goal/v1",
  "command_id": "inspection:bed_3:r4",
  "task_id": "bed_3",
  "revision": 4,
  "source": "inspection",
  "frame_id": "map",
  "x": 1.25,
  "y": -0.80,
  "target_yaw": 1.57,
  "map_session_id": "s2_20260730_001"
}
```

`frame_id` 和 `map_session_id` 必须显式给出；不接受依赖 `odom` 默认值。
adapter 只调用 `/navigate_to_pose`，不发布速度。

##### 4.2 笔记本到 GPU：导航状态

建议复用现有 UDP odom 编解码思路，并增加一个可靠的地图通道：

| 端口 | 传输 | 内容 |
|---|---|---|
| UDP `56010` | 10 Hz 左右 | `T_map_base`、协方差、序号、session、源话题和主机时间 |
| TCP `56012` | 地图变化时 | zlib 压缩 OccupancyGrid、metadata、SHA-256/CRC |

GPU receiver 发布：

```text
/s2_relay/map                  nav_msgs/msg/OccupancyGrid
/s2_relay/global_odom          nav_msgs/msg/Odometry（map -> base_link）
/s2_relay/session_state        std_msgs/msg/String（session/revision manifest）
```

第一阶段不在 GPU 域发布 `/tf` 或 `/tf_static`，避免形成第二套权威 TF。
需要全局底盘位姿的 DREAM 模块直接消费 `/s2_relay/global_odom`；相机外参
后续由相机 relay 的冻结标定合同携带。

对于 DREAM 语义建图，应使用 `/s2_relay/global_odom`，而不是单独的
`odom -> base_link`。这样 AMCL 重定位或 SLAM 回环后，语义点云与同事 Nav
的 `map` 仍处于同一全局坐标系。

现场确认 `/s2_lidar_slam/odom` 的 `header.frame_id=odom`，因此它不能直接
作为上表的全局位姿。第一阶段 sender 提供两种显式模式：

- `--pose-source topic`：仅接受本身就是 `map -> base_link` 的标准
  `Odometry`，任何 `odom` frame 输入都会被拒绝；
- `--pose-source tf`：订阅 `/s2_lidar_slam/odom` 只取得节拍、twist 和
  covariance，同时在笔记本本地用 tf2 查询真实的
  `map <- base_link`。live mapping 中同事栈提供静态 `map -> odom`，
  保存地图定位模式由 AMCL 提供 `map -> odom`，二者再与
  `odom -> base_link` 合成全局位姿。

现场应使用 `--pose-source tf`；TF 查询失败时该帧被拒绝，绝不能只把
Odometry 的 `frame_id` 字符串改成 `map`。

地图包至少包含：

```text
magic, schema_version, map_session_id, revision, source_topic,
frame_id, source_stamp, width, height, resolution, origin,
occupancy_encoding, uncompressed_length, compressed_length,
sha256, crc32, payload
```

GPU 只有在 checksum 完整且 session 一致时才替换当前地图。session 变化
必须触发显式的 DREAM 新建/重定位流程，不能静默把两次地图混在一起。

##### 4.3 笔记本到 GPU：低频 RGB + 相机点云

常规关键帧建议 2 Hz；机器人基本静止时可降频，平移超过 0.06 m、转角超过
8° 或超过 2 s 无关键帧时发送。细检暂时关闭，因此第一阶段不开放远程
高频 burst。

每个相机包在笔记本内完成以下操作：

1. 按控制器原始时间戳配对 RGB 与相机点云；
2. 保存两者原始 stamp 和配对差；
3. 记录两条消息的笔记本接收时间；
4. 在同事 Nav 的 TF 中插值/查询同一时刻的 `T_map_base`；
5. 生成一个新的 `capture_stamp`；
6. JPEG 压缩 RGB，zlib 压缩有限、合法的 float32 XYZ；
7. 附带冻结的相机内参、外参版本和点云字段定义；
8. 通过 TCP `56020` 发送。

GPU receiver 用**同一个本机 ROS 时间戳**发布：

```text
/s2_relay/color/image_raw      sensor_msgs/msg/Image
/s2_relay/color/camera_info    sensor_msgs/msg/CameraInfo
/s2_relay/camera/points        sensor_msgs/msg/PointCloud2
/s2_relay/capture_odom         nav_msgs/msg/Odometry（map -> base_link）
```

只有投影叠加验收通过后，才额外发布：

```text
/s2_relay/depth/image_rect_raw sensor_msgs/msg/Image，16UC1，单位 mm
```

该深度图由稀疏 XYZ 采用 z-buffer 投影得到；未观测像素保持 0，不做会制造
虚假几何的稠密插值。DREAM 首轮粗粒度建图仍需评估约 2,130 点/帧的几何
密度是否足够。

包头必须记录：

```text
seq, source_rgb_stamp, source_cloud_stamp, source_delta_sec,
rgb_receive_wall, cloud_receive_wall, capture_stamp,
map_session_id, T_map_base, T_base_camera, calibration_id,
rgb_shape, point_count, jpeg_quality, payload lengths and checksums
```

此“同包位姿”是解决控制器错误时间和 Wi-Fi/NTP 抖动的关键；GPU 不应再拿
相机包去匹配另一条异步、不同时间域的 odom。

#### 5. 可以直接复用的现有代码

##### 5.1 导航

- `tools/s2_nav2_http_adapter.py`
  已有 `NavigateToPose` action client、幂等 command、单目标互斥、cancel、
  持久化终态和结果回调，可继续作为笔记本端唯一写入口。
- `src/dream/navigation/executor.py`
  保留后端无关的幂等和状态机。
- `tools/g1_demo_orchestrator.py` 与
  `src/dream/navigation/automation.py`
  保留 `inspection > frontier` 优先级、脑指令抢占和终态记录。

##### 5.2 相机与位姿传输

- `tools/g1_rgbd_compressed_sender.py`
  可复用 TCP framing、JPEG、关键帧限速、断线重连、包序号和捕获元数据
  设计，但不能直接订阅 S2，因为它要求 `Image depth + CameraInfo`。
- `tools/g1_rgbd_compressed_receiver.py`
  可复用长度校验、载荷上限、接收队列、本地 ROS 发布和审计落盘。
- `tools/g1_odom_udp_sender.py` / `g1_odom_udp_receiver.py`
  可复用 UDP JSON、限频和标准 `Odometry` 序列化；S2 应转发
  `map -> base_link` 全局 pose，而不是厂商原始 `/controller/odom`。
- `tools/live_g1_dream_mapping.py`
  核心映射代码允许通过参数替换 RGB、depth、CameraInfo 和 odom topic，
  因此传输验收通过后可先用 S2 专用配置运行，不必复制映射主循环。

#### 6. 必须修改的具体位置

##### 6.1 目标坐标系不能在仲裁链中丢失

当前存在一个真实接口缺口：

- `src/dream/navigation/handoff.py` 已在 Nav2 goal 的 header 中写入 `map`；
- `src/dream/navigation/automation.py::command_from_handoff()` 读取 position，
  但没有把 header 的 `frame_id` 放入 command；
- `tools/g1_demo_orchestrator.py::_dispatch()` 又没有把 `frame_id` 放入 HTTP
  payload；
- `tools/s2_nav2_http_adapter.py` 的默认 frame 当前是 `odom`。

最小修复：

1. `command_from_handoff()` 读取
   `nav2_navigate_to_pose.goal.pose.header.frame_id`，缺失时拒绝或显式使用
   `map`；
2. `brain_command()` 保存用户 payload 的 `frame_id`；
3. orchestrator `_dispatch()` 转发 `frame_id` 和 `map_session_id`；
4. S2 adapter 默认改为 `map`，同时正式请求仍要求显式 frame；
5. 为 handoff、brain 和 HTTP 端到端测试增加 `frame_id == "map"` 断言。

##### 6.2 `/health` 不能只检查 action server

当前 `Ros2NavigateToPoseBackend.available()` 只执行
`wait_for_server()`。正式 `/health` 至少还要检查：

- `/s2_lidar_slam/map` 最近更新或已获得持久地图；
- `map -> base_link` 可查询且不陈旧；
- 标准适配 odom 正常；
- planner、controller、behavior server 的 lifecycle 为 active；
- action server 可用；
- 当前 map session 与 GPU 请求一致；
- 本地 motion bridge/安全链的状态由导航负责人确认。

未满足任一项时 `/nav` 返回 `REJECTED`，不能仅因 action 名存在就允许目标。

##### 6.3 结果回调需要断网恢复

当前 adapter 对 GPU 的结果回调是一次性 HTTP 调用。Wi-Fi 恰在终态发生时
中断，adapter 虽会把结果写入本地 state file，但 orchestrator 可能一直
认为目标 active。

最小修复是双向收敛：

- adapter 持久化未确认的 terminal result，并重试 callback；
- orchestrator 在有 active command 时轮询 adapter `/status`；
- 两者以 `command_id` 幂等合并；
- GPU 重连后必须先 reconcile，之后才能发送下一目标。

##### 6.4 新增两个小型 relay 对

建议新增，而不在 G1 文件中堆叠 S2 特例：

```text
tools/s2_nav_state_relay_sender.py      # 笔记本，domain 0
tools/s2_nav_state_relay_receiver.py    # GPU，隔离 domain
tools/s2_rgb_cloud_relay_sender.py      # 笔记本，domain 0
tools/s2_rgb_cloud_relay_receiver.py    # GPU，隔离 domain
```

共享 packet codec 可放：

```text
src/dream/s2_relay_protocol.py
```

所有节点默认只读；sender 不创建任何底盘命令 publisher。

##### 6.5 新增 S2 专用运行配置和 wrapper

完成标定后新增：

```text
configs/robots/s2_real.yaml
tools/run_s2_dream_laptop_bridge.sh
tools/run_s2_dream_gpu_bridge.sh
tools/run_s2_dream_mapping_smoke.sh
```

`s2_real.yaml` 需保持 640×400。不能照搬 G1 wrapper 的 640×360，否则会
把 640×400 内参和图像纵向缩放不一致。配置必须使用实测
`T_base_camera`，并在 `calibration_id` 中记录版本。

同事 `/home/dream/nav2` 保持只读；DREAM wrapper 只负责 source 其环境和启动
DREAM 自己的 adapter/relay。

#### 7. 暂时不能直接复用的入口

- `configs/demo/g1_s2_demo.example.yaml` 仍混有 G1 mapping/inspection 脚本；
- `tools/run_g1_mapping_demo.sh` 固定 domain 50、G1 relay 话题和 D435i 配置；
- `tools/run_g1_highres_rgbd_relay.sh` 会启动 RealSense 驱动并要求稠密对齐
  depth，不适用于控制器上的当前 S2 相机；
- `configs/robots/s2_rgbd_unknown.example.yaml` 是不可运行的发现模板；
- `tools/s2_nav2_cmd_vel_bridge.py` 不应由 DREAM 再启动，因为实际底盘输出
  应以同事 Nav 的运行链为唯一权威。

另外，当前 `live_g1_dream_mapping.py` 的实机路径仍偏向历史
`persistent_registry`。桥接成功只代表数据/导航合同打通，不等价于仿真中
完整 PBD-AG `online_memory` 已经同步。正式论文式实机演示前仍需单独完成
长期记忆主流程接入验收。

#### 8. 最小实施顺序

##### 阶段 A：纯离线，无 ROS、无硬件

1. 修复并测试 `frame_id` 全链传播；
2. 实现 packet codec，测试截断包、超长包、checksum 错误和重连；
3. 用已保存的 RGB/PointCloud2 样本测试配对、压缩和解压；
4. 测试 XYZ z-buffer 投影，确认 0 像素保持未知；
5. 测试 map revision/session 更换不会静默拼接。

##### 阶段 B：笔记本只读采集，底盘不运动

1. 启动同事 Nav 的 preview/no-motion 模式；
2. 只运行四个 sender/adapter 的 read-only 部分；
3. `/health`、`/status` 和 `--simulate` 导航测试；
4. 连续采集 60 s，记录源频率、发送频率、带宽、丢包和时间差；
5. 确认桥接节点没有任何底盘命令 publisher。

##### 阶段 C：GPU 接收与 DREAM 20 帧 smoke，无运动

1. GPU 使用独立 ROS domain；
2. 验证 map、global odom、TF、RGB、pointcloud 和 CameraInfo；
3. 运行 DREAM 20 个关键帧的粗粒度 smoke；
4. 检查点云是否重影、地图 frame 是否一致、Rerun 轨迹是否连续；
5. 若 RGB–点云投影未通过，停止正式语义建图，不以插值掩盖问题。

##### 阶段 D：受控导航

只有 A–C 全部通过，并由现场人员握住物理急停后才进行：

1. adapter 真实模式但不发目标，确认 `/health`；
2. 测试 cancel 和租约超时；
3. 由导航负责人确认同事 Nav 的 collision/safety 命令链；
4. 首个目标采用可视、空旷、低速、短距离的 `map` 目标；
5. 通过后才允许 DREAM 的 frontier/inspection 队列接管。

本文档本身不授权或包含任何实机目标下发。

#### 9. 验收条件

##### 9.1 网络和选择性

- GPU 上不能发现 `/driver/*`、`/controller/*`、原始 LiDAR 或底盘命令话题；
- 只有白名单应用端口在两台机器间通信；
- 常规相机关键帧传输总带宽目标小于 5 Mbps；
- 关闭 GPU receiver 不影响笔记本本地 Nav2；
- Wi-Fi 断开并恢复后，序号、session 和 terminal result 能收敛。

##### 9.2 RGB–点云和标定

- RGB 与相机点云源时间戳配对差分布被记录，不能只看平均值；
- 将 XYZ 用候选 K 投影到 640×400 RGB，近处物体边缘、墙/地交界和显著
  轮廓必须在多帧、多深度上稳定重合；
- 用约 1 m、2 m 的平面实测深度，排除单位和坐标轴错误；
- 复核 `T_base_camera` 后，静止旋转底盘时世界点云不能出现系统性圆弧漂移；
- 未通过前 `calibrated=false`，不发布正式对齐 depth。

##### 9.3 时间和几何

- 接收端 RGB、pointcloud、capture odom 使用同一单调递增 stamp；
- `T_map_odom × T_odom_base` 与 relay 的 `T_map_base` 在允许误差内一致；
- 每个相机关键帧都带可审计的 source stamps、host receipt、pose source；
- map session 变化被显式检测。

##### 9.4 导航安全

- HTTP goal 显式为 `frame_id=map`；
- 同一 `command_id` 重试不会创建第二个 Nav2 goal；
- `/cancel` 可重复调用；
- action server、map、定位或 TF 任一不健康时 `/nav` 被拒绝；
- DREAM/relay 的 publisher 列表中没有速度或厂商运动命令；
- 真实运动前完成同事 Nav 当前 collision/safety 命令链验收。

#### 10. 首轮实现的最小范围

为了最快获得可验证结果，首轮只实现：

1. `frame_id/map_session_id` 贯通和测试；
2. 只读 nav-state relay；
3. RGB + 原始稀疏 camera-cloud 的 2 Hz relay；
4. GPU 本地同包 capture pose；
5. 20 帧粗粒度 DREAM smoke；
6. HTTP adapter 的模拟模式与真实只读 health。

首轮明确不做：

- 透明 DDS 跨网；
- DREAM 直接速度控制；
- 自动细粒度检查；
- 对稀疏深度进行学习式/形态学补全；
- 修改 `/home/dream/nav2`；
- 未经确认的真实导航目标。

#### 11. 2026-07-30 第一阶段实现与离线验收

当前已完成导航状态桥接的只读最小实现，且所有进程均为手动命令行启动，
没有 systemd、launch 或开机自启项：

```text
src/dream/s2_relay_protocol.py
tools/s2_nav_state_relay_sender.py
tools/s2_nav_state_relay_receiver.py
tests/test_s2_nav_state_relay_protocol.py
```

其中 sender 只订阅地图、适配后 odom 和本地 TF，不创建 ROS publisher、
service、client 或 action client；receiver 只向 GPU 隔离域中的
`/s2_relay/map`、`/s2_relay/global_odom` 和
`/s2_relay/session_state` 发布，不发布 TF、速度、目标或厂商控制消息。
`session_state` 是 `RELIABLE + TRANSIENT_LOCAL` 的有界 JSON manifest，
是实时适配层获得 session、map revision 和 map checksum 的唯一来源；
receiver 不订阅任何反向状态输入。

两端都要求最终传输的是 `map <- base_link`。当前现场采用上述
`--pose-source tf` 从同事 Nav 的完整 TF 树读取，不能把原始 odom 改名
冒充全局位姿。

地图通道采用 TCP 长度前缀帧、zlib、原始数据 SHA-256、包含地图元数据的
内容 SHA-256、覆盖控制 header 与载荷的 wire SHA-256、压缩载荷 CRC32
和应用层 ACK；接收端锁定 session，并拒绝
revision 回退以及同 revision 内容冲突。位姿通道采用带 CRC32、session 和
单调序号的 UDP JSON；重复包和乱序包被丢弃。receiver 默认仅绑定
`127.0.0.1` 且只允许 `127.0.0.1`，正式跨机运行必须显式给出 Wi-Fi 绑定
地址和笔记本白名单地址，避免意外开放到所有网络。

TCP 若在长度前缀、header 或 payload 的任意位置发生超时，receiver 会关闭
整条连接，sender 重新连接并重传完整帧；绝不沿用已经失步的部分字节流。
连接另启用 keepalive 和 5 s idle deadline，避免一个半开白名单连接长期
占住单线程接收器。解码器严格拒绝 NaN/Infinity、错误嵌套类型、字段缺失、
非有限数值和错误 covariance；四元数通过有限性及范数检查后归一化。

sender 若未显式给出 `--session-id`，每次启动生成一个 UUID 型 boot
session，地图和位姿共享该 session，从而不会在相同 session 下把 revision
和 sequence 重新从零开始。receiver 默认锁定首个有效 session；sender
进程重启时应同步重启 receiver，或显式协调新的 session，不能让一次运行
静默接纳另一运行的数据。

输入地图 durability 可通过 `--map-durability transient_local|volatile`
与现场 publisher 匹配；GPU 输出 odom 默认 `RELIABLE`，同时可满足
best-effort 下游订阅者。

纯 Python 离线协议测试共 20 项，覆盖地图往返、负值栅格、截断、checksum
篡改、部分前缀超时、错误嵌套类型、NaN/Infinity、字段完整性、
revision/session 冲突、TCP ACK、位姿 CRC、乱序/重复包、boot session、
topic/TF frame 合同、严格 session-state manifest，以及静态检查 sender
不存在控制接口。测试命令为：

```bash
cd /opt/DREAM
python3 -m py_compile \
  src/dream/s2_relay_protocol.py \
  tools/s2_nav_state_relay_sender.py \
  tools/s2_nav_state_relay_receiver.py \
  tests/test_s2_nav_state_relay_protocol.py
PYTHONPATH=src python3 -m unittest -v \
  tests.test_s2_nav_state_relay_protocol
```

此外已在独立 ROS domain 和 localhost 上进行合成消息冒烟测试：
一张 `2×2` OccupancyGrid 经 TCP 被接收一次并正确保留
`[0,-1,100,0]`；40 个经限频发送的全局位姿包全部通过校验并发布，未出现
拒绝、重复或乱序，最后一次本机单程应用层延迟约 9 ms。另用一个内容为
`x=99 m` 的 `odom` frame 合成消息驱动 `--pose-source tf`，接收结果正确
采用 TF 的 `map <- base_link` 位姿 `x=3 m,y=-1 m`，证明没有把局部 odom
伪装成全局位姿。`session_state` 也已通过 ROS 冒烟测试，正确发布 session、
map revision=1 和对应 SHA-256。测试后 sender、receiver、TF 和合成
publisher 均已停止。该结果只证明桥接协议和 ROS 消息转换正确，不代表
真实 S2 网络、定位或运动已经验收。

当前 CRC/SHA 和 IP 白名单提供误码、版本及误接入防护，不提供密码学身份
认证。本阶段只允许在受控私有 LAN 中传输只读状态；在允许 DREAM 据此触发
真实导航前，应增加 HMAC-PSK 或受认证的 VPN/隧道，并把密钥放在运行时环境
而非仓库文件中。

下一步仍保持无运动：先在随车笔记本用 `ros2 topic info -v` 确认地图
durability，并验证同事 Nav 的 `map -> odom -> base_link` TF 连通，再以
`--pose-source tf` 用实际 Wi-Fi 地址做 60 秒只读采集。
相机桥接及 RGB–点云投影标定不属于本阶段实现。

受控 LAN 中的只读启动模板如下；尖括号必须替换为现场实测的 Wi-Fi 地址，
并保持导航/运动授权关闭。

GPU 侧先启动 receiver：

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=50
export PYTHONPATH=/opt/DREAM/src:${PYTHONPATH:-}
python3 /opt/DREAM/tools/s2_nav_state_relay_receiver.py \
  --bind <GPU_WIFI_IP> \
  --allowed-peer <LAPTOP_WIFI_IP> \
  --expected-map-source-topic /s2_lidar_slam/map \
  --expected-global-odom-source-topic /s2_lidar_slam/odom
```

笔记本侧在同事 Nav 与 TF 已就绪后启动 subscription-only sender：

```bash
source /opt/ros/humble/setup.bash
source /home/dream/nav2/install/setup.bash
export ROS_DOMAIN_ID=0
export PYTHONPATH=<DREAM只读部署目录>/src:${PYTHONPATH:-}
python3 <DREAM只读部署目录>/tools/s2_nav_state_relay_sender.py \
  --gpu-host <GPU_WIFI_IP> \
  --map-topic /s2_lidar_slam/map \
  --global-odom-topic /s2_lidar_slam/odom \
  --pose-source tf \
  --map-durability transient_local
```

若 `ros2 topic info -v /s2_lidar_slam/map` 显示 publisher durability 为
`VOLATILE`，最后一项必须改为 `--map-durability volatile`。首次只读采集
期间应同时检查三个输出：

```bash
ros2 topic echo --once /s2_relay/map
ros2 topic echo --once /s2_relay/global_odom
ros2 topic echo --once --full-length /s2_relay/session_state
```


---

## 来源：S2 DREAM 粗粒度语义最小安全接入（2026-07-30）

> 原文件：`S2_DREAM粗粒度语义最小安全接入_20260730.md`


#### 当前结论

现有 `S2Stage1WorldModel` 已覆盖 map-frame proposal 的跨帧关联、三次确认、
positive-only memory、authoritative relation graph 和 advisory inspection queue。
当前缺口不是关系图，而是把真实 S2 RGB/稀疏深度转换为可信 map-frame coarse
proposal 的语义适配器。

相机外参文件目前仍为：

```yaml
physically_validated: false
```

因此当前允许真实 RGB 上的 2D 开放词汇候选预览，但不允许：

- 把预览候选发布为 authoritative fixture；
- 依据候选写入正式 baseline；
- 声称候选具有可评测的 map-frame 几何；
- 为候选生成或发送导航目标。

#### 已实现的安全预览

入口：

```text
tools/s2_coarse_candidate_preview.py
```

它复用 DREAM 已有的 OWLv2 开放词汇检测器和本地模型缓存。输出只包括：

- `candidate_evidence.png`
- `candidate_evidence.json`
- `candidate_relation_graph_preview.json`
- `candidate_inspection_queue_preview.json`
- `relation_graph_latest.json`（viewer 安全视图：权威节点永远只有 floor）
- `suggested_inspection_queue_latest.json`（2D 候选只出现在 advisory items）

所有候选均固定包含：

```json
{
  "authoritative": false,
  "metric_geometry_admissible": false,
  "ground_truth_used": false
}
```

队列固定包含：

```json
{
  "advisory_only": true,
  "motion_authorized": false,
  "dispatch_enabled": false,
  "contains_navigation_commands": false
}
```

该工具不导入 ROS navigation、action、service 或 command 接口。

#### 最小运行命令

先从 `/s2_relay/color/image_raw` 保存一张真实 RGB，再执行：

```bash
cd /opt/DREAM
export HF_HUB_OFFLINE=1
export PYTHONPATH=/opt/DREAM/src:${PYTHONPATH:-}

conda run -n dream_det python tools/s2_coarse_candidate_preview.py \
  --image /path/to/real_s2_rgb.png \
  --output-dir audits/s2_live_20260730/s2_coarse_candidate_preview \
  --device cuda \
  --fixture-classes "bed,sofa,cabinet,desk,table,shelf,door" \
  --distractor-classes "person,office chair,trash bin,shoe,bag" \
  --raw-threshold 0.08 \
  --min-score 0.35 \
  --nav-session-state-json /path/to/captured_s2_relay_session_state.json
```

`--nav-session-state-json` 只把 viewer 文件绑定到已确认的 map session、
revision 和 checksum；它不会让 2D 候选获得 map-frame 几何，也不会改变
`authoritative=false`。

如果 CUDA 在隔离执行环境中不可见，可用 `--device cpu` 做功能审计。本次
OWLv2-large 单帧 CPU 测量包含模型加载共 18.39 秒；它不适合作为 2 Hz
逐帧管线。正式运行应常驻加载模型，只处理语义关键帧。

#### 本次真实短测

输入为实时 640×400 S2 画面。视野接近地面，并被人员、带轮办公椅和垃圾篓
大面积遮挡。深度审计记录为约 2108 个有效像素，覆盖率约 0.823%。

主要开放词汇检测：

- trash bin：0.4435
- office chair：0.4208
- desk（最高疑似固定设施）：0.2782
- door（最高）：0.1081

`desk` 区域实际主要覆盖椅子底座及被遮挡的办公区域；`door` 置信度很低。
在冻结的保守单帧门限 0.35 下，固定设施候选为 0。因此本轮：

- candidate graph 只有显示用 `floor_0`；
- inspection preview queue 为空；
- 没有导航目标；
- 没有把“未识别”改写成任何人工语义。

证据目录：

```text
audits/s2_live_20260730/s2_coarse_candidate_preview_current_a/
```

#### 为什么当前不直接用 Dense SigLIP

普通 SigLIP 全图向量可做图像级分类，但不能稳定给出多实例边界。现有
Mask-SigLIP 能生成稠密特征，却需要：

1. 可信 `T_map_camera`；
2. 多帧 3D 累积；
3. 对低位视角中的地面、椅腿和局部遮挡做聚类抑制；
4. 再经跨帧确认或选择性 VLM 处理类别冲突。

在外参尚未物理验证时直接运行该路径，只会把外参误差固化为语义体素漂移。
因此当前 2D OWLv2 只用于候选和证据审计；外参验证后，再接回已有
Mask-SigLIP semantic map 与 scene-graph extractor。

#### 外参验证后的正式接入顺序

1. 运行 exact-stamp Stage-1 observation recorder，冻结 RGB、稀疏深度、
   CameraInfo、capture odom、map revision 和 checksum。
2. 对语义关键帧运行 OWLv2/Mask-SigLIP；只用真实有效深度像素，不做深度补全。
3. 将 ROI 中稳健深度点通过已验证 `T_map_camera` 转成 map-frame proposal。
4. proposal 进入现有 `S2Stage1WorldModel`，经过三次跨帧关联与 verifier/memory
   双门后才成为 authoritative fixture。
5. authoritative fixtures 写入 relation graph；未确认项仅进入 advisory queue。
6. S2 低位固定相机只承担粗粒度发现。桌面细粒度检查保持禁用，直到增加合适
   高度或可转动相机。

即使完成上述步骤，导航队列仍不等于运动授权。真实目标发送必须通过独立的
Nav2 readiness、碰撞链和用户显式授权门。


---

## 来源：S2 相机采集位姿与地图会话严格绑定

> 原文件：`S2_DREAM相机采集位姿与地图会话绑定_20260730.md`


#### 目的

S2 相机 RGB 与稀疏深度不能仅凭 GPU 接收时刻同导航位姿拼接。机器人运动时，
这种做法会把图像投影到错误位置。Stage 1 因此把以下信息作为一个不可拆分的
采集契约：

- 已由 GPU map relay 确认的 Nav 会话 ID；
- 地图 revision 与内容 SHA-256；
- RGB 到达笔记本的 host 参考时刻附近、已经进入 TF buffer 的
  `map <- base_link` TF；
- TF 源时间及其与相机源时间的差值；
- RGB、稀疏深度、CameraInfo、采集位姿和审计记录的共同发布时戳。

该链路完全只读，不创建 action/service/client，不发布速度或底盘命令，也不修改
同事的 `/home/dream/nav2`。

#### 数据流

1. `s2_nav_state_relay_sender.py` 将地图发往 GPU。
2. 只有 GPU 返回包含相同 session/revision/checksum 的 ACK 后，Nav sender 才原子
   更新笔记本本地文件：
   `/tmp/dream_s2_nav_source_session_state.json`。
3. `s2_camera_tcp_sender.py` 配对 RGB 与点云后读取该已确认清单，并读取 TF buffer
   中最新、已经到达的 `map <- base_link`。代码不在相机回调中等待一个“未来的精确
   host 时刻 TF”，以免单线程 executor 阻塞 TF 回调；它记录实际
   `pose_source_stamp`，并要求该时刻与 RGB 到达笔记本的 host 参考时刻之差不超过
   0.10 秒。控制器源时钟实测落后约 10,431,947.73 秒，只用于 RGB/cloud 彼此配对，
   绝不用于查询 host TF。缺少清单、TF、地图或帧约束不一致时，该帧不发送。
4. 相机包的可选 V1 扩展 `header.nav_context` 携带：

   ```text
   schema_version
   nav_session_id
   map_revision
   map_content_sha256
   global_frame, base_frame
   pose_source=tf_map_to_base_link
   capture_reference_stamp
   pose_source_stamp
   pose_capture_delta_sec
   pose.position, pose.orientation
   ```

5. GPU `s2_camera_tcp_receiver.py` 订阅只读元数据
   `/s2_relay/session_state`。只有 session、revision、checksum、global frame、
   base frame 全部精确相同且 TF 时间差不超过 0.10 秒时才发布。

#### GPU 输出

一次通过校验的 capture 使用同一 `capture_stamp` 发布：

- `/s2_relay/color/image_raw`
- `/s2_relay/depth/image_rect_raw`
- `/s2_relay/color/camera_info`
- `/s2_relay/capture_odom`
- `/s2_relay/camera_audit`

`capture_odom` 的 frame 为 `map`、child frame 为 `base_link`，pose 来自上述
时间差受限的最新已接收 TF。TF 不提供协方差和速度，所以相应 covariance 首项为
`-1`，不得把其中的零 twist 解读为机器人静止。审计 JSON 同时保留
`nav_context`，供下游再次核验。

`capture_stamp` 与 `capture_reference_stamp` 都是 RGB 到达笔记本的 host 时刻，
用于跨主机同步发布和限制可接受的 TF 时间差；真实 TF 返回时间由
`pose_source_stamp` 记录，原始 RGB/点云 controller 源时戳继续只保留在 pairing
audit 中。

#### 按需订阅

正式配置默认为 `subscription_mode: on_demand`。发送端每 0.5 秒只做一次轻量
决策，并不再无条件打开原始相机订阅。首个窗口必开；之后读取 TF buffer 中最新、
已经到达的 `map <- base_link`，相对上一条通过源配对、位姿和投影校验的关键帧，
平面位移达到 0.10 m 或最短 yaw 差达到 8 度时才创建 RGB 和 cloud 两个订阅。
即使机器人静止，每 2.0 秒也强制打开一次窗口，以保留静态变化的周期刷新。
阈值冻结于 `relay.camera_tcp.keyframe_gate`，配置加载器拒绝缺项、拼错字段、非正
阈值、超过 180 度的 yaw 阈值，以及短于订阅决策周期的强制间隔。

获得源时差不超过 20 ms 的配对后，在投影、JPEG/PNG 压缩和 TCP 发送之前立即
销毁两个订阅。0.4 秒内没有配对则销毁订阅、清空 matcher，并在下一决策周期重试。
跳过一次无新关键帧的决策也会把下一次决策推迟 0.5 秒，避免 100 Hz 管理定时器
反复查询 TF。窗口只有在配对通过位姿和稀疏投影校验后才提交新的门控参考；超时或
坏帧不会抑制下一次重试。因此不同窗口的旧消息不会交叉配对。

发送端状态日志和每条成功 capture audit 的 `subscription.counters` 包含
`window_skipped_no_keyframe`、`window_skipped_no_tf`、`window_timeouts`、
`keyframe_windows_committed` 以及按 `first`、`motion`、`forced_interval`
分类的触发计数。`subscription.keyframe_gate.trigger` 同时记录本次窗口的触发
原因、平移量、yaw 差和距上一关键帧的时间。

控制器路径代理现场 A/B 证据：

- 按需订阅：20/20 次成功，2.085 Hz，配对时差中位数 0 ms，控制器总链路
  41.19 Mbit/s；
- 常驻订阅：0.35 Hz，控制器总链路 98.29 Mbit/s。

`--subscription-mode continuous` 仅保留给链路诊断，不是正式运行默认值。
该覆盖模式继续常驻订阅并按原 2 Hz 预算处理；源关键帧门控只作用于
`on_demand`，不会改变 continuous 的诊断语义。

#### 兼容性与失败策略

- wire schema 保持 `dream_s2_camera_tcp/v1`，历史 V1 包仍可离线解码；
- 实机配置 `nav_binding.required=true`，缺少 `nav_context` 的历史包不会在 Stage 1
  在线话题上发布；
- GPU 当前 materialized map 与采集声明的 revision/checksum 不一致时丢弃该帧，
  不猜测历史地图；
- 地图重启或会话变化必须由新的 Nav ACK 清单重新授权；
- partial-frame timeout 保持 2 秒；测得原始 RGB 在 100-Mbit 控制链路上会间歇停顿，
  因此完整帧之间的 idle timeout 调整为 60 秒，避免 5 秒误断。TCP keepalive 仍负责
  发现失联。

#### 启动顺序

1. 先启动 S2 Nav mapping/localization 与 Nav state relay；
2. 等待本地 acknowledged manifest 出现且 `map_revision >= 1`；
3. GPU domain 44 启动 Nav receiver，确认 `/s2_relay/session_state`；
4. GPU 启动 camera receiver；
5. 笔记本启动 camera sender；
6. 检查 audit 中 nav binding 拒绝计数为零，再接入 Stage 1 recorder/world model。

未经单独运动授权、急停与碰撞链验证，不发送导航目标。


---

## 来源：S2 DREAM 相机标准化只读模块

> 原文件：`S2_DREAM相机标准化只读模块_20260730.md`


#### 边界

`tools/s2_camera_standardizer.py` 只订阅 S2 控制器相机数据并发布标准
ROS 相机消息。它没有速度发布器、服务客户端或动作客户端，启动前还会强制
检查 `configs/robots/s2_real_stage1.yaml` 中：

- `motion_authorized: false`；
- 先按控制器原始时间戳配对、后统一使用主机时间戳；
- 输出话题不属于 DREAM 禁止发布的运动话题。

模块不发布 TF，也不替代同事导航栈维护的 `map -> odom -> base_link`。
`camera_front_optical` 到机器人基座的外参仍应在物理复核后由唯一的 TF 权威
发布。

#### 输入与输出

输入：

- `/driver/camera/camera_front/image/Data`
- `/driver/camera/camera_front/point_cloud/Data`

默认输出：

- `/dream/s2/camera/color/image_raw`：原始 `bgr8` 像素，共用 capture stamp；
- `/dream/s2/camera/aligned_depth_to_color/image_raw`：`32FC1`、单位米；
- `/dream/s2/camera/color/camera_info`：已查询并冻结的 K、畸变参数；
- `/dream/s2/camera/depth/color/points`：原稀疏 XYZ，共用 capture stamp；
- `/dream/s2/camera/pair_audit`：每对数据的 JSON 来源审计。

深度采用 `32FC1` 而不是 `16UC1`，以避免毫米量化和范围截断，并与 DREAM
内部米制几何保持一致。未观测像素是 `NaN`；若多个点投影到同一像素，只
保留最近深度。模块不做插值、膨胀或深度补全。

审计消息保存 RGB/点云各自的控制器源时间戳、主机接收时间、配对差值、统一
capture stamp、校准哈希、投影点数、有效像素数、覆盖率和 matcher 丢弃数。
需要落盘时可额外传入 `--audit-jsonl`。

#### 运行约束

节点应运行在连接 S2 控制器的笔记本上。先进入同事仓库规定的 CycloneDDS
环境，再显式运行系统 Python 3.10：

```bash
source /opt/ros/humble/setup.bash
source /home/dream/nav2/nav2_ws/install/setup.bash
source /home/dream/nav/install/setup.bash
source /home/dream/nav2/setup/s2_bundle_env.sh enp0s31f6

/usr/bin/python3 /path/to/DREAM/tools/s2_camera_standardizer.py \
  --config /path/to/DREAM/configs/robots/s2_real_stage1.yaml \
  --max-published-pairs 10 \
  --audit-jsonl /tmp/s2_camera_standardizer_smoke.jsonl
```

首次硬件验证使用有限的 `--max-published-pairs`。标准化消息默认限为 2 Hz；
它们仍不应作为未压缩 DDS 原始流直接跨 Wi-Fi 传输，跨机传输应由选择性、
有带宽上限的应用层桥接完成。

#### 离线验证

```bash
cd /opt/DREAM
/usr/bin/python3 -m unittest tests.test_s2_camera_standardization -v
```

冻结审计样本
`audits/s2_live_20260730/rgb_cloud_pair_a/camera_points.npz` 中 2,114 个点均
能用已验证的光学轴和 K 投影到 640×400 图像内；只有 2,114 个像素具有深度，
其余保持 `NaN`，证明没有将稀疏点云伪造为稠密 RGB-D。


---

## 来源：S2 DREAM 相机 TCP 只读桥接

> 原文件：`S2_DREAM相机TCP只读桥接_20260730.md`


#### 目的与边界

S2 控制器的 ROS domain 0 固定在有线接口。为避免在笔记本上先发布完整
`32FC1` 深度、再由另一个 DDS 订阅者接收而产生第二次本地丢包，本桥接的
发送端直接订阅：

- `/driver/camera/camera_front/image/Data`
- `/driver/camera/camera_front/point_cloud/Data`

发送端默认每 0.5 秒评估一次最新 `map <- base_link` 位姿。首帧、相对上一条
有效关键帧平移达到 0.10 m、yaw 改变达到 8 度，或距上一条有效关键帧达到
2.0 秒时，才按需创建 RGB/稀疏点云订阅；静止期间不会每 0.5 秒打开高带宽原始
相机话题。在原控制器时间域完成配对后立即销毁订阅，再进行投影与压缩，并以
不超过 2 Hz 的速率将 JPEG
RGB、uint16 毫米 PNG 深度、CameraInfo 和严格审计头通过 TCP `56020` 发往
GPU。它不发布 ROS 话题、不监听端口，也没有控制服务器、里程计订阅、
service、action 或命令接口。

S2 相机固定安装、没有 pan/tilt；需要改变拍摄方位时只能由底盘 yaw 提供。因此
Stage 1 仍保持 `fine_grained_inspection: false`，本门控只减少原始数据订阅，
不授权底盘运动或细粒度检查。

GPU 接收端只允许 `10.11.32.179` 连接，验证 magic、schema、会话、序号、
校准哈希、尺寸、分段长度、CRC32、SHA-256 和审计字段后发布：

- `/s2_relay/color/image_raw`：`rgb8`
- `/s2_relay/depth/image_rect_raw`：`32FC1` 米
- `/s2_relay/color/camera_info`
- `/s2_relay/camera_audit`

PNG 线路上的 `0` 仅用于无效深度压缩；接收端必须恢复成 `NaN`。这保证未
观测像素仍是 unknown，不会被长期记忆的可见性逻辑错误解释为自由空间或
负证据。

相机 transport session 与导航 relay 的 map session 相互独立。地图
session/revision 仍只由 `/s2_relay/session_state` 定义。

#### 断线语义

TCP 帧采用：

```text
uint32_be JSON_header_length
canonical JSON header
JPEG payload
uint16 PNG payload
```

在读取帧前缀时使用 idle timeout；读到前缀以后，头部或 payload 任一部分
超时都意味着帧边界已无法可信恢复。接收端会关闭整条连接，不尝试在当前
字节流中搜索 magic，等待发送端重新连接。两端均开启 TCP keepalive。

接收端会固定第一个有效 camera session；发送端重启产生新 session 时，应
同步重启接收端，或两端显式使用同一个新的 `--session-id`。

#### 文件

- `src/dream/s2_camera_standardization.py`：源时间配对与稀疏投影
- `src/dream/s2_camera_tcp_config.py`：共享只读配置校验
- `src/dream/s2_camera_tcp_protocol.py`：协议、校验及 JPEG/PNG codec
- `tools/s2_camera_tcp_sender.py`：笔记本发送端
- `tools/s2_camera_tcp_receiver.py`：GPU 接收与 ROS 发布端
- `tests/test_s2_camera_tcp_protocol.py`
- `tests/test_s2_camera_tcp_tools.py`

部署时必须保持 `src/dream`、`tools` 和
`configs/robots/s2_real_stage1.yaml` 的相对目录结构。

#### 安全启动顺序

先在 GPU 的 ROS domain 44 启动接收端。建议为本次测试生成一个明确且两端
相同的 session 名称：

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=44

/usr/bin/python3 /path/to/DREAM/tools/s2_camera_tcp_receiver.py \
  --config /path/to/DREAM/configs/robots/s2_real_stage1.yaml \
  --expected-session-id s2cam-stage1-smoke-01 \
  --audit-jsonl /tmp/s2_camera_receiver_smoke.jsonl
```

再在笔记本进入同事仓库规定的有线 CycloneDDS 环境并启动发送端：

```bash
source /opt/ros/humble/setup.bash
source /home/dream/nav2/nav2_ws/install/setup.bash
source /home/dream/nav/install/setup.bash
source /home/dream/nav2/setup/s2_bundle_env.sh enp0s31f6

/usr/bin/python3 /path/to/DREAM/tools/s2_camera_tcp_sender.py \
  --config /path/to/DREAM/configs/robots/s2_real_stage1.yaml \
  --session-id s2cam-stage1-smoke-01 \
  --audit-jsonl /tmp/s2_camera_sender_smoke.jsonl
```

发送端会将整帧大小限制在 300,000 bytes；在 2 Hz 时低于冻结的 5 Mbps
应用层预算。若 JPEG 质量 80 超限，会依次降低质量；仍超限则丢弃该帧，
不会绕过预算。

冻结实机审计样本 `rgb_cloud_pair_a` 的离线压缩结果为：RGB JPEG
48,352 bytes、稀疏深度 PNG 8,092 bytes、含严格 JSON 头的完整 TCP 帧
59,020 bytes；2 Hz 时约 0.944 Mbps，显著低于 5 Mbps 上限。

#### 离线验收

```bash
cd /opt/DREAM
/usr/bin/python3 -m unittest \
  tests.test_s2_camera_standardization \
  tests.test_s2_camera_tcp_protocol \
  tests.test_s2_camera_tcp_tools -v
```

测试包含真实冻结相机点云投影、JPEG/PNG 回环、NaN 恢复、校准/篡改拒绝、
session/sequence 拒绝以及“部分帧超时后关闭旧连接、新连接恢复”的 TCP
回环，不需要连接机器人。


---

## 来源：S2 × DREAM 实机接入第一阶段：信息采集、接口冻结与安全验收

> 原文件：`S2_DREAM实机接入第一阶段_20260730.md`


日期：2026-07-30  
阶段目标：先打通 S2 的粗粒度自主建图与场景图链路；暂不把低机位相机用于正式细粒度指标。

#### 1. 本轮代码审计结论

仿真中的完整方法链路目前**没有被同等地接入 S2 实机入口**，因此不能直接启动现有混合配置并把结果解释为 PBD-AG 实机验证。

已发现的主要差异如下：

| 能力 | 仿真主流程 | 当前 S2/G1 实机入口 | 第一阶段处理 |
|---|---|---|---|
| 激光地图与 Nav2 | 仿真原生地图/位姿 | 已有 S2 双雷达、里程计、二维图和 Nav2 适配器 | 接收导航同学新版接口后替换旧话题 |
| RGB-D 语义建图 | 在线 RGB-D 流 | `g1_s2_demo.example.yaml` 仍启动 G1 映射脚本和 G1 话题 | 不直接启动；先确认相机与话题 |
| 设备/ROS 域 | 仿真进程内 | S2 为 `ROS_DOMAIN_ID=0`，G1 脚本硬编码为 `50` | S2 硬件 ROS 只在随车笔记本本地运行 |
| 相机模型 | 已知内外参 | 现有 S2 示例是假定 D435i 的占位值 | 使用新的不可运行模板重新标定 |
| 可靠性记忆与可见性负证据 | 仿真主流程有专门实现 | 旧实机映射仍使用快照式 registry | 正式实机结果前需要接入统一 online memory |
| 跨帧确认、有界 VLM 与缓存 | 仿真主流程 | 旧实机入口没有同等权威确认链 | 第一阶段只做粗粒度联调，不报告等价定量结果 |
| 权威检查队列 | 仅确认节点可入队 | 旧实机队列由场景图快照和距离产生 | 正式运动前改为确认节点驱动 |
| 600 个粗粒度关键帧上限 | 仿真实验协议 | 旧实机入口未实现同一停止协议 | 实机 demo 先按时间/区域验收，正式复现实验再统一 |
| 多角度细检 | 仿真在固定底盘位姿下选择或重试若干相机朝向 | 现有强制拍摄脚本依赖 G1/D435i，且没有等价角度控制 | 低机位 S2 暂停细检 |

特别注意：

- `configs/demo/g1_s2_demo.example.yaml` 的 S2 激光和导航部分可作历史参考，但其中 `mapping.command_file` 与 `inspection.command_file` 仍指向 G1 脚本。
- `tools/run_g1_mapping_demo.sh` 使用 G1 relay 话题、G1 相机配置和 `ROS_DOMAIN_ID=50`。
- `configs/robots/s2_lens_d435i_camera.example.yaml` 是未标定的 D435i 占位文件，不适用于当前未知型号、低机位 RGB-D。
- 本阶段新增的 `configs/robots/s2_rgbd_unknown.example.yaml` 也只是信息模板。其 `calibrated=false` 且关键矩阵为空，不能直接启动。
- 现有 S2 二维建图是以底盘里程计约束的点云栅格融合。若导航同学已提供带回环或重定位的新版地图，应以其冻结接口为准，不能只修改 frame 名称来替代真实 `map -> odom` 变换。

#### 2. 推荐网络拓扑

```text
S2 控制器
  Ethernet: 192.168.127.10/24（已有资料，仍需现场确认）
       │  ROS 2 DDS，仅走有线
       │
随车笔记本
  Ethernet: 建议 192.168.127.100/24
  - S2 驱动、激光/里程计、导航同学新版 SLAM/Nav2
  - RGB-D 相机驱动
  - 压缩 RGB-D 发送端
  - 导航 HTTP 适配器
       │
       │  Wi-Fi：应用层接口
       │  压缩 RGB-D / 位姿摘要 / 导航请求与结果
       │
GPU Ubuntu 工作站
  - DREAM 语义建图、长期记忆、VLM、Rerun
  - 压缩 RGB-D 接收并发布本机 `/s2_relay/*`
```

第一阶段不建议把 S2 有线 DDS 子网透明桥接到 Wi-Fi：

1. 原始 RGB-D 和点云经 DDS 跨 Wi-Fi 容易造成高带宽、发现不稳定和 Codex/SSH 卡顿。
2. 双网卡主机会引入 DDS 绑定、组播、路由和防火墙歧义。
3. 应用层传输可以限帧率、压缩、记录序号与时间戳，并把导航写接口限制在一个明确服务上。

本次审计时，运行 DREAM/Codex 的当前 Ubuntu 主机 Wi-Fi 为
`10.11.32.63/24`，默认路由经 `10.11.32.1`；有线口 `eno1` 没有载波。
本机 HTTP/SOCKS 代理指向 `127.0.0.1:7890`，监听端口可达，且私网地址已
列入 `NO_PROXY/no_proxy`。若这台 Ubuntu 就是后续 GPU 工作站，可先把
`10.11.32.63` 作为随车笔记本的 Wi-Fi 对端；若 DHCP 地址发生变化，必须
重新以 `ip -br -4 addr` 的结果为准。S2 有线口只应安装
`192.168.127.0/24` 的直连路由，不能抢占随车笔记本经 Wi-Fi 的默认路由。

建议端口合同（最终可按现场防火墙调整）：

| 方向 | 协议/端口 | 内容 |
|---|---|---|
| 随车笔记本 → GPU 工作站 | TCP `56020` | JPEG RGB + PNG uint16 深度 + CameraInfo |
| GPU 工作站 → 随车笔记本 | TCP `56021` | 可选的同步拍摄请求；第一阶段关闭 |
| 随车笔记本 → GPU 工作站 | UDP `56010` | 可选 Odometry relay；若 RGB-D 包已携带可靠位姿则避免重复 |
| GPU 工作站 → 随车笔记本 | HTTP `5102` | `/health`、`/status`、`/nav`、`/cancel` |

防火墙只允许两台机器的固定 Wi-Fi 地址访问这些端口。不要把控制端口暴露到公共网络。

#### 3. 首先需要提供的信息

请从**随车笔记本**收集以下信息：

1. Ubuntu、ROS 2、RMW 版本，以及是否能本地看到底盘 ROS topic。
2. 有线网卡名/IP/链路状态，Wi-Fi 网卡名/IP，默认路由。
3. GPU Ubuntu 的 Wi-Fi IP，以及双方 `ping`、SSH 是否稳定。
4. RGB-D 的厂商、型号、USB ID、ROS 驱动包和节点名。
5. RGB、对齐深度、RGB CameraInfo 的准确 topic、类型、频率、QoS 和 frame。
6. RGB/深度编码、分辨率、内参、畸变模型和深度单位。
7. `base_link` 到 RGB optical frame 的 TF；若暂时没有，提供相机安装高度、前后/左右偏移、roll/pitch/yaw 和安装照片。
8. 导航同学新版地图、里程计、TF、局部障碍输入、动作/服务接口及安全参数。
9. 随车笔记本和 GPU 工作站的时间同步方式及偏差。

请不要发送 Wi-Fi 密码、API key、SSH 私钥或包含个人凭据的配置。

仓库中已提供一键只读采集脚本。先启动相机驱动与导航同学的 ROS 2
工作区，再在同一终端执行：

```bash
cd /opt/DREAM   # 若笔记本目录不同，请替换
source /opt/ros/humble/setup.bash
source REPLACE_NAV_WORKSPACE/install/setup.bash

bash tools/collect_s2_integration_info.sh \
  --controller-ip 192.168.127.10 \
  --peer-ip 10.11.32.63 \
  -o "$HOME/s2_integration_report.txt"
```

该脚本不使用 `sudo`、不修改地址/路由、不读取 Wi-Fi 密码，也不会把图像
负载或相机序列号写入报告。完成后请先人工查看，再把
`~/s2_integration_report.txt` 提供给 DREAM 端。若当前 GPU 地址不是
`10.11.32.63`，请替换 `--peer-ip`。

#### 4. 随车笔记本：网络与系统查询

以下命令均为只读查询，不修改网络：

```bash
date --iso-8601=seconds
hostnamectl
uname -a
ip -br link
ip -br -4 addr
ip route
nmcli -t -f DEVICE,TYPE,STATE,CONNECTION device status

for nic in /sys/class/net/*; do
  printf '%s carrier=%s operstate=%s speed=%s\n' \
    "$(basename "$nic")" \
    "$(cat "$nic/carrier" 2>/dev/null || true)" \
    "$(cat "$nic/operstate" 2>/dev/null || true)" \
    "$(cat "$nic/speed" 2>/dev/null || true)"
done

env | sort | rg '^(ROS_DOMAIN_ID|RMW_IMPLEMENTATION|CYCLONEDDS_URI|ROS_LOCALHOST_ONLY)='
```

现场已知初值是：

```text
S2 控制器：192.168.127.10/24
随车笔记本有线：建议 192.168.127.100/24
ROS_DOMAIN_ID=0
RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
```

但网卡名不一定是旧文档中的 `eno1`。必须使用 `ip -br link` 得到的实际名称，不能直接复用 `s2_cyclonedds.xml` 中的旧网卡名。

确定 GPU 地址后，在随车笔记本执行：

```bash
ping -c 5 REPLACE_GPU_WIFI_IP
ip route get REPLACE_GPU_WIFI_IP
```

在 GPU Ubuntu 执行：

```bash
ping -c 5 REPLACE_LAPTOP_WIFI_IP
ip route get REPLACE_LAPTOP_WIFI_IP
```

#### 5. 随车笔记本：ROS 2 与底盘查询

先打开一个干净终端，只 source 现场实际使用的 ROS 环境：

```bash
source /opt/ros/humble/setup.bash
source REPLACE_WITH_NAVIGATION_WORKSPACE/install/setup.bash

env | sort | rg '^(ROS_DOMAIN_ID|RMW_IMPLEMENTATION|CYCLONEDDS_URI|ROS_LOCALHOST_ONLY)='
ros2 doctor --report
ros2 node list
ros2 topic list -t
ros2 action list -t
ros2 service list -t
```

核对已知 S2 原始输入（若导航同学已替换，请同时查询新版话题）：

```bash
ros2 topic info -v /driver/lidar/point_cloud/Data
ros2 topic info -v /controller/odom
timeout 10 ros2 topic hz /driver/lidar/point_cloud/Data
timeout 10 ros2 topic hz /controller/odom
timeout 10 ros2 topic echo /controller/odom nav_msgs/msg/Odometry --once \
  --field header
```

旧资料显示融合点云约 10 Hz、`/controller/odom` 约 200 Hz，但必须以本次现场输出为准。还要确认新版导航是否已经把厂商的非标准姿态转换为标准四元数；DREAM 不应继续依赖“把 yaw 标量放入 `orientation.w`”的临时约定。

#### 6. RGB-D 型号与 ROS 接口查询

先查询硬件：

```bash
lsusb
lsusb -t
command -v v4l2-ctl >/dev/null && v4l2-ctl --list-devices
ls -l /dev/video* 2>/dev/null
```

相机驱动启动后查询所有图像接口：

```bash
ros2 node list | rg -i 'camera|rgb|depth|astra|orbbec|zed|realsense|kinect'
ros2 topic list -t | rg 'sensor_msgs/msg/(Image|CameraInfo)'
```

把候选 topic 填入下列变量，仅做查询：

```bash
RGB_TOPIC=REPLACE_WITH_RGB_TOPIC
DEPTH_TOPIC=REPLACE_WITH_DEPTH_ALIGNED_TO_RGB_TOPIC
INFO_TOPIC=REPLACE_WITH_RGB_CAMERA_INFO_TOPIC

ros2 topic info -v "$RGB_TOPIC"
ros2 topic info -v "$DEPTH_TOPIC"
ros2 topic info -v "$INFO_TOPIC"
timeout 10 ros2 topic hz "$RGB_TOPIC"
timeout 10 ros2 topic hz "$DEPTH_TOPIC"
timeout 10 ros2 topic hz "$INFO_TOPIC"
timeout 10 ros2 topic bw "$RGB_TOPIC"
timeout 10 ros2 topic bw "$DEPTH_TOPIC"

timeout 10 ros2 topic echo "$RGB_TOPIC" sensor_msgs/msg/Image --once \
  --field header
timeout 10 ros2 topic echo "$RGB_TOPIC" sensor_msgs/msg/Image --once \
  --field encoding
timeout 10 ros2 topic echo "$DEPTH_TOPIC" sensor_msgs/msg/Image --once \
  --field header
timeout 10 ros2 topic echo "$DEPTH_TOPIC" sensor_msgs/msg/Image --once \
  --field encoding
timeout 10 ros2 topic echo "$INFO_TOPIC" sensor_msgs/msg/CameraInfo --once
```

验收重点：

- RGB 与深度必须有稳定时间戳，时间不能恒为 0。
- 用于三维反投影的深度必须已经对齐/注册到同一 RGB 图像平面；仅有独立 depth CameraInfo 不代表已经对齐。
- RGB CameraInfo 的 `K`、`P`、宽高不能为 0，占位内参不能用于实验。
- 记录 topic 的发布 QoS；接收端必须与之兼容。
- `16UC1` 常见为毫米、`32FC1` 常见为米，但最终必须由驱动说明和实测距离共同确认。
- 将 1 m 左右平墙的中心深度与卷尺比较；深度比例错误会直接放大/缩小整张语义点云。

#### 7. TF、坐标系与时间同步查询

先从消息头找出实际 frame：

```bash
ros2 topic echo "$RGB_TOPIC" sensor_msgs/msg/Image --once --field header
ros2 topic echo "$DEPTH_TOPIC" sensor_msgs/msg/Image --once --field header
ros2 topic echo REPLACE_ODOM_TOPIC nav_msgs/msg/Odometry --once \
  --field child_frame_id
```

然后查询 TF：

```bash
timeout 10 ros2 run tf2_ros tf2_echo REPLACE_GLOBAL_FRAME base_link
timeout 10 ros2 run tf2_ros tf2_echo odom base_link
timeout 10 ros2 run tf2_ros tf2_echo base_link REPLACE_RGB_OPTICAL_FRAME
```

需要满足：

1. 导航输出一个明确的全局 frame，通常为 `map` 或 `odom`。
2. 若全局 frame 为 `map`，必须真实发布连续、可查询的 `map -> odom`；不能只重命名地图消息。
3. `odom -> base_link` 与 Odometry 内容一致，姿态为标准归一化四元数。
4. `base_link -> RGB optical frame` 是固定、测量得到的变换。
5. RGB optical frame 遵循相机光学坐标约定；若驱动只给 camera link，需要补充正确的静态 TF。
6. TF、RGB、深度、Odometry 使用同一时钟域。

查询机器间时钟：

```bash
timedatectl status
chronyc tracking 2>/dev/null || true
chronyc sources -v 2>/dev/null || true
```

建议随车笔记本与 GPU Ubuntu 使用同一局域网 NTP/chrony。首轮验收要求 RGB–depth 配对差小于 `50 ms`，RGB-D 与所用位姿差优先控制在 `100 ms` 内；实际阈值应根据运动速度和数据时间戳进一步收紧。

#### 8. 导航同学新版模块的冻结接口合同

在接入前请导航负责人按下表填写，不接受只给启动命令而不给语义定义：

| 项目 | 必须提供的内容 |
|---|---|
| 全局地图 | `nav_msgs/msg/OccupancyGrid` topic、frame、分辨率、origin、更新频率、QoS，未知/自由/占据值约定 |
| 全局定位 | `map -> odom` TF 的发布者、频率、重定位/跳变规则 |
| 里程计 | `nav_msgs/msg/Odometry` topic、`frame_id`、`child_frame_id`、协方差、频率、标准四元数 |
| 底盘 TF | `odom -> base_link` 的唯一发布者；避免多节点竞争发布 |
| 局部障碍 | PointCloud2/LaserScan topic、frame、有效高度/距离、频率、QoS |
| 导航动作 | `nav2_msgs/action/NavigateToPose` 的 action 名称和目标 frame |
| 结果语义 | succeeded/canceled/aborted/rejected、超时、卡住和恢复动作的定义 |
| 取消与急停 | action cancel、软件急停、物理急停的操作人与优先级 |
| 机器人几何 | footprint、padding、最小通道宽度和传感器盲区 |
| 速度限制 | 首轮线速度/角速度、加速度和倒车策略 |
| 地图版本 | 地图重置、回环修正或原点变化时如何通知 DREAM |
| 健康状态 | localization、map、controller、planner 是否 ready 的可查询接口 |

若沿用仓库中的 HTTP 适配器，其最小合同为：

```text
GET  /health
GET  /status
POST /nav
POST /cancel
```

`POST /nav` 至少包含唯一 command id、`x`、`y`、`yaw` 和明确的 `frame_id`。适配器必须是向底盘发送自主导航目标的唯一 DREAM 写入口；Rerun 和语义建图进程不得直接发布速度指令。

联调顺序：

1. `GET /health` 只在地图、定位、planner、controller 和 action server 全部 ready 时返回可用。
2. 先将导航 adapter 绑定 `127.0.0.1` 做本机测试。
3. 再绑定随车笔记本 Wi-Fi 地址，并以防火墙限制 GPU IP。
4. 先发原地/近距离目标，确认 cancel、超时和急停。
5. 通过后才允许 DREAM 队列发送目标。

#### 9. 低机位相机的第一阶段策略

当前先冻结为 **coarse-only**：

- 启用 RGB-D 几何累积、粗粒度 fixture 候选、跨帧确认、场景图和 Rerun。
- 对接长期记忆时，只有目标预测范围落入视锥、未被更近深度遮挡且达到冻结数量的有效未遮挡投影样本时，才允许写入负存在证据。
- 粗粒度候选先经过跨帧传感器共识；达到更严格置信度和类别间隔门槛的轨迹可直接确认，其余已成熟但尚未获得终态的候选可接受一次有界、缓存的 VLM 核验，其中包括接近阈值或类别冲突的候选。VLM 不能弥补物体根本不在相机视野内的问题。
- 只有完成确认的粗粒度实例才可进入导航队列。
- 第一阶段可以生成检查建议和记录不可达原因，但关闭自动细粒度检查、细粒度节点发布和强制拍摄控制端口。
- 不以低机位 S2 的细粒度召回评价方法优劣，也不把它与仿真细粒度结果直接合并。

启用细粒度检查前至少满足以下任一条件：

1. 相机能通过机械抬高/俯仰覆盖桌面、床面、货架等支持面；
2. 增加独立的高位或可转动 RGB-D，并完成两相机外参；
3. 经覆盖率测试证明，从安全可达的周边位置可稳定看到预定 fine-GT。

即使未来启用多视角，也应采用“到达后停车—等待图像稳定—转动相机或底盘—采集同步 RGB-D burst—质量排序—必要时补拍—提交检查”的状态机，不能拍一帧后立即离开。

#### 10. RGB-D 压缩传输的接入约束

仓库中的 `g1_rgbd_compressed_sender.py` 和 receiver 实质上能处理标准 ROS 2 Image/CameraInfo/Odometry，但名称和默认 topic 仍是 G1。第一阶段可以在**显式传入全部 S2 topic 参数**后做隔离测试，不能直接使用默认值。

推荐数据流：

```text
随车笔记本：
  RGB + aligned depth + RGB CameraInfo
    -> 同步
    -> RGB JPEG、深度无损 PNG、内参随包缩放
    -> TCP 发送

GPU Ubuntu：
  TCP 接收
    -> /s2_relay/color/image_raw
    -> /s2_relay/depth/image_rect_raw
    -> /s2_relay/color/camera_info
```

传输验收：

- RGB 与深度序号持续增长，无周期性断流。
- 接收后的宽高与 CameraInfo 一致；缩放图像时 `fx, fy, cx, cy` 同比例缩放。
- 深度使用无损编码；不能用 JPEG 压深度。
- 传输前后同一像素的深度一致，RGB/深度叠加边界无系统偏移。
- 记录最近帧率、Mbps、丢弃数、重连数和 RGB–depth 时间差。
- 普通建图可从 `640×360 @ 2 Hz` 起步；这只是带宽初值，不是最终实验参数。
- 随车笔记本断开 Wi-Fi 时，底盘本地导航必须保持安全，DREAM 不再发送新目标。

#### 11. 标定清单

将实测结果写入 `configs/robots/s2_rgbd_unknown.example.yaml` 的副本，保留模板不变：

1. 确认相机型号、序列号、固件和 ROS 驱动版本。
2. 确认 RGB、aligned depth、RGB CameraInfo 来自同一相机和同一分辨率。
3. 用 CameraInfo 填入宽高和 `K`，不手工猜焦距。
4. 通过已知距离目标确认深度单位、有效范围和无效值。
5. 测量 `base_link -> RGB optical frame` 的平移和旋转。
6. 用平墙/地面检查点云方向、尺度和地平面高度。
7. 原地静止 60 s，点云不应随时间漂移或生成双墙。
8. 低速直行和原地旋转，验证 RGB-D 与位姿同步，不出现成片体素偏移。
9. 只有全部通过后设置 `calibrated=true`。
10. 相机或支架位置一旦变化，旧外参立即失效，需新建带版本号的配置。

#### 12. 分层验收标准

##### L0：网络

- 有线链路稳定，能访问 S2 控制器。
- Wi-Fi 双向 ping 稳定，SSH 不频繁重连。
- ROS 2 DDS 只绑定正确的有线网卡，应用层服务只绑定指定 Wi-Fi 地址。

##### L1：传感器

- 激光、Odometry、RGB、aligned depth、CameraInfo 均有稳定频率。
- 无重复发布者争用同一 Odometry/TF。
- 相机内参、编码、深度单位均已验证。

##### L2：坐标与同步

- 全局 frame 到 `base_link` 连续可查。
- `base_link -> camera optical frame` 已标定。
- 静止和低速运动时无明显点云重影、尺度错误或地图外漂移。

##### L3：应用层传输

- GPU 本地 `/s2_relay/*` 连续可用。
- 图像/深度/CameraInfo 同尺寸且对齐。
- 断线可观测、可重连，不复用陈旧帧冒充实时数据。

##### L4：粗粒度 DREAM

- 从空场景图开始在线构建，不导入人工语义图。
- 同一 fixture 跨帧保持稳定 ID，不因单帧漏检被删除。
- 类别冲突候选只触发一次缓存 VLM 核验。
- 未确认候选不会触发导航。
- Rerun 同时显示 RGB-D、地图、轨迹、候选/确认状态和导航队列。

##### L5：导航

- 健康检查、目标提交、结果、取消和急停全部验证。
- 先低速、空旷、近距离，再扩大范围。
- 导航失败后只尝试安全周边视点，不直接趋近障碍物中心。

##### L6：细粒度（本阶段不启用）

- 相机覆盖、可达视点、暂停采集、多视角质量门控和补拍状态机全部通过后，才进入此层。

#### 13. 下一次联调需要回传的最小材料

请提供以下文本输出或文件：

1. 第 4 节网络命令输出。
2. `ros2 node list`、`ros2 topic list -t`、`ros2 action list -t`。
3. 三个相机 topic 的 `ros2 topic info -v`、频率、编码和一条 CameraInfo。
4. `base_link -> RGB optical frame`、全局 frame -> `base_link` 的 TF 输出。
5. 导航接口合同表，特别是 map/odom/action/frame/footprint/速度/急停。
6. 相机安装照片，以及离地高度、前后偏移和俯仰角。
7. 随车笔记本与 GPU 的 Wi-Fi IP 和 ping 结果；不要提供密码。

获得这些信息后，才能安全完成：

- 生成真正的 S2 相机配置；
- 将 G1 命名的 relay 参数化为 S2；
- 把仿真的权威确认、长期记忆、可见性门控和检查队列接入实机；
- 对接导航同学的新版 SLAM/Nav2；
- 最终启动 S2 coarse-only 实机联调。
