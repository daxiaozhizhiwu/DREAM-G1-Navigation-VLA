# PBD-AG

**Persistent Baseline-Delta Active Graphs with Uncertainty-Aware Inspection for Long-Horizon Service Robots**

🌐 **[Project Website / 项目网站](https://shuobao214.github.io/PBD-AG/)**

PBD-AG（持久基线—增量主动图）面向长时程服务机器人，将可验证的静态空间—语义基线与带时间索引的动态对象增量解耦，并以不确定性感知的主动检查维护对象类别、度量几何、支撑关系、持久身份和存在状态。工程实现覆盖 Unitree G1 预构建地图重定位、安全自主导航、细粒度语义检查、FoundationPose 6D 位姿、Rerun/OmniGibson 双数字孪生以及 VLA/Agent 顺序交接。

> 本项目基于 [BJHYZJ/DREAM](https://github.com/BJHYZJ/DREAM) 的 MIT 开源代码继续开发。原始 DREAM 的论文、作者和版权信息完整保留；本仓库重点公开后续的 G1 工程集成、可靠性门控、双孪生同步与跨主机接口代码。

## 主要能力

- **动态语义世界模型**：融合 RGB-D、点云、对象检测和关系规则，维护可增量更新的层级场景图。
- **固定地图重定位**：基于预构建二维占据图、点云匹配和人工粗初值，实现全局重定位及持续定位质量监控。
- **安全自主导航**：固定图路径规划、障碍膨胀、路径净空代价、停滞检测、终点距离/朝向分阶段控制。
- **窄门侧移**：在审核门段执行“先对齐身体方向，再按完整侧步周期横移”的专用运动合同。
- **9882 人工审核台**：选择粗初始位姿、审核定位、加载队列、Arm/Execute、状态诊断和安全恢复当前段。
- **VLM 细粒度检查**：到达观测点后读取单一 RGB-D 数据源，识别桌面细粒度对象并更新关系图。
- **FoundationPose 6D**：对象初始化、连续跟踪、身份恢复、支撑面约束、漂移/突变门控。
- **双数字孪生**：Rerun 显示地图、关系图、RGB-D 和导航状态；OmniGibson 同步机器人与对象位姿。
- **VLA 顺序交接**：导航到点后通过 ROS Topic 交接动作端口，VLA 完成后归还导航控制权。
- **Agent HTTP 接口**：提供二维地图、关系图、相机快照、导航和细检的事务式接口。
- **仿真和离线回放**：支持 OmniGibson、保存 RGB-D 回放、故障注入、指标统计和回归测试。

## 系统架构

```mermaid
flowchart LR
    S["LiDAR / RGB-D / Robot state"] --> P["Perception and localization"]
    P --> M["2-D map + semantic memory"]
    M --> N["Reviewed navigation queue"]
    N --> UI["9882 operator review"]
    N --> T["Token / SONIC motion adapter"]
    P --> F["VLM + FoundationPose"]
    F --> G["Fine-grained relation graph"]
    G --> R["Rerun"]
    G --> O["OmniGibson twin"]
    N --> H["VLA sequential handoff"]
    A["External Agent"] --> API["Agent HTTP API"]
    API --> M
    API --> N
    API --> F
```

## 可视化概览

[![PBD-AG系统概览](docs/media/overview-horizontal.png)](https://shuobao214.github.io/PBD-AG/)

### 方法架构

![PBD-AG方法架构](docs/media/architecture-white.png)

### 可见性门控与主动检查

![几何可见性门控和可达主动视点选择](docs/media/visibility-inspection-white.png)

### 实验结果

| 粗粒度结构重建 | 动态身份与事件召回 |
|---|---|
| ![三种环境下的粗粒度设施F1](docs/media/coarse-results-white.png) | ![动态身份连续性和事件召回](docs/media/dynamic-results-white.png) |

### 实机部署

![G1实机探索、检查、建图与层级关系图](docs/media/physical-deployment-transparent.png)

### 演示视频

GitHub仓库文件页无法稳定内嵌播放普通Git中的MP4。点击封面将打开项目网站提供的`video/mp4`播放器：

| 仿真演示 | G1实机演示 |
|---|---|
| [![播放仿真演示](docs/media/overview-horizontal.png)](https://shuobao214.github.io/PBD-AG/static/videos/simulation-demo.mp4) | [![播放G1实机演示](docs/media/physical-deployment-transparent.png)](https://shuobao214.github.io/PBD-AG/static/videos/real-robot-demo.mp4) |
| [▶ 在项目网站播放仿真视频](https://shuobao214.github.io/PBD-AG/static/videos/simulation-demo.mp4) | [▶ 在项目网站播放实机视频](https://shuobao214.github.io/PBD-AG/static/videos/real-robot-demo.mp4) |

仓库内仍保留最终MP4文件，供克隆或下载后本地播放：[仿真视频](docs/media/simulation-demo.mp4) · [实机视频](docs/media/real-robot-demo.mp4)。

更多说明与交互展示见[项目网站](https://shuobao214.github.io/PBD-AG/)。

详细说明见：

- [功能说明](docs/FEATURES.md)
- [软件架构](docs/ARCHITECTURE.md)
- [技术文档索引](docs/README.md)
- [开源范围与外部资产](docs/OPEN_SOURCE_SCOPE.md)
- [安全说明](#安全)
- [完整安全策略](.github/SECURITY.md)
- [上游来源与许可证](NOTICE)
- [维护者与贡献](#维护者与贡献)

## 目录

```text
src/dream/                 DREAM核心Python包
src/dream_ros2_bridge/     ROS 2桥接、URDF、机器人Mesh与ORB词典
src/anygrasp_manipulation/ AnyGrasp Python集成层（受限二进制与许可证已排除）
tools/                     G1、仿真、场景图、孪生和评估工具
configs/                   通用配置与配置模板
tests/                     单元测试、故障恢复和接口合同测试
deploy/                    部署辅助脚本
branches/                  可复用的主动细检研究分支
assets/                    可公开的对象几何、材质与纹理
third_party/               SAM2、AnyGrasp官方仓库精确版本子模块
```

AnyGrasp 属于单独许可的可选外部依赖。本仓库保留项目的 Python 集成代码和官方子模块版本引用，但不重新分发其机器绑定许可证、SDK 二进制或模型权重；使用者须按官方要求独立申请。

## 与VLA项目顺序对接

PBD-AG与VLA是两个独立项目。对接层不修改任一项目的核心源码，而是在VLA工作站上以桥接服务顺序仲裁动作端口。下述配置来自对VLA主机当前部署的只读核对；VLA侧权威说明位于：

```text
/home/lgj_4090/文档/sonic_wbc/g1_navigation_vla_bridge/使用说明.md
```

> **实机安全边界：** 以下命令只能由完成物理急停、肩带/扶持和控制器所有权确认的现场人员执行。NX SONIC在联合任务期间持续运行，不得为了切换导航/VLA而停止；任何时刻都不能让两个动作发布者同时占用NX动作端口。

### 主机职责与端口

| 设备 | 默认地址 | 职责 |
|---|---|---|
| PBD-AG导航主机 | `192.168.0.185` | 固定图重定位、规划导航、9882审核、导航队列；动作源发布到`.185:5556` |
| VLA主机 | `192.168.0.194` | PolicyServer、VLA client、完成证据和动作端口仲裁；向NX提供`.194:5556` |
| G1 NX | `192.168.0.240` | SONIC/WBC与机器人状态；始终订阅`.194:5556`，状态源为`.240:5557` |

导航阶段，VLA主机的透明转发器执行：

```text
PBD-AG tcp://192.168.0.185:5556
  → sequential_navigation_action_relay
  → tcp://192.168.0.194:5556
  → NX SONIC
```

VLA阶段，透明转发器先释放`.194:5556`，再允许VLA client绑定该端口。VLA退出并确认端口空闲后，转发器才重新打开导航通路。

双方使用相同ROS 2发现域：

```bash
export ROS_DOMAIN_ID=50
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
```

### 消息合同

PBD-AG只需要直接处理三个外部事件：

| Topic | 方向 | 含义 |
|---|---|---|
| `/nav_done` | PBD-AG → VLA | table2导航已真实到达、停止并进入交接锁定 |
| `/vla/navigation_port_ready` | VLA → PBD-AG | VLA client已退出，导航透明转发已重新占用`.194:5556` |
| `/grasp_done` | VLA → PBD-AG | VLA完成门全部通过，允许创建下一导航事务 |

VLA内部还使用`/vla/navigation_port_released`、`/vla/task_start_requested`、`/vla/task_started`、`/vla/object_grasped`、`/vla/object_removed`、`/vla/arm_lowered`、`/vla/left_arm_joints`、`/vla/task_stop_requested`和`/vla/task_stopped`完成证据与所有权切换。PBD-AG不依据单一内部证据提前续航。

完整时序：

```text
PBD-AG到达table2并发布 /nav_done
  → VLA透明转发器释放.194:5556
  → /vla/navigation_port_released
  → VLA client启动并执行抓取
  → 闭合、拿离、完成姿态和左臂稳定门通过
  → VLA策略暂停，client退出（NX SONIC保持运行）
  → /vla/task_stopped
  → 导航透明转发恢复并锁存左手闭合目标
  → /vla/navigation_port_ready
  → /grasp_done连续发布
  → PBD-AG自动执行relay1 → relay2 → 侧移relay3 → table1
```

### VLA主机启动顺序

先按VLA项目安全流程确认NX SONIC已经运行且动作输入固定指向`192.168.0.194:5556`。不要重复启动SONIC。随后在VLA主机执行：

```bash
export VLA_ROOT=/home/lgj_4090/文档/sonic_wbc

# VLA使用的顶部相机与灵巧手桥
cd "$VLA_ROOT/g1_groot_n17_inference"
INFERENCE_PROFILE=dual NX_HOST=192.168.0.240 NX_USER=dev \
  ./run_nx_top_camera.sh start
NX_HOST=192.168.0.240 NX_USER=dev WORKSTATION_HOST=192.168.0.194 \
  ./run_nx_vla_linkerhand.sh start

# 只预加载策略，不启动VLA动作client，不占用5556
cd "$VLA_ROOT/g1_navigation_vla_bridge"
./run_staged_vla_stack.sh stop
export INFERENCE_MODE=rtc
export INFERENCE_PROFILE=dual
export MODEL_PATH="$VLA_ROOT/ckpt/checkpoint-15000"
export PROMPT='Pick up the Coke can from the table.'
./run_staged_vla_stack.sh prepare

# 启动动作转发、完成证据、VLA任务适配和Topic核心桥
./run_handoff_services.sh stop
./run_handoff_services.sh start
```

`run_handoff_services.sh start`建立四面板tmux会话。必须看到`action_relay`报告`navigation_relay_opened`，并确认没有单独启动的`rtc_inference.py`提前占用`.194:5556`，才能发送导航目标。

VLA侧状态查看：

```bash
cd "$VLA_ROOT/g1_navigation_vla_bridge"
./run_staged_vla_stack.sh status
./run_handoff_services.sh status
```

### PBD-AG主机启动

VLA侧完成`prepare`和桥接服务启动后，在PBD-AG主机配置顺序交接模式：

```bash
cd /path/to/PBD-AG

# 仅在现场已经完成相应物理确认后设置这两个安全确认值
export SONIC_REAL_CONTROL_ACK=PHYSICAL_ESTOP_READY
export G1_REUSE_EXISTING_NX_SONIC_ACK=EXISTING_CONTROLLER_OWNERSHIP_AND_STAND_VERIFIED

export G1_ENABLE_VLA_HANDOFF=1
export G1_VLA_SEQUENTIAL_ACTION_HANDOFF=1
export G1_VLA_CAMERA_PIPELINE=disabled
export G1_VLA_HOST=192.168.0.194
export G1_VLA_USER=lgj_4090
export G1_VLA_SSH_IDENTITY="$HOME/.ssh/id_ed25519"

unset G1_ENABLE_AGENT_HTTP
unset G1_ENABLE_AGENT_HANDOFF
unset G1_REVIEWED_QUEUE_START_AT
unset DASHSCOPE_API_KEY

bash tools/g1_fixed_map_relocalize_navigation_workflow.sh start
```

启动器必须通过`Sequential VLA ownership precheck PASS`。顺序VLA模式下，PBD-AG相机、细检、FoundationPose和对象6D默认关闭，table2导航到达后直接进入VLA交接；这避免双方同时独占相机。Agent HTTP任务所有权与VLA交接在同一轮运行中互斥。

### 运行与故障边界

- `waiting_vla_grasp_done`：VLA仍在执行；不要在9882重新Arm下一段；
- `waiting_vla_navigation_port_ready`：VLA报告完成但`.194:5556`尚未归还；禁止续航；
- `navigation_released`：`/grasp_done`与端口归还条件均满足，PBD-AG可创建下一导航事务；
- VLA超时或完成证据不足时保持锁定，不把进程退出当作抓取成功；
- 当前O7压感未进入完成合同，仍需现场观察防止空抓；
- 如果未来共享同一相机，必须改为单一采集源与多订阅者fan-out，不能启动两个相机驱动；
- 联合任务结束后，先在机器人安全停稳条件下停止PBD-AG工作流，再停止VLA桥接服务和分阶段VLA；NX SONIC只按其独立安全流程处理。

更完整的历史接口说明见[《G1 VLA与Agent对接整合文档》](docs/G1_VLA与Agent对接整合文档.md)。

## 安装概览

完整克隆（包含固定版本第三方子模块）：

```bash
git clone --recurse-submodules https://github.com/daxiaozhizhiwu/PBD-AG.git
cd PBD-AG
```

基础 Python 环境：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

完整实机链还需要按需安装：ROS 2 Humble、CUDA/PyTorch、Open3D、Rerun、OmniGibson/Isaac Sim、FoundationPose，以及对应机器人和传感器驱动。ROS、OmniGibson 与 FoundationPose 不建议混装在同一个 Conda 环境中。

## 快速体验

离线模块和测试不需要连接机器人：

```bash
pytest -q tests
```

实机工作流依赖预先审核的地图、机器人标定、SONIC/Token 运行包和现场安全流程。仓库包含项目开发期间使用的审核地图、配置与机器人几何资产，便于复现代码结构；它们不能直接视为另一场地或另一台机器人的安全参数。原始采集数据、实验结果、日志、模型权重、许可证和密钥仍未公开，详见 [开源范围说明](docs/OPEN_SOURCE_SCOPE.md) 和 [仓库内容清单](docs/PROJECT_CONTENTS.md)。

## 安全

本项目包含真实机器人接口，但默认的离线源码不会自行运动机器人。安全问题应私下报告给维护者，不要在公开Issue中粘贴凭据、机器人网络信息或现场数据。

任何实机运行必须具备：

- 物理急停人员与人工扶持；
- 明确的动作端口唯一所有权；
- 定位审核、Arm 和 Execute 门控；
- 对陈旧传感器输入、控制反馈中断和障碍物的 fail-closed 停止；
- 对地图、机器人半径和观测点的现场复核。

不得同时运行导航和VLA两个动作发布者，不得绕过定位、障碍、反馈新鲜度和控制器所有权门控。软件急停不能替代物理急停。

所有API Key、密码、私钥和Token必须通过环境变量或本地秘密存储提供。禁止提交机器人序列号、原始传感器采集、未审核/私有场地地图和个人资料。详见[完整安全策略](.github/SECURITY.md)。

## 维护者与贡献

维护者：[@daxiaozhizhiwu](https://github.com/daxiaozhizhiwu)（`1635611987@qq.com`）

当前协作者：

| GitHub账号 | 登记邮箱 | 权限 | 状态 |
|---|---|---|---|
| [YeLuo-123](https://github.com/YeLuo-123)（Shirley Zhang） | `3283926032@qq.com` | Write | 已接受；已完成技术文档整合 |
| [shuobao214](https://github.com/shuobao214)（Master Bao） | `2675519418@qq.com` | Write | 已接受 |

贡献者应使用与GitHub账号关联的提交邮箱，并通过经过审阅的提交改进项目。仓库权限、文档登记和实际贡献统计彼此独立，GitHub会根据进入默认分支的提交自动更新贡献记录。

本公开仓库为了排除实验数据、日志、密钥、个人材料和不可再分发的第三方二进制，使用独立的干净Git历史。这表示公开整理和后续维护记录，不表示DREAM上游源码全部由当前维护者原创。

原开发仓库导出点`bbfbcab`包含267次历史提交：`yanzhijie@buaa.edu.cn`的三个显示名合计264次、`Listen-to-Hao` 2次、`zezhang` 1次。上游作者身份、论文引用和许可证继续保留，不把上游提交改写为当前维护者。二进制资产和未提交dirty worktree也不使用文本行比例伪造作者归属。

## 上游与引用

原始 DREAM 项目：<https://github.com/BJHYZJ/DREAM>

如使用 DREAM 核心框架，请引用原论文：

```bibtex
@misc{yan2026dynamicresilientspatiosemanticmemory,
  title={Dynamic Resilient Spatio-Semantic Memory with Hybrid Localization for Mobile Manipulation},
  author={Zhijie Yan and Shufei Li and Ze Zhang and Xin Liu and Yuhang Zheng and Zuoxu Wang},
  year={2026},
  eprint={2606.00576},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2606.00576}
}
```

## 许可证

仓库沿用 MIT License。第三方组件仍受其各自许可证约束；模型权重、机器人SDK及外部运行包不因本仓库而获得重新分发授权。
