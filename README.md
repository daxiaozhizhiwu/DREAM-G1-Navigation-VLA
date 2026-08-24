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

点击封面播放仓库内MP4视频：

| 仿真演示 | G1实机演示 |
|---|---|
| [![播放仿真演示](docs/media/overview-horizontal.png)](docs/media/simulation-demo.mp4) | [![播放G1实机演示](docs/media/physical-deployment-transparent.png)](docs/media/real-robot-demo.mp4) |
| [打开仿真视频](docs/media/simulation-demo.mp4) | [打开实机视频](docs/media/real-robot-demo.mp4) |

更多说明与交互展示见[项目网站](https://shuobao214.github.io/PBD-AG/)。

详细说明见：

- [功能说明](docs/FEATURES.md)
- [软件架构](docs/ARCHITECTURE.md)
- [技术文档索引](docs/README.md)
- [开源范围与外部资产](docs/OPEN_SOURCE_SCOPE.md)
- [安全说明](SECURITY.md)
- [上游来源与许可证](NOTICE)
- [贡献者与历史统计](CONTRIBUTORS.md)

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

本项目包含真实机器人接口，但默认的离线源码不会自行运动机器人。任何实机运行必须具备：

- 物理急停人员与人工扶持；
- 明确的动作端口唯一所有权；
- 定位审核、Arm 和 Execute 门控；
- 对陈旧传感器输入、控制反馈中断和障碍物的 fail-closed 停止；
- 对地图、机器人半径和观测点的现场复核。

软件急停不能替代物理急停。详见 [SECURITY.md](SECURITY.md)。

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

维护者：[@daxiaozhizhiwu](https://github.com/daxiaozhizhiwu)
