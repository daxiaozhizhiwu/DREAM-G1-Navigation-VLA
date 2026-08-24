# PBD-AG 开源范围与外部资产

## 已包含

- DREAM核心Python源码；
- G1固定图定位、导航、Web审核和恢复代码；
- 场景图、细检、FoundationPose接口和双孪生代码；
- Agent/VLA合同代码；
- 通用配置、脚本和单元测试；
- 审核地图、导航点位、标定配置和历史配置；
- ROS 2机器人URDF、Mesh、ORB词典及可复用对象资产；
- 完整项目操作手册、开发说明和接口交接文档；
- SAM2与AnyGrasp官方仓库的精确子模块版本引用；
- MIT许可证和上游引用。

## 明确未包含

- 原始点云、RGB-D、录像、Rosbag及采集数据集；
- `debug`、日志、审计结果和实验输出；
- 论文实验矩阵及生成结果；
- FoundationPose、SAM、VLM、AnyGrasp等模型权重；
- SONIC、厂商SDK、机器人固件和需要单独授权的运行包；
- VLA组独立仓库与checkpoint；
- AnyGrasp SDK 受限库及其他第三方组件的机器绑定许可证、签名与模型权重；
- 账号、密码、密钥和Token；
- 简历、实习、求职及其他个人资料。

## 为什么采用源码发布

仓库尽量保留复现工程结构所需的代码、配置、文档与机器人资产，但运行产物和原始采集数据会快速增长到数十GB，并可能包含场地画面或设备信息，因此不进入Git。公开的地图、标定和控制配置仅用于解释本项目实现，任何实机部署都必须重新审核，不能直接复制为安全参数。

## 外部组件

- [AnyGrasp SDK](https://github.com/graspnet/anygrasp_sdk)
- [SAM 2](https://github.com/facebookresearch/sam2)
- ROS 2 Humble
- NVIDIA Isaac Sim / OmniGibson
- FoundationPose
- Rerun
- Unitree/SONIC相关驱动与运行包（按各自许可获取）
