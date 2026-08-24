# 开源范围与外部资产

## 已包含

- DREAM核心Python源码；
- G1固定图定位、导航、Web审核和恢复代码；
- 场景图、细检、FoundationPose接口和双孪生代码；
- Agent/VLA合同代码；
- 通用配置、脚本和单元测试；
- 小型、可公开的对象几何及资产元数据；
- MIT许可证和上游引用。

## 明确未包含

- 真实场地二维/三维地图、点云、RGB-D、录像和Rosbag；
- `debug`、日志、审计结果和实验输出；
- 论文实验矩阵及生成结果；
- FoundationPose、SAM、VLM、AnyGrasp等模型权重；
- 大型机器人Mesh、ORB词典和压缩资产；
- SONIC、厂商SDK、机器人固件和需要单独授权的运行包；
- VLA组独立仓库与checkpoint；
- AnyGrasp SDK 源码/库及其他第三方组件的机器绑定许可证、签名与模型权重；
- 相机序列号、现场标定、账号、密码、密钥和Token；
- 简历、实习、求职及其他个人资料。

## 为什么采用源码发布

真实机器人资产通常同时包含场地隐私、设备标识、第三方许可证和大文件。仓库通过配置/接口合同描述它们，但要求使用者自行获取、标定并审核。这也防止未经验证的地图或控制参数直接用于另一台机器人。

## 外部组件

- [AnyGrasp SDK](https://github.com/graspnet/anygrasp_sdk)
- [SAM 2](https://github.com/facebookresearch/sam2)
- ROS 2 Humble
- NVIDIA Isaac Sim / OmniGibson
- FoundationPose
- Rerun
- Unitree/SONIC相关驱动与运行包（按各自许可获取）
