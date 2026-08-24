# PBD-AG 仓库内容清单

本仓库采用“完整工程源码与必要资产，排除运行数据”的发布边界。目标是让读者能够理解、复用和重建系统，而不是上传开发机器上的全部数百GB目录。

## 已发布的工程主体

- `src/dream`：动态语义记忆、场景图、定位、导航、仿真、双孪生、Agent和VLA接口；
- `src/dream_ros2_bridge`：ROS 2节点、Launch、URDF、RViz配置、机器人Mesh和ORB词典；
- `src/anygrasp_manipulation`：项目侧Python集成和PointNet2源码，不含受限二进制、许可证及权重；
- `tools`、`deploy`：完整工作流、部署、校准、回放、检查、导出和验收工具；
- `configs`：仿真配置、审核地图、导航点位、门区中继点、相机/机器人配置和历史版本；
- `tests`：单元测试、接口合同、安全恢复、导航、场景图和双孪生测试；
- `branches`：大桌主动细检可复用研究分支；
- `assets`：可乐罐几何、材质、纹理和碰撞资产；
- `docs`及根目录手册：项目操作、架构、接口、调试与验收文档；
- `third_party`：SAM2与AnyGrasp的官方固定提交子模块。

## 未发布的运行数据

以下原目录不会进入公开Git历史：

- `debug`、`audits`、`logs`；
- `data`、`simulated data`、`simulated experiments`；
- `relation_result`、`experiment_matrices`、`demo_assets`；
- `version_snapshots`、运行期`memory`；
- Rosbag、RGB-D、点云、Rerun录像、NPZ/NPY/PKL结果和实验可视化；
- 模型checkpoint、机器绑定许可证、编译SDK和本地密钥；
- 简历、实习、求职及其他个人资料。

这些排除项主要是可重新生成的运行产物、真实传感器采集或第三方受限内容，并不是缺失的项目实现代码。

## 大型但必要的资产

仓库保留了机器人Mesh、CAD文档包和ORB词典，因此普通克隆体积会明显高于最初的最小源码包。单个文件均保持在GitHub标准Git硬限制以内；第三方仓库使用子模块，模型权重仍由用户按官方方式下载。
