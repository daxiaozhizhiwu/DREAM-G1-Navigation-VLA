# PBD-AG 统一文档索引

本目录只保留当前仍适用的统一说明和上游安装资料。2026年7月至8月形成的逐次验收、临时恢复、阶段交接和参数迭代文档已合并，原文移动到：

`/home/fq/BJHYZJ_FQ/PBD-AG_archive_20260824/legacy_docs/`

## 当前统一文档

1. [G1固定图定位、导航、细检与安全恢复](PBD-AG_G1固定图定位导航统一手册.md)
2. [FoundationPose 6D与Rerun/OmniGibson双孪生](PBD-AG_6D位姿与双孪生统一手册.md)
3. [VLA与Agent接口](PBD-AG_VLA与Agent接口统一说明.md)
4. [S2只读感知与导航接入](PBD-AG_S2接入统一说明.md)

## 保留的上游/硬件资料

- `hardware_install.md`：上游机器人硬件安装；
- `service_machine_install.md`：服务主机安装；
- `install_debug.md`：上游依赖安装与历史调试记录；
- `ROBOT.zip`、`ROBOT.jpg`、`dream.png`及网络/电源示意图：硬件与展示资产。

## 文档维护规则

- 当前行为以代码、活动配置和本索引指向的统一文档为准；
- 新功能直接修改统一文档，不再创建带日期的同主题手册；
- 一次性验收证据进入外部归档，不放回`docs/`；
- 账号、密码、API Key、真实个人路径不得写入文档；
- 历史参数不能覆盖`configs/navigation/active_fixed_map`、活动点位和活动粗图合同。
