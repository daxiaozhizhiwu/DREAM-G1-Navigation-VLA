# 完整项目备份：2026-09-09

目标仓库：daxiaozhizhiwu/PBD-AG；本分支保留 DREAM 当日源代码、配置、文档、测试及仓库外的导航依赖。

完整文件快照约 15.88 GB，压缩分卷在同名日期 Release 中；包括地图、模型、运行日志、调试数据与已展开的第三方子模块。Git 内部数据库、缓存和凭据文件不在附件中。代码根目录相当于原 `/home/fq/BJHYZJ_FQ/DREAM`；`backup_workspace` 是该目录外的同级依赖及交接文档。

## 恢复完整工作区

下载 Release 的所有 `DREAM-full-20260909.tar.zst.part-*`、`SHA256SUMS`、`FILES.sha256.jsonl` 和 `BACKUP_RECEIPT.json`，在下载目录执行：

```bash
set -euo pipefail
sha256sum -c SHA256SUMS
cat DREAM-full-20260909.tar.zst.part-* | zstd -d | tar --no-same-owner -xf - -C /home/fq/BJHYZJ_FQ
```

请恢复至空目录，或先保护已有工作区，避免覆盖后续工作。历史配置及符号链接保留原绝对路径；迁移至其他机器时需要调整路径并重新检查环境。

只恢复代码时：将本分支检出为 DREAM，并将 `backup_workspace` 中的 `navigation_handoff_packages` 与 `agent_alignment_20260831` 放到 DREAM 的同级目录。

## 版本状态

定位滞后逻辑已通过 179 项离线测试及启动检查；NX 修复包仅准备好，尚未进行新一轮实机部署和行走验证。备份时机器人因充电关机，本备份不包含实时从 NX、VLA 或 Windows 大脑机器重新导出的硬盘内容。详细证据及部署候选均在完整快照内。

常见 API/GitHub token 和私钥特征扫描未发现匹配；机器凭据目录与 `.env` 未纳入。`FILES.sha256.jsonl` 保存普通文件校验值及符号链接目标。
