# 6 m × 2 m 会议桌主动多视角细检支线

本目录是独立实验支线，不修改、导入或覆盖 DREAM 主流程入口。它验证以下闭环：

```text
粗粒度 table 节点
  -> 基于当前覆盖盲区在线选择 Next-Best-View
  -> 仿真导航到位并静止
  -> 采集 RGB-D
  -> RGB-D 提议 + VLM 细粒度语义确认
  -> map 坐标三维一对一关联
  -> 更新 table 范围、覆盖图和关系图
  -> 重新判断继续检查或停止
```

与旧 `tools/run_large_round_table_multiview_demo.py` 的区别：

- 桌子是长 `6 m`、宽 `2 m` 的矩形会议桌；
- 视点不是预先固定的三个点，而是每次观测后在线重选；
- 覆盖率来自实际 RGB-D 桌面点，不使用规划视锥预测冒充已检查范围；
- 可乐罐候选来自桌面上方的 RGB-D 连通几何，VLM 只确认语义；
- 目标数未知，停止条件不读取可乐罐真值数量；
- 关系图保存持久实例和每次观测证据，仿真真值只在最终验收器中使用。

## 运行

离线、可重复回归：

```bash
cd /home/fq/BJHYZJ_FQ/DREAM
bash branches/large_rect_table_active_inspection/run_demo.sh --vlm-mode heuristic
```

真实 DashScope VLM 验收（密钥只进入当前进程环境）：

```bash
cd /home/fq/BJHYZJ_FQ/DREAM
bash branches/large_rect_table_active_inspection/run_demo.sh --vlm-mode live
```

未导出 `DASHSCOPE_API_KEY` 时脚本会隐藏输入。输出目录包含 MP4、每视角 RGB/深度、
主动决策日志、VLM 证据、覆盖轨迹和最终关系图。

## 测试

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  /home/fq/miniforge3/envs/dream/bin/python -m pytest -q \
  branches/large_rect_table_active_inspection/tests
```

当前冻结的真实 VLM 验收产物：

```text
/home/fq/BJHYZJ_FQ/DREAM/debug/large_rect_table_active_inspection_live_20260811/
```

详见 `docs/技术路线_验收结果与后续主流程合并边界_20260811.md`。

## G1固定约45°相机专项

使用保存的 G1 D435i内参、约 1.277 m光心高度、0.25 m前移和严格 45°光轴运行：

```bash
cd /home/fq/BJHYZJ_FQ/DREAM
/home/fq/miniforge3/envs/dream/bin/python \
  branches/large_rect_table_active_inspection/run_demo.py \
  --config branches/large_rect_table_active_inspection/config/large_table_6x2_g1_fixed45.yaml \
  --output-dir debug/large_rect_table_active_inspection_g1_fixed45_20260811 \
  --vlm-mode heuristic
```

该配置会在线覆盖桌子南北两侧各多个纵向区段，并对语义冲突/暂定轨迹主动复检；它的
预期结果是安全 `FAIL`，因为碰撞安全候选并集只有约 94.5%，无法满足 98%桌面细检，
不会用预测覆盖或真值物体数伪造成功。专项报告：
`docs/G1固定45度两侧主动细检与身份融合评估_20260811.md`。

## 合并边界

本支线完成验收前，不会接入 `tools/run_g1_complete_*_twin.sh`、导航派发桥、现有
`scene_graph` 或现有多视角进度文件。后续主流程合并应只抽取：主动策略状态机、
实际覆盖更新、VLM 结果合同和持久图更新适配器。
