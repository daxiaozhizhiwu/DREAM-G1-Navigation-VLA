# FoundationPose 同外观三瓶无身份提示数字孪生验收

日期：2026-08-04  
验收运行：`debug/foundationpose_identical_triple_view_demo_20260804_v2`

## 1. 本次完成范围

本次实现并实测了三个外观完全相同的临时瓶状物体从 OmniGibson RGB-D 输入，到真实 NVlabs FoundationPose 运行时，再到 Rerun 和独立 OmniGibson 数字孪生场景的在线闭环。

三个源物体使用同一套几何、颜色、语义类别和注册 Mesh。RGB-D 传输不包含源物体 ID、活动物体 ID、实例掩码或物体位姿。隐藏真值单独记录，只由运行结束后的离线评测器读取。

这仍是 OmniGibson 合成 RGB-D 和临时度量代理资产上的验证，不是 G1 实机测量，也不是生产部署结果。

## 2. 数据链路与身份保持方法

```text
OmniGibson 源场景
  ├─ 4490: RGB + metric depth + K + T_world_camera（无 ID/掩码/物体位姿）
  │          ↓
  │   深度高于已标定桌面的连通域提议
  │          ↓
  │   3 个共享同一 Mesh 的 FoundationPose 跟踪器
  │          ↓
  │   预测 6D 位姿 ↔ 无标签深度连通域的 Hungarian 关联
  │          ↓ 4492
  │       ┌───────────────┴────────────────┐
  │       ↓                                ↓
  │   Rerun 同色估计框             独立 OmniGibson 对象池
  │                                        ↓ 4493 ACK
  └─ 4491: 隔离真值日志/端口 ──────→ 运行后离线评测器
```

首次出现三个连通域时，只按世界坐标 X 从左到右建立 `bottle_track_001..003`，之后使用三个独立跟踪器的上一时刻位姿维持时间连续性，并用 Hungarian 关联检查其对应的无标签深度连通域。服务不知道 `truth_instance_a..c`，也没有真值订阅参数。

离线评测在首个完整估计帧只锁定一次“track ID → truth ID”映射。后续误差和 ID switch 均使用这份固定映射，不逐帧重新匹配来美化结果。

## 3. 反作弊审计证据

本轮运行报告给出：

- 三个源实例：同几何、同颜色、同语义类别，均为 `true`；
- RGB-D 帧包含对象 ID、实例掩码、对象位姿，均为 `false`；
- FoundationPose 服务实际观察到的禁用字段为空列表；
- 服务健康信息：`object_identity_input=false`、`instance_mask_input=false`、`ground_truth_input=false`；
- 每条估计：`object_identity_received_from_source=false`、`instance_mask_received_from_source=false`、`ground_truth_consumed=false`；
- 独立 OmniGibson twin：`ground_truth_consumed=false`；
- 1815 个估计中，与真值矩阵逐元素完全相等的数量为 0；
- 综合 `identity_oracle_audit_passed=true`。

源仿真器确实通过脚本改变瓶子位姿，这是为了生成可控的 RGB-D 运动刺激和隔离真值。该位姿不会发送给 FoundationPose、Rerun 或 twin；右侧 twin 只应用 4492 上的估计结果。

## 4. 本轮实测结果

输入与处理：

| 项目 | 实测值 |
|---|---:|
| 源 RGB-D 帧 | 630 |
| 源采集频率中位数 | 10.010 Hz |
| FoundationPose 已处理帧 | 605 |
| 每个 track 输出数 | 605 |
| 总估计数 | 1815 |
| 过期输入主动丢弃 | 25 帧 |
| 每 track 源帧覆盖率 | 96.03% |
| 失败处理帧 | 0 |
| 深度提议少于 3 个 | 4 帧 |
| 重新初始化 | 0 次 |
| twin 应用/拒绝 | 1815 / 0 |
| Rerun 可视化估计 | 1815 |

身份：

| 项目 | 实测值 |
|---|---:|
| 固定身份映射后的关联事件 | 1815 |
| 固定映射不一致 | 0 |
| ID mismatch rate | 0.0% |
| 映射变化事件 | 0 |

位姿误差：

| 指标 | 中位数 | P95 | 最大值 |
|---|---:|---:|---:|
| 平移误差 | 1.045 mm | 25.060 mm | 49.598 mm |
| 旋转误差 | 3.209° | 15.045° | 65.214° |
| ADD | 2.618 mm | 27.571 mm | 46.112 mm |
| ADD-S | 1.701 mm | 18.135 mm | 30.235 mm |

实时性：

| 指标 | 中位数 | P95 | 最大值 |
|---|---:|---:|---:|
| 深度实例提议 | 13.229 ms | 16.609 ms | 21.653 ms |
| FoundationPose 单对象跟踪 | 18.461 ms | 28.035 ms | 70.229 ms |
| 传感器到估计 | 71.808 ms | 105.307 ms | 2664.487 ms |
| 估计到 twin 应用 | 16.667 ms | 27.770 ms | 37.446 ms |
| 传感器到 twin 应用 | 92.472 ms | 125.192 ms | 2692.660 ms |
| 每 track 有效更新率 | 9.620 Hz | — | — |
| OmniGibson viewer 实际 FPS | 19.848 FPS | — | — |
| OmniGibson render | 7.622 ms | 11.584 ms | 496.682 ms |

约 2.66 秒的端到端最大值来自首次三对象注册的启动长尾。三个注册分别为 778.302、795.923、1015.522 ms；稳态中位数和 P95 如表所示。

## 5. 视频验收

视频：

`debug/foundationpose_identical_triple_view_demo_20260804_v2/foundationpose_identical_omnigibson_rerun_triple_view.mp4`

视频属性实测：

- H.264，1920×1080；
- 20 FPS，1286 帧；
- 64.3 秒；
- 4,667,659 bytes；
- 抽检第 3、18、34、50、62 秒帧的 SHA-256 均不同；
- 人工抽检可见三个窗口同步：左侧 RGB/深度源、中间 Rerun 估计、右侧 OmniGibson 估计驱动对象。

第一次完整运行 `..._v1` 的计算结果有效，但录到的是已存在的 GNOME 锁屏画面，因此未作为视频验收结果。启动器已增加当前用户活动图形会话解锁，并保留空闲抑制器；`v2` 为有效视频。

## 6. 验收指令

在 `/opt/DREAM` 执行。

### 6.1 单元测试

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 conda run -n isaacsim51 \
  pytest -q \
  tests/test_twin_identical_pose_validation.py \
  tests/test_twin_pose_validation_demo.py
```

预期：`9 passed`。

### 6.2 检查已完成运行的综合报告

```bash
python -m json.tool \
  debug/foundationpose_identical_triple_view_demo_20260804_v2/evaluation.json

python -m json.tool \
  debug/foundationpose_identical_triple_view_demo_20260804_v2/triple_view_report.json
```

重点检查：

- `identity_oracle_audit_passed` 为 `true`；
- `identity_switch_audit.assignment_mismatches` 为 `0`；
- `matched_estimates=1815`、`unmatched_estimates=0`；
- `acknowledged_estimates=1815`、`missing_acknowledgements=0`；
- `video_exists=true`。

### 6.3 检查视频编码信息并播放

```bash
ffprobe -v error \
  -show_entries format=duration,size,bit_rate:stream=codec_name,avg_frame_rate,nb_frames,width,height \
  -of json \
  debug/foundationpose_identical_triple_view_demo_20260804_v2/foundationpose_identical_omnigibson_rerun_triple_view.mp4

xdg-open \
  debug/foundationpose_identical_triple_view_demo_20260804_v2/foundationpose_identical_omnigibson_rerun_triple_view.mp4
```

### 6.4 完整复现实验

用户已经接受 NVIDIA Omniverse EULA 后执行：

```bash
OMNI_KIT_ACCEPT_EULA=YES conda run -n dream python \
  tools/run_foundationpose_identical_triple_view_demo.py \
  --rate-hz 10 \
  --pre-sequence-hold-sec 12 \
  --viewer-render-hz 20 \
  --record-framerate 20
```

启动器默认创建带时间戳的新目录，不覆盖已有运行。短测可添加：

```bash
--max-source-frames 40 --rate-hz 5 --no-record-video --no-arrange-windows
```

## 7. 主要实现文件

- `src/dream/twin/identical_pose_validation_demo.py`：同外观资产、无身份 RGB-D 协议、深度实例提议、初始 ID 和 Hungarian 关联；
- `tools/run_identical_bottle_rgbd_source.py`：独立 RGB-D 源与隔离真值；
- `tools/run_foundationpose_identical_multiobject_service.py`：三个真实 FoundationPose 跟踪器；
- `tools/run_identical_bottle_rerun.py`：Rerun 同色 track 可视化；
- `tools/run_identical_bottle_omnigibson_twin.py`：估计驱动的独立 OmniGibson 对象池；
- `tools/evaluate_foundationpose_identical_run.py`：固定映射的 ID、位姿、延迟及反作弊评测；
- `tools/run_foundationpose_identical_triple_view_demo.py`：三窗口启动、排布、录制与综合报告；
- `tests/test_twin_identical_pose_validation.py`：协议、同外观配置、无标签深度提议和关联测试。

## 8. 已知边界

1. 当前使用临时非对称度量代理瓶，不是最终可乐 Mesh/USD；最终资产替换时三个实例必须继续引用同一 Mesh 和相同外观材质。
2. 当前实例发现依赖已标定桌面平面、已知物体数量和相机外参，不是开放世界检测器。
3. 四个已处理帧只得到两个深度连通域；FoundationPose 依靠时间连续性继续跟踪，但这不能等同于已经完成严格的长时完全遮挡恢复。
4. 对完全相同且无可辨纹理的物体，如果长时间完全遮挡后发生交叉/交换，仅凭单目 RGB-D 在信息论上可能无法保持物理身份。生产方案需结合机器人抓取 ATTACH 约束、多相机、交互轨迹或可辨识标签/纹理。
5. 本轮 ID switch 为 0 只对本次“每次一个瓶子运动、无身份交叉”的受控轨迹成立，不能外推为所有遮挡和交互场景的结果。
