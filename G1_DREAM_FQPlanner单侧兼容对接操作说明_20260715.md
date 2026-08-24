# G1 DREAM 与 FQPlanner 单侧兼容对接操作说明

## 1. 对接边界

DREAM 只发布世界模型数据，不执行机器人运动，也不代理导航请求。

- DREAM 数据地址：`http://<DREAM主机IP>:8000`
- 导航地址：`http://<导航组主机IP>:5102`
- 具身大脑组只需在 FQPlanner 中填写以上两个 URL 和 fixture 映射，不需要修改 Python 源码。
- 本实现按 FQPlanner 提交 `0499ec5cf8ce0dcad8f18f91c12a86214d36ffcf` 的消费者契约验证。

FQPlanner 固定读取：

```text
GET /map.yaml
GET /map.pgm
GET /total_scene_graph_latest.json
GET /nav_map_latest.json
```

## 2. DREAM 输出目录

每次新建图 run 使用自己的 map session 和导出目录：

```bash
source /tmp/g1_dream_last_run.env
export FQPLANNER_EXPORT="${OUT}/fqplanner_export"
```

目录内容：

```text
fqplanner_export/
  map.yaml
  map.pgm
  total_scene_graph_latest.json
  nav_map_latest.json
  manifest.json
  fqplanner_fixture_mapping.yaml
  fqplanner_validation_latest.json
  README_FQPlanner_接入说明.txt
  latest.json
  fqplanner_external_id_registry.json
  revisions/
```

根目录前四个文件供 FQPlanner 读取；其余文件供配置、版本追踪和排障。

## 3. 实时建图增加实时位姿导出

在原有 `tools/live_g1_dream_mapping.py` 命令中增加：

```bash
  --fqplanner-export-dir "${OUT}/fqplanner_export" \
  --fqplanner-pose-hz 1 \
  --fqplanner-pose-stale-sec 2 \
```

该线程直接读取 `G1TopicBuffer` 的最新 odom，不依赖 RGB-D 关键帧。正常时每秒原子刷新一次 `robot_xyt`；连续 2 秒没有新 odom 时写入：

```json
{
  "pose_valid": false,
  "robot_xyt": null
}
```

这样 FQPlanner 不会继续使用旧位姿。

## 4. 启动持续发布和 HTTP 服务

另开主机终端。`--scene-graph` 应指向当前累计总关系图；若总图就在 `${OUT}`，可省略该参数。

```bash
cd /opt/DREAM
conda activate dream_det
source /tmp/g1_dream_last_run.env

python tools/serve_fqplanner_world_state.py \
  --run-dir "${OUT}" \
  --export-dir "${OUT}/fqplanner_export" \
  --scene-graph "${OUT}/total_scene_graph_latest.json" \
  --map-session-id "$(basename "${OUT}")" \
  --host 0.0.0.0 \
  --port 8000 \
  --lease-sec 5 \
  --publish-poll-sec 2 \
  --disable-source-pose-mirror \
  --support-classes "table,fridge" \
  --validation-spacing-m 0.20 \
  --validation-clearance-m 0.25 \
  --validation-min-distance-m 0.10 \
  --validation-max-reach-m 0.90 \
  --map-crop-padding-m 2.0 \
  --base-url "http://<DREAM主机IP>:8000" \
  --nav-url "http://<导航组主机IP>:5102"
```

说明：

- 地图或总关系图发生变化时自动创建新 revision。
- 一个 revision 全部写完并通过格式校验后才切换为当前版本。
- 发布失败时继续保留上一份完整快照。
- 同一客户端在 5 秒租约内连续读取世界文件时固定到同一 revision，避免 YAML 与 PGM 跨版本。
- `nav_map_latest.json` 是独立实时状态，不受世界 revision 租约限制。
- `--disable-source-pose-mirror` 表示位姿由实时建图进程直接写入；不要同时启用两套位姿写入。

## 5. 手动发布一份快照

调试或冻结地图时可单次生成：

```bash
cd /opt/DREAM
conda activate dream_det
source /tmp/g1_dream_last_run.env

python tools/publish_fqplanner_world_state.py \
  --run-dir "${OUT}" \
  --export-dir "${OUT}/fqplanner_export" \
  --scene-graph "${OUT}/total_scene_graph_latest.json" \
  --map-session-id "$(basename "${OUT}")" \
  --base-url "http://<DREAM主机IP>:8000" \
  --nav-url "http://<导航组主机IP>:5102"
```

冻结后也可使用普通静态服务：

```bash
python3 -m http.server 8000 --directory "${OUT}/fqplanner_export"
```

持续更新时必须使用第 4 节的兼容服务。

## 6. 本地验收

以下 `curl` 命令执行前，必须在另一个终端保持第 4 节的
`serve_fqplanner_world_state.py` 正在运行。单元测试使用随机临时端口，测试结束会主动关闭
临时服务器；因此只运行 `python -m unittest` 后直接访问 `127.0.0.1:8000`，出现
`Connection refused` 是正常现象，表示 8000 端口尚未启动常驻服务。

```bash
curl -f http://127.0.0.1:8000/health
curl -f http://127.0.0.1:8000/map.yaml
curl -f -o /tmp/fqplanner_map.pgm http://127.0.0.1:8000/map.pgm
curl -f http://127.0.0.1:8000/total_scene_graph_latest.json
curl -f http://127.0.0.1:8000/nav_map_latest.json
```

查看关键验证结论：

```bash
python - <<'PY'
import json, os
from pathlib import Path

root = Path(os.environ["OUT"]) / "fqplanner_export"
report = json.loads((root / "fqplanner_validation_latest.json").read_text())
print("ready_for_workpoint_generation =", report["ready_for_workpoint_generation"])
for fixture in report["fixtures"]:
    print(fixture)
PY
```

只有 `ready_for_workpoint_generation=true` 才表示所有 table/fridge 在当前 FQPlanner 中心距离规则下都有候选工作点。若为 `false`：

1. 查看具体 fixture 的 `center_in_map`、`bbox_xy_in_map` 和候选数。
2. 继续探索物体周围区域，使未知格变为真实已知自由格。
3. 核对地图与关系图是否使用同一个 `map` 坐标系。
4. 不要移动物体坐标或把未知格改成自由格来迎合工作点算法。

运行代码测试：

```bash
cd /opt/DREAM
conda activate dream_det
python -m unittest tests/test_fqplanner_integration.py -v
```

## 7. 交给具身大脑组的配置

FQPlanner `serve_dream/config.yaml` 的交换部分填写：

```yaml
exchange:
  mode: http
  base_url: "http://<DREAM主机IP>:8000"
  nav_url: "http://<导航组主机IP>:5102"
  map_yaml: map.yaml
  scene_graph: total_scene_graph_latest.json
  nav_map: nav_map_latest.json
```

fixture 名称直接从以下文件取得：

```text
${OUT}/fqplanner_export/fqplanner_fixture_mapping.yaml
```

典型内容：

```yaml
fixtures:
  table: table_1
  fridge: fridge_1
```

同一 map session 内外部 ID 单调递增且不复用。新建图 run 使用新 map session，ID 可重新从 `table_1/fridge_1` 开始。

## 8. 稀疏验证 FQPlanner 固定版本

日常开发不需要完整下载或安装 FQPlanner。需要复核消费者行为时，仅在 `/tmp` 稀疏检出适配器和工作点脚本：

```bash
rm -rf /tmp/FQPlanner-contract
git clone --filter=blob:none --no-checkout \
  https://github.com/Chemauto/FQPlanner.git \
  /tmp/FQPlanner-contract

git -C /tmp/FQPlanner-contract sparse-checkout init --no-cone
git -C /tmp/FQPlanner-contract sparse-checkout set \
  /serve_dream/ \
  /nav2/free_points_generator.py \
  /nav2/workpoints_generator.py \
  /nav2/config.yaml
git -C /tmp/FQPlanner-contract checkout \
  0499ec5cf8ce0dcad8f18f91c12a86214d36ffcf
```

不把 FQPlanner 加入 DREAM，不使用 submodule，也不安装 MuJoCo、Master、Slaver、VLA 或 Nav2 环境。

## 9. 数据语义

- 地图：P5 二进制 PGM；障碍 `0`、未知 `205`、自由 `254`。
- 坐标：`map` 系，单位米；yaw 绕 `+Z` 逆时针，单位弧度。
- fixture：只有 `floor_0` 的直接 table/fridge 子节点。
- object：细粒度对象直接挂在对应 table/fridge 下。
- `position_source=depth_backprojection`：可用于 map 系定位。
- `position_source=parent_proxy_layout`：只证明父子关系，不适合精确操作。
- `manifest.json` 的 SHA256 对应不可变 revision 文件；根目录实时 `nav_map_latest.json` 会持续变化。
- `/nav` 由导航组提供，导航失败由导航组接口和日志排查，DREAM 不下发运动控制。
