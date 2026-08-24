#!/usr/bin/env python3
"""Generate a reproducibility-oriented AAAI baseline plan."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path


OUTPUT_PATH = Path("/opt/dream-workspace/日志/2026-07-20_PBD-AG_AAAI实验Baseline筛选与复现方案.docx")


HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><style>
@page { size:A4; margin:18mm 20mm; }
body { font-family:'Times New Roman','Noto Serif CJK SC',serif; font-size:10.5pt; line-height:1.25; color:#17212b; }
h1 { font-size:17pt; text-align:center; margin:0 0 4pt; }
.meta { text-align:center; color:#52606d; margin-bottom:14pt; }
h2 { font-size:13pt; border-bottom:1px solid #9fb3c8; padding-bottom:3pt; margin:13pt 0 6pt; }
h3 { font-size:11pt; margin:9pt 0 3pt; }
p { margin:0 0 6pt; text-align:justify; }
ul,ol { margin:3pt 0 7pt 18pt; padding:0; }
li { margin-bottom:3pt; }
table { width:100%; table-layout:fixed; border-collapse:collapse; margin:6pt 0 10pt; font-size:8.7pt; }
th,td { border:1px solid #7b8794; padding:3.5pt; vertical-align:top; overflow-wrap:anywhere; word-break:break-word; }
th { background:#d9eaf7; }
.must { color:#0b6b3a; font-weight:bold; }
.optional { color:#8a4b08; font-weight:bold; }
a { color:#0b57a3; text-decoration:none; }
</style></head><body>
<h1>PBD-AG：AAAI 实验 Baseline 筛选与复现方案</h1>
<p class="meta">用少量正交且可复现的强基线，分别验证持久表示、不确定性融合与主动观测。</p>

<h2>1. 筛选原则</h2>
<p>主表方法应具有公开论文与代码，能够接受 posed RGB-D、点云或占据图，并可在相同仿真轨迹上离线回放。不同机器人本体和导航栈不应混入核心感知比较；Nav2 真机结果单独作为系统验证。核心基线覆盖“静态开放词汇图、动态语义记忆、主动探索”三个方向。</p>

<h2>2. 推荐主 Baseline</h2>
<h3>DynaMem｜动态记忆主基线（必做）</h3>
<p><a href="https://dynamem.github.io/">项目页</a>。DynaMem 面向动态时空语义记忆与开放世界移动操作，是 PBD-AG 在动态记忆方向最直接的强基线。复现时不必部署完整机械臂控制，而是输入完全相同的 RGB-D、位姿与查询，比较动态对象检索、存在状态和任务成功率。难度中等，离线记忆评测明显比完整 Stretch 部署容易。</p>
<h3>ConceptGraphs｜静态开放词汇场景图主基线（必做）</h3>
<p><a href="https://github.com/concept-graphs/concept-graphs">官方代码</a>。该方法用于检验 baseline-delta 与时间信念是否优于一次性多视角场景图融合。使用相同 posed RGB-D 序列，在统一 taxonomy 和坐标系后评价节点、边及三维位置。输入与现有仿真和手持采集数据高度匹配。</p>
<h3>VLFM｜主动探索主基线（必做）</h3>
<p><a href="https://github.com/rai-opensource/vlfm">官方代码</a>。VLFM 用视觉语言价值图引导前沿探索，可检验任务图熵策略是否优于语言价值前沿。只比较探索子任务，固定占据图、候选前沿、目标类别和运动预算；优先移植 frontier value 评分，不复现 Spot 控制。难度中等偏高，需统一 Habitat 与 OmniGibson 观测接口。</p>

<h2>3. 可选扩展 Baseline</h2>
<ul>
<li><b>HOV-SG</b>（<a href="https://github.com/hovsg/HOV-SG">代码</a>）：比较 floor-room-object 层次和图压缩；Habitat-Sim 与数据构建依赖较重，时间充足时加入。</li>
<li><b>VLMaps</b>（<a href="https://github.com/vlmaps/vlmaps">代码</a>）：作为“无对象身份、无显式关系”的稠密视觉语言地图基线，适合补充材料。</li>
<li><b>Hydra</b>（<a href="https://github.com/MIT-SPARK/Hydra">代码</a>）：实时层次场景图经典系统，但 C++/ROS 集成较重且并非开放词汇动态记忆，不建议首轮主表。</li>
<li><b>ConceptFusion</b>（<a href="https://concept-fusion.github.io/">项目页</a>）：可作开放集稠密多模态地图基线，但缺少持久对象身份和主动图更新。</li>
</ul>

<h2>4. 必需内部 Baseline 与消融</h2>
<ol>
<li><b>Static-only：</b>只使用预建静态图，量化地图陈旧。</li>
<li><b>Online-remap：</b>每个时刻从零重建，验证持久基线的效率和身份稳定性。</li>
<li><b>Append-only：</b>观测只累计不删除，量化幽灵对象和错误保留。</li>
<li><b>Last-observation：</b>最近观测覆盖历史，量化遮挡和单帧误判影响。</li>
<li><b>PBD without calibration：</b>保留 baseline-delta，但把多源信念换成固定阈值。</li>
<li><b>Geometry-only：</b>视点只最大化表面覆盖，不使用对象不确定性。</li>
<li><b>Nearest / Random / Frontier：</b>最近可达、随机可达和经典前沿策略。</li>
<li><b>PBD-AG full：</b>持久表示、多源信念与任务条件主动检查全部启用。</li>
</ol>

<h2>5. 公平复现协议</h2>
<ul>
<li><b>感知与记忆：</b>所有方法使用相同 RGB-D、相机位姿、类别查询和时间变化序列；算法禁止读取仿真真值。</li>
<li><b>主动策略：</b>固定候选视点、初始地图、速度和运动预算。仿真主表采用相同路径执行器隔离控制误差，Nav2 另表报告。</li>
<li><b>数据划分：</b>按房间划分训练/验证/测试，覆盖办公室、酒店、会议室和茶水间，并设置出现、消失、移动、遮挡及同类多实例变化。</li>
<li><b>真实验证：</b>至少两类真实区域、多个布局和不同日期重复测试；演示视频不能替代统计结果。</li>
<li><b>统计：</b>多个随机种子，报告均值、标准差或 95% 置信区间，并对相同 episode 做配对比较。</li>
</ul>

<h2>6. 指标与论文表格</h2>
<ul>
<li><b>语义与计数：</b>Object Precision/Recall/F1、Count MAE、长尾召回，评价漏检与幻觉。</li>
<li><b>三维与关系：</b>3D center error、mask IoU、parent accuracy、edge F1、graph edit distance，评价几何与关系落点。</li>
<li><b>长期一致性：</b>IDF1、ID switch、存在状态 F1、错误遗忘/保留率，评价跨时刻记忆。</li>
<li><b>主动观测：</b>达到目标 graph F1 的视点数、路径长度、时间和 graph-quality AUC，评价预算效率。</li>
<li><b>系统表现：</b>任务成功率、P50/P95 时延、GPU 时间、网络量和 API 成本，评价真机可用性。</li>
</ul>

<h2>7. 最小可发表组合</h2>
<p><b>主表：</b>DynaMem、ConceptGraphs、VLFM-style frontier、Online-remap、Append-only、Geometry-only、PBD-AG。</p>
<p><b>消融：</b>依次移除 baseline-delta、多源校准、时间一致性、关系约束和任务不确定性视点效用。</p>
<p><b>真机：</b>DynaMem、Static-only 与 PBD-AG 在相同长时程服务任务上的对象恢复、导航到位和端到端成功率。该组合规模可控，同时能证明论文贡献不是单纯系统集成。</p>
</body></html>"""


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pbdag_baseline_plan_") as temp_dir:
        source = Path(temp_dir) / f"{OUTPUT_PATH.stem}.html"
        source.write_text(HTML, encoding="utf-8")
        subprocess.run(
            [
                "libreoffice",
                "--headless",
                "--convert-to",
                "docx:Office Open XML Text",
                "--outdir",
                str(OUTPUT_PATH.parent),
                str(source),
            ],
            check=True,
        )
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
