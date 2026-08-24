#!/usr/bin/env python3
"""Generate the current AAAI abstract draft as a reviewable DOCX artifact."""

from __future__ import annotations

import html
import subprocess
import tempfile
from pathlib import Path

try:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt

    HAS_PYTHON_DOCX = True
except ModuleNotFoundError:
    HAS_PYTHON_DOCX = False


OUTPUT_PATH = Path("/opt/dream-workspace/日志/2026-07-20_PBD-AG_AAAI论文摘要终稿候选.docx")


TITLE_EN = (
    "PBD-AG: Persistent Baseline-Delta Active Graphs with "
    "Uncertainty-Aware Inspection for Long-Horizon Service Robots"
)
TITLE_ZH = "PBD-AG：面向长时程服务机器人的持久基线-增量主动图与不确定性感知检查"

ABSTRACT_EN = (
    "Long-horizon service robots must maintain a navigable and queryable world state that "
    "remains faithful to object changes under limited sensing and motion budgets. Purely "
    "online mapping is vulnerable to restricted viewpoints, localization drift, and "
    "low-quality observations; static pre-built maps cannot represent persistent object "
    "changes; and holistic vision-language predictions lack verifiable 3D geometric evidence. "
    "We present PBD-AG, a task-conditioned persistent 3D scene graph that decouples a "
    "verifiable static spatial-semantic baseline from temporally indexed dynamic object "
    "deltas. For each object, PBD-AG maintains a calibrated belief over category, metric "
    "geometry, support relation, persistent identity, and existence by integrating "
    "complementary semantic, geometric, and temporal evidence. This formulation suppresses "
    "recognition hallucinations and preserves relational consistency across revisits. We "
    "further introduce an uncertainty-aware active inspection policy that selects among "
    "reachable viewpoints by maximizing the expected reduction in task-relevant graph "
    "entropy while jointly accounting for visibility, motion cost, and safety. Extensive "
    "experiments in diverse simulated service environments, complemented by validations on "
    "a physical mobile-robot platform, show that PBD-AG improves object and relation recovery, "
    "reduces identity switches, and reaches a target graph quality with fewer observations "
    "than dynamic semantic memory, static open-vocabulary scene-graph, and geometry-driven "
    "inspection baselines. By transforming open-vocabulary observations into a persistent, "
    "uncertainty-calibrated, and action-conditioned relational memory, PBD-AG provides an "
    "embodied world-perception substrate for continual perception, navigation, and downstream "
    "manipulation in changing environments."
)

ABSTRACT_ZH = (
    "长时程服务机器人需要在有限感知与运动预算下维护可导航、可查询并能持续反映物体变化的世界状态。"
    "然而，纯在线建图容易受到受限视角、定位漂移和低质量观测影响，静态预建图无法表达任务相关物体的"
    "持续变化，而视觉大模型的整体识别又缺乏可验证的三维几何证据。本文提出 PBD-AG，一种任务条件的"
    "持久三维场景图方法，将可验证的静态空间-语义基线与带时间索引的动态对象增量解耦。PBD-AG 为每个"
    "对象维护关于类别、度量几何、承载关系、持续身份与存在状态的校准信念，并融合互补的语义、几何和"
    "时序证据，以抑制识别幻觉并维持跨时刻关系图一致性。在此基础上，我们提出不确定性感知的主动检查"
    "策略，在可达视点集合中联合考虑可见性、运动代价与安全约束，最大化任务相关关系图信念的期望熵下降。"
    "我们在多类仿真服务环境中开展系统评测，并在真实移动机器人平台上进行验证。实验表明，与动态语义"
    "记忆、静态开放词汇场景图和几何驱动检查策略相比，PBD-AG 能够提高对象与关系恢复质量、减少身份切换，"
    "并以更少观测达到目标关系图质量。通过将开放词汇观测转化为持久、不确定性校准且受行动约束的关系"
    "记忆，PBD-AG 为动态环境中的持续感知、导航与下游操作提供了统一的具身世界感知基础。"
)


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill)
    tc_pr.append(shading)


def set_run_font(run, *, size: float, bold: bool = False, chinese: str = "宋体") -> None:
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.bold = bold
    run._element.rPr.rFonts.set(qn("w:eastAsia"), chinese)


def add_heading(document: Document, text: str) -> None:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(8)
    paragraph.paragraph_format.space_after = Pt(4)
    run = paragraph.add_run(text)
    set_run_font(run, size=11, bold=True, chinese="黑体")


def add_body(document: Document, text: str, *, chinese: bool = False) -> None:
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    paragraph.paragraph_format.first_line_indent = Pt(0)
    paragraph.paragraph_format.line_spacing = 1.05
    paragraph.paragraph_format.space_after = Pt(6)
    run = paragraph.add_run(text)
    set_run_font(run, size=10.5, chinese="宋体" if chinese else "Times New Roman")


def build_document() -> Document:
    document = Document()
    section = document.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.9)
    section.right_margin = Inches(0.9)

    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(5)
    set_run_font(title.add_run(TITLE_EN), size=15, bold=True)

    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(8)
    set_run_font(subtitle.add_run(TITLE_ZH), size=13, bold=True, chinese="黑体")

    authors = document.add_paragraph()
    authors.alignment = WD_ALIGN_PARAGRAPH.CENTER
    authors.paragraph_format.space_after = Pt(10)
    set_run_font(authors.add_run("Anonymous Authors | AAAI Submission Draft"), size=10)

    add_heading(document, "Abstract")
    add_body(document, ABSTRACT_EN)
    keywords = document.add_paragraph()
    keywords.paragraph_format.space_after = Pt(10)
    set_run_font(keywords.add_run("Keywords: "), size=10, bold=True)
    set_run_font(
        keywords.add_run(
            "persistent 3D scene graph; active perception; uncertainty-aware inspection; "
            "open-vocabulary world modeling; service robots"
        ),
        size=10,
    )

    add_heading(document, "中文摘要")
    add_body(document, ABSTRACT_ZH, chinese=True)
    zh_keywords = document.add_paragraph()
    set_run_font(zh_keywords.add_run("关键词："), size=10, bold=True, chinese="黑体")
    set_run_font(
        zh_keywords.add_run("持久三维场景图；主动感知；不确定性感知检查；开放词汇世界模型；服务机器人"),
        size=10,
        chinese="宋体",
    )

    return document


def build_fallback_html() -> str:
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
@page {{ size: letter; margin: 0.75in 0.9in; }}
body {{ font-family: 'Times New Roman', 'Noto Serif CJK SC', serif; font-size: 10.5pt; line-height: 1.16; }}
h1 {{ font-size: 15pt; text-align: center; margin: 0 0 5pt; }}
h2.title-zh {{ font-family: 'Noto Sans CJK SC', sans-serif; font-size: 13pt; text-align: center; margin: 0 0 8pt; }}
.authors {{ text-align: center; margin: 0 0 10pt; }}
h2 {{ font-size: 11pt; margin: 8pt 0 4pt; }}
p {{ text-align: justify; margin: 0 0 6pt; }}
</style></head><body>
<h1>{html.escape(TITLE_EN)}</h1>
<h2 class="title-zh">{html.escape(TITLE_ZH)}</h2>
<p class="authors">Anonymous Authors | AAAI Submission Draft</p>
<h2>Abstract</h2><p>{html.escape(ABSTRACT_EN)}</p>
<p><b>Keywords:</b> persistent 3D scene graph; active perception; uncertainty-aware inspection; open-vocabulary world modeling; service robots</p>
<h2>中文摘要</h2><p>{html.escape(ABSTRACT_ZH)}</p>
<p><b>关键词：</b>持久三维场景图；主动感知；不确定性感知检查；开放词汇世界模型；服务机器人</p>
</body></html>"""


def save_with_libreoffice() -> None:
    with tempfile.TemporaryDirectory(prefix="dream_aaai_abstract_") as temp_dir:
        source = Path(temp_dir) / f"{OUTPUT_PATH.stem}.html"
        source.write_text(build_fallback_html(), encoding="utf-8")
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


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if HAS_PYTHON_DOCX:
        document = build_document()
        document.save(OUTPUT_PATH)
    else:
        save_with_libreoffice()
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
