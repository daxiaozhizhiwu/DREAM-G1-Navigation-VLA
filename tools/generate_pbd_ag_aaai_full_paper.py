#!/usr/bin/env python3
"""Generate the working AAAI manuscript for PBD-AG as a formatted DOCX."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


OUTPUT = Path(
    "/opt/dream-workspace/日志/2026-07-21_PBD-AG_AAAI完整论文初稿.docx"
)


TITLE = (
    "PBD-AG: Persistent Baseline-Delta Active Graphs with "
    "Uncertainty-Aware Inspection for Long-Horizon Service Robots"
)


ABSTRACT = (
    "Long-horizon service robots must maintain a navigable and queryable world state "
    "that remains faithful to object changes under limited sensing and motion budgets. "
    "Purely online mapping is vulnerable to restricted viewpoints, localization drift, "
    "and low-quality observations; static pre-built maps cannot represent persistent "
    "object changes; and holistic vision-language predictions lack verifiable 3D "
    "geometric evidence. We present PBD-AG, a task-conditioned persistent 3D scene graph "
    "that decouples a verifiable static spatial-semantic baseline from temporally indexed "
    "dynamic object deltas. For each object, PBD-AG maintains a calibrated belief over "
    "category, metric geometry, support relation, persistent identity, and existence by "
    "integrating complementary semantic, geometric, visibility, and temporal evidence. "
    "This formulation suppresses recognition hallucinations and preserves relational "
    "consistency across revisits. We further introduce an uncertainty-aware active "
    "inspection policy that selects among reachable viewpoints by maximizing the expected "
    "reduction in task-relevant graph entropy while accounting for visibility, motion "
    "cost, and safety. We evaluate PBD-AG in diverse simulated service environments and "
    "on a physical mobile-robot platform against dynamic semantic memory, static "
    "open-vocabulary scene-graph, and language-guided frontier baselines. The completed "
    "evaluation will quantify persistent object and relation recovery, identity "
    "consistency, change-detection latency, and graph quality per sensing and motion cost."
)


REFERENCES = [
    (
        "Chaplot et al. 2020",
        "Chaplot, D. S.; Gandhi, D.; Gupta, A.; Gupta, S.; and Salakhutdinov, R. "
        "2020. Learning to Explore Using Active Neural SLAM. In ICLR."
    ),
    (
        "Ester et al. 1996",
        "Ester, M.; Kriegel, H.-P.; Sander, J.; and Xu, X. 1996. A Density-Based "
        "Algorithm for Discovering Clusters in Large Spatial Databases with Noise. "
        "In KDD, 226-231."
    ),
    (
        "Gu et al. 2024",
        "Gu, Q.; Kuwajerwala, A.; Morin, S.; Jatavallabhula, K. M.; Sen, B.; Agarwal, A.; "
        "Rivera, C.; Paul, W.; Ellis, K.; Chellappa, R.; Gan, C.; de Melo, C. M.; "
        "Tenenbaum, J. B.; Torralba, A.; Shkurti, F.; and Paull, L. 2024. ConceptGraphs: "
        "Open-Vocabulary 3D Scene Graphs for Perception and Planning. In ICRA."
    ),
    (
        "Guo et al. 2017",
        "Guo, C.; Pleiss, G.; Sun, Y.; and Weinberger, K. Q. 2017. On Calibration of "
        "Modern Neural Networks. In ICML, 1321-1330."
    ),
    (
        "Huang et al. 2023",
        "Huang, C.; Mees, O.; Zeng, A.; and Burgard, W. 2023. Visual Language Maps for "
        "Robot Navigation. In ICRA, 10608-10615."
    ),
    (
        "Hughes et al. 2022",
        "Hughes, N.; Chang, Y.; and Carlone, L. 2022. Hydra: A Real-Time Spatial "
        "Perception System for 3D Scene Graph Construction and Optimization. In RSS."
    ),
    (
        "Jatavallabhula et al. 2023",
        "Jatavallabhula, K. M.; Kuwajerwala, A.; Gu, Q.; Omama, M.; Iyer, G.; Saryazdi, S.; "
        "Chen, T.; Maalouf, A.; Li, S.; Keetha, N.; Tewari, A.; Tenenbaum, J. B.; de Melo, "
        "C. M.; Krishna, M.; Paull, L.; Shkurti, F.; and Torralba, A. 2023. ConceptFusion: "
        "Open-Set Multimodal 3D Mapping. In RSS."
    ),
    (
        "Li et al. 2022",
        "Li, C.; Xia, F.; Martin-Martin, R.; Lingelbach, M.; Srivastava, S.; Shen, B.; "
        "Vainio, K.; Gokmen, C.; Dharan, G.; Jain, T.; Kurenkov, A.; Liu, K.; Gweon, H.; "
        "Wu, J.; Fei-Fei, L.; and Savarese, S. 2022. BEHAVIOR-1K: A Benchmark for Embodied "
        "AI with 1,000 Everyday Activities and Realistic Simulation. In CoRL."
    ),
    (
        "Liu et al. 2024a",
        "Liu, P.; Guo, Z.; Warke, M.; Chintala, S.; Paxton, C.; Shafiullah, N. M. M.; and "
        "Pinto, L. 2024a. DynaMem: Online Dynamic Spatio-Semantic Memory for Open World "
        "Mobile Manipulation. arXiv:2411.04999."
    ),
    (
        "Liu et al. 2024b",
        "Liu, S.; Zeng, Z.; Ren, T.; Li, F.; Zhang, H.; Yang, J.; Jiang, Q.; Li, C.; "
        "Yang, J.; Su, H.; Zhu, J.; and Zhang, L. 2024b. Grounding DINO: Marrying DINO "
        "with Grounded Pre-Training for Open-Set Object Detection. In ECCV."
    ),
    (
        "Macenski et al. 2020",
        "Macenski, S.; Martin, F.; White, R.; and Clavero, J. G. 2020. The Marathon 2: A "
        "Navigation System. In IROS, 2718-2725."
    ),
    (
        "Ravi et al. 2024",
        "Ravi, N.; Gabeur, V.; Hu, Y.-T.; Hu, R.; Ryali, C.; Ma, T.; Khedr, H.; Radle, R.; "
        "Rolland, C.; Gustafson, L.; Mintun, E.; Pan, J.; Alwala, K. V.; Carion, N.; Wu, "
        "C.-Y.; Girshick, R.; Dollar, P.; and Feichtenhofer, C. 2024. SAM 2: Segment "
        "Anything in Images and Videos. arXiv:2408.00714."
    ),
    (
        "Schonberger and Frahm 2016",
        "Schonberger, J. L.; and Frahm, J.-M. 2016. Structure-from-Motion Revisited. "
        "In CVPR, 4104-4113."
    ),
    (
        "Werby et al. 2024",
        "Werby, A.; Huang, C.; Buchner, M.; Valada, A.; and Burgard, W. 2024. Hierarchical "
        "Open-Vocabulary 3D Scene Graphs for Language-Grounded Robot Navigation. In RSS."
    ),
    (
        "Yamauchi 1997",
        "Yamauchi, B. 1997. A Frontier-Based Approach for Autonomous Exploration. "
        "In CIRA, 146-151."
    ),
    (
        "Yan et al. 2025",
        "Yan, Z.; Li, S.; Wang, Z.; Wu, L.; Wang, H.; Zhu, J.; Chen, L.; and Liu, J. 2025. "
        "Dynamic Open-Vocabulary 3D Scene Graphs for Long-Term Language-Guided Mobile "
        "Manipulation. IEEE Robotics and Automation Letters."
    ),
    (
        "Yokoyama et al. 2024",
        "Yokoyama, N.; Ha, S.; Batra, D.; Wang, J.; and Bucher, B. 2024. VLFM: "
        "Vision-Language Frontier Maps for Zero-Shot Semantic Navigation. In ICRA, 42-48."
    ),
    (
        "Zhai et al. 2023",
        "Zhai, X.; Mustafa, B.; Kolesnikov, A.; and Beyer, L. 2023. Sigmoid Loss for "
        "Language Image Pre-Training. In ICCV, 11975-11986."
    ),
]


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=40, start=50, bottom=40, end=50) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for tag, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{tag}"))
        if node is None:
            node = OxmlElement(f"w:{tag}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def set_columns(section, count: int, space_twips: int = 360) -> None:
    sect_pr = section._sectPr
    cols = sect_pr.xpath("./w:cols")
    if cols:
        cols_el = cols[0]
    else:
        cols_el = OxmlElement("w:cols")
        sect_pr.append(cols_el)
    cols_el.set(qn("w:num"), str(count))
    cols_el.set(qn("w:space"), str(space_twips))


def set_table_layout(table, widths: list[float]) -> None:
    """Force a table to respect the current section/column width."""
    table.autofit = False
    tbl_pr = table._tbl.tblPr
    layout = tbl_pr.find(qn("w:tblLayout"))
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        tbl_pr.append(layout)
    layout.set(qn("w:type"), "fixed")
    total_twips = int(sum(widths) * 1440)
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(total_twips))
    tbl_w.set(qn("w:type"), "dxa")
    grid_cols = table._tbl.tblGrid.gridCol_lst
    for i, width in enumerate(widths):
        if i < len(grid_cols):
            grid_cols[i].set(qn("w:w"), str(int(width * 1440)))
    for row in table.rows:
        for i, width in enumerate(widths):
            row.cells[i].width = Inches(width)


def add_column_section(doc, count: int):
    section = doc.add_section(WD_SECTION.CONTINUOUS)
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.72)
    section.bottom_margin = Inches(0.72)
    section.left_margin = Inches(0.72)
    section.right_margin = Inches(0.72)
    set_columns(section, count, 320)
    return section


def set_keep_with_next(paragraph, value=True) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    keep = p_pr.find(qn("w:keepNext"))
    if keep is None:
        keep = OxmlElement("w:keepNext")
        p_pr.append(keep)
    keep.set(qn("w:val"), "1" if value else "0")


def add_para(doc, text="", *, bold_prefix=None, italic=False, align=None, style=None):
    p = doc.add_paragraph(style=style)
    if bold_prefix and text.startswith(bold_prefix):
        r1 = p.add_run(bold_prefix)
        r1.bold = True
        p.add_run(text[len(bold_prefix):])
    else:
        r = p.add_run(text)
        r.italic = italic
    if align is not None:
        p.alignment = align
    return p


def add_heading(doc, text: str, level: int = 1):
    p = doc.add_paragraph(style=f"Heading {level}")
    p.add_run(text)
    set_keep_with_next(p)
    return p


def add_equation(doc, text: str, number: int | None = None):
    table = doc.add_table(rows=1, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_layout(table, [3.00, 0.22])
    left, right = table.rows[0].cells
    left.merge(right) if number is None else None
    p = left.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.font.name = "Cambria Math"
    run.font.size = Pt(9)
    if number is not None:
        p2 = right.paragraphs[0]
        p2.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p2.add_run(f"({number})")
    for cell in table.rows[0].cells:
        set_cell_margins(cell, 0, 0, 0, 0)
    return table


def add_figure_placeholder(doc, label: str, caption: str, lines: list[str]):
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_layout(table, [3.22])
    cell = table.cell(0, 0)
    set_cell_shading(cell, "F2F2F2")
    set_cell_margins(cell, 100, 100, 100, 100)
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(label)
    r.bold = True
    r.font.size = Pt(9)
    for line in lines:
        q = cell.add_paragraph()
        q.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = q.add_run(line)
        run.font.size = Pt(8)
        run.font.color.rgb = RGBColor(70, 70, 70)
    cp = doc.add_paragraph()
    cp.paragraph_format.space_after = Pt(4)
    cr = cp.add_run(caption)
    cr.font.size = Pt(8)
    cr.bold = True
    return table


def add_table(doc, headers: list[str], rows: list[list[str]], caption: str):
    # AAAI permits wide tables spanning both columns. A continuous one-column
    # section keeps multi-metric tables readable without changing page size.
    add_column_section(doc, 1)
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_before = Pt(3)
    cp.paragraph_format.space_after = Pt(2)
    rr = cp.add_run(caption)
    rr.bold = True
    rr.font.size = Pt(8)
    set_keep_with_next(cp)

    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    weights = [1.25] + [1.0] * (len(headers) - 1)
    scale = 6.98 / sum(weights)
    set_table_layout(table, [weight * scale for weight in weights])
    header = table.rows[0]
    set_repeat_table_header(header)
    for i, text in enumerate(headers):
        cell = header.cells[i]
        set_cell_shading(cell, "D9EAF7")
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(7)
        set_cell_margins(cell)
    for row in rows:
        cells = table.add_row().cells
        for i, text in enumerate(row):
            cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i else WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(text)
            run.font.size = Pt(7)
            set_cell_margins(cells[i])
            if "TBD" in text:
                set_cell_shading(cells[i], "FFF2CC")
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    add_column_section(doc, 2)
    return table


def add_algorithm(doc):
    caption = doc.add_paragraph()
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = caption.add_run("Algorithm 1: Persistent baseline-delta update and active inspection")
    r.bold = True
    r.font.size = Pt(8)
    set_keep_with_next(caption)
    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    set_table_layout(table, [3.22])
    cell = table.cell(0, 0)
    set_cell_margins(cell, 80, 80, 80, 80)
    lines = [
        ("Input:", " verified baseline B, current graph beliefs G_(t-1), observation z_t, task weights w"),
        ("1:", " inventory candidate classes in the fixture-centered RGB region"),
        ("2:", " localize candidates; segment masks; back-project valid depth to metric proposals Q_t"),
        ("3:", " calibrate semantic, geometric, visibility, and temporal evidence for each proposal"),
        ("4:", " associate Q_t with persistent tracks using gated class, geometry, appearance, and support costs"),
        ("5:", " update matched beliefs; confirm births; update visible-but-missing evidence; preserve occluded tracks"),
        ("6:", " append add, update, move, reparent, or remove events to the delta log and materialize G_t"),
        ("7:", " construct reachable candidate views from known-free occupancy cells around uncertain fixtures"),
        ("8:", " select v* = argmax_v U(v); execute inspection before frontier exploration when one is pending"),
        ("9:", " on arrival, acquire a stabilized RGB-D burst, retain the quality-maximizing synchronized frame"),
        ("Output:", " persistent scene graph G_t, event log, uncertainty scores, and next inspection view v*"),
    ]
    for i, (prefix, text) in enumerate(lines):
        p = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        r1 = p.add_run(prefix)
        r1.bold = prefix in {"Input:", "Output:"}
        r1.font.size = Pt(7.5)
        r2 = p.add_run(text)
        r2.font.size = Pt(7.5)


def configure_document(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.72)
    section.bottom_margin = Inches(0.72)
    section.left_margin = Inches(0.72)
    section.right_margin = Inches(0.72)
    section.header_distance = Inches(0.2)
    section.footer_distance = Inches(0.2)
    set_columns(section, 1)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.font.size = Pt(9.5)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    normal.paragraph_format.space_after = Pt(2.5)
    normal.paragraph_format.widow_control = True

    for level, size in ((1, 12), (2, 10), (3, 9.5)):
        style = styles[f"Heading {level}"]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.space_before = Pt(7 if level == 1 else 5)
        style.paragraph_format.space_after = Pt(2)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.alignment = (
            WD_ALIGN_PARAGRAPH.CENTER if level == 1 else WD_ALIGN_PARAGRAPH.LEFT
        )


def add_title_block(doc: Document) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(7)
    r = p.add_run(TITLE)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(16)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run("Anonymous AAAI Submission")
    r.font.name = "Times New Roman"
    r.font.size = Pt(10)

    note = doc.add_paragraph()
    note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    note.paragraph_format.space_after = Pt(8)
    run = note.add_run(
        "Working manuscript: highlighted TBD fields must be replaced before submission."
    )
    run.italic = True
    run.font.size = Pt(8)
    run.font.color.rgb = RGBColor(120, 60, 0)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run("Abstract")
    r.bold = True
    r.font.size = Pt(10)
    a = doc.add_paragraph()
    a.paragraph_format.left_indent = Inches(0.32)
    a.paragraph_format.right_indent = Inches(0.32)
    a.paragraph_format.space_after = Pt(6)
    a.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    ar = a.add_run(ABSTRACT)
    ar.font.size = Pt(9)

    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.32)
    p.paragraph_format.right_indent = Inches(0.32)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run("Keywords: ")
    r.bold = True
    r.font.size = Pt(8.5)
    r2 = p.add_run(
        "persistent world models; dynamic 3D scene graphs; active perception; "
        "open-vocabulary mapping; long-horizon service robots"
    )
    r2.font.size = Pt(8.5)

    body = doc.add_section(WD_SECTION.CONTINUOUS)
    body.page_width = Inches(8.5)
    body.page_height = Inches(11)
    body.top_margin = Inches(0.72)
    body.bottom_margin = Inches(0.72)
    body.left_margin = Inches(0.72)
    body.right_margin = Inches(0.72)
    set_columns(body, 2, 320)


def build_document() -> Document:
    doc = Document()
    configure_document(doc)
    add_title_block(doc)

    add_heading(doc, "Introduction", 1)
    add_para(
        doc,
        "Long-horizon service robots operate in environments whose geometry changes slowly "
        "but whose task-relevant objects change continually. A meeting table may remain fixed "
        "for months while cups, documents, tools, and waste appear, disappear, or move between "
        "support surfaces within minutes. To act reliably, a robot therefore needs more than a "
        "single reconstructed map or a collection of recent images: it needs a persistent world "
        "state that is metrically grounded, relationally structured, temporally revisable, and "
        "cheap enough to maintain under finite motion, sensing, and model-call budgets."
    )
    add_para(
        doc,
        "Existing representations expose a tension between stability and adaptability. Online "
        "semantic mapping can immediately incorporate observations, but its geometry and object "
        "identities inherit restricted viewpoints, localization drift, and transient perception "
        "errors. Offline open-vocabulary maps and 3D scene graphs provide rich global context, yet "
        "they generally assume a static world and are expensive to reconstruct after local changes. "
        "Dynamic memories update more readily, but treating every observation as equally reliable "
        "can erase occluded objects, duplicate moved objects, or retain stale geometry. Finally, a "
        "vision-language model (VLM) can describe an image holistically, but its categories and counts "
        "do not by themselves provide metric position, instance identity, or evidence that a predicted "
        "object occupies a particular 3D support surface."
    )
    add_para(
        doc,
        "We argue that persistent robotic perception should explicitly separate information by its "
        "rate and mode of change. Static geometry and large fixtures should be verified carefully and "
        "retained as a baseline; frequently changing tabletop or container contents should be recorded "
        "as time-indexed deltas; uncertain statements should remain beliefs rather than irreversible "
        "facts; and new sensing should be directed toward graph elements whose uncertainty matters to "
        "the current task. This decomposition transforms mapping from repeated reconstruction into "
        "maintenance of an embodied relational memory."
    )
    add_para(
        doc,
        "To realize this idea, we introduce Persistent Baseline-Delta Active Graphs (PBD-AG). The "
        "method couples a revisioned spatial-semantic baseline with a dynamic object layer whose nodes "
        "carry calibrated category, geometry, support, existence, identity, and freshness beliefs. A "
        "hierarchical observation pipeline first obtains task-relevant object hypotheses, then grounds "
        "them with open-set detection, promptable segmentation, synchronized depth, and persistent "
        "appearance evidence. Crucially, negative observations are accepted only when an object should "
        "have been visible, preventing ordinary occlusion from becoming false deletion. An active "
        "inspection policy then evaluates reachable viewpoints according to expected task-weighted "
        "graph entropy reduction, visibility, travel cost, and risk. Pending fixture inspections take "
        "priority over generic frontier exploration, while progress monitoring rejects viewpoints that "
        "produce oscillation or negligible motion."
    )
    add_para(doc, "Our contributions are fourfold:")
    for text in [
        "We formulate long-horizon service-robot mapping as persistent baseline-delta graph maintenance, separating verified static structure from revisable dynamic object events without discarding a common metric frame.",
        "We introduce a visibility-aware multi-evidence update that jointly reasons about open-vocabulary semantics, mask-supported depth geometry, support relations, appearance, and temporal consistency to maintain persistent object identity and existence.",
        "We propose a task-conditioned active inspection objective that selects reachable, safe views by their expected reduction of relation-graph uncertainty rather than geometric coverage alone.",
        "We define a reproducible evaluation protocol spanning static graph reconstruction, controlled object changes, active inspection, robustness, and physical-robot transfer, with strict separation between shared replay and independent rollout experiments.",
    ]:
        p = doc.add_paragraph(style="Normal")
        p.paragraph_format.left_indent = Inches(0.13)
        p.paragraph_format.first_line_indent = Inches(-0.11)
        p.add_run("• ").bold = True
        p.add_run(text)

    add_figure_placeholder(
        doc,
        "SYSTEM OVERVIEW PLACEHOLDER",
        "Figure 1: PBD-AG separates a verified static baseline from time-indexed dynamic deltas. "
        "Uncertainty-aware inspection closes the loop between relational memory, traversable "
        "viewpoint selection, grounded RGB-D observation, and belief revision.",
        [
            "Offline baseline: RGB-D / LiDAR -> geometry, fixtures, frame alignment",
            "Runtime delta: VLM inventory -> detector -> masks -> depth -> evidence update",
            "Active loop: graph uncertainty -> reachable views -> inspection -> revised graph",
        ],
    )

    add_heading(doc, "Related Work", 1)
    add_heading(doc, "Open-Vocabulary 3D Maps and Scene Graphs", 2)
    add_para(
        doc,
        "Open-vocabulary 3D mapping grounds language-aligned visual features in metric space. "
        "VLMaps projects vision-language features into spatial maps for language-conditioned "
        "navigation (Huang et al. 2023), while ConceptFusion fuses local multimodal features into an "
        "open-set 3D map without task-specific supervision (Jatavallabhula et al. 2023). These dense "
        "representations support flexible queries but can be memory intensive and do not directly "
        "encode object-level temporal state. ConceptGraphs instead associates foundation-model "
        "detections across posed RGB-D views to form a compact open-vocabulary object graph (Gu et al. "
        "2024). HOV-SG extends such abstraction to floor-room-object hierarchies (Werby et al. 2024), "
        "and Hydra incrementally constructs metric-semantic 3D scene graphs with hierarchical spatial "
        "structure (Hughes et al. 2022). PBD-AG builds on object-centric graph representations but "
        "focuses on persistence under repeated local changes, explicitly separating immutable baseline "
        "evidence from dynamic state revisions."
    )
    add_heading(doc, "Dynamic Semantic Memory", 2)
    add_para(
        doc,
        "Dynamic world models must decide not only what is observed but also whether an object is new, "
        "moved, temporarily occluded, or removed. DynaMem maintains an online spatio-semantic point-cloud "
        "memory and revises observed regions as objects change (Liu et al. 2024a). DREAM constructs "
        "dynamic open-vocabulary 3D scene graphs for long-term language-guided mobile manipulation (Yan "
        "et al. 2025). These systems demonstrate that mutable memory benefits open-world manipulation, "
        "yet persistent service operation still requires a disciplined treatment of observation "
        "reliability, identity continuity, and negative evidence. PBD-AG retains an event-sourced delta "
        "history over a verified baseline and delays births and removals until confidence and visibility "
        "conditions are met. This representation supports both the current materialized graph and an "
        "auditable history of why it changed."
    )
    add_heading(doc, "Active Exploration and Semantic Inspection", 2)
    add_para(
        doc,
        "Frontier exploration selects boundaries between known free and unknown space to increase "
        "geometric coverage (Yamauchi 1997), while learned methods such as Active Neural SLAM optimize "
        "exploration policies from map state (Chaplot et al. 2020). VLFM combines depth-derived "
        "occupancy frontiers with a language-grounded visual value map for zero-shot object navigation "
        "(Yokoyama et al. 2024). These methods answer where to search for a target or where to expand a "
        "map. Our problem is complementary: once a persistent relational memory exists, the robot must "
        "decide which uncertain fixture or object relation deserves another observation and from which "
        "safe view. PBD-AG thus scores viewpoints by expected task-relevant graph belief improvement, "
        "using frontier exploration only when no higher-priority inspection remains."
    )

    add_heading(doc, "Method", 1)
    add_heading(doc, "Problem Formulation", 2)
    add_para(
        doc,
        "A robot receives a stream of synchronized RGB-D observations z_t = (I_t, D_t, K_t, T_t), "
        "where I_t and D_t are color and depth images, K_t contains camera intrinsics, and T_t maps the "
        "camera frame into a persistent world frame. The robot also maintains a 2D occupancy map A_t "
        "whose known-free cells define traversable viewpoint candidates. Given task relevance weights w "
        "over object categories, supports, and relations, the objective is to maintain a world state that "
        "maximizes graph fidelity under a cumulative sensing-and-motion budget C."
    )
    add_equation(
        doc,
        "W_t = {B, Delta_(1:t), G_t, A_t},     G_t = Materialize(B, Delta_(1:t))",
        1,
    )
    add_para(
        doc,
        "The baseline B = (M_geo, M_sem, G_static, F) contains verified metric geometry, stable semantic "
        "fixtures, their relations, and the transforms F that align camera, occupancy, and navigation "
        "frames. Delta_(1:t) is an append-only sequence of dynamic events. Materializing these events "
        "produces the current graph G_t without rewriting B. Every dynamic node i maintains belief"
    )
    add_equation(
        doc,
        "b_i^t = {p_i^cls, p_i^exist, mu_i, Sigma_i, p_i^parent, a_i, tau_i, h_i}",
        2,
    )
    add_para(
        doc,
        "where p_i^cls is a categorical semantic distribution, p_i^exist is existence probability, "
        "(mu_i, Sigma_i) describes metric center uncertainty, p_i^parent is a distribution over support "
        "parents, a_i is a persistent appearance embedding, tau_i is the last reliable observation "
        "time, and h_i is a stable identity. The graph quality function combines object, relation, "
        "identity, and calibration terms; it is used for evaluation, whereas online decisions use only "
        "sensor-derived belief and occupancy information. Ground truth is never exposed to the policy."
    )

    add_heading(doc, "Verified Static Baseline and Frame Alignment", 2)
    add_para(
        doc,
        "PBD-AG treats baseline construction as a quality-controlled initialization rather than an "
        "ordinary online frame. A high-overlap handheld RGB-D sequence supplies detailed appearance and "
        "depth; structure-from-motion and RGB-D fusion estimate camera poses and dense geometry "
        "(Schonberger and Frahm 2016). Independently, a planar LiDAR trajectory provides a navigation "
        "occupancy map with stable free-space boundaries. Cross-modal anchor correspondences or a "
        "calibrated sensor transform align both products into a common map frame. Large fixtures are "
        "constructed from multi-view evidence and manually audited only at baseline release time. The "
        "released baseline is immutable and versioned by content hash."
    )
    add_para(
        doc,
        "At runtime, localization estimates are transformed into the baseline frame. A new session "
        "creates a delta branch rather than modifying the baseline files. This design has two practical "
        "consequences. First, repeated demonstrations cannot silently corrupt the approved static map. "
        "Second, multiple test sessions can be compared against the same baseline and either merged or "
        "discarded after validation. Our evaluation separately perturbs translation, yaw, and temporal "
        "alignment to measure how localization uncertainty propagates into object association and graph "
        "quality."
    )

    add_heading(doc, "Hierarchical Grounded Observation", 2)
    add_para(
        doc,
        "A single perception model is poorly suited to simultaneous open-world recall, instance "
        "localization, pixel support, and metric reconstruction. We therefore factor observation into "
        "complementary stages. For a fixture-centered view, a multimodal VLM inventories candidate "
        "categories, counts, attributes, and coarse image regions using a task taxonomy. A second prompt "
        "performs an independent omission check. The union is normalized through a synonym and superclass "
        "taxonomy, but generic labels that cannot be grounded to an instance are retained only as low-"
        "confidence hypotheses."
    )
    add_para(
        doc,
        "Only inventoried categories are passed to Grounding DINO for open-set localization (Liu et al. "
        "2024b), reducing prompt competition relative to detecting a large fixed vocabulary. SAM 2 refines "
        "each retained box into an object mask (Ravi et al. 2024). Valid depth pixels inside the mask are "
        "back-projected with K_t and transformed by T_t; robust depth statistics remove edge leakage and "
        "produce a metric centroid, extent, and covariance. A SigLIP embedding provides appearance "
        "evidence for association (Zhai et al. 2023). Ambiguous crops alone are returned to the VLM for "
        "verification, limiting both cost and confirmation bias."
    )
    add_equation(
        doc,
        "q_j^t = {s_vlm, s_det, s_mask, r_depth, mu_j, Sigma_j, a_j, parent_j}",
        3,
    )
    add_para(
        doc,
        "The observation reliability vector includes VLM confidence s_vlm, detector score s_det, mask "
        "quality s_mask, valid-depth ratio r_depth, metric geometry, appearance, and a candidate support "
        "parent. The parent is selected by combining 3D containment or proximity with the currently "
        "inspected fixture identity. This prevents a television visible behind a table from being attached "
        "to the tabletop merely because both occur in the same image."
    )

    add_heading(doc, "Calibrated Multi-Evidence Belief Update", 2)
    add_para(
        doc,
        "Raw confidence scores from heterogeneous models are not directly comparable. On held-out "
        "validation scenes, we fit monotonic temperature or logistic calibrators without using test-scene "
        "labels (Guo et al. 2017). At runtime, a proposal's positive evidence is a reliability-weighted "
        "combination of calibrated semantics, mask-supported geometry, appearance consistency, support "
        "compatibility, and repeated observation."
    )
    add_equation(
        doc,
        "e_j^+ = sigmoid(theta^T [cal(s_vlm), cal(s_det), s_mask, r_depth, v_cov, k_temp] + b)",
        4,
    )
    add_para(
        doc,
        "Here v_cov describes how well the candidate is observed and k_temp rewards independent temporal "
        "confirmation. A high-confidence proposal can create a track immediately; a weak proposal must be "
        "confirmed in multiple consistent observations. This asymmetric birth rule favors recall without "
        "turning one-frame VLM hypotheses into persistent objects."
    )
    add_para(
        doc,
        "Association uses gated class compatibility, Mahalanobis center distance, cosine appearance "
        "distance, extent overlap, and support consistency. The one-to-one assignment cost is"
    )
    add_equation(
        doc,
        "C(i,j) = l_g d_M(i,j) + l_a[1-cos(a_i,a_j)] + l_s d_cls(i,j) + l_p 1[parent_i != parent_j]",
        5,
    )
    add_para(
        doc,
        "with hard gates that reject physically implausible matches. Persistent identity is allowed to "
        "survive a large displacement or parent change only when appearance and category evidence remain "
        "strong; otherwise a new identity is created. Matched beliefs are updated by reliability-weighted "
        "Bayesian filtering. The event type is update for small changes, move for significant geometric "
        "change, and reparent when a support transition is confirmed."
    )
    add_para(
        doc,
        "Absence requires evidence, not merely a missing detection. We project an existing object's "
        "geometry into the current camera and test whether it falls within the valid image region, is not "
        "occluded by nearer measured depth, and receives sufficient pixel coverage. Only then does a "
        "miss contribute negative evidence."
    )
    add_equation(
        doc,
        "logit p_i^exist(t) = logit p_i^exist(t-1) + e_i^+ - 1[visible_i] e_i^-",
        6,
    )
    add_para(
        doc,
        "Several visible misses are required before a remove event is committed; occluded or unobserved "
        "objects retain their prior belief with increasing staleness. This visibility gate directly "
        "addresses false forgetting caused by viewpoint changes and partial observations."
    )

    add_heading(doc, "Persistent Delta Graph", 2)
    add_para(
        doc,
        "The dynamic layer records events (add, update, move, reparent, remove) with source frame, timestamp, "
        "evidence summary, and persistent identity. The current graph is a deterministic materialization "
        "of the baseline plus accepted events. Static fixture nodes remain direct children of the floor or "
        "room hierarchy; fine-grained objects are attached directly to their table, refrigerator, shelf, "
        "or container. A globally unique external identifier is stable across graph revisions even when "
        "internal clustering identifiers change. This contract permits downstream planners to query "
        "current contents while preserving traceability to metric observations."
    )
    add_para(
        doc,
        "Because deltas are session-scoped, an unsuccessful experiment can be removed without reconstructing "
        "the baseline. Validated sessions can be merged by replaying their events in timestamp order and "
        "resolving conflicts through belief confidence and freshness. The representation therefore supports "
        "both deployment and controlled experimentation with ablated update rules."
    )

    add_heading(doc, "Uncertainty-Aware Active Inspection", 2)
    add_para(
        doc,
        "PBD-AG converts graph uncertainty into an inspection objective. Candidate views are sampled from "
        "known-free occupancy cells around the footprint and bounding box of a target fixture, not from its "
        "center. Candidates must satisfy robot clearance, standoff, line-of-sight, camera-height, and view-"
        "angle constraints. A path planner estimates travel cost and rejects unreachable candidates. For a "
        "candidate v, the utility is"
    )
    add_equation(
        doc,
        "U(v) = sum_i w_i E[H(b_i)-H(b_i | z_v)] + l_c Cov(v) - l_d Dist(v) - l_r Risk(v) - l_q Repeat(v)",
        7,
    )
    add_para(
        doc,
        "where w_i is task relevance, H is entropy over semantic, existence, and parent beliefs, Cov(v) "
        "approximates visible fixture surface, Dist(v) is path length, Risk(v) combines obstacle clearance "
        "and unknown-space exposure, and Repeat(v) penalizes recently uninformative views. Expected entropy "
        "reduction is approximated from current belief, predicted visibility, range-dependent depth quality, "
        "and empirical detector recall on validation data. No test ground truth is used."
    )
    add_para(
        doc,
        "Inspection targets have priority over frontiers whenever an uninspected or high-uncertainty fixture "
        "exists. Generic frontier goals are introduced only after fixture queries are satisfied or no safe "
        "inspection view is reachable. During execution, a progress monitor detects negligible displacement, "
        "oscillation, or timeout over a fixed horizon, blacklists the failed local goal, and requests the next "
        "candidate. This prevents narrow passages from consuming the remainder of the sensing budget."
    )
    add_para(
        doc,
        "At an accepted view, the robot waits for pose stabilization and captures a synchronized RGB-D burst. "
        "Frames are scored by sharpness, valid-depth support over the fixture region, exposure, motion, and "
        "view coverage; only the best frame is committed to fine-grained inference. The higher-resolution "
        "inspection image changes observation quality but not the representation or evaluation protocol."
    )
    add_algorithm(doc)

    add_heading(doc, "System Integration and Complexity", 2)
    add_para(
        doc,
        "The mapping, graph, navigation-handoff, inspection, and publication components communicate through "
        "versioned files and explicit coordinate-frame metadata. Navigation consumes only occupancy maps and "
        "metric goals; it is not credited as a perception contribution. In simulation, shortest-path or Nav2-"
        "equivalent execution can be used, but every active policy receives the same navigator, collision model, "
        "and failure rule. In physical experiments, LiDAR supplies the navigation occupancy map while RGB-D "
        "supplies open-vocabulary 3D semantics."
    )
    add_para(
        doc,
        "For N active tracks and M observations, gated association is O(NM) before one-to-one selection. "
        "View scoring is O(KN_v) for K reachable candidates and N_v task-relevant uncertain nodes, and can be "
        "parallelized. The baseline remains fixed in memory; storage grows linearly with accepted delta events "
        "and can be compacted by retaining periodic materialized checkpoints plus the subsequent event suffix."
    )

    add_heading(doc, "Experiments", 1)
    add_para(
        doc,
        "This section specifies the complete evaluation protocol. Numerical cells marked TBD are intentionally "
        "left blank until all baselines, seeds, and physical trials have completed. Pilot runs are used only for "
        "debugging and hyperparameter selection and will not be reported as final test results."
    )
    add_heading(doc, "Research Questions", 2)
    for text in [
        "RQ1: Does baseline-delta factorization improve static object and relation recovery relative to open-vocabulary mapping baselines under identical posed RGB-D input?",
        "RQ2: Does visibility-aware calibrated updating preserve identity and existence across object appearance, disappearance, motion, and cross-support transfer?",
        "RQ3: Does graph-uncertainty inspection reach a target persistent-graph quality with fewer views, shorter paths, and fewer VLM calls than frontier, language-value, and geometry-only strategies?",
        "RQ4: How robust is PBD-AG to pose drift, depth corruption, missed detections, semantic confusion, and communication delay?",
        "RQ5: Do the gains transfer from simulation to a physical mobile service-robot platform?",
    ]:
        p = doc.add_paragraph(style="Normal")
        p.paragraph_format.left_indent = Inches(0.10)
        p.add_run(text)

    add_heading(doc, "Environments and Ground Truth", 2)
    add_para(
        doc,
        "Simulation uses photorealistic service environments in OmniGibson/BEHAVIOR, including hotel suites, "
        "meeting rooms, offices, and pantry-like spaces (Li et al. 2022). Each scene contains stable fixtures "
        "and scripted dynamic episodes with object appearance, disappearance, within-support motion, and "
        "cross-support transfer. Simulator object poses and identities generate ground truth only after rollout "
        "and only for evaluation. A manual audit removes non-rendered, inaccessible, or ontology-mismatched "
        "entities before the benchmark is frozen; the audit log and excluded IDs are published."
    )
    add_para(
        doc,
        "Physical validation uses a mobile base carrying an RGB-D camera and 3D/2D LiDAR in a real service "
        "environment. The static baseline is prepared once and inspected manually. Dynamic episodes are staged "
        "with independently measured object identities and support transitions. Each trial starts from a defined "
        "pose, uses the same path and model-call budget as its paired baseline, and is repeated with at least "
        "[TBD] seeds or arrangements. Real data are split into validation and held-out test zones to prevent "
        "threshold selection on evaluation objects."
    )

    add_heading(doc, "Protocols and Baselines", 2)
    add_para(
        doc,
        "We use three non-interchangeable protocols. (P1) Static shared replay gives every mapper the same posed "
        "RGB-D sequence and query vocabulary. It compares ConceptGraphs, optional ConceptFusion/HOV-SG, and the "
        "static materialization of PBD-AG. (P2) Dynamic shared observation supplies every memory method the same "
        "ordered RGB-D stream with scripted changes. It compares DynaMem, append-only and last-observation "
        "controls, and PBD-AG. (P3) Active independent rollout lets each policy choose its own actions, while "
        "fixing scene, start pose, navigator, collision constraints, maximum path length, maximum observations, "
        "and VLM-call budget. It compares PBD-AG inspection with VLFM, frontier, nearest-fixture, random, and "
        "geometry-only strategies. Results from P1/P2 are never presented as active-policy gains."
    )
    add_table(
        doc,
        ["Method", "Role", "Official code", "Input parity", "Fidelity label"],
        [
            ["ConceptGraphs", "Static graph", "Pinned", "P1 posed RGB-D", "Official/adapted I/O"],
            ["DynaMem", "Dynamic memory", "Pinned", "P2 RGB-D stream", "Official/adapted I/O"],
            ["VLFM", "Active exploration", "Pinned", "P3 independent", "Official backend/adapted rollout"],
            ["PBD-AG", "Full method", "Ours", "P1/P2/P3", "Full"],
            ["Ablations", "Mechanism tests", "Ours", "Matched protocol", "Controlled"],
        ],
        "Table 1: Primary baselines and fairness protocol. Final paper will report repository commit, weight hash, and adaptation boundary for every method.",
    )

    add_heading(doc, "Metrics", 2)
    add_para(
        doc,
        "Static graph quality is measured by object precision, recall, and F1; count mean absolute error; mask "
        "IoU; centroid and extent error; support-parent accuracy; relation F1; and graph edit distance. Dynamic "
        "memory is measured by IDF1, ID switches, existence-state F1, false deletion and stale retention rates, "
        "move/reparent accuracy, and detection delay in frames and seconds. Active inspection is measured by "
        "graph F1 and uncertainty calibration as a function of views, path length, wall-clock time, and VLM calls; "
        "we report area under the quality-budget curve and budget required to reach fixed quality thresholds."
    )
    add_para(
        doc,
        "Navigation diagnostics include success rate, collision count, goal blacklisting, oscillation events, and "
        "distance traveled without graph gain. Calibration is evaluated with expected calibration error and "
        "Brier score for existence and class beliefs. Systems metrics include per-stage latency, GPU memory, disk "
        "growth, network load, and API cost. We report mean, standard deviation, and 95% bootstrap confidence "
        "intervals over scenes and seeds. Paired bootstrap or permutation tests are applied where runs share scene "
        "and initial condition, with Holm correction across primary comparisons."
    )

    add_heading(doc, "Implementation Details", 2)
    add_para(
        doc,
        "All methods use the same camera calibration, depth scale, world-frame convention, and evaluation "
        "taxonomy. Official baseline environments are isolated and pinned to immutable commits; model weights "
        "are identified by SHA256. Each official baseline first passes a 20-frame smoke test checking model "
        "loading, non-empty output, depth units, coordinate transforms, and ground-truth isolation. Hyperparameters "
        "are selected on validation scenes and frozen before test rollout. PBD-AG uses a fixed VLM version and "
        "prompt, Grounding DINO for phrase grounding, SAM 2 for masks, SigLIP for appearance, and depth "
        "back-projection for metric proposals. Full versions, thresholds, and hardware will be inserted here after "
        "the experiment lock: [TBD IMPLEMENTATION TABLE]."
    )

    add_heading(doc, "Main Results", 2)
    add_table(
        doc,
        ["Method", "Obj. F1 up", "Center m down", "Parent Acc. up", "Edge F1 up", "GED down"],
        [
            ["ConceptGraphs", "TBD", "TBD", "TBD", "TBD", "TBD"],
            ["HOV-SG (optional)", "TBD", "TBD", "TBD", "TBD", "TBD"],
            ["PBD-AG static", "TBD", "TBD", "TBD", "TBD", "TBD"],
        ],
        "Table 2: Static shared-replay scene-graph quality (P1). Best and second-best values will be bolded and underlined after all seeds complete.",
    )
    add_para(
        doc,
        "Planned analysis for RQ1 will separate semantic failure, instance over-segmentation, geometric error, "
        "and relation error. In addition to aggregate scores, per-class results will show whether improvements "
        "are concentrated in easy large fixtures or extend to small task-relevant objects."
    )
    add_table(
        doc,
        ["Method", "IDF1 up", "Exist. F1 up", "ID Sw. down", "Delay down", "False del. down"],
        [
            ["DynaMem", "TBD", "TBD", "TBD", "TBD", "TBD"],
            ["Append-only", "TBD", "TBD", "TBD", "TBD", "TBD"],
            ["Last observation", "TBD", "TBD", "TBD", "TBD", "TBD"],
            ["PBD-AG", "TBD", "TBD", "TBD", "TBD", "TBD"],
        ],
        "Table 3: Dynamic shared-observation memory quality (P2). Delay is reported separately for appearance, disappearance, movement, and reparenting.",
    )
    add_para(
        doc,
        "RQ2 will test the central persistence hypothesis: a method should react quickly to true change while "
        "not deleting objects that were merely occluded. We will therefore plot existence belief around every "
        "change event and report survival under controlled occlusion durations."
    )
    add_table(
        doc,
        ["Policy", "Graph F1 up", "AUC up", "Views down", "Path m down", "VLM calls down", "Nav succ. up"],
        [
            ["Random", "TBD", "TBD", "TBD", "TBD", "TBD", "TBD"],
            ["Frontier", "TBD", "TBD", "TBD", "TBD", "TBD", "TBD"],
            ["VLFM", "TBD", "TBD", "TBD", "TBD", "TBD", "TBD"],
            ["Geometry-only", "TBD", "TBD", "TBD", "TBD", "TBD", "TBD"],
            ["PBD-AG", "TBD", "TBD", "TBD", "TBD", "TBD", "TBD"],
        ],
        "Table 4: Active independent-rollout efficiency (P3) under equal path, frame, and VLM-call budgets.",
    )
    add_para(
        doc,
        "For RQ3, quality-budget curves are more informative than a single endpoint. We will report whether a "
        "policy obtains early gains from high-value fixture inspection, whether it later saturates, and how much "
        "travel is wasted on unreachable or repeated views."
    )

    add_heading(doc, "Ablation and Robustness", 2)
    add_table(
        doc,
        ["Variant", "Obj. F1", "Exist. F1", "IDF1", "Parent Acc.", "AUC"],
        [
            ["Full PBD-AG", "TBD", "TBD", "TBD", "TBD", "TBD"],
            ["From-scratch remap", "TBD", "TBD", "TBD", "TBD", "TBD"],
            ["Append-only", "TBD", "TBD", "TBD", "TBD", "TBD"],
            ["No calibration", "TBD", "TBD", "TBD", "TBD", "TBD"],
            ["No visibility gate", "TBD", "TBD", "TBD", "TBD", "TBD"],
            ["No persistent ID", "TBD", "TBD", "TBD", "TBD", "TBD"],
            ["Geometry-only view", "TBD", "TBD", "TBD", "TBD", "TBD"],
        ],
        "Table 5: Mechanism ablations. Each row changes one component while retaining the same protocol and observation budget.",
    )
    add_para(
        doc,
        "Robustness experiments independently vary translational and rotational pose noise, depth dropout, "
        "semantic false positives and false negatives, missing-frame bursts, and communication delay. A second "
        "factorial subset combines pose and semantic noise to reveal interactions. We expect baseline-delta "
        "maintenance to be most sensitive to systematic frame misalignment, while visibility-gated evidence "
        "should specifically reduce false removal under depth and detection failure. These hypotheses are stated "
        "before test execution; the final manuscript will report all outcomes, including negative results."
    )
    add_table(
        doc,
        ["Noise", "Level", "Obj. F1", "Center m", "IDF1", "ECE"],
        [
            ["Pose translation", "0 / TBD / TBD m", "TBD", "TBD", "TBD", "TBD"],
            ["Pose yaw", "0 / TBD / TBD deg", "TBD", "TBD", "TBD", "TBD"],
            ["Depth dropout", "0 / TBD / TBD %", "TBD", "TBD", "TBD", "TBD"],
            ["Detection miss", "0 / TBD / TBD %", "TBD", "TBD", "TBD", "TBD"],
            ["Frame delay", "0 / TBD / TBD s", "TBD", "TBD", "TBD", "TBD"],
        ],
        "Table 6: Robustness protocol and results placeholder. Levels will be fixed from validation data before final test runs.",
    )

    add_heading(doc, "Physical-Robot Validation", 2)
    add_para(
        doc,
        "The physical study evaluates end-to-end persistence rather than manipulation success, which depends on "
        "a separate embodied planner and controller. The robot loads the approved baseline, localizes in its map, "
        "receives or selects a fixture inspection goal, navigates to a reachable view, acquires synchronized RGB-D, "
        "updates the dynamic graph, and publishes the new revision. Trials include repeated tabletop inventory, "
        "object removal and replacement, and transfer between two fixtures. We report perception quality, identity "
        "continuity, navigation success, total time, and graph-publication latency. Qualitative panels will show "
        "the baseline, selected viewpoint, observation masks, 3D proposals, and before/after graph."
    )
    add_para(
        doc,
        "[TBD RESULTS PARAGRAPH] Insert the number of environments, trials, successful inspections, aggregate "
        "metrics, confidence intervals, and the largest simulation-to-real performance gap. Do not claim mobile "
        "manipulation success unless the corresponding downstream execution is evaluated under a separate metric."
    )

    add_heading(doc, "Qualitative Analysis and Failure Modes", 2)
    add_para(
        doc,
        "The final qualitative analysis will organize failures by causal stage rather than showing isolated "
        "examples. Perception failures include VLM omissions or hallucinations, detector phrase competition, mask "
        "merging, and invalid depth. Memory failures include incorrect long-range association, delayed deletion, "
        "and support ambiguity. Planning failures include no safe view, occupancy-map incompleteness, narrow-passage "
        "oscillation, and a nominally visible but practically poor camera angle. For each case we will provide the "
        "raw image, predicted mask, depth support, belief history, selected action, and ground-truth event."
    )

    add_heading(doc, "Limitations and Broader Impact", 1)
    add_para(
        doc,
        "PBD-AG assumes that runtime localization can be expressed in the baseline frame; severe uncorrected drift "
        "can make otherwise sound evidence appear inconsistent. The current hierarchy emphasizes fixtures and "
        "their contents and does not fully model deformable objects, articulated state, liquid quantity, or fine "
        "contact relationships. Open-vocabulary components inherit category bias and may remain overconfident in "
        "unfamiliar domains. Active inspection also depends on a sufficiently complete free-space map and may be "
        "unable to obtain a top-down view with a fixed camera. These limitations motivate explicit localization "
        "uncertainty, articulated-state models, and viewpoint-aware sensor placement."
    )
    add_para(
        doc,
        "Persistent visual memory raises privacy and data-governance concerns in workplaces and homes. A deployed "
        "system should minimize retained imagery, store compact geometric evidence where possible, apply access "
        "control and retention limits, and expose uncertainty rather than presenting inferred object state as "
        "certain fact. The method is intended to support perception and planning; safety-critical motion and "
        "manipulation require independent collision checking and human override."
    )

    add_heading(doc, "Conclusion", 1)
    add_para(
        doc,
        "We presented PBD-AG, a persistent embodied world-perception framework that separates a verified static "
        "spatial-semantic baseline from confidence-aware dynamic graph deltas. Its observation model grounds "
        "open-vocabulary hypotheses in segmented RGB-D geometry, while visibility-aware temporal updating preserves "
        "identity and avoids interpreting occlusion as disappearance. Its active inspection policy closes the loop "
        "between relational uncertainty and safe, reachable sensing. Together, these components define a world "
        "representation that can remain stable enough for navigation and querying yet responsive enough to support "
        "long-horizon service tasks in changing environments."
    )
    add_para(
        doc,
        "[TBD FINAL EVIDENCE SENTENCE] After all preregistered experiments complete, summarize only statistically "
        "supported improvements in static graph quality, dynamic identity/existence tracking, observation efficiency, "
        "robustness, and real-robot transfer. The broader objective is to move embodied world perception from "
        "one-shot reconstruction toward auditable, uncertainty-aware memory maintenance that provides reliable "
        "state for continual navigation, reasoning, and manipulation."
    )

    add_heading(doc, "References", 1)
    for _, ref in REFERENCES:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.12)
        p.paragraph_format.first_line_indent = Inches(-0.12)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(ref)
        r.font.size = Pt(8)

    # Document properties must not identify the author in an anonymous submission.
    props = doc.core_properties
    props.title = TITLE
    props.subject = "Anonymous AAAI working manuscript"
    props.author = "Anonymous"
    props.last_modified_by = "Anonymous"
    props.comments = "Working draft with explicit TBD result placeholders."
    props.keywords = "persistent scene graph, active perception, service robotics"
    return doc


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    document = build_document()
    document.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
