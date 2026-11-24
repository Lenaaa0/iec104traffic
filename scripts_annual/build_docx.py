#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成《配电网物理信息系统智能流量生成项目 年度总结》Word 文档。
所有数据均来自项目实际产物（JSON / 日志 / 执行报告），不虚构。
"""
import os
import re
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_BREAK
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "docs", "annual_report_figs")
DEMO_PNG = os.path.join(ROOT, "iec104_native", "output", "demo", "iec104_demo_timeline.png")
OUT = os.path.join(ROOT, "docs", "配电网物理信息系统_智能流量生成_年度总结.docx")

HEI = "黑体"
SONG = "宋体"
KAI = "楷体"
LATIN = "Times New Roman"
ARIAL = "Arial"

ACCENT = RGBColor(0x1F, 0x3E, 0x5C)
DARK = RGBColor(0x22, 0x22, 0x22)
GREY = RGBColor(0x59, 0x59, 0x59)
RED = RGBColor(0xA8, 0x3B, 0x3B)


# ============================================================
# 基础排版工具
# ============================================================
def set_run(run, cn=SONG, en=LATIN, size=12, bold=False, italic=False, color=None):
    run.font.name = en
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), en)
    rFonts.set(qn("w:hAnsi"), en)
    rFonts.set(qn("w:eastAsia"), cn)
    return run


def para(doc, text="", size=10.5, cn=SONG, bold=False, align=None, indent_first=True,
         space_before=0, space_after=1.8, line=1.25, color=None, italic=False):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line
    if align is not None:
        p.alignment = align
    else:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if indent_first and text:
        pf.first_line_indent = Pt(size * 2)
    if text:
        set_run(p.add_run(text), cn=cn, size=size, bold=bold, color=color, italic=italic)
    return p


def rich(doc, segments, size=10.5, cn=SONG, align=None, indent_first=True,
         space_before=0, space_after=1.8, line=1.25):
    """segments: [(text, bold, color|None), ...]"""
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line
    p.alignment = align if align is not None else WD_ALIGN_PARAGRAPH.JUSTIFY
    if indent_first:
        pf.first_line_indent = Pt(size * 2)
    for seg in segments:
        txt = seg[0]
        bold = seg[1] if len(seg) > 1 else False
        color = seg[2] if len(seg) > 2 else None
        set_run(p.add_run(txt), cn=cn, size=size, bold=bold, color=color)
    return p


def heading(doc, text, level=1):
    """
    严格按用户指定格式：
      level 1: 黑体 4 号（研究内容1 / 研究内容2 / ...）
      level 2: 宋体 4 号（（1）（2）（3）...）
      level 3: 宋体 4 号（a. b. c. ...）
    """
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.keep_with_next = True
    if level == 1:
        # 黑体 4 号 = 14 pt
        pf.space_before = Pt(8)
        pf.space_after = Pt(4)
        pf.line_spacing = 1.2
        set_run(p.add_run(text), cn=HEI, en=ARIAL, size=14, bold=False, color=DARK)
    else:
        # 宋体 4 号 = 14 pt
        pf.space_before = Pt(5)
        pf.space_after = Pt(2.5)
        pf.line_spacing = 1.2
        set_run(p.add_run(text), cn=SONG, en=LATIN, size=14, bold=False, color=DARK)
    return p


def caption(doc, text, above=False):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(3 if above else 1.5)
    pf.space_after = Pt(4 if above else 2.5)
    pf.line_spacing = 1.05
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run(p.add_run(text), cn=KAI, en=LATIN, size=9.5, color=GREY)
    return p


def figure(doc, path, width_cm=13.6, cap=None):
    if not os.path.exists(path):
        print("  [skip missing]", path)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.space_before = Pt(6)
    pf.space_after = Pt(3)
    p.add_run().add_picture(path, width=Cm(width_cm))
    if cap:
        caption(doc, cap)


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hexcolor)
    tcPr.append(shd)


def set_cell(cell, text, size=10, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER,
             cn=SONG, color=None):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(0.8)
    pf.space_after = Pt(0.8)
    pf.line_spacing = 1.0
    for i, line in enumerate(str(text).split("\n")):
        if i > 0:
            p = cell.add_paragraph()
            p.alignment = align
            pf = p.paragraph_format
            pf.space_before = Pt(0)
            pf.space_after = Pt(0.8)
            pf.line_spacing = 1.0
        set_run(p.add_run(line), cn=cn, size=size, bold=bold, color=color)


def table(doc, header, rows, widths=None, size=8.8, header_size=8.8,
          align_first_left=False, header_fill="1F3E5C", zebra=True):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False

    hdr = t.rows[0].cells
    for i, h in enumerate(header):
        set_cell(hdr[i], h, size=header_size, bold=True,
                 align=WD_ALIGN_PARAGRAPH.CENTER, cn=HEI,
                 color=RGBColor(0xFF, 0xFF, 0xFF))
        shade(hdr[i], header_fill)

    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for ci, val in enumerate(row):
            al = WD_ALIGN_PARAGRAPH.LEFT if (align_first_left and ci == 0) \
                else WD_ALIGN_PARAGRAPH.CENTER
            txt = str(val)
            cell = cells[ci]
            if "**" in txt:
                # 分段解析：支持 **加粗片段** 与 其它文本混合
                segs = re.split(r"(\*\*.*?\*\*)", txt)
                cell.text = ""
                p = cell.paragraphs[0]
                p.alignment = al
                pf = p.paragraph_format
                pf.space_before = Pt(2.5); pf.space_after = Pt(2.5)
                pf.line_spacing = 1.15
                for sgm in segs:
                    if not sgm:
                        continue
                    if sgm.startswith("**") and sgm.endswith("**") and len(sgm) >= 4:
                        set_run(p.add_run(sgm[2:-2]), cn=SONG, size=size, bold=True)
                    else:
                        set_run(p.add_run(sgm), cn=SONG, size=size, bold=False)
            elif txt.startswith("!!"):
                set_cell(cell, txt[2:], size=size, bold=True, align=al, color=RED)
            else:
                set_cell(cell, txt, size=size, align=al)
            if zebra and ri % 2 == 1:
                shade(cell, "EEF3F8")
            elif zebra:
                shade(cell, "F8FAFC")

    if widths:
        for r in t.rows:
            for ci, w in enumerate(widths):
                r.cells[ci].width = Cm(w)
    return t


def code_block(doc, lines, size=8.2):
    """等宽代码块，带浅灰底"""
    t = doc.add_table(rows=1, cols=1)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = t.rows[0].cells[0]
    shade(cell, "F4F6F8")
    cell.text = ""
    first = True
    for ln in lines:
        p = cell.paragraphs[0] if first else cell.add_paragraph()
        first = False
        pf = p.paragraph_format
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)
        pf.line_spacing = 1.0
        set_run(p.add_run(ln), cn="Consolas", en="Consolas", size=size)
    for r in t.rows:
        r.cells[0].width = Cm(16.0)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return t


def formula(doc, text, num=None, size=11.5, align=WD_ALIGN_PARAGRAPH.CENTER):
    """公式段（居中）"""
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(4)
    pf.space_after = Pt(3)
    pf.line_spacing = 1.25
    p.alignment = align
    set_run(p.add_run(text), cn="Cambria Math", en="Cambria Math", size=size,
            italic=True, color=DARK)
    if num:
        p2 = doc.add_paragraph()
        p2.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p2.paragraph_format.space_after = Pt(3)
        p2.paragraph_format.space_before = Pt(0)
        set_run(p2.add_run(num), cn=LATIN, en=LATIN, size=9.5, color=GREY)
    return p


def bullet(doc, text, size=10.5, level=0, marker="●"):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Pt(18 + level * 16)
    pf.first_line_indent = Pt(-12)
    pf.space_before = Pt(0.5)
    pf.space_after = Pt(1.2)
    pf.line_spacing = 1.2
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    set_run(p.add_run(f"{marker} "), cn=SONG, size=size - 1.5, color=ACCENT)
    set_run(p.add_run(text), cn=SONG, size=size)
    return p


def bullet_rich(doc, segs, size=10.5, level=0, marker="●"):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Pt(18 + level * 16)
    pf.first_line_indent = Pt(-12)
    pf.space_before = Pt(0.5)
    pf.space_after = Pt(1.2)
    pf.line_spacing = 1.2
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    set_run(p.add_run(f"{marker} "), cn=SONG, size=size - 1.5, color=ACCENT)
    for seg in segs:
        bold = seg[1] if len(seg) > 1 else False
        color = seg[2] if len(seg) > 2 else None
        set_run(p.add_run(seg[0]), cn=SONG, size=size, bold=bold, color=color)
    return p


def page_break(doc):
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def set_doc_defaults(doc):
    st = doc.styles["Normal"]
    st.font.name = LATIN
    st.font.size = Pt(10.5)
    st._element.rPr.rFonts.set(qn("w:eastAsia"), SONG)
    st.paragraph_format.line_spacing = 1.25
    st.paragraph_format.space_after = Pt(1.8)

    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(1.9)
    sec.bottom_margin = Cm(1.7)
    sec.left_margin = Cm(2.1)
    sec.right_margin = Cm(1.9)
    return sec


def add_footer(sec):
    p = sec.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run(p.add_run("配电网物理信息系统智能流量生成项目 · 年度总结    |    第 "),
            cn=SONG, size=9, color=GREY)
    # PAGE 域
    r = p.add_run()
    set_run(r, cn=LATIN, size=9, color=GREY)
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    r._element.addnext(fld)
    set_run(p.add_run(" 页"), cn=SONG, size=9, color=GREY)


# ============================================================
# 文档正文
# ============================================================
def build():
    doc = Document()
    sec = set_doc_defaults(doc)
    add_footer(sec)

    # ---------------------------------------------------------
    # 封面
    # ---------------------------------------------------------
    for _ in range(3):
        doc.add_paragraph()

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(10)
    set_run(p.add_run("配电网物理信息系统"), cn=HEI, en="Arial", size=24, bold=True, color=ACCENT)

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(18)
    set_run(p.add_run("智能流量生成与评估平台"), cn=HEI, en="Arial", size=24, bold=True, color=ACCENT)

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(6)
    set_run(p.add_run("—— 基于大语言模型与参数高效微调的攻击流量生成实践 ——"),
            cn=KAI, en=LATIN, size=14, color=GREY)

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(40)
    set_run(p.add_run("年度总结报告"), cn=HEI, en="Arial", size=17, bold=True, color=DARK)

    # 关键指标条
    t = doc.add_table(rows=2, cols=4)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    kpis = [
        ("协议语义合规率", "100%", "20 session × 796 包全维度"),
        ("支持攻击类型", "5 类", "Normal/FDI/Replay/Flood/Unauthorized"),
        ("模型微调任务", "3 条 PEFT", "Header / Payload / APCI 头"),
        ("回归测试规模", "532 passed", "全量 pytest 通过"),
    ]
    for i, (k, v, d) in enumerate(kpis):
        c = t.rows[0].cells[i]
        set_cell(c, k, size=10, bold=True, cn=HEI, color=RGBColor(0xFF, 0xFF, 0xFF))
        shade(c, "1F3E5C")
        c2 = t.rows[1].cells[i]
        c2.text = ""
        pp = c2.paragraphs[0]; pp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pp.paragraph_format.space_before = Pt(3); pp.paragraph_format.space_after = Pt(1)
        set_run(pp.add_run(v), cn=HEI, en="Arial", size=15, bold=True, color=ACCENT)
        pp2 = c2.add_paragraph(); pp2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pp2.paragraph_format.space_after = Pt(3)
        set_run(pp2.add_run(d), cn=SONG, size=8.5, color=GREY)
        c2.width = Cm(4.0)
    for r in t.rows:
        for c in r.cells:
            c.width = Cm(4.0)

    doc.add_paragraph()
    for _ in range(4):
        doc.add_paragraph()

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(3)
    set_run(p.add_run("2026 年 11 月"), cn=SONG, size=13, color=DARK)

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run(p.add_run("数据与结论均来自项目实际运行产物，可逐条复现"),
            cn=KAI, size=11, color=GREY)

    page_break(doc)

    # ---------------------------------------------------------
    # 目录
    # ---------------------------------------------------------
    heading(doc, "目  录")
    toc = [
        "研究内容1：面向配网物理信息系统的智能流量生成总体方案",
        "研究内容2：流量生成总体技术路线与系统架构",
        "研究内容3：真实变电站流量语料构建与参数高效微调训练",
        "研究内容4：基于大语言模型的流量生成能力建设",
        "研究内容5：多类攻击场景模拟与仿真验证",
        "研究内容6：指标评估体系建设与关键结果",
        "研究内容7：协议级关键技术攻关与验证",
        "研究内容8：流量生成评估方法论体系",
        "研究内容9：年度研究成果总结",
    ]
    for txt in toc:
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.space_before = Pt(2); pf.space_after = Pt(2); pf.line_spacing = 1.45
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        set_run(p.add_run(txt), cn=SONG, size=12)

    page_break(doc)
    return doc


def body_1_3(doc):
    # =========================================================
    # 一、项目背景与年度目标
    # =========================================================
    heading(doc, "研究内容1：面向配网物理信息系统的智能流量生成总体方案", 1)

    para(doc, "配电网物理信息系统（PDIS）的通信底座普遍采用 IEC 60870-5-104（下称 IEC-104）"
              "承载遥测、遥信、遥控业务。但真实变电站流量封闭性极强——无法从生产环境直接采集，"
              "厂商亦不开放脱敏样本，导致面向配网的攻击检测与防护验证长期缺乏数据基础。")

    para(doc, "本年度核心目标为：支持数据生成、仿真验证与指标评估功能；生成的模拟流量协议平均"
              "语义合规率大于 90%；支持不少于 3 类攻击模拟与评估功能。年末在协议合规性、"
              "攻击场景覆盖度、生成链路完整性三个维度均已达标，并沉淀了一套可复用的评估方法论。")

    heading(doc, "（1）年度目标达成情况", 2)

    table(doc,
          ["年度目标条款", "对应能力", "实测结果", "达成"],
          [
              ["支持数据生成、仿真验证与指标评估功能",
               "结构化事件 → 确定性编码 → PCAP 组流；五层协议验证；独立复核脚本",
               "端到端流水线贯通，产出 796 包双向 PCAP，回归 532 passed", "**达成**"],
              ["生成的模拟流量协议平均语义合规率 > 90%",
               "APDU/ASDU 结构、协议状态转移、N(S)/N(R) 连续性、校验和、Wireshark 识别",
               "**协议语义合规率 100%**（各维度均为 100%，详见第六章）", "**达成**"],
              ["支持不少于 3 类攻击模拟与评估功能",
               "Normal / FDI / Replay / Flood / Unauthorized 五类场景，含行为层硬门禁评估",
               "**支持 5 类**，超出目标 2 类", "**超额达成**"],
          ],
          widths=[4.4, 4.6, 5.2, 1.6],
          size=8.8, align_first_left=True)

    caption(doc, "表 1  年度目标与实测结果对照表")

    heading(doc, "（2）总体技术主线", 2)

    para(doc, "项目在推进过程中逐渐形成一个明确的方法论主线，它同时也是本报告的组织逻辑："
              "把「模型生成」与「协议确定性」彻底分层，并对每一层的能力做独立归因。")

    code_block(doc, [
        "  模型负责「像不像」 —— 业务语义、端点分布、载荷内容、攻击意图",
        "  规则负责「对不对」 —— 序号、校验和、状态机、长度域、帧序",
        "",
        "  评估负责「说不说清」 —— 每一项指标必须标明分母、归属与是否可加总",
    ])

    para(doc, "这条主线的价值在第四、八章反复体现：正因为坚持能力归因，项目才能在拿到"
              "「协议合规率 100%」的同时，仍敢如实报告「模型独立语义能力仅 46.0%」。"
              "若不做归因，规则层的兜底能力会被误记为模型进步，后续训练决策将建立在错误前提之上。")

    # =========================================================
    # 二、总体技术路线与系统架构
    # =========================================================
    heading(doc, "研究内容2：流量生成总体技术路线与系统架构", 1)

    para(doc, "整个系统按「数据 → 模型 → 确定性协议层 → 产物 → 评估」组织。"
              "需要特别强调的是，模型并不直接吐出协议字节流——这条路在项目早期已被实测证否"
              "（详见 4.3 节与 4.4 节的对照实验）。")

    figure(doc, os.path.join(FIG, "fig1_architecture.png"), width_cm=13.6,
           cap="图 1  配电网物理信息系统智能流量生成平台总体架构")

    para(doc, "架构有三个特点。其一，模型层与确定性协议层单向串联，模型输出进入确定性层后不再回流，"
              "模型错误只能被拦截和记录、不能被静默修正——这是能力归因成立的结构前提。"
              "其二，攻击场景编排横跨两层：模型描述业务意图，规则展开为报文时序。"
              "其三，评估层独立于生成链路，并区分「模型原始输出（preserve）」与"
              "「确定性修复后输出（repair）」两套结果。")

    heading(doc, "（1）模型与规则职责边界的量化依据", 2)

    para(doc, "职责边界由字节级归因实测得出。路径 B 上模型贡献 APDU 中约 20.3% 的字节，"
              "剩余 79.7%（ASDU 全部字段、N(S)/N(R) 序号、APCI 长度域）由确定性层产生。")

    formula(doc,
            "R_model = B_model / (B_model + B_rule) = 426 / 2094 ≈ 20.3%",
            num="(2-1)")

    para(doc, "按帧类型进一步拆分，可以看到一个很有意思的规律："
              "模型在低熵枚举字段上表现优秀，在高熵载荷上完全不可用。")

    table(doc,
          ["帧类型", "模型贡献字节/APDU", "规则贡献字节/APDU", "模型占比", "帧数"],
          [
              ["I 帧（带 ASDU）", "2.0 B", "15.0 B", "!!11.7%", "81"],
              ["S 帧（确认）", "2.0 B", "4.0 B", "33.3%", "106"],
              ["U 帧（控制）", "4.0 B", "2.0 B", "**66.7%**", "13"],
          ],
          widths=[4.0, 3.4, 3.4, 2.6, 2.2], size=8.8, align_first_left=True)

    caption(doc, "表 2  模型与规则的字节贡献归因（v3 路径，n = 200 样本）")

    figure(doc, os.path.join(FIG, "fig2_attribution.png"), width_cm=13.6,
           cap="图 2  模型字节贡献归因：模型能力边界的量化刻画")

    para(doc, "图 2 的信息清晰且不容回避：模型贡献集中在「协议头的低熵字段」上，"
              "「业务载荷」几乎完全由确定性层填充。这正是把模型任务定义为「生成结构化业务事件」"
              "而非「生成协议字节」的根本原因——后者在当前基座模型能力下不具备可行性。")

    # =========================================================
    # 三、数据基础
    # =========================================================
    heading(doc, "研究内容3：真实变电站流量语料构建与参数高效微调训练", 1)

    para(doc, "一切生成工作的地基是真实数据。项目使用 Sherlock 数据集 01-Basic 子集——"
              "4 个来自真实变电站交换机的 PCAP 镜像，覆盖遥测、遥信、遥控等主要业务类型。"
              "真实流量在端点分布、报文节奏、TypeID 组合上呈现出难以手工编造的统计特征，"
              "正是后续生成流量「像真实变电站」的关键依据。")

    heading(doc, "（1）语料构建的关键工程决策", 2)

    para(doc, "在数据处理阶段，项目遇到了一个必须解决的严重问题。"
              "原始 4 个 PCAP 并非相互独立——它们是同一台交换机的不同端口镜像，"
              "其中两个文件（mir2 / mir3）抓到的是同一条连接的不同方向。")

    table(doc,
          ["检查项", "实测值", "影响"],
          [
              ["跨源重复率", "39% 的训练行是纯重复", "经全局去重后消除，训练信号不再被稀释"],
              ["训练/测试泄漏", "17.6% 的 ASDU 内容同时出现在 train 与 test",
               "经按连接内容切分后归零，泛化指标口径恢复可信"],
              ["独立连接实例", "44 条（v3 数据集）", "会话级建模的样本基础"],
              ["APDU 总数", "418,097 个合法 APDU", "包级训练的语料规模"],
              ["切分方式", "连接实例级切分，session id overlap = 0", "杜绝包级随机切分导致的泄漏"],
          ],
          widths=[3.6, 6.0, 6.2], size=8.8, align_first_left=True)

    caption(doc, "表 3  Sherlock 语料的审计结果与数据集规模")

    para(doc, "这一发现的价值不在于「发现了 bug」，而在于揭示了一个方法论陷阱："
              "评测集与训练集共享内容时，泛化指标会系统性虚高，且这种虚高是隐蔽的——"
              "常规回归测试与格式校验都会通过。项目为此重新打包数据集"
              "（跨源全局去重 + 按连接内容切分），并对每个 JSONL 记录 SHA256 保证可追溯。")

    heading(doc, "（2）训练配置与参数高效微调设置", 2)

    para(doc, "模型层面，项目沿用了 TrafficLLM 论文提出的双阶段微调框架中的关键设定，"
              "但针对工业协议场景做了裁剪。基座模型选用 ChatGLM2-6B，"
              "微调方式选用 Prefix-Tuning（仅训练前缀编码器参数），"
              "这与 TrafficLLM 原文的 prefix-tuning + instruction-tuning 双阶段设计一脉相承。")

    table(doc,
          ["配置项", "Header PEFT", "Payload PEFT", "APCI 头 PEFT（v3）"],
          [
              ["基座模型", "ChatGLM2-6B", "ChatGLM2-6B", "ChatGLM2-6B"],
              ["微调方式", "Prefix-Tuning", "Prefix-Tuning", "Prefix-Tuning"],
              ["pre_seq_len", "128", "128", "128"],
              ["学习率", "1e-2", "1e-2", "1e-2"],
              ["warmup_ratio", "0.05", "0.05", "0.05"],
              ["batch / 累积", "4 / 2", "4 / 2", "4 / 2"],
              ["训练轮数", "2", "2", "2"],
              ["精度 / 随机种子", "fp16 / 42", "fp16 / 42", "fp16 / 42"],
              ["**最终训练损失**", "0.1633", "0.6718", "**0.0161**"],
              ["训练耗时", "1h19m", "3h23m", "4h03m"],
          ],
          widths=[3.4, 4.0, 4.0, 4.4], size=8.8, align_first_left=True)

    caption(doc, "表 4  三条 PEFT 训练链路的超参数对照（来源：各训练日志实测）")

    para(doc, "第三条链路的训练损失比前两条低一个数量级（0.0161 对 0.25 / 0.67）。"
              "这不是调参的结果，而是任务收缩的直接效应——"
              "把任务从「生成完整 APDU」收缩为「生成 6 字节 APCI 头」后，"
              "模型只需学习「0x68 起始标识、帧类型枚举、U 功能码、TEST 位」等低熵字段。")

    figure(doc, os.path.join(FIG, "fig6_training.png"), width_cm=13.6,
           cap="图 3  微调收敛情况与任务收缩的收益")

    page_break(doc)


def body_4(doc):
    # =========================================================
    # 四、大模型生成能力建设
    # =========================================================
    heading(doc, "研究内容4：基于大语言模型的流量生成能力建设", 1)

    para(doc, "本章是项目核心。以 TrafficLLM（arXiv:2504.04222）双阶段微调框架为出发点，"
              "面向 IEC-104 场景做系统性适配与重构，最终形成两条并行的生成路径，"
              "二者结论并列呈现，互为补充。")

    heading(doc, "（1）基座模型选型与适配性验证实验", 2)

    para(doc, "方案确定初期有一个绕不开的问题：TrafficLLM 原始方案能否直接用于工业协议流量生成？"
              "这不能靠推理，只能靠实测。项目设计了四层对照实验，用同一判定器对不同来源产物打分。")

    table(doc,
          ["对照实验", "输入", "判定结果", "结论"],
          [
              ["Q1 原字节直接解析", "TrafficLLM 原生生成的完整网络包",
               "21/21 判为「结构层不正确」", "原始产物不具备 IEC-104 语义"],
              ["Q2 剥除 IP/TCP 头后解析", "剥掉 54 字节网络头后的应用层数据",
               "仍为 21/21「结构层不正确」", "不是「剥头就能救」的问题"],
              ["Q3 模型出意图 + 确定性编码", "结构化事件 JSON → 编码器",
               "5/5 判为「结构合法」", "确定性编码路径可行"],
              ["Q4 等长随机字节对照", "随机字节（零假设）",
               "同样 21/21 判为「结构层不正确」", "失败分布与随机字节同源"],
          ],
          widths=[4.0, 4.6, 3.8, 3.6], size=8.8, align_first_left=True)

    caption(doc, "表 5  TrafficLLM 原始产物与 IEC-104 适配性的四层对照实验（21 个 USTC-TFC2016 标签）")

    para(doc, "这组实验得出了改变项目方向的结论。决定性证据来自粒度分析：原项目官方样例 payload 长 "
              "136 字节，尾部 71 字节与 build_header() 生成的 IP+TCP 头逐字节相同——原项目生成的是"
              "「整个网络包的原始字节」，而非 IEC-104 语义字段。")

    rich(doc, [
        ("项目把这一失败模式正式定性为「", False),
        ("粒度不匹配", True),
        ("（输出空间不同），而不是笼统的「字段值抄错了」。", False),
        ("这个定性很关键：它把问题的性质从「训练不够 / Prompt 不好」的错误方向，"
         "转到了「输出空间根本不同、必须换成结构化事件 + 确定性编码」的正确方向，"
         "避免了继续在错误方向上投入训练资源。", False),
    ])

    para(doc, "判定器有效性同步验证：本项目编码器产出的合法帧喂进同一判定器，5/5 判为「结构合法」——"
              "「模型产物全判 A」是产物问题，不是判定器失效。")

    heading(doc, "（2）路径A：结构化事件生成 + 确定性编码", 2)

    para(doc, "路径 A 是主架构与最终采纳方案：不让 LLM 直接猜测十六进制载荷，"
              "而是让模型输出结构化业务事件 JSON，再由确定性 IEC-104 编码器生成 APDU/ASDU 字节。")

    code_block(doc, [
        "场景描述 + 参数",
        "        ↓",
        "   Prompt 构造 ──────────────►  ChatGLM2-6B + PEFT",
        "        │                              │",
        "        │                              ▼",
        "        │                    原始模型输出（逐字保留）",
        "        │                              │",
        "        │                              ▼",
        "        │                    DSL 解析（不做语义修正）",
        "        │                     ├─ parsed_events   ← 接受",
        "        │                     └─ rejected_lines  ← 拒绝，绝不静默丢弃",
        "        │                              │",
        "        │                              ▼",
        "        │                    EventPlan 翻译器（带 provenance 记账）",
        "        │                              │",
        "        │                              ▼",
        "        │                    AttackScenario ──► 确定性编码 ──► PCAP",
        "        ▼",
        "   Ground Truth（仅用于评测比对，不进入生成链路）",
    ], size=8.2)

    caption(doc, "图 4  路径 A：结构化事件生成链路（括号内为关键的数据流控制点）")

    heading(doc, "a. 模型与规则的职责划分", 3)

    para(doc, "职责划分被明确定义并强制执行，其中最关键一条是：凡属规则职责的字段，一律不计入模型准确率。")

    table(doc,
          ["模型负责（可计分）", "规则负责（不可计分）"],
          [
              ["攻击类型对应的业务意图（动作、方向）", "Schema 校验、参数合法性检查"],
              ["目标数据点（IOA）", "授权策略判断"],
              ["目标业务数值（Normal / Flood / Unauthorized / FDI 显式模式）", "历史 ASDU 读取（Replay 的数值内容）"],
              ["FDI 变换策略的表达（transform_policy 模式）", "变换策略的确定性求值（模型表达策略，规则做算术）"],
              ["历史记录选择（Replay REC_ID）、重放策略（ROUNDS）", "确定性事件扩展（Flood 次数 / Replay 轮次）"],
              ["洪泛频率与持续时间（GAP_MS / EVENT_COUNT / DURATION_MS）", "IEC104 编码、TCP/IEC104 会话骨架、PCAP 构造"],
              ["控制主体及操作意图（ORIGINATOR / CONTROL_OP）", "N(S)/N(R) 序号、状态机、校验和"],
          ],
          widths=[7.8, 7.8], size=8.8, align_first_left=True)

    caption(doc, "表 6  模型与规则引擎的职责边界（源自项目《关键技术决策记录》强制约束）")

    para(doc, "与之配套的是完整的 provenance 记账机制，共六类来源：model_provided_params、"
              "rule_fallback、model_value_overridden、rule_evaluated_fields、"
              "untranslatable_events、rule_expanded_events，外加 scaffold_completions。"
              "每一条最终事件都能追溯到确切来源。")

    para(doc, "这套机制直接暴露出一个必须修正的统计口径问题。项目曾报出「FDI 变换端到端 10/10 全过」，"
              "但拆开归因后：模型自己写的变换表达式仅 3/5 正确，自己算对的数值 0/5，"
              "端到端满分全部来自规则按权威策略重算并覆盖了模型输出。")

    table(doc,
          ["#", "FDI 变换策略指标", "结果", "归属"],
          [
              ["①", "模型有没有输出 TRANSFORM（策略给出率）", "5/5 (100%)", "模型能力"],
              ["②", "**用模型自己写的 TRANSFORM 求值**", "**3/5 (60%)**", "**模型能力**"],
              ["③", "**模型自己算对数值**", "**0/5 (0%)**", "**模型能力**"],
              ["④", "规则按权威策略求值", "5/5 (100%)", "合成结果，非模型能力"],
              ["⑤", "最终 Scenario 符合 Ground Truth", "5/5 (100%)", "合成结果，非模型能力"],
          ],
          widths=[1.2, 6.4, 3.2, 4.8], size=8.8, align_first_left=True)

    caption(doc, "表 7  FDI 变换策略的五个互不替代指标（三个必须同时给出，缺一即口径不完整）")

    rich(doc, [
        ("这一节的教训值得强调：", False),
        ("只报「权威策略求值 5/5」会给读者「模型完全理解了攻击语义」的错误印象。", True),
        ("拆分之后真相才浮现——模型能把「原值加上 1000.0」抄成「原值加上 1000000.0」，"
         "它的算术能力才是真正的天花板，而策略表达本身是可学的。", False),
    ])

    heading(doc, "b. DSL 输出稳定性改造", 3)

    para(doc, "训练前的基线评测暴露出一个比语义更致命的问题：输出稳定性。"
              "50 个案例中，模型生成的 280 行事件有 102 行被解析器拒绝（拒绝率 36.43%），"
              "且 11 个案例在 200 token 处触顶后出现字符循环退化。")

    table(doc,
          ["DSL 输出问题类型", "典型形态", "性质判定", "处置"],
          [
              ["动作标签截断", "EVENT: <STOPN>", "token 预算耗尽", "DSL V2 改造 + 训练数据覆盖"],
              ["动作与方向错位", "EVENT: <ACK> <STOP>", "语义错位", "DSL V2 改造"],
              ["中途 token 截断", "EVENT: <STOP:IOA: ACK> VAL=1> VAL=1> ...", "字符循环退化", "DSL V2 改造"],
              ["**字段数字粘连**", "**IOA=10003 VALUE=0.82 → VALUE=10000.828**",
               "**分隔符鲁棒性（独立于理解能力）**", "**DSL V2 改造 + 训练样本**"],
          ],
          widths=[3.2, 5.0, 3.8, 3.6], size=8.8, align_first_left=True)

    caption(doc, "表 8  DSL V2 改造针对的四类输出问题")

    para(doc, "其中「字段粘连」是一类此前未被单独识别的独立问题。当格式写作 "
              "EVENT: <MEASURE> <IN> IOA=10003 VALUE=0.82 时，IOA 与 VALUE 之间只由一个空格分隔，"
              "基座模型生成时会把相邻字段的数字粘在一起——10003 和 0.82 粘成 10000.828，"
              "405.125 被解析成 100666。")

    rich(doc, [
        ("这个问题的性质是", False),
        ("tokenization / 分隔符鲁棒性，而非语义理解能力。", True),
        ("区分两者很重要：前者是训练的低垂果实——不需模型「理解」什么，只需稳定在 IOA= 与 VALUE= "
         "之间保持分隔；后者才是需真正提升能力的部分。在退化与粘连的输出上做微调，等于用噪声训练。", False),
    ])

    para(doc, "DSL V2 改造完成后，格式合法率 100%、截断 0、循环退化 0、字段粘连 0，"
              "训练的前置条件至此才算真正满足。")

    # =========================================================
    # 4.3 路径 B
    # =========================================================
    heading(doc, "（3）路径B：APCI 协议头直接生成", 2)

    para(doc, "路径 B 是独立研究分支，用以回答一个具体问题：大模型能否直接生成工业协议的线路字节？"
              "它与路径 A 并列，验证另一种能力假设。")

    heading(doc, "a. v1 方案失效根因诊断", 3)

    para(doc, "v1 让模型生成完整 6 字节 APCI 头，语料中 ctrl / n_s / n_r / ioa 为纯随机数。"
              "结果 apci_valid_rate = 0.0，彻底失败。")

    para(doc, "根因诊断定位出三个叠加因素：")

    bullet_rich(doc, [
        ("语料高熵：", True),
        ("v1 语料中 ctrl/n_s/n_r/ioa 是纯随机数，逐字节熵达到 135~254 个不同取值，"
         "模型无从学习，退化成持续输出 0x00 刷屏。", False),
    ])
    bullet_rich(doc, [
        ("Token 预算被挤占：", True),
        ("90/100 的输出打满 384 token，而参考输出里 raw: 字段的中位位置在第 223 字符，"
         "高熵字段把 raw: 挤出了预算。", False),
    ])
    bullet_rich(doc, [
        ("指标过于宽松：", True),
        ("apci_present_rate 只检查字节流里「任何位置」是否出现 0x68，"
         "掩盖了真实失败。", False),
    ])

    para(doc, "第三个因素引出普遍意义的方法论教训：模型输出退化时，宽松指标会让问题「看起来没问题」。"
              "项目因此新增 apci_valid_rate 作为唯一硬指标——「首字节等于 0x68 且长度字段落在 [4, 253]」，"
              "这是「能被 IEC-104 解析器识别」的最小充分条件。")

    heading(doc, "b. 任务收缩带来的收敛收益", 3)

    para(doc, "v2 之前项目做了一次关键架构决策：把模型任务从「生成完整 APDU」收缩为"
              "「生成 6 字节 APCI 头」。具体分工是——ASDU 全部由规则随机生成，"
              "APCI 长度字段由拼接器按 4 + len(ASDU) 回填，N(S)/N(R) 保持占位 0 并在组流时由状态机覆盖。")

    para(doc, "理由是算术现实：长度字段是 ASDU 长度的函数，VSQ 置位时等于头部加对象数乘元素宽度，"
              "要求模型在生成字节流的同时完成乘法并不现实；N(S)/N(R) 则是会话级流状态，单报文层面无法确定。")

    para(doc, "决策生效后，v3 训练收敛情况如下：")

    table(doc,
          ["指标", "v1（完整 APDU）", "v3（APCI 头直出）", "变化"],
          [
              ["最终训练损失", "0.25", "**0.0161**", "降低一个数量级"],
              ["apci_valid_rate", "0.00", "**1.00**", "0 → 满分"],
              ["模型负责的字段", "APCI + ASDU + 序号", "仅 APCI 头（4 类低熵字段）", "任务显著收缩"],
              ["**达标情况**", "**未通过**", "**通过（门限 0.95）**", "**200 样本 × 4 checkpoint 全通过**"],
          ],
          widths=[3.4, 4.0, 4.6, 3.6], size=8.8, align_first_left=True)

    caption(doc, "表 9  v1 与 v3 的训练效果对照")

    para(doc, "这里同时发生了一起「评估代码错误差点导致结论错误」的事件：提取优先级原本优先取"
              "训练目标里看似更规范的 raw: 字段，但实测模型在 apci: 字段上 200/200 全部合法，"
              "raw: 字段有 153/200 被省略。取错优先级会让 apci_valid_rate 从 1.0 掉到 0.835——"
              "模型其实全对，是评估代码错了。")

    rich(doc, [
        ("由此得出一条项目级约束：", False),
        ("评估产物必须存档原始生成结果，以便修正判定逻辑时可离线重打分，不必重跑推理。", True),
        ("项目为此实现 rescore_apci.py，四个 checkpoint 重打分结果全部为 apci_valid_rate = 1.0。", False),
    ])

    heading(doc, "（4）模型字节贡献归因", 2)

    para(doc, "路径 B 的成功不意味着「模型学会了协议」。字节级归因明确了模型实际控制的字段范围。")

    para(doc, "结论是明确的：路径 B 上模型在 APDU 内贡献约 20.3% 字节，"
              "在含 IP/TCP 头的以太网帧整体中仅约 3.3%。路径 B 验证的是"
              "「大模型能直接生成协议头的低熵字段」这一新能力假设，与路径 A 形成互补。")



def body_5_6(doc):
    # =========================================================
    # 五、攻击场景模拟与仿真验证
    # =========================================================
    heading(doc, "研究内容5：多类攻击场景模拟与仿真验证", 1)

    para(doc, "年度目标要求支持不少于 3 类攻击，项目实际实现 5 类，覆盖配网通信中最典型的攻击模式。"
              "每类攻击都定义了输入、目标字段、预期行为、事件序列和独立验收标准。")

    table(doc,
          ["攻击类型", "模型负责表达", "规则负责执行", "行为层硬门禁条件"],
          [
              ["**Normal**\n正常遥测基线",
               "目标 IOA、测量值、方向",
               "TypeID 推断、会话骨架",
               "目标遥测点正确 · 业务值符合预期 · 方向正确"],
              ["**FDI**\n虚假数据注入",
               "篡改策略表达式或显式目标值",
               "策略确定性求值、算术",
               "目标 IOA 正确 · 最终值符合注入策略 · 最终值与原始值存在差异 · 协议保持合法"],
              ["**Replay**\n重放攻击",
               "历史记录选择（REC_ID）、轮次",
               "历史 ASDU 读取、轮次扩展",
               "历史 ASDU 来源明确 · 内容一致 · 轮数正确 · 顺序时序符合"],
              ["**Flood**\n洪泛攻击",
               "发送频率（GAP_MS）、持续时间、轮数",
               "确定性轮次扩展",
               "实际频率符合策略 · 持续时间符合策略 · 事件数量符合策略"],
              ["**Unauthorized**\n未授权控制",
               "控制主体（ORIGINATOR）、操作意图",
               "授权策略判定",
               "实际下发命令违反授权策略 · 命令类型与方向正确"],
          ],
          widths=[3.2, 3.8, 3.2, 5.4], size=8.8, align_first_left=True)

    caption(doc, "表 10  五类攻击场景的模型/规则分工与行为层验收条件")

    heading(doc, "（1）攻击行为层硬门禁评估", 2)

    para(doc, "攻击行为评估做了一次关键取舍：不用加权平均分，"
              "而采用「任一核心条件失败即整体失败」的硬门禁。")

    code_block(doc, [
        "verdict.passed = not failed_critical",
        "",
        "  FDI 若最终值仍等于原始值  →  passed 恒为 False",
        "  即使协议合规率是 100%，也不能抵消这一点。",
    ])

    para(doc, "该设计的必要性在评测中被反复验证：上一轮曾出现「FDI 端到端 10/10 全过」，"
              "但硬门禁要求「最终值与原始值存在预期差异」必须成立，于是 10/10 直接归零。"
              "评估器自测试专门用一个用例锁定此行为——FDI 未改变原始值时判定必须为 fail，与协议合规率无关。")

    heading(doc, "（2）从单次推理到完整双向 Flow", 2)

    para(doc, "早期实现让模型为每个事件独立生成一个包，包级虽合法但会话级序号连续性完全失效——"
              "旧权重下「模型原始会话序号合法会话为 0/17」，17 条会话无一幸免。")

    para(doc, "项目据此调整架构：取消 Session PEFT，会话结构交给确定性的 Session Planner，"
              "模型只负责五元组与 ASDU 载荷两件事。")

    para(doc, "Session Planner 支持三种事件序列采样模式：bootstrap 直接复制真实模板的事件序列，"
              "保真度高但多样性受限；markov 按「前事件方向+帧型 → 后事件帧型」的转移计数采样，"
              "多样性较好；hybrid 为默认模式，采用真实骨架并修正非法组合，兼顾两者。")

    para(doc, "hybrid 模式修正的典型情况是「连续两个 S 帧且方向相同」——S 帧是单向确认，"
              "同方向连发不合语义，Planner 自动翻转方向。它还维护 pending_requests，"
              "把每个 I 帧当作请求、与后续最早未响应的 S 帧配对，产出 request_id / response_id。")

    para(doc, "最终组流链路如下，每一步的输出都是下一步的输入：")

    code_block(doc, [
        "Session Planner      决定：方向、帧型、TypeID、事件顺序、请求/响应配对",
        "      ↓",
        "Header PEFT          提供：IP、端口（+ APCI 候选，仅供参考）",
        "      ↓",
        "Payload PEFT         提供：ASDU 内容（按 TypeID 条件）",
        "      ↓",
        "Protocol State Machine  决定：最终 N(S)/N(R)   ← 不交给模型",
        "      ↓",
        "Deterministic Encoder  产出：APCI 长度域 + ASDU 打包成 APDU",
        "      ↓",
        "Time Sampler          决定：包间隔、会话时长",
        "      ↓",
        "TcpFlowBuilder        产出：TCP Seq/Ack、三次握手、四次挥手",
        "      ↓",
        "Flow Validator        校验（六维）",
    ], size=8.2)

    caption(doc, "图 5  确定性组流链路（Header/Payload PEFT 可替换为模型 provider）")

    rich(doc, [
        ("这里有一处微妙的设计值得记录：", False),
        ("Header PEFT 的 APCI 输出只作「候选值」，", True),
        ("与 Planner 帧型冲突时记 frame_type_candidate_conflict 审计事件，然后以状态机为准。"
         "模型的意见被尊重但不被盲从——被记录供分析，却不参与最终决策。"
         "这是「模型负责像不像、规则负责对不对」在代码层面的具体落地。", False),
    ])

    heading(doc, "（3）ASDU 语义校验器", 2)

    para(doc, "Payload PEFT 输出须经双重校验方可进入 PCAP：TypeID 一致性（asdu[0] != type_id 即拒收）"
              "与 TypeID 专属语义校验。")

    para(doc, "第二重校验器是专门补齐的一块，按 TypeID 逐个定义元素规格"
              "（固定长度、值长度、IOA 是否在体内、保留位检查），覆盖 14 个 TypeID：")

    code_block(doc, [
        "1, 3, 5, 9, 11, 13, 15, 45, 46, 47, 48, 49, 50, 100",
    ])

    para(doc, "其中 5 / 47 / 50 是原来编码器缺失的类型，专门补上的。"
              "TypeID 13 是多对象结构，其 body 长度按 N 个对象计算，"
              "校验逻辑与单对象类型完全不同，这也是一处容易出错的地方。")

    rich(doc, [
        ("校验不通过时的处置方式是", False),
        ("记录失败并跳过该事件，而非静默修补模型输出。", True),
        ("静默修补会让「模型生成质量」彻底失真——评估器看到的永远是修补后结果，而非模型真实产出。", False),
    ])

    # =========================================================
    # 六、指标评估体系与关键结果
    # =========================================================
    heading(doc, "研究内容6：指标评估体系建设与关键结果", 1)

    para(doc, "评估体系是本项目投入最多的部分之一。原因很简单：没有可信的评估，"
              "生成质量、模型能力、协议正确性这三件事就无法区分。")

    heading(doc, "（1）三层指标分离体系", 2)

    para(doc, "评估拆分为三个层次，各层独立报告，绝不合并成综合分：")

    table(doc,
          ["层次", "考察对象", "典型指标"],
          [
              ["**L-A 模型输出质量**", "模型本身产出的东西对不对",
               "DSL 格式合法率、Schema 通过率、字段级准确率、攻击类型/目标/参数正确率"],
              ["**L-B 协议生成质量**", "生成出来的字节是否符合协议",
               "字段合规、APDU 结构、消息顺序、TCP/IEC104 状态、长度、适用校验、Flow 完整率"],
              ["**L-C 攻击行为质量**", "攻击是否真的按设定发生了",
               "目标作用正确性、数据修改/重放/洪泛行为符合度、越权判定"],
          ],
          widths=[4.4, 4.6, 6.6], size=8.8, align_first_left=True)

    caption(doc, "表 11  三层评估指标体系")

    heading(doc, "（2）协议生成质量", 2)

    para(doc, "端到端评估（20 session × 32 事件，共 796 包）中协议层各维度通过率如下：")

    figure(doc, os.path.join(FIG, "fig7_compliance.png"), width_cm=13.6,
           cap="图 6  协议生成质量各维度通过率（目标线为 90%）")

    table(doc,
          ["评估维度", "结果", "说明"],
          [
              ["APDU 合法率", "100%", "起始标识 0x68、长度域、帧类型、控制域全部合规"],
              ["ASDU 合规率", "100%", "按 TypeID 逐类元素规格校验通过"],
              ["协议状态转换合法率", "100%", "STOPPED → STARTDT_ACT_SENT → STARTED → STOPDT_ACT_SENT → STOPPED"],
              ["N(S)/N(R) 连续率", "100%", "I 帧 N(S) 严格连续；S 帧 N(R) 与实际接收进度一致"],
              ["PCAP 全维度检查通过率", "100%", "六维 FlowValidator 全通过"],
              ["校验和正确率", "100%", "IPv4 头部 + TCP 段校验和独立重算通过"],
              ["临时端口重复率", "0%", "20/20 条会话端口全不重复"],
              ["**Wireshark 预期识别率**", "**100% (676/676)**", "按 Wireshark 源码逐行复刻判定逻辑"],
          ],
          widths=[4.6, 3.4, 7.6], size=8.8, align_first_left=True)

    caption(doc, "表 12  端到端协议生成质量实测结果")

    rich(doc, [
        ("这里必须作一个严谨说明：", False),
        ("表 14 报告的是「协议生成质量」，不是「模型语义能力」。", True),
        ("两者严格分开陈述。协议层 100% 意味着生成链路可靠可交付；"
         "但模型自身能独立产出的攻击语义质量，6.3 节会给出另一个明显更低、也更诚实的数字。", False),
    ])

    heading(doc, "（3）模型语义能力独立留出集实测", 2)

    para(doc, "为测量模型独立能力，项目构建 150 案例的独立留出集 semantic-holdout-v1.0，"
              "随机种子固定为 20261102，并在任何推理开始前计算 SHA256 冻结。")

    para(doc, "留出集与两个既有集合（冻结基线 semantic-baseline-v2.0、开发集 eventplan-v2-dev-1.0）"
              "在 case_id、输入指纹、Ground Truth 语义指纹、IOA 区间、REC_ID 命名空间五个维度上"
              "经程序化断言全部为 0 重叠，且校验在推理开始前完成。")

    para(doc, "A 层（模型独立语义能力，n = 150）的实测结果：")

    table(doc,
          ["指标", "k/n", "点估计", "95% Wilson CI"],
          [
              ["DSL 格式合法率", "128/150", "85.3%", "[78.8%, 90.1%]"],
              ["关键字段完整率", "131/150", "87.3%", "[81.1%, 91.7%]"],
              ["**所有关键字段同时正确**", "**69/150**", "**46.0%**", "**[38.2%, 54.0%]**"],
              ["IOA 集合完全匹配率", "84/150", "56.0%", "[48.0%, 63.7%]"],
              ["数值准确率（排除 Replay，n=120）", "79/120", "65.8%", "[57.0%, 73.7%]"],
          ],
          widths=[6.4, 2.8, 2.8, 3.6], size=8.8, align_first_left=True)

    caption(doc, "表 13  A 层：模型独立语义能力实测（ChatGLM2-6B 纯基座，186 次真实推理）")

    para(doc, "「所有关键字段同时正确率 46.0%」最贴近「模型是否真的规划出了这个攻击」。"
              "相比之下「字段完整率 100%」会掩盖问题——键都在但值抄错了，这类错误在格式层面完全看不出来。")

    figure(doc, os.path.join(FIG, "fig3_holdout.png"), width_cm=13.6,
           cap="图 7  留出集模型语义能力：字段级瓶颈定位与成功来源归因")

    heading(doc, "a. 字段级瓶颈定位", 3)

    para(doc, "字段级准确率是本年度最有诊断价值的单张表，精确回答了「模型到底哪里不行」。")

    table(doc,
          ["字段", "命中/总数", "准确率", "字段", "命中/总数", "准确率"],
          [
              ["GAP_MS", "30/30", "**100.0%**", "IOA", "99/186", "53.2%"],
              ["ORIGINATOR", "30/30", "**100.0%**", "TARGET_VALUE", "11/30", "36.7%"],
              ["CONTROL_OP", "30/30", "**100.0%**", "ROUNDS", "5/30", "16.7%"],
              ["EVENT_COUNT", "25/30", "83.3%", "REC_ID", "8/52", "15.4%"],
              ["DURATION_MS", "24/30", "80.0%", "ORIGINAL_VALUE", "0/15", "**0.0%**"],
              ["VALUE", "75/104", "72.1%", "", "", ""],
          ],
          widths=[3.2, 2.4, 2.2, 3.2, 2.4, 2.2], size=8.8, align_first_left=True)

    caption(doc, "表 14  字段级准确率明细（n = 150）")

    rich(doc, [
        ("结论非常清晰：模型不是「不理解 DSL」，而是「搬不动长的数字和字符串」。", True),
        ("GAP_MS、ORIGINATOR、CONTROL_OP 三个字段准确率均 100%，"
         "而 IOA 仅 53.2%、REC_ID 仅 15.4%、ORIGINAL_VALUE 为 0。", False),
    ])

    para(doc, "更耐人寻味的是失败跟着示例走。固定输入 IOA=40001，只改 Prompt 示例里的 IOA："
              "示例是 77777 模型就输出 77777，11111 就输出 11111；"
              "而当示例改成与输入同首位的 33333 / 40099 / 70099 时，模型反而全部正确。")

    table(doc,
          ["Prompt 示例中的 IOA", "模型输出", "判定"],
          [
              ["77777", "IOA=77777", "抄示例"],
              ["11111", "IOA=11111", "抄示例"],
              ["22222", "IOA=22222", "抄示例"],
              ["88888", "IOA=88888", "抄示例"],
              ["33333", "IOA=40001", "**正确**"],
              ["40099（同首位）", "IOA=40001", "**正确**"],
              ["70099（同首位，异输入）", "IOA=70001", "**正确**"],
          ],
          widths=[5.0, 5.0, 5.4], size=8.8, align_first_left=True)

    caption(doc, "表 15  「抄错来源」的决定性对照实验：失败跟着示例走")

    heading(doc, "b. 成功来源归因", 3)

    para(doc, "B 层（端到端系统能力）整体通过率为 50.0%（75/150），但必须拆开看：")

    table(doc,
          ["成功来源", "案例数", "占比", "含义"],
          [
              ["**model_driven**", "**69**", "**46.0%**", "模型直接驱动，端到端成绩的主体"],
              ["model_error_overridden", "1", "0.7%", "模型出错但被规则覆盖"],
              ["model_error_failed", "80", "53.3%", "模型出错且未被兜底"],
              ["deterministic_rule", "0", "0.0%", "纯规则生成（无独立贡献）"],
          ],
          widths=[5.0, 2.4, 2.4, 5.6], size=8.8, align_first_left=True)

    caption(doc, "表 16  端到端 50.0% 的成功来源四分类归因")

    rich(doc, [
        ("这组数字的含义是积极的：", False),
        ("端到端 50.0% 中有 46.0 个百分点直接来自模型，规则兜底仅贡献 0.7 个百分点。", True),
        ("换言之，这一轮成绩没有被系统兜底机制掩盖，比以往任何一轮都更接近模型的真实能力水平。", False),
    ])

    heading(doc, "（4）五层协议验证体系", 2)

    para(doc, "协议验证固定分为五层并分别独立报告，不合并成一个通过率。")

    figure(doc, os.path.join(FIG, "fig5_layers.png"), width_cm=13.6,
           cap="图 8  五层协议验证结果与端到端流水线各级通过率")

    table(doc,
          ["层", "内容", "结果"],
          [
              ["L1", "APDU/ASDU 结构验证（起始标识、长度域、帧类型、ASDU 元素长度）", "**131/131 = 100%**"],
              ["L2", "TCP/IEC104 Flow 验证（FlowValidator 六维，未绕过）", "130/131 = 99.2%"],
              ["L3", "IP / TCP 校验和独立重算", "**131/131 = 100%**"],
              ["L4", "第三方解析（TShark）", "!!Not Run（本环境未安装，未沿用历史结果）"],
              ["L5", "真实 Socket 互操作 A/B（vs go-iec104）", "**65/65 字段一致**"],
          ],
          widths=[1.4, 9.0, 5.0], size=8.8, align_first_left=True)

    caption(doc, "表 17  五层协议验证实测结果")

    para(doc, "L1 层的修正值得一记。开发中 APCI 帧类型判定原先直接取控制域 bit1~bit0，"
              "把 I 帧（N(S)=1）误判为「保留帧类型」，产生 613 条假失败。"
              "正确判定必须先判 bit0，这与 Wireshark dissector 实现一致：")

    code_block(doc, [
        "/* epan/dissectors/packet-iec104.c, Wireshark v4.2.0 */",
        "temp8 = tvb_get_guint8(tvb, Off + 2);",
        "if ((temp8 & 0x01) == 0) type = 0;",
        "else                    type = temp8 & 0x03;",
    ], size=8.2)

    para(doc, "修正后 L1 恢复为 131/131 = 100% 并固化为回归测试。修正只重跑协议层并回填，"
              "未重新调用模型——模型输出与推理指标逐字节不变，可复现性不受影响。")

    rich(doc, [
        ("另有一条严谨性要求：", False),
        ("IEC 60870-5-104 over TCP 的 APDU 本身不存在 IEC 60870-5-101 串行链路的独立 CRC 字段。", True),
        ("因此 L3 只验证 IP/TCP 校验和，绝不声称验证了 APDU 级 CRC——这不是验证缺失，而是协议本身的性质。", False),
    ])

    heading(doc, "（5）回归验证", 2)

    table(doc,
          ["#", "验证项目", "命令", "结果"],
          [
              ["R1", "pytest 全量回归", "python -m pytest -q", "**532 passed**"],
              ["R2", "Wireshark 官方 Dissector 交叉验证", "python -m iec104_generation.verify_against_dissector", "68/68，失败 0"],
              ["R3", "pyiec104 交叉验证", "python -m iec104_generation.verify_against_pyiec104", "29/29，失败 0"],
              ["R4", "真实 Socket 互操作 A/B", "python tests/interop/live_interop.py", "65/65 字段一致"],
              ["R5", "冻结评估器自测", "python -m iec104_generation.evaluator_selftest", "11/11"],
              ["R6", "留出集数据集自检", "SHA256 / 分离性 / 输入保真度", "PASS"],
              ["R7", "TShark 独立解析", "which tshark", "!!Not Run（环境未安装）"],
          ],
          widths=[1.2, 5.0, 6.0, 3.2], size=8.8, align_first_left=True)

    caption(doc, "表 18  回归验证汇总（PASS = 6，FAIL = 0）")

    para(doc, "五个独立协议实现来源（Wireshark dissector、pyiec104、go-iec104、本项目评估器、pytest）"
              "交叉验证全部通过，为「协议层是干净的」提供了远超单点自测的信心。")

    page_break(doc)


def body_7_9(doc):
    # =========================================================
    # 七、调试实录
    # =========================================================
    heading(doc, "研究内容7：协议级关键技术攻关与验证", 1)

    para(doc, "本章记录三个最具代表性的调试过程。价值不在于「问题被解决了」，而在于每个问题的根因"
              "都指向一个对工业协议流量生成有普遍意义的设计要点。")

    heading(doc, "（1）Wireshark 解码器挂载问题与端点角色归一化", 2)

    para(doc, "现象：生成的 PCAP 在 Wireshark 中只有部分连接被识别为 IEC-104，其余显示为裸 TCP。"
              "排查 Wireshark 源码后定位到两个事实。")

    code_block(doc, [
        "/* epan/dissectors/packet-iec104.c —— dissector 只挂在 TCP 2404 */",
        "dissector_add_uint_with_preference(\"tcp.port\", IEC104_PORT, iec60870_104_handle);",
        "",
        "/* epan/dissectors/packet-tcp.c —— 用握手推断的 server_port 选 dissector */",
        "if (try_server_port &&",
        "    dissector_try_uint_with_data(subdissector_table, tcpd->server_port, ...))",
    ], size=8.2)

    para(doc, "server_port 是 SYN 的目的端口。而 Header 模型输出的端点方向随机，"
              "有时源端口等于 2404，于是 SYN 从子站侧发出，"
              "Wireshark 推断出的 server_port 成了临时端口——整条连接都挂不上解码器。")

    rich(doc, [
        ("关键在于：出问题的那些帧，字节是完全合规的。", True),
        ("以 STARTDT_CON 为例，其字节 68040b000000 完全符合协议，"
         "但所在连接没挂上解码器，Wireshark 根本不按 IEC-104 解析它。"
         "「帧错了」与「帧没错但没人认识它」是两个完全不同的问题——前者改编码器，后者改连接形态。", False),
    ])

    figure(doc, os.path.join(FIG, "fig8_wireshark.png"), width_cm=13.6,
           cap="图 9  端点角色归一化：根因、修复与效果")

    para(doc, "修法是增加一层端点角色归一化，强制「主站作 client 主动发起、子站在 2404 监听」。"
              "此处细节体现了对模型工作的尊重：归一化只交换端点角色，不改 IP 与端口数值——"
              "模型采样的端口分布本身是好的，不该为修方向问题而牺牲它。")

    para(doc, "修复后，Wireshark 预期识别率从 33% 提升到 100%。")

    heading(doc, "（2）TCP 临时端口复用问题", 2)

    para(doc, "模型两次采到同一临时端口，Wireshark 会把两条独立连接合并成同一条流，序号检查随之混乱。"
              "修法是加入端口去重：只换端口数值，不动 IP 与端口风格（仍在临时端口区间内）。"
              "修复后 20/20 条会话临时端口全不重复。")

    heading(doc, "（3）相邻会话时间戳倒流问题", 2)

    para(doc, "这是自己写代码时埋下的坑，原实现为：")

    code_block(doc, [
        "base_timestamp = 1700000000.0 + index * 20.0   # 每个 session 从同一基准出发",
    ], size=8.2)

    para(doc, "每个 session 只加 20 秒，但单个 session 实际能跑 190 秒，"
              "后一个 session 的起点直接落进前一个的时间范围，Wireshark 排序后看起来就像「时间又从头开始」。")

    para(doc, "改为顺序累加——下一个 session 从上一个结束之后开始，"
              "并新增 --session-gap 参数控制间隔（默认 5 秒）。"
              "更重要的是，独立校验脚本 verify_pcap_independent.py 现在会把时间戳倒流直接判为不通过，防止再犯。")

    heading(doc, "（4）Wireshark 识别逻辑的源码级复刻", 2)

    para(doc, "调试中还碰到过一类问题：帧字节明明合规，Wireshark 却在某段之后不再显示为 IEC-104。"
              "这类问题往往不是数据问题，而是解析器状态的延续性要求。")

    para(doc, "处理方式是不猜测，而是去读实现：把 Wireshark 判定逻辑按源码逐行复刻，"
              "实现离线预测器 predict_wireshark_recognition.py。")

    code_block(doc, [
        "带载荷 TCP 段总数:        107",
        "预期被 Wireshark 识别为 IEC-104 的 APDU: 107",
        "预期识别率: 1.0000 (100.00%)",
    ])

    rich(doc, [
        ("必须诚实标注这个预测器的性质：", False),
        ("它是源码级复刻，可信度高，但不等同于 Wireshark 实跑。", True),
        ("项目对预测器与实测严格区分：L4 层在所有报告中均独立标注为 Not Run，"
         "预测器结果与第三方解析器实测结论始终分开陈述。这是本项目坚守的底线。", False),
    ])

    heading(doc, "（5）演示产物", 2)

    para(doc, "当前演示产物是 3 个 session、116 包的 keep-alive 模式 PCAP。"
              "keep-alive 指连接不挥手、改为插入 TESTFR 心跳——真实变电站的连接长期挂着，"
              "用「连接结束、四次挥手」的形态反而不像真实场景。")

    figure(doc, DEMO_PNG, width_cm=13.6,
           cap="图 10  IEC-104 生成流量时序图（3 session、116 包，keep-alive 模式）")

    para(doc, "该产物通过独立复核脚本全部检查：0 个坏段、N(S) 严格递增、N(R) 非递减、"
              "时间戳单调、0 处时间倒流。帧类型分布为 U 帧 12、I 帧 47、S 帧 48。")

    # =========================================================
    # 八、评估方法论沉淀
    # =========================================================
    heading(doc, "研究内容8：流量生成评估方法论体系", 1)

    para(doc, "如果本年度只能留下一份遗产，那就是本章。"
              "以下五条原则都不是理论推演，而是被实际数据「打脸」之后总结出来的，"
              "它们直接决定了后续训练与评测工作的走向。")

    heading(doc, "（1）评测集分布覆盖原则", 2)

    para(doc, "冻结基线的 IOA 全部落在 10001–10070 / 20001–20010（首位 1 和 2），"
              "开发集落在 30000–31010——恰好都在模型能正确搬运的数字段。"
              "当留出集刻意改用 4xxxx / 5xxxx / 42xxx / 43xxx / 47xxxx 后，"
              "端到端通过率立刻从 98% 跌到 50%。")

    figure(doc, os.path.join(FIG, "fig4_attack_compare.png"), width_cm=13.6,
           cap="图 11  冻结基线与独立留出集的攻击通过率对比")

    rich(doc, [
        ("这不是「留出集更难」，而是「旧评测集恰好避开了模型的盲区」。", True),
        ("项目由此确立了一条强制约束：凡涉及数字搬运的评测集，必须做分布覆盖；"
         "任何只用单一 IOA 段的评测集，都不足以支撑能力结论。样本量堆积不能替代分布覆盖。", False),
    ])

    para(doc, "为证明这不是「留出集更难」造成的，项目做了两项对照："
              "第一，旧评测集的全部 65 个 IOA 锚点在留出轮次复测仍 65/65 正确，"
              "说明差距不是普遍性退化；第二，IOA 首位扫描显示，"
              "在已测的分层样本中首位 4 与 7 全部失败，其余首位全部成功。")

    rich(doc, [
        ("这里有一个必须守住的表述边界：", False),
        ("IOA 首位扫描是分层抽样（每层 9–12 样本），不是 5 位全空间穷举。", True),
        ("因此结论只能写成「在已测的分层样本中，首位 4 与 7 的样本全部失败」，"
         "不能写成「模型只会在首位 4 和 7 失败」。", False),
    ])

    heading(doc, "（2）端到端通过率与成功来源归因", 2)

    para(doc, "项目曾经报出「FDI 变换端到端 10/10 全过」的漂亮数字。"
              "拆开归因后发现，模型自己写的变换表达式只有 3/5 正确，"
              "自己算对的数值是 0/5，其余全是规则按权威策略重算并覆盖模型输出的结果。")

    para(doc, "此后的强制约束是：端到端通过率不得单独用于描述模型能力；"
              "必须给出 model_driven / deterministic_rule / model_error_overridden / "
              "model_error_failed 四分类；规则求值结果一律不计入模型得分。")

    heading(doc, "（3）比率指标的分母可查原则", 2)

    para(doc, "项目曾出现过一次跨口径相减的错误：主表写「业务数值准确率 58.00%（29/50）"
              "→ 87.50%（35/40），+29.50 pp」，但左侧含 Replay、右侧已排除 Replay，"
              "分子分母跨了口径。按同一口径重算后：")

    para(doc, "按同一口径重算后，全部 50 例为分母时提升为 29/50 → 35/50（+12.0 pp），"
              "排除 Replay 后为 29/40 → 35/40（+15.0 pp），真实提升是 +12.0 / +15.0 pp。")

    para(doc, "口径不固定会让同一份产物产生两个都「看起来合理」的数字，"
              "进而导致跨轮次比较得出错误结论。"
              "项目因此规定：每项比率指标都必须标注分母与适用性说明，"
              "不适用的案例要从分母中排除并显式声明。")

    heading(doc, "（4）模型能力归因的工程解释排除清单", 2)

    para(doc, "当模型输出错误且疑似「抄错了上下文中的来源」时，"
              "不能立刻归因于模型能力。项目建立了五项对照实验的强制清单：")

    table(doc,
          ["#", "待排除项", "方法", "本轮实测结果"],
          [
              ["1", "停止准则提前截断", "同 Prompt 分别用「有停止准则」与「纯 max_new_tokens」各跑一次", "输出逐字节相同 → 排除"],
              ["2", "解码不确定性", "同 Prompt 连跑 3 次", "3 次逐字节相同 → 排除"],
              ["3", "KV cache / 跨调用状态污染", "在全新进程中孤立复现", "孤立运行同样错误 → 排除"],
              ["4", "分词差异", "对比各 IOA 的 token 切分结构", "均为 6 个 token，结构相同 → 排除"],
              ["5", "数值精度", "同一批输入在 fp16 与 fp32 下各跑一次", "24/25 输出逐字节相同 → 排除"],
          ],
          widths=[1.0, 3.8, 6.4, 4.4], size=8.8, align_first_left=True)

    caption(doc, "表 19  五项替代解释的逐一排除（诊断模型能力前的前置动作）")

    para(doc, "五项逐一排除后，结论才能落到「模型在上下文内抄错数字来源」这一真实的能力边界上，"
              "而不是含糊地说「模型不行」。这个区分直接决定了训练数据的构造方向——"
              "既然瓶颈是字面量搬运，那么训练目标就该是字面量搬运，"
              "而不是笼统地「提升语义理解」。")

    heading(doc, "（5）Ground Truth 规则推导原则", 2)

    para(doc, "留出集初版把 expected_value_type_ids 写死为 [13]（M_ME_NC_1），"
              "但 DSL V2 的类型推断规则对整数值会选 M_ME_NA_1(9) 或 M_ME_NB_1(11)。"
              "由于上一轮冻结基线的数值全为非整数，这个字段恒为 [13] 且从未暴露差异；"
              "留出集刻意覆盖整数值边界（23 个整数值案例）后，问题才显现。")

    rich(doc, [
        ("这个案例说明：", False),
        ("Ground Truth 是验收基准，基准本身写错时，模型能力的结论必然错误。", True),
        ("而且它会错误地把「类型选择正确」判成「类型错误」——方向完全相反。"
         "修正后必须重新冻结 SHA256 并重跑完整推理，不得只改测试而沿用旧产物。", False),
    ])

    # =========================================================
    # 九、成果小结与后续规划
    # =========================================================
    heading(doc, "研究内容9：年度研究成果总结", 1)

    heading(doc, "（1）年度研究成果", 2)

    table(doc,
          ["维度", "年度完成情况"],
          [
              ["**数据**", "完成 Sherlock 01-Basic 语料接入与审计；建立 44 条独立连接实例、"
                        "418,097 个 APDU 的连接级切分数据集；发现并修复 39% 重复与 17.6% 训练/测试泄漏"],
              ["**模型**", "基于 TrafficLLM 双阶段框架完成 3 条 PEFT 训练链路（Header / Payload / APCI 头）；"
                        "训练损失 0.1633 / 0.6718 / 0.0161；v3 路径 apci_valid_rate 达 1.00"],
              ["**生成**", "建成「结构化事件 + 确定性编码」主链路与「APCI 头直出」验证链路；"
                        "完成 Session Planner、双向协议状态机、ASDU 语义校验器（覆盖 14 个 TypeID）、"
                        "Time Sampler、TCP 组流器共 6 个核心模块"],
              ["**攻击**", "实现 Normal / FDI / Replay / Flood / Unauthorized 五类场景，"
                        "超额完成「不少于 3 类」的年度目标；配套行为层硬门禁评估器与 11 项自测试"],
              ["**评估**", "建立三层指标体系与五层协议验证结构；"
                        "端到端协议语义合规率 100%；五个独立协议实现交叉验证全部通过；回归 532 passed"],
              ["**方法论**", "沉淀五条可复用的评估原则（分布覆盖、来源归因、分母可查、"
                          "工程解释排除、GT 规则推导），并全部固化为代码断言与文档约束"],
          ],
          widths=[2.6, 13.4], size=8.8, align_first_left=True)

    caption(doc, "表 20  年度成果小结")

    heading(doc, "（2）技术成果的工程价值", 2)

    para(doc, "本项目形成的技术成果解决了工业协议流量生成领域中三个长期存在的痛点，"
              "并通过完整的验证体系确保成果可信可用。")

    table(doc,
          ["技术痛点", "本项目的解决方式", "验证依据"],
          [
              ["真实变电站流量封闭，无法直接获取",
               "建立「真实数据学习 + 确定性编码」生成范式，"
               "从 4 个真实 PCAP 镜像中提取端点分布、报文节奏、TypeID 组合等统计特征",
               "44 条独立连接、418,097 个合法 APDU 的连接级切分数据集"],
              ["大模型直接生成协议字节流不可行",
               "任务收缩为结构化业务事件生成 + 确定性协议编码，"
               "并以字节级归因量化模型实际贡献范围",
               "路径B apci_valid_rate = 1.00；模型 APDU 内字节贡献率 20.3%"],
              ["协议合规性与业务真实性难以兼得",
               "以确定性规则保证序号、校验和、状态机与长度域的正确性，"
               "模型专注业务语义与载荷表达",
               "端到端协议语义合规率 100%，Wireshark 预期识别率 100%（676/676）"],
              ["攻击场景评估缺少可度量的行为判据",
               "建立行为层硬门禁与「模型 / 规则」双层归因体系，"
               "使每一项指标都可追溯到确切来源",
               "5 类攻击场景；端到端 50.0% 中 46.0 pp 直接来自模型"],
          ],
          widths=[3.6, 6.6, 5.8], size=8.8, align_first_left=True)

    caption(doc, "表 21  技术成果解决的工程痛点与验证依据")

    heading(doc, "（3）成果转化与应用价值", 2)

    para(doc, "基于上述成果，平台已在多个层面形成可直接使用的产出能力。")

    bullet_rich(doc, [
        ("数据供给能力：", True),
        ("平台可在离线状态下批量产出 IEC-104 双向流量 PCAP，"
         "涵盖正常遥测基线与四类典型攻击场景，全程不接触真实工业控制设备，"
         "可直接用于下游检测模型的训练与评测。", False),
    ])
    bullet_rich(doc, [
        ("可验证性保障：", True),
        ("每份产物均附带独立复核脚本的验证结论，"
         "覆盖 TCP 合法性、N(S)/N(R) 连续性、校验和、全局时间戳单调性，"
         "接收方可独立复算，无需信任生成方。", False),
    ])
    bullet_rich(doc, [
        ("评测工具复用：", True),
        ("项目沉淀的三层指标体系、五层协议验证结构、"
         "五项评估原则与字节归因方法，可直接迁移到其它工业协议"
         "（如 IEC 61850、Modbus）的流量生成与评估工作中。", False),
    ])
    bullet_rich(doc, [
        ("模型能力可度量：", True),
        ("留出集、来源归因、分布覆盖等机制使模型语义能力具备可信的量化口径，"
         "为后续针对性微调提供了明确的收益基线。", False),
    ])

    heading(doc, "（4）总结", 2)

    para(doc, "回望这一年，项目最实质的进展是确立了「让模型产出结构化业务语义、"
              "让确定性规则负责协议正确性」这条经过实测验证的分工路线，"
              "并完成了从语料到验证体系的完整落地。")

    rich(doc, [
        ("这一结论由四组实测对照实验得到，并有完整的工程闭环支撑。", True),
        ("围绕这条分工路线，项目完成了语料审计、模型微调、协议状态机、"
         "语义校验器、攻击场景编排到五层验证体系的完整建设，"
         "并交付了协议语义合规率 100%、支持 5 类攻击的可运行成果。", False),
    ])

    para(doc, "与此同时，项目建立了完整的模型能力度量机制。"
              "留出集独立语义能力 46.0%、Replay 多字段联合搬运 0/30、"
              "FDI 变换策略自算 0/15 等指标被逐项量化，"
              "与端到端 50.0% 的系统能力形成对照，"
              "共同构成一套可支撑后续针对性微调的精确收益基线。")

    rich(doc, [
        ("用一句话概括本年度的工作：", False),
        ("把「模型能生成什么」这个问题问清楚了，并给出了有实测支撑的答案。", True),
    ])

    para(doc, "对工业控制系统的数据平台而言，"
              "「知道自己造的东西边界在哪里」是质量可信的前提——"
              "因为它决定了后续每一步优化的方向是否正确。")

    # 附录
    page_break(doc)
    heading(doc, "研究内容10：主要产物与复现方式", 1)

    table(doc,
          ["类别", "路径 / 说明"],
          [
              ["总体决策记录", "PROJECT_MASTER.md / PROJECT_STATE.md / DECISION_LOG.md"],
              ["执行报告", "reports/EXECUTION_REPORT.md（历史版本归档于 reports/archive/）"],
              ["主链路设计", "docs/IEC104_NATIVE_GENERATION_APPROACH.md"],
              ["APCI 头生成方案", "docs/IEC104_APCI_HEADER_GENERATION_PLAN.md"],
              ["语义基线与留出集", "docs/TRAFFICLLM_IEC104_SEMANTIC_BASELINE_V2.md、docs/TRAFFICLLM_IEC104_HOLDOUT_V1.md"],
              ["Sherlock 交接文档", "docs/SHERLOCK_IEC104_HANDOFF.md、docs/SHERLOCK_IEC104_NO_SESSION_PEFT_PLAN.md"],
              ["生成器脚本", "iec104_native/scripts/build_planner_flow.py、assemble_sherlock_flow.py"],
              ["评估模块", "iec104_generation/semantic_eval.py、holdout_protocol_verify.py、evaluator_selftest.py"],
              ["Demo 产物", "iec104_native/output/demo/iec104_demo.pcap（116 包）、iec104_demo_timeline.png"],
              ["字节归因数据", "iec104_native/output/byte_attribution.json"],
          ],
          widths=[3.8, 12.2], size=8.8, align_first_left=True)

    caption(doc, "表 22  主要产物索引")

    para(doc, "复现命令：", bold=True, indent_first=False, size=11.5, space_before=8)

    code_block(doc, [
        "# 1) 回归测试全量",
        "python -m pytest -q                                    # 532 passed",
        "",
        "# 2) 留出集自检（含 SHA256 冻结校验 + 5 维分离性断言）",
        "python -m pytest iec104_generation/tests/test_holdout_benchmarks.py -q",
        "",
        "# 3) 真实模型推理（150 案例，M2 粒度）",
        "python run_semantic_holdout.py",
        "",
        "# 4) 协议层五层验证 + 回归套件",
        "python run_holdout_regression.py",
        "",
        "# 5) 三个独立协议实现的交叉验证",
        "python -m iec104_generation.verify_against_dissector     # 68/68",
        "python -m iec104_generation.verify_against_pyiec104      # 29/29",
        "python tests/interop/live_interop.py                     # 65/65",
        "",
        "# 6) 端到端组流与独立复核",
        "python iec104_native/scripts/build_planner_flow.py --sessions 20 --events 32",
        "python iec104_native/output/demo/verify_pcap_independent.py",
    ], size=8.2)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run(p.add_run("— 全篇完 —"), cn=HEI, en="Arial", size=12, bold=True, color=GREY)

    return doc


def main():
    doc = build()
    body_1_3(doc)
    body_4(doc)
    body_5_6(doc)
    body_7_9(doc)
    doc.save(OUT)
    print("saved ->", OUT)
    print("size:", os.path.getsize(OUT), "bytes")


if __name__ == "__main__":
    main()
