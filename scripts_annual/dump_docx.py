#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
按文档真实阅读顺序抽取全部内容（含表格、代码块、图片锚点），
用于人工核对排版顺序、图文对应关系与渲染完整性。
"""
import os
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from docx.oxml.ns import qn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCX = os.path.join(ROOT, "docs", "配电网物理信息系统_智能流量生成_年度总结.docx")

doc = Document(DOCX)
body = doc.element.body

img_counter = 0
out_lines = []
page = 1


def has_image(p_el):
    return p_el.findall(".//" + qn("a:blip")) != []


def para_text(p):
    return "".join(n.text or "" for n in p.iter(qn("w:t")))


for child in body.iterchildren():
    tag = child.tag.split("}")[-1]
    if tag == "p":
        p = Paragraph(child, doc)
        txt = p.text.strip()
        # 分页符检测
        if child.findall(".//" + qn("w:br")):
            for br in child.findall(".//" + qn("w:br")):
                if br.get(qn("w:type")) == "page":
                    out_lines.append(f"\n{'='*30} [分页符 → 第 {page+1} 页] {'='*30}\n")
                    page += 1
        if has_image(child):
            img_counter += 1
            out_lines.append(f"  ┌─────── [图片 {img_counter}] ───────┐")
        if txt:
            # 判断标题
            sz = None
            for r in p.runs:
                if r.font.size:
                    sz = r.font.size.pt
                    break
            prefix = ""
            if sz and sz >= 15:
                prefix = "\n"
            out_lines.append(prefix + txt)
        if has_image(child):
            out_lines.append(f"  └{'─'*28}┘")
    elif tag == "tbl":
        t = Table(child, doc)
        ncol = len(t.columns)
        if ncol == 1:
            # 代码/公式块
            cell_txt = t.rows[0].cells[0].text
            out_lines.append("  ┌─[代码/公式块]─" + "─" * 45)
            for ln in cell_txt.split("\n"):
                out_lines.append("  │ " + ln)
            out_lines.append("  └" + "─" * 57)
        else:
            out_lines.append("  ┌─[表格 " + str(len(t.rows)) + "×" + str(ncol) + "]─" + "─" * 40)
            for ri, r in enumerate(t.rows):
                cells = [c.text.replace("\n", " / ").strip() for c in r.cells]
                out_lines.append("  │ " + " ┆ ".join(cells))
            out_lines.append("  └" + "─" * 57)

text = "\n".join(out_lines)
outp = os.path.join(ROOT, "scripts_annual", "docx_dump.txt")
with open(outp, "w", encoding="utf-8") as f:
    f.write(text)

print(f"总行数: {len(out_lines)}")
print(f"图片锚点: {img_counter}")
print(f"分页符: {page - 1}")
print(f"内容 dump -> {outp}")
print("=" * 70)
print(text[:6000])
