#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""更精确的 docx 页数估算：表格按列宽计算换行，正文按标点/字符宽度折行。"""
import sys
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from docx.oxml.ns import qn

path = sys.argv[1] if len(sys.argv) > 1 else "docs/配电网物理信息系统_智能流量生成_年度总结.docx"
doc = Document(path)
body = doc.element.body
sec = doc.sections[0]
uw = sec.page_width.cm - sec.left_margin.cm - sec.right_margin.cm
uh = sec.page_height.cm - sec.top_margin.cm - sec.bottom_margin.cm
CM = 0.03528

def run_size(p, default=10.5):
    for r in p.runs:
        if r.font.size:
            return r.font.size.pt
    return default

def para_lines(p, width_cm, size):
    # 中文按 1 字宽，西文按 0.55 字宽
    w = 0.0
    for ch in p.text:
        w += 1.0 if ord(ch) > 0x2E80 else 0.55
    cap = max(1.0, width_cm / (size * CM))
    return max(1, int(w / cap + 0.9999))

total = 0.0
nimg = 0
ntbl = 0
for ch in body.iterchildren():
    t = ch.tag.split('}')[-1]
    if t == 'p':
        ext = ch.find('.//' + qn('wp:extent'))
        if ext is not None:
            total += int(ext.get('cy')) / 360000.0
            nimg += 1
            continue
        p = Paragraph(ch, doc)
        sz = run_size(p)
        ls = p.paragraph_format.line_spacing
        ls = ls if isinstance(ls, float) else 1.25
        sb = p.paragraph_format.space_before.pt if p.paragraph_format.space_before else 0
        sa = p.paragraph_format.space_after.pt if p.paragraph_format.space_after else 0
        total += para_lines(p, uw, sz) * sz * CM * ls + (sb + sa) * CM
    elif t == 'tbl':
        ntbl += 1
        tb = Table(ch, doc)
        ncol = max(1, len(tb.columns))
        grid = ch.find('.//' + qn('w:tblGrid'))
        if grid is not None:
            cols = [int(gc.get(qn('w:w'))) for gc in grid.findall(qn('w:gridCol'))]
            widths = [c / 567.0 for c in cols]  # twips->cm
        else:
            widths = [uw / ncol] * ncol
        s = sum(widths)
        if s > 0:
            widths = [w * uw / s for w in widths]
        for row in tb.rows:
            rh = 0.0
            for ci, cell in enumerate(row.cells):
                cw = widths[min(ci, len(widths) - 1)] - 0.25
                ch_ = 0.0
                for p in cell.paragraphs:
                    sz = run_size(p, 8.8)
                    ls = p.paragraph_format.line_spacing
                    ls = ls if isinstance(ls, float) else 1.0
                    ch_ += para_lines(p, cw, sz) * sz * CM * ls
                    ch_ += 0.05
                rh = max(rh, ch_)
            total += rh + 0.06

nbrk = len(body.findall('.//' + qn('w:br')))
pagebrk = sum(1 for b in body.findall('.//' + qn('w:br')) if b.get(qn('w:type')) == 'page')
print(f"版心: {uw:.1f} x {uh:.1f} cm")
print(f"内容总高: {total:.1f} cm")
print(f"纯内容页数: {total/uh:.1f}")
print(f"显式分页符: {pagebrk} 个")
print(f"表格: {ntbl}  图片: {nimg}")
print(f"→ 预计总页数: {total/uh + pagebrk:.1f} 页")
