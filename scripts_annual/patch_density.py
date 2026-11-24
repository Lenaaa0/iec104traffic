#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""整体密度提升：表格字号/行距、图宽、正文行距、页边距。"""
P = "scripts_annual/build_docx.py"
s = open(P, encoding="utf-8").read()
orig = len(s)

# ---- 1. 表格单元格更紧凑 ----
s = s.replace(
    """    pf.space_before = Pt(1.5)
    pf.space_after = Pt(1.5)
    pf.line_spacing = 1.05
    for i, line in enumerate(str(text).split("\\n")):
        if i > 0:
            p = cell.add_paragraph()
            p.alignment = align
            pf = p.paragraph_format
            pf.space_before = Pt(0)
            pf.space_after = Pt(1.5)
            pf.line_spacing = 1.05""",
    """    pf.space_before = Pt(0.8)
    pf.space_after = Pt(0.8)
    pf.line_spacing = 1.0
    for i, line in enumerate(str(text).split("\\n")):
        if i > 0:
            p = cell.add_paragraph()
            p.alignment = align
            pf = p.paragraph_format
            pf.space_before = Pt(0)
            pf.space_after = Pt(0.8)
            pf.line_spacing = 1.0""")

# ---- 2. 表格字号再降一档 ----
s = s.replace("size=9.2, align_first_left=True", "size=8.8, align_first_left=True")
s = s.replace("size=9.4, align_first_left=True", "size=8.8, align_first_left=True")
s = s.replace("size=10, align_first_left=True", "size=8.8, align_first_left=True")
s = s.replace("def table(doc, header, rows, widths=None, size=10, header_size=10,",
              "def table(doc, header, rows, widths=None, size=8.8, header_size=8.8,")

# ---- 3. 正文更紧凑 ----
s = s.replace("def para(doc, text=\"\", size=11, cn=SONG, bold=False, align=None, indent_first=True,\n"
              "         space_before=0, space_after=2.5, line=1.35, color=None, italic=False):",
              "def para(doc, text=\"\", size=10.5, cn=SONG, bold=False, align=None, indent_first=True,\n"
              "         space_before=0, space_after=1.8, line=1.25, color=None, italic=False):")
s = s.replace("def rich(doc, segments, size=11, cn=SONG, align=None, indent_first=True,\n"
              "         space_before=0, space_after=2.5, line=1.35):",
              "def rich(doc, segments, size=10.5, cn=SONG, align=None, indent_first=True,\n"
              "         space_before=0, space_after=1.8, line=1.25):")
s = s.replace("def bullet_rich(doc, segs, size=11, level=0, marker=\"●\"):",
              "def bullet_rich(doc, segs, size=10.5, level=0, marker=\"●\"):")
s = s.replace("def bullet(doc, text, size=11, level=0, marker=\"●\"):",
              "def bullet(doc, text, size=10.5, level=0, marker=\"●\"):")
s = s.replace("    pf.space_before = Pt(0.5)\n    pf.space_after = Pt(2)\n    pf.line_spacing = 1.3",
              "    pf.space_before = Pt(0.5)\n    pf.space_after = Pt(1.2)\n    pf.line_spacing = 1.2")

# ---- 4. Normal 样式 ----
s = s.replace("    st.font.size = Pt(11)", "    st.font.size = Pt(10.5)")
s = s.replace("    st.paragraph_format.line_spacing = 1.35", "    st.paragraph_format.line_spacing = 1.25")
s = s.replace("    st.paragraph_format.space_after = Pt(2.5)", "    st.paragraph_format.space_after = Pt(1.8)")

# ---- 5. 页边距收紧 ----
s = s.replace("    sec.top_margin = Cm(2.1)", "    sec.top_margin = Cm(1.9)")
s = s.replace("    sec.bottom_margin = Cm(2.0)", "    sec.bottom_margin = Cm(1.7)")
s = s.replace("    sec.left_margin = Cm(2.4)", "    sec.left_margin = Cm(2.1)")
s = s.replace("    sec.right_margin = Cm(2.2)", "    sec.right_margin = Cm(1.9)")

# ---- 6. 标题间距收紧 ----
s = s.replace("        pf.space_before = Pt(10)\n        pf.space_after = Pt(6)\n        pf.line_spacing = 1.3",
              "        pf.space_before = Pt(8)\n        pf.space_after = Pt(4)\n        pf.line_spacing = 1.2")
s = s.replace("        pf.space_before = Pt(6)\n        pf.space_after = Pt(4)\n        pf.line_spacing = 1.3",
              "        pf.space_before = Pt(5)\n        pf.space_after = Pt(2.5)\n        pf.line_spacing = 1.2")

# ---- 7. 图表题注收紧 ----
s = s.replace("    pf.space_before = Pt(4 if above else 2)\n    pf.space_after = Pt(6 if above else 4)\n    pf.line_spacing = 1.15",
              "    pf.space_before = Pt(3 if above else 1.5)\n    pf.space_after = Pt(4 if above else 2.5)\n    pf.line_spacing = 1.05")

# ---- 8. 图宽缩到 13.2cm 左右 ----
import re
def shrink(m):
    w = float(m.group(1))
    return "width_cm=%.1f" % min(w, 13.6)
s = re.sub(r"width_cm=([0-9.]+)", shrink, s)

# ---- 9. 代码块字号 ----
s = s.replace("], size=8.8)", "], size=8.2)")
s = s.replace("], size=9)", "], size=8.2)")
s = s.replace("def code_block(doc, lines, size=9):", "def code_block(doc, lines, size=8.2):")

open(P, "w", encoding="utf-8").write(s)
print("density patch applied, len %d -> %d" % (orig, len(s)))
