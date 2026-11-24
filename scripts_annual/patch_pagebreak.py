#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""压缩页数：去掉章节间强制分页（保留封面/目录/附录分页）。"""
P = "scripts_annual/build_docx.py"
s = open(P, encoding="utf-8").read()
orig = len(s)

# 在每个"研究内容N"一级标题前，去掉紧邻的 page_break
import re
# 匹配 page_break(doc) 后跟空行 + 注释块 + heading(doc, "研究内容
pat = re.compile(
    r"    page_break\(doc\)\n\n(    # =+\n(?:    # .*\n)*?    # =+\n)"
    r"(    heading\(doc, \"研究内容[2-9])",
)
s2, n = pat.subn(r"\1\2", s)
print("removed chapter page breaks:", n)
s = s2

# 封面 / 目录 / 附录的分页保留
open(P, "w", encoding="utf-8").write(s)
print("len %d -> %d" % (orig, len(s)))
