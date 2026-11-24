#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按文档出现顺序重排图题注编号（图 1..N）。"""
import re
P = "scripts_annual/build_docx.py"
s = open(P, encoding="utf-8").read()
orig = len(s)

# 收集所有图题注出现位置（含 figure 的 cap= 与 caption(doc, "图 N ...)）
pat = re.compile(r'(cap="图\s*\d+\s[^"]*"|caption\(doc, "图\s*\d+\s[^"]*"\))')
items = list(pat.finditer(s))
print("found", len(items), "figure captions")

# 按出现顺序重编号
out = []
last = 0
n = 0
for m in items:
    seg = m.group(1)
    n += 1
    if seg.startswith('cap="'):
        new = re.sub(r'(cap="图\s*)\d+(\s)', r'\g<1>%d\g<2>' % n, seg)
    else:
        new = re.sub(r'(caption\(doc, "图\s*)\d+(\s)', r'\g<1>%d\g<2>' % n, seg)
    out.append(s[last:m.start()])
    out.append(new)
    last = m.end()
out.append(s[last:])
s = "".join(out)
open(P, "w", encoding="utf-8").write(s)
print("renumbered 1..%d, len %d -> %d" % (n, orig, len(s)))
