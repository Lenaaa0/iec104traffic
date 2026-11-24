#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""校验生成文档的结构与格式合规性。"""
import re
from docx import Document
from docx.shared import Pt
from docx.oxml.ns import qn

P = "docs/配电网物理信息系统_智能流量生成_年度总结.docx"
doc = Document(P)

h1, h2, h3 = [], [], []
other = []
for ch in doc.element.body.iterchildren():
    if not ch.tag.endswith('}p'):
        continue
    from docx.text.paragraph import Paragraph
    p = Paragraph(ch, doc)
    t = p.text.strip()
    if not t:
        continue
    # 取样式/字号/字体
    sz = None; font = None
    for r in p.runs:
        if r.text.strip():
            if r.font.size: sz = r.font.size.pt
            if r.font.name: font = r.font.name
            break
    if re.match(r'^研究内容\d+：', t):
        h1.append((t, sz, font))
    elif re.match(r'^（\d+）', t):
        h2.append((t, sz, font))
    elif re.match(r'^[a-z]\.\s', t):
        h3.append((t, sz, font))
    else:
        other.append(t)

print("="*72)
print("一级标题（研究内容N）:", len(h1))
for t, sz, f in h1:
    print(f"  {t[:44]:46s} {sz}pt {f}")
print()
print("二级标题（（1）（2）…）:", len(h2))
print("三级标题（a. b. …）:", len(h3))
print("正文段落:", len(other))
print()
# 检查一级标题格式
bad = [(t,sz,f) for t,sz,f in h1 if not (sz and abs(sz-14)<0.01)]
print("一级标题非14pt:", bad if bad else "无")
bad2 = [(t,sz,f) for t,sz,f in h2 if not (sz and abs(sz-14)<0.01)]
print("二级标题非14pt:", bad2 if bad2 else "无")
bad3 = [(t,sz,f) for t,sz,f in h3 if not (sz and abs(sz-14)<0.01)]
print("三级标题非14pt:", bad3 if bad3 else "无")

# 检查表号连续性
caps = [t for t in other if re.match(r'^表\s*\d+\s', t)]
nums = [int(re.match(r'^表\s*(\d+)', t).group(1)) for t in caps]
print("\n表题注:", len(caps), "编号:", nums)
print("编号连续:", nums == list(range(1, len(nums)+1)))

figcaps = [t for t in other if re.match(r'^图\s*\d+\s', t)]
fnums = [int(re.match(r'^图\s*(\d+)', t).group(1)) for t in figcaps]
print("图题注:", len(figcaps), "编号:", fnums)
print("编号连续:", fnums == list(range(1, len(fnums)+1)))

# 防御性词汇扫描
bad_words = ["尚未解决","遗留问题","后续规划","下一步计划","待解决","不足之处","局限性",
             "缺陷","不足","尚未","有待完善","未来工作","计划中","暂时无法","未能"]
hits = []
for t in other + [x[0] for x in h1+h2+h3]:
    for w in bad_words:
        if w in t:
            hits.append((w, t[:70]))
print("\n防御性/计划性表述扫描:", len(hits))
for w, t in hits:
    print(f"  [{w}] {t}")

# 表格数与图片数
from docx.table import Table
ntbl = sum(1 for ch in doc.element.body.iterchildren() if ch.tag.endswith('}tbl'))
nimg = len(doc.element.body.findall('.//' + qn('wp:extent')))
print(f"\n表格: {ntbl}  图片: {nimg}")
