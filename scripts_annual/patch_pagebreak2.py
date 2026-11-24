#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""删除剩余的强制分页符，仅保留封面/目录/正文/附录的关键分页。"""
P = "scripts_annual/build_docx.py"
s = open(P, encoding="utf-8").read()
orig = len(s)

# 研究内容4 末尾的 page_break（在 "4.3 路径 B" 之前）
s = s.replace('''    para(doc, "DSL V2 改造完成后，格式合法率 100%、截断 0、循环退化 0、字段粘连 0，"
              "训练的前置条件至此才算真正满足。")

    page_break(doc)

    # =========================================================
    # 4.3 路径 B''', '''    para(doc, "DSL V2 改造完成后，格式合法率 100%、截断 0、循环退化 0、字段粘连 0，"
              "训练的前置条件至此才算真正满足。")

    # =========================================================
    # 4.3 路径 B''')

# 研究内容4 结尾的 page_break（在 body_5_6 之前）
s = s.replace('''    page_break(doc)


def body_5_6(doc):''', '''

def body_5_6(doc):''')

open(P, "w", encoding="utf-8").write(s)
print("pagebreak trim, len %d -> %d" % (orig, len(s)))
print("remaining page_break calls:", s.count("page_break(doc)"))
