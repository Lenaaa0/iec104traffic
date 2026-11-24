#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把 DejaVu Sans 的拉丁/数字字形复制进 Droid Sans Fallback（覆盖 CJK），
产出单一字体 DejaVuSansCJK.ttf，供 matplotlib 单一字体使用。
本环境 matplotlib 的 per-glyph fallback 不生效，必须物理合并字形。
"""
import os
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables._c_m_a_p import CmapSubtable

CJK_FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
LATIN_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
OUT_FONT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "DejaVuSansCJK.ttf")


def build():
    cjk = TTFont(CJK_FONT)
    latin = TTFont(LATIN_FONT)

    cjk_glyph_order = cjk.getGlyphOrder()
    cjk_set = set(cjk_glyph_order)
    cjk_cmap = cjk.getBestCmap()
    latin_cmap = latin.getBestCmap()

    # 需要从 latin 搬过来的码位：latin 有、cjk 没有
    todo = sorted(cp for cp in latin_cmap if cp not in cjk_cmap)
    print("code points to import from Latin:", len(todo))

    latin_glyph_order = latin.getGlyphOrder()
    latin_glyph_set = set(latin_glyph_order)
    latin_glyf = latin["glyf"]
    latin_hmtx = latin["hmtx"]

    cjk_glyf = cjk["glyf"]
    cjk_hmtx = cjk["hmtx"]
    glyf = cjk_glyf

    # 复合字形可能引用其它字形，需要记录引用以决定是否一并搬运
    remap = {}
    imported = 0

    def import_glyph(gname):
        """递归复制一个 latin 字形到 cjk，返回新名字。"""
        nonlocal imported
        if gname in remap:
            return remap[gname]
        new_name = gname
        if new_name in cjk_set:
            new_name = gname + ".cjkdup"
        if new_name in cjk_set:
            i = 1
            while f"{gname}.lat{i}" in cjk_set:
                i += 1
            new_name = f"{gname}.lat{i}"
        remap[gname] = new_name

        g = latin_glyf[gname]
        # 复制 glyf 条目
        import copy
        cjk_glyf.glyphs[new_name] = copy.deepcopy(g)
        # 复制度量
        cjk_hmtx.metrics[new_name] = latin_hmtx[gname]

        # 处理复合字形的组件引用
        if g.isComposite():
            for comp in g.components:
                comp_glyph = comp.glyphName
                if comp_glyph in latin_glyph_set and comp_glyph not in cjk_set:
                    comp.glyphName = import_glyph(comp_glyph)
        imported += 1
        return new_name

    for cp in todo:
        gname = latin_cmap[cp]
        if gname not in latin_glyph_set:
            continue
        new_name = import_glyph(gname)
        cjk_cmap[cp] = new_name

    print("glyphs imported:", imported)

    # 重建 cmap：改用 format 12（支持全 Unicode 范围），避免 format 4 的 16 位上限
    from fontTools.ttLib.tables._c_m_a_p import CmapSubtable
    full = {cp: cjk_cmap[cp] for cp in sorted(cjk_cmap)}
    new_sub = CmapSubtable.newSubtable(12)
    new_sub.platformID = 3
    new_sub.platEncID = 10
    new_sub.language = 0
    new_sub.cmap = full
    # format 12 需要一个 format 4 作为「最后一段」占位，fontTools 会自动生成
    cjk["cmap"].tables = [new_sub]
    print("cmap rebuilt as format 12, entries:", len(full))

    # glyph order 需要包含新字形
    order = list(cjk_glyph_order)
    for gname in remap.values():
        if gname not in order:
            order.append(gname)
    cjk.setGlyphOrder(order)

    # maxp 更新
    maxp = cjk["maxp"]
    maxp.numGlyphs = len(order)

    # 重命名族名，避免 matplotlib 把它误认成系统里的 Droid Sans Fallback
    NEW_FAMILY = "DejaVuCJK"
    for rec in cjk["name"].names:
        try:
            cur = rec.toUnicode()
        except Exception:
            continue
        if rec.nameID in (1, 3, 4, 16):
            if rec.nameID == 6:
                continue  # PostScript name 单独处理
            rec.string = cur.replace("Droid Sans Fallback", NEW_FAMILY).encode(rec.getEncoding())

    cjk.save(OUT_FONT)
    print("saved ->", OUT_FONT)

    # 验证
    chk = TTFont(OUT_FONT)
    cm = chk.getBestCmap()
    test = "ABCxyz0123()[]%-+/ 模型负责像不像测试语义合规率"
    miss = [c for c in test if ord(c) not in cm]
    print("verification missing:", miss if miss else "NONE ✓")


if __name__ == "__main__":
    build()
