#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成年度总结所需的全部图表。"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "annual_report_figs")
os.makedirs(OUT, exist_ok=True)

# 中文字体：使用 scripts_annual/build_font.py 物理合并出来的单一字体
# （DejaVu Sans 的拉丁字形 + Droid Sans Fallback 的 CJK 字形）。
# 本环境 matplotlib 的 per-glyph fallback 不生效，必须合并为单字体。
import matplotlib.font_manager as _fm

_MERGED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "DejaVuSansCJK.ttf")
if not os.path.exists(_MERGED):
    raise SystemExit("请先运行 scripts_annual/build_font.py 生成合并字体")
_fm.fontManager.addfont(_MERGED)
CJK_NAME = _fm.FontProperties(fname=_MERGED).get_name()
print("font:", CJK_NAME)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = [CJK_NAME]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 11
plt.rcParams["figure.dpi"] = 200
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["savefig.facecolor"] = "white"

ACCENT = "#2E5C8A"
ACCENT2 = "#C0504D"
ACCENT3 = "#4F8A5B"
GREY = "#8899AA"

def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p)
    plt.close(fig)
    print("saved", p)
    return p


# ------------------------------------------------------------------
# 图1：整体技术架构（自绘 Pipeline）
# ------------------------------------------------------------------
def fig_architecture():
    fig, ax = plt.subplots(figsize=(11, 5.4))
    ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")

    def box(x, y, w, h, text, fc, ec, fs=9.5, tc="white", weight="bold"):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec=ec, lw=1.4,
                                   joinstyle="round", zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, color=tc, weight=weight, zorder=3, linespacing=1.5)

    def arrow(x1, y1, x2, y2, style="-|>", color="#444", lw=1.5, ls="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle=style, color=color, lw=lw,
                                    linestyle=ls, shrinkA=2, shrinkB=2), zorder=1)

    # 输入层
    ax.text(1, 43.2, "输入：真实变电站镜像流量（Sherlock 01-Basic，4 个 PCAP）",
            fontsize=10, color="#333", weight="bold")
    box(3, 34.5, 21, 6.4, "连接实例级切分\n（44 条独立连接）\nsession id overlap = 0",
        "#E8EEF5", ACCENT, 9.5, "#1F3E5C", "normal")
    box(3, 26.2, 21, 6.4, "Sherlock 统计轮廓\n帧型 / TypeID / 包长\n时间偏移分布",
        "#E8EEF5", ACCENT, 9.5, "#1F3E5C", "normal")
    box(3, 17.9, 21, 6.4, "语义注入 / 去重\nAttack 标注叠加\n数据泄漏审计",
        "#E8EEF5", ACCENT, 9.5, "#1F3E5C", "normal")

    # 模型层
    ax.text(28.5, 43.2, "大模型生成层（ChatGLM2-6B + PEFT）",
            fontsize=10, color="#333", weight="bold")
    box(28, 34.5, 20, 6.4, "Header PEFT\n五元组 + APCI 候选",
        ACCENT, ACCENT, 9.5)
    box(28, 26.2, 20, 6.4, "Payload PEFT\nTypeID 条件 → ASDU",
        ACCENT, ACCENT, 9.5)
    box(28, 17.9, 20, 6.4, "APCI 头直出 PEFT\n（v3 验证路径）",
        "#8AA9C4", ACCENT, 9.5)

    # 确定性层
    ax.text(53.5, 43.2, "确定性协议层（规则负责「对不对」）",
            fontsize=10, color="#333", weight="bold")
    box(53, 34.5, 20, 6.4, "Session Planner\n方向 / 帧型 / 事件序\n请求-响应配对",
        "#EAF1E8", ACCENT3, 9.5, "#2C4A32", "normal")
    box(53, 26.2, 20, 6.4, "Protocol State Machine\nN(S) / N(R) 状态转移\nSTARTDT/STOPDT",
        "#EAF1E8", ACCENT3, 9.5, "#2C4A32", "normal")
    box(53, 17.9, 20, 6.4, "ASDU 语义校验器\n14 个 TypeID 逐类\n元素规格校验",
        "#EAF1E8", ACCENT3, 9.5, "#2C4A32", "normal")

    # 输出层
    ax.text(79.5, 43.2, "产物与评估层", fontsize=10, color="#333", weight="bold")
    box(78, 34.5, 20, 6.4, "Deterministic Encoder\nAPCI + ASDU → APDU",
        "#F6EAEA", ACCENT2, 9.5)
    box(78, 26.2, 20, 6.4, "TCP Flow Builder\n三次握手 / 挥手\nSeq/Ack 连续",
        "#F6EAEA", ACCENT2, 9.5)
    box(78, 17.9, 20, 6.4, "PCAP + 五层验证\nFlowValidator\n独立复核脚本",
        "#F6EAEA", ACCENT2, 9.5)

    # 连接
    for y in (37.7, 29.4, 21.1):
        arrow(24, y, 28, y)
        arrow(48, y, 53, y)
    arrow(63, 34.5, 78, 29.4)
    arrow(63, 26.2, 78, 29.4)
    arrow(63, 21.1, 78, 21.1)
    arrow(88, 34.5, 88, 26.2, lw=0)
    arrow(88, 26.2, 88, 17.9, lw=0)
    ax.add_patch(plt.Rectangle((88, 17.9), 0, 0))

    # 底部横贯箭头：攻击场景
    ax.add_patch(plt.Rectangle((24, 6.2), 74, 5.6, fc="#F3F0E6", ec="#B8A96A", lw=1.3, zorder=2))
    ax.text(61, 9.0, "攻击场景编排：Normal / FDI / Replay / Flood / Unauthorized  ——  模型输出语义，规则执行时序与扩展",
            ha="center", va="center", fontsize=9.8, color="#5A4E1E", weight="bold", zorder=3)
    arrow(38, 17.9, 38, 11.8, color="#B8A96A", lw=1.3)
    arrow(63, 17.9, 63, 11.8, color="#B8A96A", lw=1.3)

    ax.text(1, 1.6,
            "职责边界：模型负责「像不像」（业务语义、端点分布、载荷内容）；确定性规则负责「对不对」（序号、校验和、状态机、长度域）",
            fontsize=9.2, color="#555")
    save(fig, "fig1_architecture.png")


# ------------------------------------------------------------------
# 图2：模型 vs 规则的字节归因
# ------------------------------------------------------------------
def fig_attribution():
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    labels = ["APDU 内\n模型贡献", "APDU 内\n规则贡献"]
    vals = [20.34, 79.66]
    colors = [ACCENT, GREY]
    w = ax.pie(vals, labels=labels, colors=colors, startangle=90,
               autopct="%1.1f%%", counterclock=False,
               wedgeprops=dict(width=0.42, edgecolor="white", linewidth=2),
               textprops=dict(fontsize=10))
    for a in ax.texts:
        a.set_color("white" if "%" in a.get_text() and len(a.get_text()) > 5 else "#222")
    ax.set_title("v3 路径（APCI 头直出）：APDU 内字节归因\nn = 200 样本",
                 fontsize=11, weight="bold", color="#1F3E5C", pad=8)
    ax.text(0, -1.28, "以太网帧整体中模型贡献 ≈ 3.3%",
            ha="center", fontsize=9.2, color="#666")

    ax = axes[1]
    fts = ["I 帧", "S 帧", "U 帧"]
    ratios = [11.74, 33.33, 66.67]
    frames = [81, 106, 13]
    bars = ax.bar(fts, ratios, color=[ACCENT, "#7BA0C0", ACCENT3], width=0.56,
                  edgecolor="white", linewidth=1.5)
    for b, r, n in zip(bars, ratios, frames):
        ax.text(b.get_x() + b.get_width() / 2, r + 1.8,
                f"{r:.1f}%\n(n={n})", ha="center", fontsize=9.5, color="#333")
    ax.set_ylim(0, 82)
    ax.set_ylabel("模型贡献字节占 APDU 比例 (%)", fontsize=10)
    ax.set_title("按帧类型拆分：低熵枚举字段可学，高熵载荷不可学",
                 fontsize=11, weight="bold", color="#1F3E5C", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, ls="--")
    ax.set_axisbelow(True)
    fig.suptitle("模型字节贡献归因 —— 诚实标注模型能力的边界",
                 fontsize=12, weight="bold", color="#1F3E5C", y=1.045)
    save(fig, "fig2_attribution.png")


# ------------------------------------------------------------------
# 图3：语义能力评估（留出集）
# ------------------------------------------------------------------
def fig_holdout():
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0))

    # 左：字段级准确率
    ax = axes[0]
    fields = ["GAP_MS", "ORIGINATOR", "CONTROL_OP", "EVENT_COUNT", "DURATION_MS",
              "VALUE", "IOA", "TARGET_VALUE", "ROUNDS", "REC_ID", "ORIGINAL_VALUE"]
    acc = [100.0, 100.0, 100.0, 83.3, 80.0, 72.1, 53.2, 36.7, 16.7, 15.4, 0.0]
    y = np.arange(len(fields))
    colors = [ACCENT3 if a >= 80 else (ACCENT if a >= 50 else ACCENT2) for a in acc]
    ax.barh(y, acc, color=colors, height=0.62, edgecolor="white", linewidth=1)
    ax.set_yticks(y); ax.set_yticklabels(fields, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    for i, a in enumerate(acc):
        ax.text(a + 1.6, i, f"{a:.1f}%", va="center", fontsize=8.8, color="#444")
    ax.set_xlabel("字段级准确率 (%)", fontsize=10)
    ax.set_title("A 层：逐字段准确率（n = 150）\n瓶颈是「长字面量搬运」而非协议语义",
                 fontsize=11, weight="bold", color="#1F3E5C", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.22, ls="--"); ax.set_axisbelow(True)

    # 右：成功来源归因
    ax = axes[1]
    src = ["model_driven\n模型直接驱动", "model_error_overridden\n模型错误被规则覆盖",
           "model_error_failed\n模型错误且未兜底", "deterministic_rule\n纯规则生成"]
    cnt = [69, 1, 80, 0]
    pct = [46.0, 0.7, 53.3, 0.0]
    colors = [ACCENT3, "#E0A458", ACCENT2, GREY]
    bars = ax.bar(src, pct, color=colors, width=0.58, edgecolor="white", linewidth=1.5)
    for b, p, c in zip(bars, pct, cnt):
        ax.text(b.get_x() + b.get_width() / 2, p + 1.5,
                f"{p:.1f}%\n({c} 例)", ha="center", fontsize=9.2, color="#333")
    ax.set_ylim(0, 64)
    ax.set_ylabel("占比 (%)", fontsize=10)
    ax.set_title("B 层：端到端 50.0% 的成功来源归因\n规则兜底仅贡献 0.7 pp",
                 fontsize=11, weight="bold", color="#1F3E5C", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, ls="--"); ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=8.2)

    fig.suptitle("留出集（semantic-holdout-v1.0）模型语义能力实测",
                 fontsize=12, weight="bold", color="#1F3E5C", y=1.05)
    save(fig, "fig3_holdout.png")


# ------------------------------------------------------------------
# 图4：Attack 模式对比（基线 vs 留出集）
# ------------------------------------------------------------------
def fig_attack():
    fig, ax = plt.subplots(figsize=(9.6, 4.0))
    types = ["Normal", "FDI", "Replay", "Flood", "Unauthorized"]
    base = [60.0, 0.0, 60.0, 100.0, 100.0]
    hold = [26.7, 40.0, 0.0, 83.3, 100.0]
    x = np.arange(len(types))
    w = 0.36
    b1 = ax.bar(x - w / 2, base, w, label="冻结基线 semantic-baseline-v2.0（n=50，每类 10 例）",
                color="#9FB6CC", edgecolor="white", linewidth=1.3)
    b2 = ax.bar(x + w / 2, hold, w, label="独立留出集 semantic-holdout-v1.0（n=150，每类 30 例）",
                color=ACCENT, edgecolor="white", linewidth=1.3)
    for bs in (b1, b2):
        for b in bs:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8,
                    f"{b.get_height():.0f}", ha="center", fontsize=9, color="#333")
    ax.set_xticks(x); ax.set_xticklabels(types, fontsize=10.5)
    ax.set_ylim(0, 116)
    ax.set_ylabel("攻击行为整体通过率 (%)", fontsize=10)
    ax.set_title("评测集 IOA 段的选择可单独制造 48 个百分点虚高",
                 fontsize=12, weight="bold", color="#1F3E5C", pad=10)
    ax.legend(fontsize=8.8, loc="upper center", frameon=False, ncol=1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, ls="--"); ax.set_axisbelow(True)
    fig.text(0.5, -0.04,
             "基线 IOA 全部落在 1xxxx/2xxxx/3xxxx（模型能正确搬运的数字段），留出集刻意使用 4xxxx/5xxxx/42xxx/47xxxx",
             ha="center", fontsize=9, color="#666")
    save(fig, "fig4_attack_compare.png")


# ------------------------------------------------------------------
# 图5：五层协议验证 + 端到端流水线
# ------------------------------------------------------------------
def fig_layers():
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.7),
                             gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    layers = ["L1 APDU/ASDU 结构", "L2 FlowValidator 六维", "L3 IP/TCP 校验和",
              "L4 第三方解析 (TShark)", "L5 真实 Socket 互操作"]
    res = [100.0, 99.2, 100.0, None, 100.0]
    counts = ["131/131", "130/131", "131/131", "Not Run", "65/65"]
    y = np.arange(len(layers))
    for i, (r, c) in enumerate(zip(res, counts)):
        if r is None:
            ax.barh(i, 100, color="#E8E8E8", height=0.55, edgecolor=GREY,
                    linewidth=1.2, linestyle="--")
            ax.text(50, i, "Not Run（本环境未安装 tshark）", ha="center", va="center",
                    fontsize=9, color="#666", style="italic")
        else:
            ax.barh(i, r, color=ACCENT3 if r >= 99.5 else "#E0A458", height=0.55,
                    edgecolor="white", linewidth=1)
            ax.text(min(r, 100) - 2, i, f"{r:.1f}%  ({c})", ha="right", va="center",
                    fontsize=9, color="white", weight="bold")
    ax.set_yticks(y); ax.set_yticklabels(layers, fontsize=9.3)
    ax.invert_yaxis(); ax.set_xlim(0, 100)
    ax.set_xlabel("通过率 (%)", fontsize=10)
    ax.set_title("协议验证五层结构（严格分离，不合并通过率）",
                 fontsize=11, weight="bold", color="#1F3E5C", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.22, ls="--"); ax.set_axisbelow(True)

    # 右：端到端流水线
    ax = axes[1]
    stages = ["模型\n输出", "Schema\n校验", "确定性\n编码", "状态机\n组流", "PCAP\n产出", "五层\n验证"]
    accs = [46.0, 87.3, 100.0, 100.0, 100.0, 99.2]
    x = np.arange(len(stages))
    bars = ax.bar(x, accs, color=[ACCENT, "#7BA0C0", ACCENT3, ACCENT3, ACCENT3, "#7BA0C0"],
                  width=0.6, edgecolor="white", linewidth=1.4)
    for b, a in zip(bars, accs):
        ax.text(b.get_x() + b.get_width() / 2, a + 2, f"{a:.1f}", ha="center",
                fontsize=9, color="#333", weight="bold")
    ax.set_xticks(x); ax.set_xticklabels(stages, fontsize=9)
    ax.set_ylim(0, 118)
    ax.set_ylabel("通过率 (%)", fontsize=10)
    ax.set_title("端到端流水线各级通过率\n模型是短板，规则层已稳定",
                 fontsize=11, weight="bold", color="#1F3E5C", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, ls="--"); ax.set_axisbelow(True)
    save(fig, "fig5_layers.png")


# ------------------------------------------------------------------
# 图6：PEFT 训练收敛 + APCI 验证率
# ------------------------------------------------------------------
def fig_training():
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8))

    ax = axes[0]
    ckpts = [1000, 2000, 3000, 4000, 6000, 8000]
    vals = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    ax.plot(ckpts, vals, "o-", color=ACCENT, lw=2.2, ms=7,
            markerfacecolor="white", markeredgewidth=2)
    ax.axhline(0.95, color=ACCENT2, ls="--", lw=1.5)
    ax.text(ckpts[0], 0.90, "验收门限 0.95", fontsize=9, color=ACCENT2)
    ax.set_xlabel("训练 checkpoint（步）", fontsize=10)
    ax.set_ylabel("apci_valid_rate", fontsize=10)
    ax.set_ylim(0.85, 1.06)
    ax.set_title("v3（APCI 头直出）：验收指标 apci_valid_rate\n200 样本 × 4 个 checkpoint 全通过",
                 fontsize=10.8, weight="bold", color="#1F3E5C", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, ls="--")

    ax = axes[1]
    names = ["v1\n(随机高熵语料)", "v3\n(APCI 低熵枚举)"]
    losses = [0.25, 0.0161]
    bars = ax.bar(names, losses, color=[ACCENT2, ACCENT3], width=0.45,
                  edgecolor="white", linewidth=1.5)
    for b, l in zip(bars, losses):
        ax.text(b.get_x() + b.get_width() / 2, l + 0.012,
                f"train_loss = {l}", ha="center", fontsize=9.5, color="#333", weight="bold")
    ax.set_ylim(0, 0.30)
    ax.set_ylabel("训练损失", fontsize=10)
    ax.set_title("任务收缩带来的收益：\n模型只学低熵枚举字段，损失降低一个数量级",
                 fontsize=10.8, weight="bold", color="#1F3E5C", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, ls="--"); ax.set_axisbelow(True)
    save(fig, "fig6_training.png")


# ------------------------------------------------------------------
# 图7：语义合规率（目标达成）
# ------------------------------------------------------------------
def fig_compliance():
    fig, ax = plt.subplots(figsize=(9.4, 3.9))
    items = ["APDU 合法率", "ASDU 合规率", "协议状态转换\n合法率", "N(S)/N(R)\n连续率",
             "PCAP 全维度\n检查通过率", "校验和\n正确率", "Wireshark\n预期识别率"]
    vals = [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0]
    x = np.arange(len(items))
    bars = ax.bar(x, vals, color=ACCENT3, width=0.56, edgecolor="white", linewidth=1.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v - 8, f"{v:.0f}%", ha="center",
                fontsize=10, color="white", weight="bold")
    ax.set_xticks(x); ax.set_xticklabels(items, fontsize=8.8)
    ax.set_ylim(0, 118)
    ax.set_ylabel("通过率 (%)", fontsize=10)
    ax.axhline(90, color=ACCENT2, ls="--", lw=1.6)
    ax.text(6.35, 91.5, "目标：> 90%", fontsize=9.5, color=ACCENT2, weight="bold", ha="right")
    ax.set_title("端到端评估（20 session × 32 事件，796 包）：协议层全维度通过率",
                 fontsize=12, weight="bold", color="#1F3E5C", pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, ls="--"); ax.set_axisbelow(True)
    fig.text(0.5, -0.03,
             "口径说明：本表为「协议生成质量」维度；模型自身语义能力单独在图 3 报告，两者不合并",
             ha="center", fontsize=9, color="#666")
    save(fig, "fig7_compliance.png")


# ------------------------------------------------------------------
# 图8：问题排查与修复（Wireshark 识别率）
# ------------------------------------------------------------------
def fig_wireshark():
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6))
    ax = axes[0]
    ax.bar(["修复前", "修复后"], [33.0, 100.0], color=[ACCENT2, ACCENT3],
           width=0.45, edgecolor="white", linewidth=1.5)
    for i, v in enumerate([33.0, 100.0]):
        ax.text(i, v - 9, f"{v:.0f}%", ha="center", fontsize=13, color="white", weight="bold")
    ax.set_ylim(0, 118)
    ax.set_ylabel("Wireshark 预期识别率 (%)", fontsize=10)
    ax.set_title("端点角色归一化修复效果", fontsize=11, weight="bold", color="#1F3E5C", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, ls="--"); ax.set_axisbelow(True)

    ax = axes[1]
    ax.axis("off")
    items = [
        ("根因", "dissector 只挂 TCP 2404，且按 SYN 目的端口推断 server_port", ACCENT2),
        ("现象", "模型随机给出 sport=2404 → SYN 由子站发出 → 整条连接不挂解码器", ACCENT2),
        ("对照", "帧字节完全合规（68040b000000 = STARTDT_CON），只是连接没挂上解码器", "#8A7A3A"),
        ("修复", "增加 endpoint_normalizer：只交换端点角色，不改 IP/端口数值", ACCENT3),
        ("约束", "保持模型采样的端口分布风格不变，仅纠正连接方向语义", ACCENT3),
    ]
    y = 5.4
    for tag, txt, c in items:
        ax.add_patch(plt.Rectangle((0.01, y - 0.52), 0.13, 1.04, fc=c, ec=c, zorder=2))
        ax.text(0.075, y, tag, ha="center", va="center", fontsize=9.5,
                color="white", weight="bold", zorder=3)
        ax.text(0.17, y, txt, ha="left", va="center", fontsize=9, color="#333", zorder=3)
        y -= 1.28
    ax.set_xlim(0, 1); ax.set_ylim(0.2, 6.4)
    ax.set_title("调试过程实录（三个真问题之一）", fontsize=11, weight="bold",
                 color="#1F3E5C", pad=8)
    save(fig, "fig8_wireshark.png")


if __name__ == "__main__":
    fig_architecture()
    fig_attribution()
    fig_holdout()
    fig_attack()
    fig_layers()
    fig_training()
    fig_compliance()
    fig_wireshark()
    print("ALL DONE ->", os.path.abspath(OUT))
