# coding=utf-8
"""端口扫描字段词汇表与编解码：每条探测 = [START] + gap(4字节,微秒) + port(2字节)。

与 sandi_fields 同一套设计：模型只学字段分布，语法合法性由采样器的
字段域约束保证（field_number / field_choices 只让模型在合法选项里选）。

gap 用微秒（4 字节大端，最大约 71.6 分钟）而非毫秒：参考抓包 66-75% 的
相邻探测间隔是亚毫秒级，毫秒取整会把它们全部压成 0（语料 82.5% 零 gap），
微秒编码保留真实时序。
"""
START = 256
VOCAB = 257
MAX_GAP_US = (1 << 32) - 1
ROUND_GAP_MS = 1000.0   # 相邻探测间隔 >= 1 秒视为轮间空隙（毫秒语义，用于切轮）
ROUND_GAP_US = 1_000_000
CONTEXT = 128           # 每条训练窗口最多含的探测数


def field_number(width, maximum=None):
    value = 0
    for i in reversed(range(width)):
        limit = 255 if maximum is None else min(255, (maximum - (value << (8 * (i + 1)))) >> (8 * i))
        value = value * 256 + (yield tuple(range(limit + 1)))
    return value


def field_choices(values, width):
    value = 0
    options = tuple(sorted(set(values)))
    for i in reversed(range(width)):
        token = yield tuple(sorted({(choice >> (i * 8)) & 255 for choice in options}))
        options = tuple(choice for choice in options if ((choice >> (i * 8)) & 255) == token)
        value = (value << 8) + token
    return value


def encode_probe(gap_us, port):
    yield from int(min(MAX_GAP_US, max(0, round(gap_us)))).to_bytes(4, "big")
    yield from int(port).to_bytes(2, "big")


def select_probe(ports, gap_cap_us=None):
    """字段域生成器：依次产出 gap 与 port 的候选 token 域，返回 (gap_us, port)。"""
    cap = gap_cap_us if gap_cap_us is not None else MAX_GAP_US
    gap = yield from field_number(4, min(cap, MAX_GAP_US))
    port = yield from field_choices(ports, 2)
    return gap, port
