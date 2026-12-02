"""Build a unified normal+flood generation instruction corpus for one router PEFT.

Output schema: {type, rate_pps?, duration_s?, packets?, sessions?, scope?}
Hard cases (number fidelity / ambiguity-null / under-parsing) are integrated
directly into the balanced FORM templates rather than appended as a skewed block.
"""
from pathlib import Path
import json
import random

OUT = Path(__file__).resolve().parent

PROMPT = (
    "把用户生成IEC-104离线流量的要求转成一行JSON。"
    "type取normal或flood，省略默认normal。"
    "normal只填packets包数；提到多条连接时加sessions与scope(each每条/total合计)。"
    "flood填rate_pps每秒包数、或duration_s秒数加packets、或只有packets。"
    "只填明说的数值，不要推算。近似、冲突、范围或单位不支持输出null。请求："
)

def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")

def number(i):
    if i < 10:
        return "零一二三四五六七八九"[i]
    for base, unit in [(1000, "千"), (100, "百"), (10, "十")]:
        if i >= base:
            a, b = divmod(i, base)
            prefix = ("" if base == 10 and a == 1 else number(a)) + unit
            return prefix + (("零" if b < base // 10 else "") + number(b) if b else "")

FORM = {
    "count": ["共{n}个包", "包数为{n}", "{n}个数据包", "总计{n}包", "生成{n}个包"],
    "each": ["{s}条连接，每条{n}包", "{s}个会话，各有{n}包", "每条{n}个包，一共有{s}条连接"],
    "total": ["{s}条连接，合计{n}包", "共{n}包，分布于{s}个会话", "一共{s}个会话，全文件{n}包",
              "{s}条连接合起来{n}包", "把{n}个包合计在{s}条会话中"],
    "rate": ["{r}pps", "每秒{r}个包", "速率为{r}包/秒", "{r} PPS"],
    "duration_count": ["{d}秒内共{n}包", "{d}s {n}个包", "全程{d}秒，合计{n}个包", "共{n}包，时长{d}秒",
                       "{d}s{n}个包", "{d}秒{n}个包"],
    "duration_rate": ["持续{d}秒，每秒{r}包", "{r}pps，时长{d}s", "{d}秒，每秒{r}个数据包", "速率{r}包/秒，共{d}秒",
                      "{d}s每秒{r}包"],
    "invalid": ["速率大概{r}pps", "约{d}秒", "总共{n}个ASDU", "至少{n}包", "{s}条连接，{n}包",
                "每秒{r}字节", "每秒{r}包的正常流量", "持续{d}秒的正常流量", "{n}个I帧", "{n}包HTTP数据",
                "包数在{n}上下", "正常还是洪泛都没定要{n}包"],
}

DEV = {
    "count": "文件中共有{n}包", "each": "{s}条会话里各有{n}个包", "total": "把{n}个包合计在{s}条会话中",
    "rate": "平均每秒有{r}包", "duration_count": "用{d}秒收齐{n}个包", "duration_rate": "按每秒{r}包观察{d}秒",
    "invalid": "包数在{n}上下",
}

SCENES = [
    ("normal", ["正常", "普通", "常规", ""]),
    ("flood", ["洪泛", "Flood", "洪水", "flood"]),
]
VALID = {
    "normal": ("count", "each", "total"),
    "flood": ("count", "each", "total", "rate", "duration_count", "duration_rate"),
}

def label(kind, scene, r, n, d, s):
    if kind == "invalid":
        return None
    result = {"type": scene}
    if kind in ("rate", "duration_rate"):
        result["rate_pps"] = r
    if kind in ("duration_count", "duration_rate"):
        result["duration_s"] = d
    if kind in ("count", "duration_count", "each", "total"):
        result["packets"] = n
    if kind in ("each", "total"):
        result.update(sessions=s, scope=kind)
    return result

def corpus(split, per_cell, seen, rng):
    rows = []
    for scene, tokens in SCENES:
        for kind in VALID[scene] + ("invalid",):
            for _ in range(per_cell):
                while True:
                    r, n = (rng.randint(12, 9900) for _ in range(2))
                    d, s = rng.randint(1, 59), rng.randint(2, 8)
                    v = {k: (number(x) if rng.random() < .45 else str(x))
                         for k, x in dict(r=r, n=n, d=d, s=s).items()}
                    body = (rng.choice(FORM[kind]) if split == "train" else DEV[kind]).format(**v)
                    tag = rng.choice(tokens)
                    unit = rng.choice(["流量", "抓包", "样本", "记录"])
                    if split == "train":
                        start = rng.choice(["请生成", "请做一份", "给我", "帮我生成", "来一份", "整一个"])
                        query = rng.choice([f"{start}{body}的{tag}{unit}", f"{start}{tag}{unit}，{body}", f"{tag}{unit}，要求{body}"])
                    else:
                        query = f"生成一份这样的{tag}{unit}：{body}"
                    if query not in seen and 2000 not in (r, n):
                        break
                seen.add(query)
                rows.append(dict(text=query, kind=kind, scene=scene,
                                 expected=label(kind, scene, r, n, d, s)))
    rng.shuffle(rows)
    return rows

def hard_samples():
    """Explicit hard cases: exact holdout failures + type-only + range + numerals."""
    samples = []
    exact = [
        ("请生成1s5000个包的flood", dict(type="flood", duration_s=1, packets=5000)),
        ("帮我生成两条连接合起来六百包的正常样本", dict(type="normal", packets=600, sessions=2, scope="total")),
        ("给我一条IEC-104连接，抓包里一共三十二个包", dict(type="normal", packets=32)),
        ("生成2000pps的正常流量", None),
        ("要两条连接，七十个包", None),
        ("查一个一千到两千包的抓包", None),
        ("正常抓包请提供一份", dict(type="normal")),
        ("正常还是洪泛都没定，要500包", None),
        ("请生成、5个连接500个包的iec104流量", None),
    ]
    for t, e in exact:
        samples.append((t, e))
    # type-only positive
    samples += [
        ("给我一份洪泛流量", dict(type="flood")),
        ("来一份正常的抓包", dict(type="normal")),
        ("洪泛抓包来一份", dict(type="flood")),
    ]
    # range -> null
    samples += [
        ("查一个一千到两千包的抓包", None),
        ("要五百到一千五百个包", None),
        ("查一个一百到三百包的抓包", None),
        ("要二十到五十个包", None),
    ]
    # Chinese numeral packets (number fidelity)
    for n in [30, 32, 45, 57, 70, 95]:
        samples.append((f"抓包里一共{number(n)}个包", dict(type="normal", packets=n)))
    # undecided scenario
    for n in [100, 500]:
        samples.append((f"正常还是洪泛都没定，要{n}包", None))
    return samples

def prompt(text):
    return PROMPT + text + "\nJSON："

def main():
    rng = random.Random(1128)
    hold = [
        ("生成2000pps的洪泛流量", dict(type="flood", rate_pps=2000)),
        ("请生成1s5000个包的flood", dict(type="flood", duration_s=1, packets=5000)),
        ("生成2000个包的洪泛流量", dict(type="flood", packets=2000)),
        ("洪泛抓包，历时二十秒，共四千包", dict(type="flood", duration_s=20, packets=4000)),
        ("帮我生成两条连接合起来六百包的正常样本", dict(type="normal", packets=600, sessions=2, scope="total")),
        ("三条会话，每条四十个包", dict(type="normal", packets=40, sessions=3, scope="each")),
        ("请生成5条连接，每条500个包的iec104流量", dict(type="normal", packets=500, sessions=5, scope="each")),
        ("给我一条IEC-104连接，抓包里一共三十二个包", dict(type="normal", packets=32)),
        ("不要洪泛，我要正常样本，共500个包", dict(type="normal", packets=500)),
        ("生成2000pps的正常流量", None),
        ("找洪泛样本，速率大约每秒二千包", None),
        ("取500个ASDU的普通样本", None),
        ("要两条连接，七十个包", None),
        ("查一个一千到两千包的抓包", None),
        ("正常抓包请提供一份", dict(type="normal")),
        ("正常还是洪泛都没定，要500包", None),
        ("请生成、5个连接500个包的iec104流量", None),
    ]
    seen = {t for t, _ in hold}
    for split, size in [("train", 200), ("validation", 8)]:
        data = corpus(split, size, seen, rng)
        if split == "train":
            for text, expected in hard_samples():
                data.append(dict(text=text, kind="hard", scene="mixed", expected=expected))
            rng.shuffle(data)
        with (OUT / f"{split}.jsonl").open("w") as f:
            for row in data:
                f.write(json.dumps(dict(instruction=prompt(row["text"]),
                                        output=json.dumps(row["expected"], separators=(",", ":")),
                                        text=row["text"], kind=row["kind"], scene=row["scene"]),
                                 ensure_ascii=False) + "\n")
    write_json(OUT / "holdout.json", [dict(text=t, expected=e) for t, e in hold])

if __name__ == "__main__":
    main()
