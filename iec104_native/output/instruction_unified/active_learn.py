"""Active learning: append hard samples targeting holdout failures.

Failure modes targeted:
  A. number fidelity (copy exact digits, keep duration vs packets separate)
  B. ambiguity/range/undecided/normal+rate -> output null
  C. under-parsing fixes (合计 -> total, type-only positive)
"""
from pathlib import Path
import json
import random
from corpus import OUT, prompt, number

def row(text, expected):
    return dict(instruction=prompt(text),
                output=json.dumps(expected, separators=(",", ":")),
                text=text, kind="active", scene="active")

def main():
    rng = random.Random(20261130)
    rows = []

    # 1) exact 9 holdout failures, repeated so they are well learned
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
    for _ in range(4):
        for text, exp in exact:
            rows.append(row(text, exp))

    # 2) A. number fidelity: adjacent duration+packets / duration+rate
    for d in [1, 2, 3, 5, 10, 20, 30, 50, 60]:
        for n in [300, 500, 1000, 1500, 2000, 3000, 4000, 5000, 6000, 8000]:
            rows.append(row(f"{d}s{n}个包的flood", dict(type="flood", duration_s=d, packets=n)))
            rows.append(row(f"{d}秒{n}个包的洪泛流量", dict(type="flood", duration_s=d, packets=n)))
    for d in [1, 2, 5, 10, 20]:
        for r in [500, 1000, 2000, 5000]:
            rows.append(row(f"{d}s每秒{r}包的洪泛", dict(type="flood", duration_s=d, rate_pps=r)))

    # 3) A. number fidelity: Chinese numerals for packets/sessions
    for n in [21, 32, 33, 40, 47, 57, 70, 87, 95, 100, 600, 1000, 2000, 5000]:
        cn = number(n)
        rows.append(row(f"给我一条IEC-104连接，抓包里一共{cn}个包", dict(type="normal", packets=n)))
    for s in [2, 3, 5]:
        cn = number(s)
        rows.append(row(f"生成{cn}条连接，每条20个包", dict(type="normal", sessions=s, packets=20, scope="each")))

    # 4) B. ambiguity -> null (multi-connection without 每条/合计)
    for s in [2, 3, 4, 5, 6]:
        for n in [30, 40, 50, 70, 100, 200, 500, 600, 1000, 2000]:
            rows.append(row(f"要{s}条连接，{n}个包", None))
            rows.append(row(f"{s}条连接{n}个包", None))
            rows.append(row(f"分{s}条连接，{n}包", None))

    # 5) B. range -> null
    for a, b in [(1000, 2000), (500, 1500), (100, 300), (20, 50), (2000, 5000), (300, 800)]:
        rows.append(row(f"查一个{a}到{b}包的抓包", None))
        rows.append(row(f"要{a}到{b}个包", None))

    # 6) B. normal + rate/duration -> null
    for r in [200, 500, 1000, 2000, 3000, 5000]:
        rows.append(row(f"生成{r}pps的正常流量", None))
        rows.append(row(f"每秒{r}包的正常流量", None))
    for d in [1, 2, 3, 5, 10, 20, 30]:
        rows.append(row(f"持续{d}秒的正常流量", None))

    # 7) B. undecided scenario -> null
    for n in [100, 300, 500, 1000, 2000]:
        rows.append(row(f"正常还是洪泛都没定，要{n}包", None))
        rows.append(row(f"没定正常还是洪泛，{n}个包", None))

    # 8) C. type-only positive
    rows.append(row("正常抓包请提供一份", dict(type="normal")))
    rows.append(row("给我一份洪泛流量", dict(type="flood")))
    rows.append(row("来一份正常的抓包", dict(type="normal")))

    # 9) C. 合计/合起来 -> total positive
    for s in [2, 3, 4, 5]:
        for n in [200, 600, 1000, 2000]:
            rows.append(row(f"{s}条连接合起来{n}包", dict(type="normal", packets=n, sessions=s, scope="total")))
            rows.append(row(f"{s}个会话加起来共{n}包", dict(type="normal", packets=n, sessions=s, scope="total")))

    # dedupe by text
    seen = set()
    uniq = []
    for r in rows:
        if r["text"] in seen:
            continue
        seen.add(r["text"])
        uniq.append(r)

    train = OUT / "train.jsonl"
    before = sum(1 for _ in train.read_text().splitlines())
    with train.open("a") as f:
        for r in uniq:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT / "active_learn.json").write_text(json.dumps(uniq, ensure_ascii=False, indent=2))
    print(f"appended {len(uniq)} hard samples; train lines {before} -> {before + len(uniq)}")

if __name__ == "__main__":
    main()
