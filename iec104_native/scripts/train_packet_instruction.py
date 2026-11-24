"""Build paired Chinese count instructions, then fit a separate prefix with train_native."""
import json
import random
import subprocess
import sys
from pathlib import Path
from iec104_native.packet_instruction import PROMPT

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "iec104_native/output/instruction_v1"
TEMPLATES = {
    "one": ["生成{n}个包", "单条IEC104连接，包的数量是{n}", "抓一份共有{n}包的PCAP", "给我做{n}个IEC104数据包", "报文总数定为{n}，一个会话", "我想拿到恰好{n}包的抓包文件"],
    "total": ["{s}条连接总共{n}包", "总数为{n}包，拆成{s}个会话", "全部{s}条连接加起来{n}个数据包", "给我{s}条会话，合计{n}包", "一份{n}包的文件，里面放{s}条连接"],
    "each": ["生成{s}条连接，每条各{n}包", "{s}个会话分别包含{n}个包", "每条连接{n}包，建{s}条", "做{s}条相同长度的连接，单条包数{n}", "给我{s}条会话，各要{n}包"],
    "reject": ["大概{n}包", "请构造{n}个ASDU", "这{s}条连接每条{n}包但总共只有{n}包", "一些IEC104流量", "{n}个I帧", "给我{s}条连接，{n}包", "需要{n}包HTTP数据", "至少{n}个包"],
}

def chinese(n):
    digits = "零一二三四五六七八九"
    if n < 10:
        return digits[n]
    tens, units = divmod(n, 10)
    return (digits[tens] if tens > 1 else "") + "十" + (digits[units] if units else "")

def main():
    rng = random.Random(171)
    OUT.mkdir(parents=True, exist_ok=True)
    for split, size in [("train", 960), ("validation", 64)]:
        rows = []
        for i in range(size):
            kind = list(TEMPLATES)[i % 4]
            templates = TEMPLATES[kind]
            template = rng.choice(templates[:-1]) if split == "train" else templates[-1]
            s = rng.randint(2, 4)
            n = rng.choice([x for x in range(8 if kind == "one" else 8*s, 96)
                            if x not in (21, 32, 33, 57)])
            words = dict(s=chinese(s) if rng.random() < .55 else s,
                         n=chinese(n) if rng.random() < .55 else n)
            target = None if kind == "reject" else dict(sessions=1 if kind == "one" else s,
                       packets=n, scope="each" if kind == "each" else "total")
            rows.append(dict(instruction=PROMPT + template.format(**words) + "\nJSON：",
                             output=json.dumps(target, separators=(",", ":"))))
        rng.shuffle(rows)
        (OUT / f"{split}.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False)+"\n" for row in rows))
    subprocess.run([sys.executable, "iec104_native/scripts/train_native.py", "--do_train",
                    "--model_name_or_path", "models/chatglm2/chatglm2-6b",
                    "--train_file", str(OUT/"train.jsonl"), "--validation_file", str(OUT/"validation.jsonl"),
                    "--output_dir", str(OUT/"instruction_peft"), "--prompt_column", "instruction",
                    "--response_column", "output", "--pre_seq_len", "128", "--fp16",
                    "--per_device_train_batch_size", "4", "--max_steps", "180", "--save_steps", "180",
                    "--logging_steps", "20", "--learning_rate", "0.01", "--warmup_ratio", "0.05",
                    "--max_source_length", "512", "--max_target_length", "48", "--seed", "171"],
                   cwd=ROOT, check=True)

if __name__ == "__main__":
    main()
