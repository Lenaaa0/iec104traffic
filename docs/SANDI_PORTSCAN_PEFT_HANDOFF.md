# 端口扫描字段 PEFT 交接（2026-12-03）

独立适配器方案：端口扫描的 gap/端口分布学自多源公开抓包，不与 normal/flood 的
IEC-104 字段适配器共用权重。

## 数据（`/root/autodl-tmp/users/zln/data/`）

| 来源 | 内容 | 探测数（SYN） | 用途 |
|---|---|---|---|
| SANDI-2024 `capture104-portscanattack.pcap` | 实验台多端口扫掠（原参考） | 16,070 / 44 轮 | 基准 |
| CTU-IDSEVAL-6（Zenodo 21027042，本机下载后上传） | 三段专用扫描：portscan-1/2/3，含 131k 探测的**全端口 1-65535 双轮扫掠** | 133,344 / 6 轮 | 端口全域覆盖 |
| CICIDS2017 周五 pcap（HF 镜像 bencorn/CICIDS2017，8.84GB） | 官方 PortScan 段 14:00–16:21 ADT，扫描方 172.16.0.1，nmap 风格 1000 端口重扫 | 255,785 / 425 轮 | 慢速长时扫描 |

注：CIC 官方直链已失效（JS 落地页）；Zenodo/archive.org 从训练机不可达；
数据经本机中转下载后 scp 上传。CICIDS 标签 CSV 时间戳有 +13h 偏移
（CICFlowMeter 在 NZ 时区运行所致），窗口按官方攻击时刻表 + pcap epoch 换算。

## 语料（`iec104_native/output/sandi_portscan/`，脚本 `prepare_multi.py`）

- 三源合并 405,199 条探测 / 475 轮；每源按探测时间序 70/15/15 切分后合并切分
  （单源轮数过少时按轮切分会把巨型轮整轮掉进 test，已改为探测级切分）
- token 编码与 prepare.py 一致：`[START, gap×3字节(ms), port×2字节]`
- 词表：256 字节 token + START；目的端口域 65,535（CTU 全端口扫掠带来）

## 训练

- 模型：与 sandi_fields.FieldModel 同构——ChatGLM2-6B 冻结主干 + LoRA(r=8, 末 12 层 QKV)
  + 257 词表输入/输出头；checkpoint 只存可训练参数（10 MB）
- 三轮消融：v1 = SANDI（1200 步）；v2 = SANDI+CTU（4800 步）；v3 = 三源全量（6000 步）
- batch 2（共享机器其他用户占显存，batch 4 OOM）；best checkpoint 按验证 loss 选择
- 复跑需 GPU ~20 GB

## 验收（evaluation.json / evaluation-v2.json / evaluation-v3.json）

留出 = 各源最后 15% 探测（v3 参考 60,780 条）。三轮消融的关键指标：

| 指标 | v1 (SANDI) | v2 (SANDI+CTU) | v3 (三源全量) |
|---|---:|---:|---:|
| 验证 loss | 0.51 | 1.93 | **0.92** |
| 模型端口多样性 | 443 | 14,546 | 4,348 |
| 突发间隔 p90 (ms，参考 5) | 0 | 2 | 0 |
| 轮间空隙 | 无 | 无 | 少量（2 轮） |

结论：数据量扩大后模型学到的分布明显变好（v1→v2 端口多样性 ×33、验证 loss
随词表/数据量正常化后 v3 最优），但**混合源的频率头重脚轻**（CTU 全端口均匀
扫掠把 65k 端口的长尾摊薄，CICIDS 的 1000 端口高频重扫主导输出），加上轮界
事件稀疏，模型在生成结构上仍不如经验采样。**默认生成模式保持结构化经验采样**
（v3 下：端口 33k、轮数 76 vs 参考 70、轮大小 231 vs 150，结构最接近参考）。
PEFT 保留为 `--generation model` 对照；改进路径：按源加权采样、gap 分位桶
编码、更多轮界样本。

## 生成器三模式（`iec104_native/scripts/make_portscan_pcap.py`）

| 模式 | 说明 |
|---|---|
| `auto`（默认）= `empirical` | 结构化经验采样，学自 train+validation 语料分布 |
| `model` | 字段 PEFT 适配器自回归采样 gap/端口（需 `--adapter` 存在） |
| `rule` | 固定 2 ms + 知名端口表 + 7.6 s 轮间空隙的确定性兜底 |

三种模式共同结构件：纯发送端（只发 SYN）、扫描方固定 192.0.2.10、
源端口全程固定（种子 927）、写后回读校验（含独立 IP/TCP 校验和）。

## 生成质量指标（`sandi_portscan/metrics.py`，8 项，GPT 建议清单已落实）

口径统一应用于参考来源与生成样本；结果在 `output/sandi_portscan/metrics.json`。

| 指标 | 参考数据实测 | 经验模式（默认） | 模型模式 |
|---|---|---|---|
| TCP/IP 报文合法率 / 校验和 | — / — | 5000/5000 帧有效，校验和 100% | 同左 |
| 目的端口 JS 距离 vs 参考 | — | 0.58 | **0.48（最好）** |
| 端口重复率（总体） | SANDI 16× / CICIDS 256× | 1.59× | 4.57× |
| 轮内重复因子 | SANDI 1.92（并发扫描器）/ CICIDS 226（真实重试） | **1.0（严格轮内去重）** | 4.57（无轮界约束） |
| IAT p50/p90（μs） | 20-153 / 984-5181 | 41 / 2192 | 0 / 0（坍缩） |
| 零间隔比例（μs） | 0-3.2% | **1.7%** | 96.7%（坍缩） |
| Burst size 中位 | 170-1987 | 783 | 4999（单轮） |
| 目标响应率 | SANDI ~1.5%（响应多数也分片）/ CTU ~0.1-0.5% / CICIDS 0% | N/A（纯发送端设计，与 CICIDS 参考一致） | N/A |

**12-04 μs 修复**：经验池与生成时间戳从毫秒改为微秒（`pools_us.json`），
消除 ms 取整造成的伪零间隔（修复前生成样本零间隔 ≈100%，参考数据为 0%）。

**两个问题的数据答案**：
- 突发性是原始数据自带（SANDI 74.5% 间隔亚毫秒、CTU 中位 20-34μs）；
  之前的全零间隔是 ms 取整伪影，已修。
- 端口重复是原始数据行为（跨轮重扫：SANDI 16×/端口、CICIDS 256×/端口）；
  轮内重复因来源而异（SANDI 轮内基本不重复、CICIDS 有真实重试）。
  经验模式轮内严格去重 + 跨轮频率重扫 = 复刻 SANDI 结构；
  模型模式按学习频率独立采样，未学到轮界依赖（从不输出 ≥1s gap）。

## 复跑命令

```bash
cd /root/autodl-tmp/users/zln/workspace/trafficLLM
export PYTHONUSERBASE=/root/autodl-tmp/users/zln/.local
python -m iec104_native.sandi_portscan.prepare_multi   # 三源语料（含微秒池）
python -m iec104_native.sandi_portscan.train --batch 2 --out .../adapter-v3.pt  # 训练（GPU）
python -m iec104_native.sandi_portscan.evaluate --adapter .../adapter-v3.pt      # 留出验收
python -m iec104_native.sandi_portscan.metrics --samples <生成的pcap...>          # 8 项质量指标
python -m iec104_native.scripts.make_portscan_pcap --ports 1000 --out out.pcap  # 生成（默认经验模式）
```

