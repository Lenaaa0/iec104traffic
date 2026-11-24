#!/usr/bin/env bash
# TrafficLLM 一键复现脚本
#
# 用法:
#   bash reproduce.sh [评估样本数]     # 默认 200 条/任务 (快速, 约 5 分钟)
#   bash reproduce.sh --full           # 全量评估 (18,180 条, 数小时)
#   bash reproduce.sh --full --tasks MTD,WAD
set -euo pipefail

WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDA_ENV="${CONDA_ENV:-trafficllm}"
N_SAMPLES="${1:-200}"

MODE="sample"
if [[ "${1:-}" == "--full" ]]; then
    MODE="full"
    shift
fi

echo "=========================================="
if [[ "${MODE}" == "full" ]]; then
    echo " TrafficLLM 复现 (环境: ${CONDA_ENV}, 全量评估)"
else
    echo " TrafficLLM 复现 (环境: ${CONDA_ENV}, 样本数: ${N_SAMPLES}/任务)"
fi
echo "=========================================="

# 1. 激活环境
source /root/miniconda3/etc/profile.d/conda.sh
conda activate "${CONDA_ENV}"
cd "${WORKDIR}"

python - <<'PY'
import torch, transformers, sys
print(f"Python  : {sys.version.split()[0]}")
print(f"torch   : {torch.__version__} (CUDA {torch.version.cuda})")
print(f"transformers: {transformers.__version__}")
print(f"GPU      : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")
assert torch.cuda.is_available(), "需要可用的 GPU"
PY

# 2. 校验 LFS 指针是否全部解析 (CDN 下载会留下未解析的 LFS 指针)
echo ""
echo "[1/7] 校验 LFS 对象完整性 (修复未解析的 git-lfs 指针)..."
python fetch_lfs_objects.py

# 3. 校验资产完整性
echo ""
echo "[2/7] 校验模型与数据资产..."
python verify_assets.py

# 4. 校验 PEFT 权重（NaN 检查）
echo ""
echo "[3/7] 校验 PEFT checkpoint 数值完整性..."
python verify_peft.py

# 5. 官方 prompt 构造路径一致性校验
echo ""
echo "[4/7] 官方 prompt 构造路径一致性校验..."
python verify_prompt_paths.py

# 6. 双阶段推理演示
echo ""
echo "[5/7] 双阶段推理演示 (Stage1 任务理解 -> Stage2 流量分类)..."
python demo_dual_stage.py

# 7. 生成任务 (MTG) 双 PEFT 链路验证
echo ""
echo "[6/7] 生成任务 MTG 双 PEFT 链路验证..."
python eval_generation_mtg.py

# 8. 各任务批量评估
echo ""
if [[ "${MODE}" == "full" ]]; then
    echo "[7/7] 全量评估各下游任务 (18,180 条, 耗时较长)..."
    python run_full_evals.py "$@"
else
    echo "[7/7] 批量评估各下游任务 (每任务 ${N_SAMPLES} 条)..."
    python run_all_evals.py --num_samples "${N_SAMPLES}"
fi

echo ""
echo "=========================================="
echo " 复现完成！结果见 results/ 目录"
echo "=========================================="
