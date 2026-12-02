set -eu
export PYTHONUSERBASE=/root/autodl-tmp/users/zln/.local
export PYTHONPATH=.
export HF_HUB_OFFLINE=1
export WANDB_MODE=disabled
run_dir=$(dirname "$0")
py=/root/miniconda3/bin/python
"$py" "$run_dir/corpus.py"
"$py" iec104_native/scripts/train_native.py --do_train \
  --model_name_or_path models/chatglm2/chatglm2-6b \
  --train_file "$run_dir/train.jsonl" \
  --validation_file "$run_dir/validation.jsonl" \
  --output_dir "$run_dir/adapter" \
  --prompt_column instruction --response_column output \
  --pre_seq_len 128 --fp16 \
  --per_device_train_batch_size 8 --num_train_epochs 1 \
  --save_strategy no --logging_steps 24 \
  --learning_rate 0.008 --warmup_ratio 0.05 \
  --max_source_length 208 --max_target_length 72 \
  --seed 1128 --disable_tqdm true --report_to none
