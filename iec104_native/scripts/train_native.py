#!/usr/bin/env python
# coding=utf-8
"""IEC-104 原生流量生成 —— TrafficLLM 微调（Stage 2：Task-Specific Traffic Tuning）。

对应论文 §III-C 的第二阶段：让 LLM 在**给定任务指令**的条件下直接生成
IEC-104 线路字节（而不是结构化 JSON 字段）。

与既有 ``dual-stage-tuning/main.py`` 的关系
-------------------------------------------
本脚本**独立实现**，不修改原训练器。差异点：

1. 训练数据来自 ``iec104_native/data/*.jsonl``（IEC-104 原生语料）。
2. 评估指标换成 IEC-104 专用指标（字节完全匹配率、APDU 可解析率、
   APCI 结构合规率），而非 BLEU/ROUGE。
3. 输出目录固定在 ``iec104_native/peft/``，与既有 PEFT 权重隔离。

依赖：复用原项目的 ``ChatGLM2`` 权重加载路径与 p-tuning v2 prefix encoder。

用法::

    python iec104_native/scripts/train_native.py \
        --model_name_or_path models/chatglm2/chatglm2-6b \
        --train_file iec104_native/data/train.jsonl \
        --validation_file iec104_native/data/validation.jsonl \
        --output_dir iec104_native/peft/iec104-native-generation \
        --pre_seq_len 128 --num_train_epochs 1
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dual-stage-tuning"))

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import (  # noqa: E402
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    HfArgumentParser,
    Seq2SeqTrainingArguments,
    set_seed,
)

from iec104_native.native_arguments import (  # noqa: E402
    NativeDataTrainingArguments,
    NativeModelArguments,
)
from iec104_native.native_trainer import NativeSeq2SeqTrainer  # noqa: E402
from iec104_native.prefix_init import init_prefix_encoder  # noqa: E402

# 复用既有 ChatGLM2 兼容垫片（transformers 4.5x 兼容）
from iec104_generation.trafficllm_backend import (  # noqa: E402
    patch_chatglm_generation,
    patch_chatglm_tokenizer,
)

from iec104_native.metrics import (  # noqa: E402
    NativeGenerationMetrics,
    evaluate_native_predictions,
)
from iec104_native.jsonl_data import (  # noqa: E402
    JsonlDataset,
    load_jsonl_dataset,
)

logger = logging.getLogger(__name__)


def get_parser() -> Tuple[HfArgumentParser, argparse.ArgumentParser]:
    """返回两个解析器。

    * ``HfArgumentParser`` —— 复用原项目的 ``ModelArguments`` /
      ``DataTrainingArguments`` / ``Seq2SeqTrainingArguments``；
    * ``argparse.ArgumentParser`` —— 承载本实验额外参数
      （``--native_report_path``）。

    分成两个解析器，是因为 ``HfArgumentParser`` 只支持一组 dataclass，
    而我们需要额外参数且不能污染原项目的 arguments 模块。
    """
    hf_parser = HfArgumentParser(
        (NativeModelArguments, NativeDataTrainingArguments, Seq2SeqTrainingArguments)
    )
    extra_parser = argparse.ArgumentParser(add_help=False)
    extra_parser.add_argument(
        "--native_report_path",
        type=str,
        default=None,
        help="把 IEC-104 原生生成的最终评估报告写到这个路径",
    )
    return hf_parser, extra_parser


def _init_prefix_encoder(model, pre_seq_len: Optional[int], logger) -> None:
    """兼容旧调用点：委托给 :func:`iec104_native.prefix_init.init_prefix_encoder`。"""
    init_prefix_encoder(model, pre_seq_len, logger)


def main() -> int:
    hf_parser, extra_parser = get_parser()

    native_report_path: Optional[str] = None
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args = hf_parser.parse_json_file(
            json_file=os.path.abspath(sys.argv[1])
        )
    else:
        # 先摘出本实验的额外参数，剩余参数交给 HfArgumentParser。
        # 必须同时从 sys.argv 中移除，否则 HfArgumentParser 会因
        # 「不认识的参数」而报错。
        extra_known, remaining = extra_parser.parse_known_args()
        native_report_path = extra_known.native_report_path
        sys.argv = [sys.argv[0]] + remaining
        model_args, data_args, training_args = hf_parser.parse_args_into_dataclasses()

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    set_seed(training_args.seed)

    # ---- 数据 -------------------------------------------------------------
    data_files = {}
    if data_args.train_file:
        data_files["train"] = data_args.train_file
    if data_args.validation_file:
        data_files["validation"] = data_args.validation_file
    if data_args.test_file:
        data_files["test"] = data_args.test_file
    if not data_files:
        raise ValueError("至少需要 --train_file")

    raw_datasets: Dict[str, Any] = {}
    for split, path in data_files.items():
        records = load_jsonl_dataset(path)
        logger.info("加载 %s: %d 条 (%s)", split, len(records), path)
        raw_datasets[split] = JsonlDataset(records)

    # ---- 模型 -------------------------------------------------------------
    config = AutoConfig.from_pretrained(
        model_args.model_name_or_path, trust_remote_code=True
    )
    if model_args.pre_seq_len is not None:
        config.pre_seq_len = model_args.pre_seq_len
        config.prefix_projection = model_args.prefix_projection
    if not hasattr(config, "num_hidden_layers"):
        config.num_hidden_layers = int(getattr(config, "num_layers", 28))

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path, trust_remote_code=True
    )
    # 兼容垫片是**类级别**的，须在实例化之后用 type(instance) 调用。
    patch_chatglm_tokenizer(type(tokenizer))

    if model_args.ptuning_checkpoint:
        model = AutoModel.from_pretrained(
            model_args.model_name_or_path, config=config, trust_remote_code=True
        )
        prefix_state_dict = torch.load(
            os.path.join(model_args.ptuning_checkpoint, "pytorch_model.bin"),
            map_location="cpu",
        )
        new_prefix_state_dict = {
            k[len("transformer.prefix_encoder."):]: v
            for k, v in prefix_state_dict.items()
            if k.startswith("transformer.prefix_encoder.")
        }
        model.transformer.prefix_encoder.load_state_dict(new_prefix_state_dict)
        logger.info(
            "已从 %s 载入 p-tuning v2 prefix encoder", model_args.ptuning_checkpoint
        )
    else:
        model = AutoModel.from_pretrained(
            model_args.model_name_or_path, config=config, trust_remote_code=True
        )
        _init_prefix_encoder(model, model_args.pre_seq_len, logger)

    # 生成兼容垫片（类级别），必须在模型实例化之后调用。
    patch_chatglm_generation(type(model))
    # ---- 可选：field 专用 LoRA -------------------------------------------
    # 该路径只用于 tamper field 实验，默认关闭，不影响原 native 训练。
    field_lora_targets = []
    if model_args.lora:
        if model_args.pre_seq_len is None:
            raise ValueError("--lora requires --pre_seq_len for frozen-base field training")
        from peft import LoraConfig, inject_adapter_in_model
        layers = model.transformer.num_layers
        field_lora_targets = []
        for layer in range(layers):
            field_lora_targets.extend([
                f"encoder.layers.{layer}.self_attention.query_key_value",
                f"encoder.layers.{layer}.self_attention.dense",
                f"encoder.layers.{layer}.mlp.dense_h_to_4h",
                f"encoder.layers.{layer}.mlp.dense_4h_to_h",
            ])
        model.transformer.requires_grad_(False)
        inject_adapter_in_model(
            LoraConfig(r=model_args.lora_rank, lora_alpha=model_args.lora_alpha,
                       target_modules=field_lora_targets),
            model.transformer,
        )
        if getattr(model.transformer, "prefix_encoder", None) is not None:
            model.transformer.prefix_encoder.requires_grad_(True)
        lora_dir = Path(training_args.output_dir)
        lora_dir.mkdir(parents=True, exist_ok=True)
        (lora_dir / "field_lora.json").write_text(json.dumps({
            "enabled": True, "rank": model_args.lora_rank,
            "alpha": model_args.lora_alpha, "target_modules": field_lora_targets,
        }, ensure_ascii=False, indent=2) + "\n")
        trainables = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info("field LoRA enabled: rank=%s trainable=%s", model_args.lora_rank, trainables)
        print(f"field LoRA enabled: rank={model_args.lora_rank} trainable={trainables}", flush=True)


    if model_args.quantization_bit is not None:
        model = model.quantize(model_args.quantization_bit)
    if model_args.pre_seq_len is not None:
        model = model.half()
        model.transformer.prefix_encoder.float()
    else:
        model = model.float()
    if model_args.pre_seq_len is not None:
        model = model.half()
        model.transformer.prefix_encoder.float()
    else:
        model = model.float()
    if model_args.lora:
        # GradScaler cannot unscale FP16 gradients.  Keep only the trainable
        # prefix/LoRA parameters in fp32 while the frozen base remains fp16.
        converted = 0
        for name, param in model.named_parameters():
            if ".lora_" in name and param.requires_grad:
                param.data = param.data.float()
                converted += 1
        logger.info("field LoRA parameters kept in fp32: %s", converted)

    # ---- 预处理 -----------------------------------------------------------
    prompt_column = data_args.prompt_column or "instruction"
    response_column = data_args.response_column or "output"
    history_column = data_args.history_column
    prefix = data_args.source_prefix or ""

    def preprocess_function_train(rec: Dict[str, Any]) -> Dict[str, List]:
        """把单条记录转成 ``input_ids`` / ``labels``。

        注意：本项目的 :class:`JsonlDataset.map` 按**单条记录**调用，
        因此这里不是 batched 版本（与原 ``dual-stage-tuning/main.py``
        的 batched 版本语义不同，但结果等价）。
        """
        max_seq_length = data_args.max_source_length + data_args.max_target_length + 1
        query = rec.get(prompt_column)
        answer = rec.get(response_column)
        if not query or not answer:
            return {}

        history = rec.get(history_column) if history_column else None
        prompt = prefix + tokenizer.build_prompt(query, history)

        a_ids = tokenizer.encode(
            text=prompt,
            add_special_tokens=True,
            truncation=True,
            max_length=data_args.max_source_length,
        )
        b_ids = tokenizer.encode(
            text=answer,
            add_special_tokens=False,
            truncation=True,
            max_length=data_args.max_target_length,
        )

        context_length = len(a_ids)
        input_ids = a_ids + b_ids + [tokenizer.eos_token_id]
        labels = (
            [tokenizer.pad_token_id] * context_length
            + b_ids
            + [tokenizer.eos_token_id]
        )
        pad_len = max_seq_length - len(input_ids)
        input_ids = input_ids + [tokenizer.pad_token_id] * pad_len
        labels = labels + [tokenizer.pad_token_id] * pad_len
        if data_args.ignore_pad_token_for_loss:
            labels = [(l if l != tokenizer.pad_token_id else -100) for l in labels]

        return {"input_ids": input_ids, "labels": labels}

    def preprocess_function_eval(rec: Dict[str, Any]) -> Dict[str, Any]:
        """把单条记录转成模型输入（推理/评估用）。

        与训练预处理不同，评估时**不做定长填充**——不同样本长度不同，
        由 ``DataCollatorForSeq2Seq`` 在组批时统一 pad。
        """
        query = rec.get(prompt_column)
        answer = rec.get(response_column)
        if not query or not answer:
            return {}
        history = rec.get(history_column) if history_column else None
        prompt = prefix + tokenizer.build_prompt(query, history)

        model_inputs = tokenizer(
            prompt,
            max_length=data_args.max_source_length,
            truncation=True,
            padding=False,
        )
        labels = tokenizer(
            text_target=answer,
            max_length=data_args.val_max_target_length,
            truncation=True,
        )
        if data_args.ignore_pad_token_for_loss:
            # 单条记录时 ``text_target=`` 返回的是**扁平** id 列表，
            # 而批量调用时是嵌套列表——两种形态都要处理。
            label_ids = labels["input_ids"]
            if label_ids and not isinstance(label_ids[0], list):
                labels["input_ids"] = [
                    l if l != tokenizer.pad_token_id else -100 for l in label_ids
                ]
            else:
                labels["input_ids"] = [
                    [(l if l != tokenizer.pad_token_id else -100) for l in label]
                    for label in label_ids
                ]
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    column_names = raw_datasets["train"].column_names

    if training_args.do_train:
        train_dataset = raw_datasets["train"]
        if data_args.max_train_samples is not None:
            train_dataset = train_dataset.select(
                range(min(len(train_dataset), data_args.max_train_samples))
            )
        train_dataset = train_dataset.map(
            preprocess_function_train,
            remove_columns=column_names,
            desc="Tokenizing train dataset",
        )
        logger.info("训练集预处理完成: %d 条", len(train_dataset))

    eval_dataset = None
    eval_targets: List[str] = []
    if "validation" in raw_datasets:
        raw_val = raw_datasets["validation"]
        if data_args.max_eval_samples is not None:
            raw_val = raw_val.select(
                range(min(len(raw_val), data_args.max_eval_samples))
            )
        eval_targets = [r[response_column] for r in raw_val.to_list()]
        if training_args.do_eval:
            eval_dataset = raw_val.map(
                preprocess_function_eval,
                remove_columns=column_names,
                desc="Tokenizing validation dataset",
            )
            logger.info("验证集预处理完成: %d 条", len(eval_dataset))

    # ---- 指标 -------------------------------------------------------------
    native_metrics = NativeGenerationMetrics()

    def compute_metrics(eval_preds):
        """计算 IEC-104 原生生成指标。

        参数
        ----
        eval_preds:
            ``(preds, labels)``。``preds`` 在
            ``predict_with_generate=True`` 时是**生成出的 token id 序列**，
            否则是 logits。

        参考文本
        --------
        参考标签这里用 ``eval_targets``（验证集的**原始输出字符串**），
        而不是 ``eval_preds`` 里的 ``labels``：

        * ``labels`` 是**截断后**的 token 序列（``val_max_target_length``），
          逐字节比对会失真；
        * 原始字符串才是「参考字节」的真身。
        """
        preds, _labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]

        # numpy 数组不能直接用于布尔判断。
        preds_list = list(preds) if preds is not None else []
        if preds_list and isinstance(preds_list[0], str):
            decoded_preds = list(preds_list)
        else:
            decoded_preds = tokenizer.batch_decode(
                preds_list, skip_special_tokens=True
            )

        decoded_labels = list(eval_targets)

        result = native_metrics.compute(decoded_preds, decoded_labels)

        # 保留传统文本指标作为辅助观察（不作为主指标）
        try:
            from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

            bleu = []
            for pred, label in zip(decoded_preds, decoded_labels):
                ref_tokens = label.split()
                hyp_tokens = pred.split()
                if not ref_tokens or not hyp_tokens:
                    continue
                bleu.append(
                    sentence_bleu(
                        [ref_tokens], hyp_tokens,
                        smoothing_function=SmoothingFunction().method1,
                    )
                )
            if bleu:
                result["bleu-4"] = round(float(np.mean(bleu)), 4)
        except Exception as exc:  # pragma: no cover - 可选指标
            logger.warning("BLEU 计算失败（忽略）: %s", exc)

        logger.info("IEC104 原生生成评估指标: %s", result)
        return result

    # 训练集样本已定长填充（见 preprocess_function_train），长度一致；
    # 验证集样本长度不一，因此这里启用动态 padding，
    # 由 tokenizer.pad 在组批时统一补齐。
    # ChatGLM2 的 tokenizer 固定使用 left padding，与既有实验一致。
    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        label_pad_token_id=(
            -100 if data_args.ignore_pad_token_for_loss else tokenizer.pad_token_id
        ),
        pad_to_multiple_of=None,
        padding=True,
    )

    trainer = NativeSeq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset if training_args.do_train else None,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        tokenizer=tokenizer,  # prediction_step 需要它来解码生成结果
        save_changed=True,  # 只保存 prefix encoder（p-tuning v2）
    )

    if training_args.do_train:
        train_result = trainer.train()
        trainer.save_model()
        metrics = train_result.metrics
        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)
        trainer.save_state()

    if training_args.do_eval and eval_dataset is not None:
        metrics = trainer.evaluate()
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    # ---- 写出最终原生评估报告 -------------------------------------------
    if native_report_path and eval_targets:
        out_path = Path(native_report_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        decoded: List[str] = []
        if eval_dataset is not None:
            predictions = trainer.predict(
                eval_dataset,
                metric_key_prefix="final",
            )
            preds = predictions.predictions
            # ``predictions.predictions`` 在 transformers 4.57 中是 numpy
            # 数组，不能直接用于布尔判断（会触发 ambiguous truth value）。
            preds_list = list(preds) if preds is not None else []
            if preds_list and isinstance(preds_list[0], str):
                decoded = list(preds_list)
            else:
                decoded = tokenizer.batch_decode(
                    preds_list, skip_special_tokens=True
                )
        else:
            # 未开启 do_eval 时，用验证集原始 prompt 单独跑一次生成。
            logger.info("do_eval 未开启，单独执行一次生成以产出原生评估报告")
            decoded = _generate_without_eval(
                trainer, tokenizer, raw_datasets["validation"],
                response_column, data_args,
            )

        report = evaluate_native_predictions(decoded, eval_targets)
        report["sut"] = {
            "model_name_or_path": model_args.model_name_or_path,
            "ptuning_checkpoint": model_args.ptuning_checkpoint,
            "pre_seq_len": model_args.pre_seq_len,
            "max_source_length": data_args.max_source_length,
            "max_target_length": data_args.max_target_length,
            "val_max_target_length": data_args.val_max_target_length,
            "do_sample": bool(getattr(training_args, "do_sample", False)),
            "num_beams": getattr(training_args, "generation_num_beams", None) or 1,
            "predict_with_generate": training_args.predict_with_generate,
        }
        out_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\n原生生成评估报告已写入: {out_path}")

    return 0


def _generate_without_eval(
    trainer: NativeSeq2SeqTrainer,
    tokenizer,
    raw_val,
    response_column: str,
    data_args,
) -> List[str]:
    """在未做 eval 的情况下，用验证集 prompt 跑一次生成。"""
    import torch

    device = next(trainer.model.parameters()).device
    model = trainer.model
    model.eval()

    prompts = []
    for rec in raw_val.to_list():
        prompt = tokenizer.build_prompt(rec["instruction"], None)
        ids = tokenizer(
            prompt,
            max_length=data_args.max_source_length,
            truncation=True,
            padding=False,
            return_tensors="pt",
        ).to(device)
        prompts.append(ids)

    outputs: List[str] = []
    with torch.no_grad():
        for ids in prompts:
            gen = model.generate(
                **ids,
                max_new_tokens=data_args.val_max_target_length,
                do_sample=False,
            )
            text = tokenizer.decode(
                gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True
            )
            outputs.append(text)
    return outputs


if __name__ == "__main__":
    raise SystemExit(main())
