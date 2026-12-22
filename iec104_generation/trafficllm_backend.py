"""TrafficLLM 真实推理后端（ChatGLM2 prefix-tuning）。

本模块是**新增的独立适配器**，不修改 TrafficLLM 原始核心文件
（``tutorials/generation.py`` / ``inference_dual_stage.py`` / ``models/**``）。

与原仓库推理入口的复用关系
--------------------------
1. **权重加载逻辑**：完全复用 ``tutorials/generation.py::load_model()`` 的
   prefix-tuning 权重加载方式（只提取 ``transformer.prefix_encoder.*``）。
   参考实现见本文件 :func:`load_prefix_tuning_weights`。
2. **推理入口**：复用 ChatGLM2 remote code 的 ``model.build_inputs()``
   与 ``model.generate()``（即 ``modeling_chatglm.py::ChatGLMForConditionalGeneration.chat``
   所用的同一路径）。本模块额外记录 **生成 Token 数量** 与 **推理耗时**。
3. **不复用**其 Header/Payload 两段式十六进制输出路径 —— 该路径与 IEC104
   的结构化事件生成不匹配。

.. important::
   **兼容性垫片的必要性（实测证据）**

   本机 transformers 为 **4.57.6**，而 ChatGLM2 的 remote code 按
   transformers 4.27 编写，直接推理会连续失败三次：

   1. ``ChatGLMTokenizer._pad() got an unexpected keyword argument
      'padding_side'`` —— 4.56 起 ``_pad`` 新增了 ``padding_side`` 形参；
   2. ``'ChatGLMConfig' object has no attribute 'num_hidden_layers'``
      —— 4.5x 的 ``DynamicCache`` 初始化读取该字段；
   3. ``AttributeError: 'NoneType' object has no attribute 'shape'``
      —— 4.5x 改用 ``Cache`` 对象，而 ChatGLM2 仍使用旧式 tuple 缓存。

   因此本模块在**运行时**给 ChatGLM2 的类打兼容垫片。
   垫片是**运行时内存中的 monkey-patch**，**不触碰磁盘上的任何原始文件**，
   也不改变模型的数值行为 —— 只把 4.57 的调用约定还原成 4.27 的约定。

   .. warning::
      **基座权重不含 ``prefix_encoder.embedding.weight``。**

      实测：``models/chatglm2/chatglm2-6b/pytorch_model.bin.index.json`` 中
      不含该键，而 PEFT checkpoint 中**只有**这一个键（shape
      ``(128, 14336)``）。若不加载 PEFT 权重，``prefix_encoder.embedding``
      会保持随机初始化，模型输出为无意义字符（实测 CPU fp32 输出
      ``'霭专家执执执执执...'``），并在 fp16 下触发 NaN。

      ⇒ **必须加载 PEFT 权重才能得到有意义的输出。**
      若希望使用纯基座模型（不注入任何 prefix），应把 ``pre_seq_len``
      设为 ``None``，此时模型不启用 prefix-tuning 通路。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .llm_adapter import ModelBackend


# ---------------------------------------------------------------------------
# 兼容性垫片
# ---------------------------------------------------------------------------


def patch_chatglm_tokenizer(cls: type) -> bool:
    """给 ChatGLM2 的 tokenizer 补上 transformers>=4.56 的 ``padding_side`` 形参。

    transformers 4.56 起 ``PreTrainedTokenizerBase._pad()`` 会传入
    ``padding_side=``，而 ChatGLM2 的 ``_pad()`` 签名里没有该参数，
    直接调用会抛 ``TypeError``。

    ChatGLM2 的 ``_pad()`` 内部已断言 ``padding_side == 'left'``，
    因此这里直接忽略传入值即可，不改变任何行为。

    Args:
        cls: ``ChatGLMTokenizer`` 类。

    Returns:
        是否实际打上了垫片（重复调用返回 False）。
    """
    if getattr(cls, "_iec104_compat_padded", False):
        return False

    original = cls._pad

    def _pad(  # type: ignore[no-untyped-def]
        self,
        encoded_inputs,
        max_length=None,
        padding_strategy=None,
        pad_to_multiple_of=None,
        return_attention_mask=None,
        padding_side=None,
        **kwargs,
    ):
        return original(
            self,
            encoded_inputs,
            max_length=max_length,
            padding_strategy=padding_strategy,
            pad_to_multiple_of=pad_to_multiple_of,
            return_attention_mask=return_attention_mask,
        )

    cls._pad = _pad  # type: ignore[assignment]
    cls._iec104_compat_padded = True
    return True


def patch_chatglm_generation(cls: type) -> bool:
    """把 ChatGLM2 的旧式 tuple 缓存契约适配到 transformers 4.5x。

    4.5x 的 ``generate()`` 默认会预置一个 ``DynamicCache``，而 ChatGLM2
    的 ``forward()`` 期望 ``past_key_values`` 是
    ``Tuple[Tuple[Tensor, Tensor], ...]``。这里做三件事：

    1. ``_supports_default_dynamic_cache()`` 返回 ``False`` —— 让
       transformers **不**预置 ``DynamicCache``；
    2. 覆写 ``_update_model_kwargs_for_generation()`` —— 4.5x 的实现会写
       ``cache_position`` 并要求 ``Cache`` 对象，这里还原成 4.27 的行为；
    3. 覆写 ``prepare_inputs_for_generation()`` —— 4.5x 不再传
       ``is_first_forward``，改为依据 ``past_key_values`` 自行判断。

    Args:
        cls: ``ChatGLMForConditionalGeneration`` 类。

    Returns:
        是否实际打上了垫片（重复调用返回 False）。
    """
    if getattr(cls, "_iec104_compat_generation", False):
        return False

    import torch

    cls._supports_default_dynamic_cache = classmethod(lambda c: False)  # type: ignore[assignment]

    def _update_model_kwargs_for_generation(
        self, outputs, model_kwargs, is_encoder_decoder=False, num_new_tokens=1
    ):
        model_kwargs["past_key_values"] = outputs.past_key_values
        if "attention_mask" in model_kwargs:
            attention_mask = model_kwargs["attention_mask"]
            model_kwargs["attention_mask"] = torch.cat(
                [attention_mask, attention_mask.new_ones((attention_mask.shape[0], 1))],
                dim=-1,
            )

        # ChatGLM2 原版 remote code 会在每一步递增值 ``position_ids``。
        # transformers 4.5x 的基类改用 ``cache_position``，不再维护
        # ``position_ids``；若这里不补回递增逻辑，prepare_inputs_for_generation
        # 每次都会从初始 prompt 的 position_ids 中取最后一个值，导致增量解码
        # 时生成位置被冻结，模型退化为重复输出且无法产生 EOS。
        if "position_ids" in model_kwargs:
            position_ids = model_kwargs["position_ids"]
            new_position_id = position_ids[..., -1:].clone() + 1
            model_kwargs["position_ids"] = torch.cat(
                [position_ids, new_position_id], dim=-1
            )
        return model_kwargs

    cls._update_model_kwargs_for_generation = _update_model_kwargs_for_generation  # type: ignore[assignment]

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        position_ids=None,
        use_cache=None,
        is_first_forward=True,
        **kwargs,
    ):
        # 不信任调用方可能传入的旧 position_ids；始终依据当前 input_ids
        # 重新计算，避免 transformers 4.5x 预置值在增量解码中过期。
        position_ids = self.get_position_ids(input_ids, device=input_ids.device)
        if past_key_values is not None:
            position_ids = position_ids[..., -1:]
            input_ids = input_ids[:, -1:]
        return {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "position_ids": position_ids,
            "attention_mask": attention_mask,
            "return_last_logit": True,
            "use_cache": use_cache,
        }

    cls.prepare_inputs_for_generation = prepare_inputs_for_generation  # type: ignore[assignment]
    cls._iec104_compat_generation = True
    return True


# ---------------------------------------------------------------------------
# 权重加载
# ---------------------------------------------------------------------------


def load_prefix_tuning_weights(model: Any, peft_path: Optional[str]) -> List[str]:
    """把 prefix-tuning checkpoint 加载进 ChatGLM2 模型。

    复用 ``tutorials/generation.py::load_model()`` 的权重提取逻辑：
    只取 ``transformer.prefix_encoder.*`` 前缀的键。

    Args:
        model: ChatGLM2 模型实例。
        peft_path: PEFT checkpoint 目录（含 ``pytorch_model.bin``）。

    Returns:
        实际加载的权重键名列表（空列表表示未加载任何 PEFT）。

    Raises:
        FileNotFoundError: ``peft_path`` 存在但缺少 ``pytorch_model.bin``。
    """
    if not peft_path:
        return []

    import torch

    # 兼容两种保存格式：
    #   * 旧 Trainer：``pytorch_model.bin``（完整 prefix encoder 状态字典）
    #   * transformers Trainer：``model.safetensors``（prefix encoder 状态字典）
    bin_file = Path(peft_path) / "pytorch_model.bin"
    safetensors_file = Path(peft_path) / "model.safetensors"
    if bin_file.exists():
        weight_file = bin_file
        state_dict = torch.load(str(weight_file), map_location="cpu")
    elif safetensors_file.exists():
        weight_file = safetensors_file
        from safetensors.torch import load_file

        state_dict = load_file(str(weight_file), device="cpu")
    else:
        raise FileNotFoundError(
            f"PEFT 权重文件不存在: {bin_file} 或 {safetensors_file}"
        )

    prefix_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith("transformer.prefix_encoder."):
            prefix_state_dict[key[len("transformer.prefix_encoder.") :]] = value

    if not prefix_state_dict:
        raise ValueError(
            f"PEFT 权重中没有 prefix_encoder 参数: {weight_file}；"
            "该 checkpoint 可能不是 prefix-tuning 权重"
        )

    prefix_encoder = getattr(model.transformer, "prefix_encoder", None)
    if prefix_encoder is None:
        raise ValueError(
            "当前模型实例没有 prefix_encoder（pre_seq_len=None 时模型不启用 "
            "prefix-tuning 通路）。若要加载 PEFT 权重，请把 pre_seq_len "
            "设为训练时使用的长度（通常 128）。"
        )

    prefix_encoder.load_state_dict(prefix_state_dict)
    return list(prefix_state_dict.keys())


# ---------------------------------------------------------------------------
# 推理结果
# ---------------------------------------------------------------------------


@dataclass
class InferenceRecord:
    """一次真实模型推理的完整记录。

    该记录会随生成结果一起落盘，用于**可复核**地说明
    「哪些输出真的来自模型推理」。
    """

    #: 本次使用的 Prompt。
    prompt: str = ""
    #: 模型原始输出（未经任何清洗）。
    raw_output: str = ""
    #: 推理耗时（秒）。
    latency_seconds: float = 0.0
    #: 生成的 Token 数量（不含 Prompt）。
    generated_tokens: int = 0
    #: Prompt 的 Token 数量。
    prompt_tokens: int = 0
    #: 本次使用的 PEFT checkpoint 路径（None 表示纯基座模型）。
    peft_path: Optional[str] = None
    #: 推理设备。
    device: str = "cpu"
    #: 数值精度。
    dtype: str = "float32"
    #: 采样参数。
    generation_params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            "prompt": self.prompt,
            "raw_output": self.raw_output,
            "latency_seconds": round(self.latency_seconds, 4),
            "generated_tokens": self.generated_tokens,
            "prompt_tokens": self.prompt_tokens,
            "peft_path": self.peft_path,
            "device": self.device,
            "dtype": self.dtype,
            "generation_params": self.generation_params,
        }


# ---------------------------------------------------------------------------
# 后端实现
# ---------------------------------------------------------------------------


class ChatGLM2Backend(ModelBackend):
    """基于 ChatGLM2-6B 的真实推理后端。

    .. note::
       **不使用 PEFT 权重时必须设 ``pre_seq_len=None``。**

       基座权重不含 ``prefix_encoder.embedding.weight``（见模块文档），
       若 ``pre_seq_len`` 非 None 而又不加载 PEFT，prefix embedding 会保持
       随机初始化，输出为无意义内容（fp16 下还会触发 NaN）。
       设为 ``None`` 时模型完全不启用 prefix 通路，等价于纯基座推理。

    Args:
        model_path: ChatGLM2 基座模型目录。
        peft_path: prefix-tuning checkpoint 目录；``None`` 表示不使用 prefix。
        device: ``"cuda"`` / ``"cpu"``。
        dtype: ``"float16"`` / ``"float32"``。
        pre_seq_len: prefix 长度，须与训练时一致（通常 128）。
            传 ``None`` 表示禁用 prefix-tuning 通路。
        max_new_tokens: 单次生成的最大新 Token 数。
        do_sample: 是否采样。默认 ``False``（贪心），保证结果可复现。
        temperature: 采样温度。
        top_p: 核采样阈值。
    """

    def __init__(
        self,
        model_path: str,
        peft_path: Optional[str] = None,
        device: str = "cuda",
        dtype: str = "float32",
        pre_seq_len: Optional[int] = 128,
        field_lora: bool = False,
        num_beams: int = 1,
        max_new_tokens: int = 512,
        do_sample: bool = False,
        temperature: float = 0.8,
        top_p: float = 0.8,
    ) -> None:
        """初始化后端（不立即加载模型，首次推理时惰性加载）。"""
        self.model_path = str(model_path)
        self.peft_path = str(peft_path) if peft_path else None
        self.device = device
        self.dtype = dtype
        self.pre_seq_len = pre_seq_len
        self.field_lora = field_lora
        self.num_beams = num_beams
        self.max_new_tokens = max_new_tokens
        self.do_sample = do_sample
        self.temperature = temperature
        self.top_p = top_p

        self._model: Any = None
        self._tokenizer: Any = None
        #: 最近一次推理的完整记录。
        self.last_record: Optional[InferenceRecord] = None

    # -- 加载 -----------------------------------------------------------

    def _torch_dtype(self) -> Any:
        """把 dtype 字符串转成 torch dtype。"""
        import torch

        if self.dtype == "float16":
            return torch.float16
        if self.dtype == "bfloat16":
            return torch.bfloat16
        return torch.float32

    def _load(self) -> None:
        """惰性加载模型与 tokenizer。"""
        if self._model is not None:
            return

        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        # 1) tokenizer + 兼容垫片
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True
        )
        patch_chatglm_tokenizer(type(self._tokenizer))

        # 2) config + 兼容垫片（4.5x 的 Cache 初始化需要 num_hidden_layers）
        #    pre_seq_len=None 表示**禁用 prefix-tuning 通路**（纯基座模型）。
        #    传入 0 也按 None 处理 —— 0 不是合法的 prefix 长度。
        pre_seq_len = self.pre_seq_len if self.pre_seq_len else None
        model_config = AutoConfig.from_pretrained(
            self.model_path, trust_remote_code=True, pre_seq_len=pre_seq_len
        )
        if not hasattr(model_config, "num_hidden_layers"):
            model_config.num_hidden_layers = int(
                getattr(model_config, "num_layers", 28)
            )

        # 3) 模型
        model = AutoModel.from_pretrained(
            self.model_path, config=model_config, trust_remote_code=True
        )
        patch_chatglm_generation(type(model))

        # 4) PEFT prefix 权重
        load_prefix_tuning_weights(model, self.peft_path)

        # 4b) field 专用 LoRA（由 train_native --lora 生成）
        if self.field_lora:
            if not self.peft_path:
                raise ValueError("field_lora requires an adapter directory")
            import json as _json
            from peft import LoraConfig, inject_adapter_in_model
            cfg_path = Path(self.peft_path) / "field_lora.json"
            if not cfg_path.exists():
                raise FileNotFoundError(f"缺少 field_lora.json: {cfg_path}")
            cfg = _json.loads(cfg_path.read_text())
            inject_adapter_in_model(
                LoraConfig(r=int(cfg["rank"]), lora_alpha=int(cfg["alpha"]),
                           target_modules=list(cfg["target_modules"])),
                model.transformer,
            )
            # The adapter checkpoint contains only trainable prefix/LoRA keys.
            lora_file = Path(self.peft_path) / "pytorch_model.bin"
            if not lora_file.exists():
                lora_file = Path(self.peft_path) / "model.safetensors"
            if lora_file.suffix == ".safetensors":
                from safetensors.torch import load_file
                state = load_file(str(lora_file), device="cpu")
            else:
                state = torch.load(str(lora_file), map_location="cpu")
            lora_state = {k: v for k, v in state.items() if ".lora_" in k}
            if not lora_state:
                raise ValueError(f"adapter has no LoRA weights: {lora_file}")
            missing, unexpected = model.load_state_dict(lora_state, strict=False)
            if unexpected:
                raise ValueError(f"unexpected LoRA keys: {list(unexpected)[:3]}")

        # 5) 精度与设备
        dtype = self._torch_dtype()
        model = model.to(dtype=dtype)
        if self.device == "cuda" and torch.cuda.is_available():
            model = model.cuda()
            if dtype == torch.float16:
                # prefix embedding 保持 fp32，避免 fp16 下数值塌陷
                # （pre_seq_len=None 时模型根本没有 prefix_encoder）
                prefix_encoder = getattr(model.transformer, "prefix_encoder", None)
                if prefix_encoder is not None:
                    prefix_encoder.float()
        self._model = model.eval()

    # -- 推理 -----------------------------------------------------------

    def generate_candidates(self, prompt: str, num_return_sequences: int = 1) -> List[str]:
        """返回多个 beam 候选；只改变解码，不修改模型输出。"""
        import torch
        self._load()
        assert self._model is not None and self._tokenizer is not None
        inputs = self._model.build_inputs(self._tokenizer, prompt, history=[])
        prompt_tokens = int(inputs["input_ids"].shape[1])
        params = {
            "max_new_tokens": self.max_new_tokens,
            "num_beams": max(self.num_beams, num_return_sequences),
            "num_return_sequences": num_return_sequences,
            "do_sample": False,
            "top_p": 1.0,
            "temperature": 1.0,
        }
        with torch.inference_mode():
            outputs = self._model.generate(**inputs, **params)
        results = []
        for row in outputs:
            decoded = self._tokenizer.decode(row[prompt_tokens:], skip_special_tokens=True)
            results.append(self._model.process_response(decoded))
        return results

    def generate(self, prompt: str) -> str:
        """执行真实模型推理，返回**未经任何清洗**的原始输出文本。"""
        record = self.generate_with_record(prompt)
        return record.raw_output

    def generate_with_record(self, prompt: str) -> InferenceRecord:
        """执行推理并返回含完整元数据的记录。"""
        import torch

        self._load()
        assert self._model is not None and self._tokenizer is not None

        # 训练时 prompt 是 ``tokenizer.build_prompt(query, history)``，其中包含
        # ``[Round 1] / 问： / 答：`` 结构。推理必须复现同一模板，否则
        # prefix-tuning 看到的是分布外输入。
        #
        # ChatGLM2 的 ``build_inputs`` 内部已经调用 ``tokenizer.build_prompt``；
        # 若在此处再包装一次会得到双重模板，因此保持调用原实现。
        inputs = self._model.build_inputs(
            self._tokenizer,
            prompt,
            history=[],
        )
        prompt_tokens = int(inputs["input_ids"].shape[1])

        params: Dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "num_beams": self.num_beams,
            "do_sample": self.do_sample,
            "top_p": self.top_p if self.do_sample else 1.0,
            "temperature": self.temperature if self.do_sample else 1.0,
        }

        start = time.perf_counter()
        with torch.inference_mode():
            outputs = self._model.generate(**inputs, **params)
        latency = time.perf_counter() - start

        generated_tokens = int(outputs.shape[1]) - prompt_tokens
        decoded = self._tokenizer.decode(
            outputs[0][prompt_tokens:], skip_special_tokens=True
        )
        raw_output = self._model.process_response(decoded)

        record = InferenceRecord(
            prompt=prompt,
            raw_output=raw_output,
            latency_seconds=latency,
            generated_tokens=generated_tokens,
            prompt_tokens=prompt_tokens,
            peft_path=self.peft_path,
            device=self.device,
            dtype=self.dtype,
            generation_params=params,
        )
        self.last_record = record
        return record

    def generate_batch(self, prompts: List[str], batch_size: int = 16) -> List[str]:
        """Batched generation with the same prompt template as generate().

        Only batching/scheduling changes; the model, prompt format, and decoded
        labels are untouched. Left padding is the only padding side ChatGLM2
        supports.
        """
        import torch

        self._load()
        assert self._model is not None and self._tokenizer is not None
        if not prompts:
            return []
        results: List[str] = []
        params: Dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "num_beams": self.num_beams,
            "do_sample": self.do_sample,
            "top_p": self.top_p if self.do_sample else 1.0,
            "temperature": self.temperature if self.do_sample else 1.0,
        }
        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start:start + batch_size]
            texts = [self._tokenizer.build_prompt(p, history=[]) for p in chunk]
            inputs = self._tokenizer(texts, padding=True, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                outputs = self._model.generate(**inputs, **params)
            prompt_tokens = int(inputs["input_ids"].shape[1])
            for row in outputs:
                decoded = self._tokenizer.decode(row[prompt_tokens:], skip_special_tokens=True)
                results.append(self._model.process_response(decoded))
        return results

    # -- 辅助 -----------------------------------------------------------

    def unload(self) -> None:
        """释放模型占用的显存。"""
        if self._model is not None:
            import torch

            del self._model
            self._model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 离线后端（用于对比实验与单元测试）
# ---------------------------------------------------------------------------


class ScriptedBackend(ModelBackend):
    """按预设脚本返回输出的后端。

    **这不是模型推理。** 它只用于：

    * 单元测试（不依赖 GPU）；
    * 对比实验中的对照组（与模型组使用完全相同的 Prompt）。

    产出的记录会明确标注 ``device="scripted"``，
    以便在报告中与真实模型结果严格区分。
    """

    def __init__(self, outputs: List[str], latency: float = 0.0) -> None:
        """初始化脚本后端。

        Args:
            outputs: 依次返回的输出列表；用尽后重复最后一个。
            latency: 模拟的推理耗时（秒）。
        """
        if not outputs:
            raise ValueError("outputs 不能为空")
        self.outputs = list(outputs)
        self.latency = latency
        self.calls = 0
        self.last_record: Optional[InferenceRecord] = None

    def generate(self, prompt: str) -> str:
        """返回脚本中的下一个输出。"""
        index = min(self.calls, len(self.outputs) - 1)
        self.calls += 1
        output = self.outputs[index]
        self.last_record = InferenceRecord(
            prompt=prompt,
            raw_output=output,
            latency_seconds=self.latency,
            generated_tokens=0,
            prompt_tokens=0,
            peft_path=None,
            device="scripted",
            dtype="n/a",
            generation_params={"source": "scripted"},
        )
        return output


class HexPayloadBackend(ModelBackend):
    """让模型「直接生成十六进制 Payload」的后端（对比实验 B 组）。

    该后端把 **Prompt 原样回显** —— 这精确模拟了「模型不理解 IEC104
    语义、只能复读 Prompt」的退化情形，用于如实测量 B 组的失败率，
    **不做任何修复或补救**。

    .. note::
       这**不是**模型推理结果。它是一个**受控的退化对照**，用于在
       相同测试条件下量化「让 LLM 直接吐十六进制」的失败率。
       报告中会明确标注其性质。
    """

    def __init__(self) -> None:
        """初始化。"""
        self.calls = 0
        self.last_record: Optional[InferenceRecord] = None

    def generate(self, prompt: str) -> str:
        """返回 Prompt 原文。"""
        self.calls += 1
        self.last_record = InferenceRecord(
            prompt=prompt,
            raw_output=prompt,
            latency_seconds=0.0,
            generated_tokens=0,
            prompt_tokens=0,
            peft_path=None,
            device="degraded_control",
            dtype="n/a",
            generation_params={"source": "hex_payload_control"},
        )
        return prompt


# ---------------------------------------------------------------------------
# 权重清点
# ---------------------------------------------------------------------------


@dataclass
class WeightInventory:
    """模型权重清点结果。"""

    #: 基座模型目录。
    base_model_path: str
    #: 基座权重分片数。
    base_shard_count: int = 0
    #: 基座权重总字节数。
    base_size_bytes: int = 0
    #: 基座权重索引中是否含 ``prefix_encoder``。
    base_has_prefix_encoder: bool = False
    #: 各 PEFT checkpoint 的信息。
    peft_checkpoints: List[Dict[str, Any]] = field(default_factory=list)
    #: 是否存在 IEC104 专用 PEFT checkpoint。
    has_iec104_checkpoint: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            "base_model_path": self.base_model_path,
            "base_shard_count": self.base_shard_count,
            "base_size_bytes": self.base_size_bytes,
            "base_has_prefix_encoder": self.base_has_prefix_encoder,
            "has_iec104_checkpoint": self.has_iec104_checkpoint,
            "peft_checkpoints": self.peft_checkpoints,
        }


def inventory_weights(model_path: str, peft_root: str) -> WeightInventory:
    """清点模型权重现状（不加载模型，只读文件系统）。

    Args:
        model_path: ChatGLM2 基座模型目录。
        peft_root: PEFT checkpoint 根目录。

    Returns:
        权重清点结果。
    """
    import torch

    base = Path(model_path)
    inventory = WeightInventory(base_model_path=str(base))

    index_file = base / "pytorch_model.bin.index.json"
    if index_file.exists():
        with index_file.open("r", encoding="utf-8") as fin:
            index = json.load(fin)
        weight_map = index.get("weight_map", {})
        inventory.base_shard_count = len(set(weight_map.values()))
        inventory.base_has_prefix_encoder = any(
            "prefix_encoder" in key for key in weight_map
        )
    for shard in base.glob("pytorch_model*.bin"):
        inventory.base_shard_count = max(inventory.base_shard_count, 1)
        inventory.base_size_bytes += shard.stat().st_size
    if inventory.base_size_bytes == 0:
        inventory.base_size_bytes = sum(
            p.stat().st_size for p in base.glob("*.bin")
        )

    peft_base = Path(peft_root)
    if peft_base.exists():
        for checkpoint_dir in sorted(peft_base.glob("*/checkpoint-*")):
            weight_file = checkpoint_dir / "pytorch_model.bin"
            if not weight_file.exists():
                continue
            state_dict = torch.load(str(weight_file), map_location="cpu")
            keys = list(state_dict.keys())
            inventory.peft_checkpoints.append(
                {
                    "name": checkpoint_dir.parent.name,
                    "checkpoint": checkpoint_dir.name,
                    "path": str(checkpoint_dir),
                    "tensor_count": len(keys),
                    "keys": keys,
                    "shape": (
                        list(state_dict[keys[0]].shape) if keys else None
                    ),
                    "size_bytes": weight_file.stat().st_size,
                }
            )
            if "iec104" in str(checkpoint_dir).lower():
                inventory.has_iec104_checkpoint = True

    return inventory


def default_peft_paths(peft_root: str) -> Dict[str, str]:
    """列出仓库内已有的 PEFT checkpoint 路径。

    Returns:
        任务名 → checkpoint 路径的映射。
    """
    peft_base = Path(peft_root)
    result: Dict[str, str] = {}
    if not peft_base.exists():
        return result
    for checkpoint_dir in sorted(peft_base.glob("*/checkpoint-*")):
        if (checkpoint_dir / "pytorch_model.bin").exists():
            result[checkpoint_dir.parent.name] = str(checkpoint_dir)
    return result
