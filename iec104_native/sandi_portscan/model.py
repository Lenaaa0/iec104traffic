# coding=utf-8
"""端口扫描字段模型：ChatGLM2 冻结主干 + LoRA（末 12 层 QKV）+ 小词表输入/输出头。

与 sandi_fields.FieldModel 同构（同基座、同 LoRA 结构），但词表来自
sandi_portscan.schema（START + 256 字节 token），训练数据只含端口扫描语料。
"""
from pathlib import Path
import io,hashlib

import torch
from torch import nn

from iec104_generation.trafficllm_backend import ChatGLM2Backend
from iec104_native.sandi2.learn import ROOT

from .schema import VOCAB

OUT = ROOT / "iec104_native/output/sandi_portscan"
MODEL_PATH = ROOT / "models/chatglm2/chatglm2-6b"


class PortscanModel(nn.Module):
    def __init__(self, model_path=MODEL_PATH):
        super().__init__()
        from peft import LoraConfig, inject_adapter_in_model

        from iec104_native.field_runtime import cpu_load_enabled, finalize
        backend = ChatGLM2Backend(str(model_path), pre_seq_len=None, dtype="bfloat16",
                                  device="cpu" if cpu_load_enabled() else "cuda")
        backend._load()
        self.backbone = backend._model.transformer.requires_grad_(False)
        layers = self.backbone.num_layers
        targets = [f"encoder.layers.{i}.self_attention.query_key_value"
                   for i in range(layers - 12, layers)]
        inject_adapter_in_model(LoraConfig(r=8, lora_alpha=16, target_modules=targets), self.backbone)
        hidden = self.backbone.config.hidden_size
        self.input = nn.Embedding(VOCAB, hidden)
        self.output = nn.Linear(hidden, VOCAB)
        finalize(self)

    def forward(self, tokens, cache=None, position=None, use_cache=False, last=False):
        embeds = self.input(tokens).transpose(0, 1).contiguous().bfloat16()
        out = self.backbone(input_ids=tokens, inputs_embeds=embeds, past_key_values=cache,
                            position_ids=position, use_cache=use_cache, return_dict=True)
        h = out.last_hidden_state[-1:] if last else out.last_hidden_state
        return self.output(h.transpose(0, 1).float()), out.past_key_values

    def weights(self):
        return {name: p.detach().cpu() for name, p in self.named_parameters() if p.requires_grad}


def load(path, model_path=MODEL_PATH):
    payload = Path(path).read_bytes()
    state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    model = PortscanModel(model_path)
    if set(state["weights"]) != {name for name, p in model.named_parameters() if p.requires_grad}:
        raise ValueError("Incompatible portscan field adapter")
    own = model.state_dict()
    compatible = {k: v for k, v in state["weights"].items()
                  if k in own and own[k].shape == v.shape}
    model.load_state_dict(compatible, strict=False)
    model.checkpoint = dict(path=str(Path(path).resolve()),sha256=hashlib.sha256(payload).hexdigest(),inference_runtime=getattr(model,"inference_runtime","bfloat16"))
    from .timing import ScanTiming
    model.timing_profile = ScanTiming(Path(path).parent / "train.jsonl")
    return model.eval()
