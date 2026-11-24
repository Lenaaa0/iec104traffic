"""Train a small field vocabulary with LoRA inside the ChatGLM2 transformer."""
from pathlib import Path

import torch
from torch import nn

from iec104_generation.trafficllm_backend import ChatGLM2Backend
from iec104_native.sandi2.learn import ROOT
from .events import VOCAB

OUT = ROOT / "iec104_native/output/sandi_fields"
MODEL_PATH = ROOT / "models/chatglm2/chatglm2-6b"


class FieldModel(nn.Module):
    def __init__(self, model_path=MODEL_PATH):
        super().__init__()
        from peft import LoraConfig, inject_adapter_in_model

        backend = ChatGLM2Backend(str(model_path), pre_seq_len=None, dtype="bfloat16")
        backend._load()
        self.backbone = backend._model.transformer.requires_grad_(False)
        layers = self.backbone.num_layers
        targets = [f"encoder.layers.{i}.self_attention.query_key_value" for i in range(layers - 12, layers)]
        inject_adapter_in_model(LoraConfig(r=8, lora_alpha=16, target_modules=targets), self.backbone)
        hidden = self.backbone.config.hidden_size
        self.input = nn.Embedding(VOCAB, hidden)
        self.output = nn.Linear(hidden, VOCAB)
        self.cuda()

    def forward(self, tokens, cache=None, position=None, use_cache=False, last=False):
        embeds = self.input(tokens).transpose(0, 1).contiguous().bfloat16()
        out = self.backbone(input_ids=tokens, inputs_embeds=embeds, past_key_values=cache,
                            position_ids=position, use_cache=use_cache, return_dict=True)
        h = out.last_hidden_state[-1:] if last else out.last_hidden_state
        return self.output(h.transpose(0, 1).float()), out.past_key_values

    def weights(self):
        return {name: p.detach().cpu() for name, p in self.named_parameters() if p.requires_grad}


def load(path, model_path=MODEL_PATH):
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = FieldModel(model_path)
    if set(state["weights"]) != {name for name, p in model.named_parameters() if p.requires_grad}:
        raise ValueError("Incompatible field adapter")
    model.load_state_dict(state["weights"], strict=False)
    model.representation = state.get("representation", "legacy")
    return model.eval()
