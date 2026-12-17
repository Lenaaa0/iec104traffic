"""Train a small field vocabulary with LoRA inside the ChatGLM2 transformer."""
from pathlib import Path
import hashlib
import io
import math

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

        from iec104_native.field_runtime import cpu_load_enabled, finalize
        backend = ChatGLM2Backend(str(model_path), pre_seq_len=None, dtype="bfloat16",
                                  device="cpu" if cpu_load_enabled() else "cuda")
        backend._load()
        self.backbone = backend._model.transformer.requires_grad_(False)
        layers = self.backbone.num_layers
        targets = [f"encoder.layers.{i}.self_attention.query_key_value" for i in range(layers - 12, layers)]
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


def load(path, model_path=MODEL_PATH, *, require_scene=False):
    # Hash the exact bytes deserialized, not a second read of a mutable path.
    payload = Path(path).read_bytes()
    state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if require_scene and not state.get("scene_conditioned", False):
        raise ValueError("Shared generation requires a scene-conditioned checkpoint")
    if require_scene and state["weights"]["input.weight"].shape[0] != VOCAB:
        raise ValueError("Shared checkpoint has an incompatible scene vocabulary")
    gap_encoding = state.get("gap_encoding", "raw_microseconds")
    profiles = state.get("gap_profiles", {})
    if gap_encoding not in ("raw_microseconds", "training_quantile_128"):
        raise ValueError("Unknown gap encoding")
    if bool(profiles) != (gap_encoding == "training_quantile_128"):
        raise ValueError("Gap encoding/profile mismatch")
    for bounds in profiles.values():
        if len(bounds) != 129 or any(not math.isfinite(x) or x < 0 or x > (1 << 24)-1 for x in bounds) or bounds != sorted(bounds):
            raise ValueError("Invalid quantile gap profile")
    model = FieldModel(model_path)
    if set(state["weights"]) != {name for name, p in model.named_parameters() if p.requires_grad}:
        raise ValueError("Incompatible field adapter")
    weights = state["weights"]
    own = model.state_dict()
    compatible = {k: v for k, v in weights.items() if k in own and own[k].shape == v.shape}
    if require_scene and len(compatible) != len(weights):
        raise ValueError("Shared checkpoint contains incompatible parameter shapes")
    model.load_state_dict(compatible, strict=False)
    # Handle vocabulary expansion (e.g. delta.pt 264 -> current 266 with scene tokens):
    # copy the shared prefix, leaving the newly added token rows at their random init.
    with torch.no_grad():
        old_vocab = weights["input.weight"].shape[0]
        if old_vocab < model.input.weight.shape[0]:
            model.input.weight[:old_vocab].copy_(weights["input.weight"])
            model.output.weight[:old_vocab].copy_(weights["output.weight"])
            model.output.bias[:old_vocab].copy_(weights["output.bias"])
    model.representation = state.get("representation", "legacy")
    model.scene_conditioned = state.get("scene_conditioned", False)
    model.gap_profiles = state.get("gap_profiles", {})
    model.checkpoint = dict(path=str(Path(path).resolve()), sha256=hashlib.sha256(payload).hexdigest(),
                            step=state.get("step"), representation=model.representation,
                            scene_conditioned=model.scene_conditioned,
                            model_path=str(Path(model_path).resolve()),
                            catalogs=state.get("catalogs", {}),
                            sampling_policy=state.get("sampling_policy", {}),
                            gap_encoding=state.get("gap_encoding", "raw_microseconds"))
    if state.get("scope") == "normal_only":
        model.checkpoint.update(scope="normal_only", parent_sha256=state.get("init_sha256"),
                                refinement_source_sha256=state.get("training_script_sha256"))
    return model.eval()
