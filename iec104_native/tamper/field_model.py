"""ChatGLM2 field model for conditional tamper edit generation (v1).

This is a new adapter; it never writes or loads the existing scene.pt as a
destination.  Initialising from scene.pt is optional and copies weights into a
new checkpoint only.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import torch
from torch import nn
from peft import LoraConfig, inject_adapter_in_model

from iec104_generation.trafficllm_backend import ChatGLM2Backend
from iec104_native.field_runtime import finalize
from .schema import VOCAB, OUT_END, EDIT, SAMPLE

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models/chatglm2/chatglm2-6b"


class TamperFieldModel(nn.Module):
    """Field-token ChatGLM2 with a new condition/edit vocabulary."""

    def __init__(self, model_path=MODEL_PATH, lora_layers: int = 12,
                 pre_seq_len: int | None = None, prefix_path=None, lora_mlp: bool = False):
        super().__init__()
        backend = ChatGLM2Backend(
            str(model_path), peft_path=str(prefix_path) if prefix_path else None,
            pre_seq_len=pre_seq_len if (pre_seq_len or prefix_path) else None,
            dtype="bfloat16", device="cuda")
        backend._load()
        self.backbone = backend._model.transformer.requires_grad_(False)
        layers = self.backbone.num_layers
        targets = [f"encoder.layers.{i}.self_attention.query_key_value"
                   for i in range(layers - lora_layers, layers)]
        if lora_mlp:
            targets += [f"encoder.layers.{i}.self_attention.dense"
                        for i in range(layers - lora_layers, layers)]
            targets += [f"encoder.layers.{i}.mlp.dense_h_to_4h"
                        for i in range(layers - lora_layers, layers)]
            targets += [f"encoder.layers.{i}.mlp.dense_4h_to_h"
                        for i in range(layers - lora_layers, layers)]
        inject_adapter_in_model(LoraConfig(r=8, lora_alpha=16, target_modules=targets), self.backbone)
        # PEFT injection freezes non-adapter parameters; re-enable the learned
        # ChatGLM2 prefix encoder here when this field model uses prefix tuning.
        if getattr(self.backbone, "prefix_encoder", None) is not None:
            self.backbone.prefix_encoder.requires_grad_(True)
        hidden = self.backbone.config.hidden_size
        self.input = nn.Embedding(VOCAB, hidden)
        self.output = nn.Linear(hidden, VOCAB)
        self.token_schema = "tamper_v1"
        finalize(self)

    def forward(self, tokens, cache=None, position=None, use_cache=False, last=False,
                attention_mask=None):
        embeds = self.input(tokens).transpose(0, 1).contiguous().bfloat16()
        out = self.backbone(input_ids=tokens, inputs_embeds=embeds, past_key_values=cache,
                            position_ids=position, attention_mask=attention_mask,
                            use_cache=use_cache, return_dict=True)
        hidden = out.last_hidden_state[-1:] if last else out.last_hidden_state
        return self.output(hidden.transpose(0, 1).float()), out.past_key_values

    def weights(self):
        return {name: p.detach().cpu() for name, p in self.named_parameters() if p.requires_grad}


def _compatible_load(model: TamperFieldModel, weights: dict) -> int:
    """Copy old prefix rows / LoRA params into a larger model.  Returns old vocab."""
    own = model.state_dict()
    compatible = {name: value for name, value in weights.items()
                  if name in own and own[name].shape == value.shape}
    model.load_state_dict(compatible, strict=False)
    old_vocab = int(weights["input.weight"].shape[0])
    with torch.no_grad():
        # New rows start near the old embedding distribution; training moves
        # them.  This is only a warm start for the new condition marker tokens.
        if old_vocab < model.input.weight.shape[0]:
            # The old rows must be copied explicitly because the full tensor's
            # shape differs from the new vocabulary.
            model.input.weight[:old_vocab].copy_(weights["input.weight"][:old_vocab])
            model.output.weight[:old_vocab].copy_(weights["output.weight"][:old_vocab])
            if model.output.bias is not None:
                model.output.bias[:old_vocab].copy_(weights["output.bias"][:old_vocab])
            mean_in = weights["input.weight"][:old_vocab].mean(dim=0, keepdim=True)
            mean_out = weights["output.weight"][:old_vocab].mean(dim=0, keepdim=True)
            model.input.weight[old_vocab:].copy_(mean_in.expand_as(model.input.weight[old_vocab:]))
            model.output.weight[old_vocab:].copy_(mean_out.expand_as(model.output.weight[old_vocab:]))
            if model.output.bias is not None:
                model.output.bias[old_vocab:].copy_(
                    weights["output.bias"][:old_vocab].mean().expand_as(model.output.bias[old_vocab:]))
    return old_vocab


def load_scene_init(model: TamperFieldModel, path) -> dict:
    raw = Path(path).read_bytes()
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if "weights" not in state:
        raise ValueError("scene init checkpoint has no weights")
    old_vocab = _compatible_load(model, state["weights"])
    return {"path": str(Path(path).resolve()), "sha256": hashlib.sha256(raw).hexdigest(),
            "old_vocab": old_vocab}



def load_tamper_weights(model: TamperFieldModel, path) -> dict:
    """Copy a previously trained tamper checkpoint into a fresh adapter."""
    raw = Path(path).read_bytes()
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if state.get("token_schema") not in (None, "tamper_v1"):
        raise ValueError("checkpoint token schema is not tamper_v1")
    weights = state["weights"]
    if weights["input.weight"].shape[0] != model.input.weight.shape[0]:
        raise ValueError("resume checkpoint vocabulary mismatch")
    own = model.state_dict()
    missing = set(weights) - set(own)
    if missing:
        raise ValueError(f"checkpoint contains unknown tensors: {sorted(missing)[:4]}")
    model.load_state_dict({name: value for name, value in weights.items()
                           if name in own}, strict=False)
    return {"path": str(Path(path).resolve()), "sha256": hashlib.sha256(raw).hexdigest(),
            "step": state.get("step"), "validation": state.get("validation")}


def _lora_layer_count(weights: dict) -> int:
    layers = set()
    for name in weights:
        parts = name.split(".")
        if "encoder" in parts and "layers" in parts:
            index = parts[parts.index("layers") + 1]
            if index.isdigit():
                layers.add(int(index))
    return len(layers) or 12


def load_model(path, model_path=MODEL_PATH) -> tuple[TamperFieldModel, dict]:
    raw = Path(path).read_bytes()
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    lora_layers = int(state.get("lora_layers", _lora_layer_count(state["weights"])))
    pre_seq_len = state.get("pre_seq_len")
    lora_mlp = bool(state.get("lora_mlp", any("mlp.dense_h_to_4h" in key for key in state["weights"])))
    model = TamperFieldModel(model_path=model_path, lora_layers=lora_layers,
                             pre_seq_len=pre_seq_len, lora_mlp=lora_mlp)
    if state.get("token_schema") not in (None, "tamper_v1"):
        raise ValueError("checkpoint token schema is not tamper_v1")
    weights = state["weights"]
    if weights["input.weight"].shape[0] != VOCAB:
        raise ValueError("checkpoint vocabulary mismatch")
    missing = set(weights) - set(model.state_dict())
    if missing:
        raise ValueError(f"checkpoint contains unknown tensors: {sorted(missing)[:4]}")
    model.load_state_dict({name: value for name, value in weights.items()
                           if name in model.state_dict()}, strict=False)
    model.eval()
    checkpoint = {
        "path": str(Path(path).resolve()), "sha256": hashlib.sha256(raw).hexdigest(),
        "step": state.get("step"), "validation": state.get("validation"),
        "seed": state.get("seed"), "init": state.get("init"),
        "token_schema": state.get("token_schema", "tamper_v1"),
        "output_format": state.get("output_format", "edit_list"),
        "prompt_order": state.get("prompt_order", "condition_first"),
        "lora_layers": lora_layers,
        "pre_seq_len": pre_seq_len,
        "lora_mlp": lora_mlp,
    }
    return model, checkpoint


@torch.inference_mode()
def generate_raw(model: TamperFieldModel, prompt: list[int], max_new_tokens: int = 160) -> list[int]:
    """Greedy generation with no content constraints.

    The program does not inspect the expected label while generating.  OUT_END
    is the only stop token.  A sequence that fails to emit OUT_END is invalid
    and is counted as a failure by the evaluator.
    """
    if not prompt:
        raise ValueError("empty prompt")
    tokens = torch.tensor([prompt], dtype=torch.long, device="cuda")
    positions = torch.arange(len(prompt), dtype=torch.long, device="cuda").unsqueeze(0)
    logits, cache = model(tokens, None, positions, use_cache=True, last=True)
    position = len(prompt)
    generated = []
    for _ in range(max_new_tokens):
        token = int(logits[0, -1].argmax().item())
        generated.append(token)
        if token == OUT_END:
            break
        if position >= 512:
            break
        token_tensor = torch.tensor([[token]], dtype=torch.long, device="cuda")
        position_tensor = torch.tensor([[position]], dtype=torch.long, device="cuda")
        logits, cache = model(token_tensor, cache, position_tensor, use_cache=True, last=True)
        position += 1
    return generated


@torch.inference_mode()
def generate_format_constrained(model: TamperFieldModel, prompt: list[int], value_width: int,
                                max_new_tokens: int = 160) -> list[int]:
    """Greedy generation constrained only to the edit grammar.

    Grammar: (EDIT index sign magnitude(value_width) | OUT_END)*.  No content
    is constrained: any index/value byte and any number of edit groups is
    permitted.  This keeps the semantic decisions with the model.
    """
    if not prompt:
        raise ValueError("empty prompt")
    tokens = torch.tensor([prompt], dtype=torch.long, device="cuda")
    positions = torch.arange(len(prompt), dtype=torch.long, device="cuda").unsqueeze(0)
    logits, cache = model(tokens, None, positions, use_cache=True, last=True)
    position = len(prompt)
    generated: list[int] = []
    state = "group"
    magnitude_left = 0
    for _ in range(max_new_tokens):
        score = logits[0, -1]
        if state == "group":
            allowed = torch.tensor([EDIT, OUT_END], device="cuda", dtype=torch.long)
        elif state == "index":
            allowed = torch.arange(256, device="cuda", dtype=torch.long)
        elif state == "sign":
            allowed = torch.tensor([0, 1], device="cuda", dtype=torch.long)
        else:
            allowed = torch.arange(256, device="cuda", dtype=torch.long)
        mask = torch.full_like(score, float("-inf"))
        mask[allowed] = score[allowed]
        token = int(mask.argmax().item())
        generated.append(token)
        if token == OUT_END:
            break
        # Advance the syntax state to describe the next expected token.
        if state == "group":
            state = "index"
        elif state == "index":
            state = "sign"
        elif state == "sign":
            state = "magnitude"
            magnitude_left = value_width
        else:
            magnitude_left -= 1
            if magnitude_left == 0:
                state = "group"
        if position >= 512:
            break
        token_tensor = torch.tensor([[token]], dtype=torch.long, device="cuda")
        position_tensor = torch.tensor([[position]], dtype=torch.long, device="cuda")
        logits, cache = model(token_tensor, cache, position_tensor, use_cache=True, last=True)
        position += 1
    return generated


@torch.inference_mode()
def generate_range_format_constrained(model: TamperFieldModel, prompt: list[int], value_width: int,
                                      sample_count: int, max_new_tokens: int = 160) -> list[int]:
    """Greedy decode constrained only to the one-range edit grammar.

    Grammar: OUT_END | EDIT start end value(start..end) OUT_END.  Start/end are
    restricted to the presented sample indices; no condition window, target
    value or expected answer is used.  This prevents malformed/over-long edit
    groups but leaves start, end and every value to the model.
    """
    if not prompt:
        raise ValueError("empty prompt")
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    tokens = torch.tensor([prompt], dtype=torch.long, device="cuda")
    positions = torch.arange(len(prompt), dtype=torch.long, device="cuda").unsqueeze(0)
    logits, cache = model(tokens, None, positions, use_cache=True, last=True)
    position = len(prompt)
    generated: list[int] = []
    state = "start"
    start = end = 0
    remaining = 0
    mag_left = 0
    for _ in range(max_new_tokens):
        score = logits[0, -1]
        if state == "start":
            allowed = torch.tensor([EDIT, OUT_END], device="cuda")
        elif state == "start_index":
            allowed = torch.arange(sample_count, device="cuda")
        elif state == "end_index":
            allowed = torch.arange(start, sample_count, device="cuda")
        elif state == "sign":
            allowed = torch.tensor([0, 1], device="cuda")
        elif state == "magnitude":
            allowed = torch.arange(256, device="cuda")
        else:  # expect_end
            allowed = torch.tensor([OUT_END], device="cuda")
        mask = torch.full_like(score, float("-inf"))
        mask[allowed] = score[allowed]
        token = int(mask.argmax().item())
        generated.append(token)
        if token == OUT_END:
            break
        if state == "start":  # EDIT
            state = "start_index"
        elif state == "start_index":
            start = token
            state = "end_index"
        elif state == "end_index":
            end = token
            remaining = end - start + 1
            state = "sign"
        elif state == "sign":
            state = "magnitude"
            mag_left = value_width
        elif state == "magnitude":
            mag_left -= 1
            if mag_left == 0:
                remaining -= 1
                state = "sign" if remaining > 0 else "expect_end"
        if position >= 512:
            break
        token_tensor = torch.tensor([[token]], dtype=torch.long, device="cuda")
        position_tensor = torch.tensor([[position]], dtype=torch.long, device="cuda")
        logits, cache = model(token_tensor, cache, position_tensor, use_cache=True, last=True)
        position += 1
    return generated


@torch.inference_mode()
def generate_full_format_constrained(model: TamperFieldModel, prompt: list[int], value_width: int,
                                     sample_count: int, max_new_tokens: int = 220) -> list[int]:
    """Greedy decode a complete target-channel trajectory.

    The format is forced to SAMPLE,index,value for index 0..N-1, then OUT_END.
    Sample headers and indices are format structure; every value sign and
    magnitude byte is chosen by the model.  No condition window or expected
    value is consulted.
    """
    if not prompt:
        raise ValueError("empty prompt")
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    tokens = torch.tensor([prompt], dtype=torch.long, device="cuda")
    positions = torch.arange(len(prompt), dtype=torch.long, device="cuda").unsqueeze(0)
    logits, cache = model(tokens, None, positions, use_cache=True, last=True)
    position = len(prompt)
    generated: list[int] = []
    for sample_index in range(sample_count):
        # SAMPLE header and its index are the declared output structure.
        for forced in (SAMPLE, sample_index):
            generated.append(forced)
            if position >= 512:
                return generated
            token_tensor = torch.tensor([[forced]], dtype=torch.long, device="cuda")
            position_tensor = torch.tensor([[position]], dtype=torch.long, device="cuda")
            logits, cache = model(token_tensor, cache, position_tensor, use_cache=True, last=True)
            position += 1
        # sign token is a model decision
        score = logits[0, -1]
        allowed = torch.tensor([0, 1], device="cuda", dtype=torch.long)
        mask = torch.full_like(score, float("-inf"))
        mask[allowed] = score[allowed]
        token = int(mask.argmax().item())
        generated.append(token)
        if position >= 512:
            return generated
        token_tensor = torch.tensor([[token]], dtype=torch.long, device="cuda")
        position_tensor = torch.tensor([[position]], dtype=torch.long, device="cuda")
        logits, cache = model(token_tensor, cache, position_tensor, use_cache=True, last=True)
        position += 1
        # value magnitude bytes are model decisions
        for _ in range(value_width):
            score = logits[0, -1]
            allowed = torch.arange(256, device="cuda", dtype=torch.long)
            mask = torch.full_like(score, float("-inf"))
            mask[allowed] = score[allowed]
            token = int(mask.argmax().item())
            generated.append(token)
            if position >= 512:
                return generated
            token_tensor = torch.tensor([[token]], dtype=torch.long, device="cuda")
            position_tensor = torch.tensor([[position]], dtype=torch.long, device="cuda")
            logits, cache = model(token_tensor, cache, position_tensor, use_cache=True, last=True)
            position += 1
    # The trajectory is complete; the only allowed closing token is OUT_END.
    generated.append(OUT_END)
    return generated


@torch.inference_mode()
def generate_full_marked_format_constrained(model: TamperFieldModel, prompt: list[int],
                                            value_width: int, sample_count: int,
                                            max_new_tokens: int = 220) -> list[int]:
    """Decode a complete trajectory with a model-chosen SAMPLE/EDIT header.

    sample indices and count are format structure; the header choice, value
    sign and every magnitude byte are chosen by the model.  No condition window
    or expected label is consulted.
    """
    if not prompt:
        raise ValueError("empty prompt")
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    tokens = torch.tensor([prompt], dtype=torch.long, device="cuda")
    positions = torch.arange(len(prompt), dtype=torch.long, device="cuda").unsqueeze(0)
    logits, cache = model(tokens, None, positions, use_cache=True, last=True)
    position = len(prompt)
    generated: list[int] = []
    for sample_index in range(sample_count):
        # Header: SAMPLE (unchanged) or EDIT (changed), chosen by the model.
        score = logits[0, -1]
        allowed = torch.tensor([SAMPLE, EDIT], device="cuda", dtype=torch.long)
        mask = torch.full_like(score, float("-inf"))
        mask[allowed] = score[allowed]
        header = int(mask.argmax().item())
        for token in (header, sample_index):
            generated.append(token)
            if position >= 512:
                return generated
            token_tensor = torch.tensor([[token]], dtype=torch.long, device="cuda")
            position_tensor = torch.tensor([[position]], dtype=torch.long, device="cuda")
            logits, cache = model(token_tensor, cache, position_tensor, use_cache=True, last=True)
            position += 1
        # Sign and magnitude values are model decisions.
        score = logits[0, -1]
        allowed = torch.tensor([0, 1], device="cuda", dtype=torch.long)
        mask = torch.full_like(score, float("-inf"))
        mask[allowed] = score[allowed]
        token = int(mask.argmax().item())
        generated.append(token)
        if position >= 512:
            return generated
        token_tensor = torch.tensor([[token]], dtype=torch.long, device="cuda")
        position_tensor = torch.tensor([[position]], dtype=torch.long, device="cuda")
        logits, cache = model(token_tensor, cache, position_tensor, use_cache=True, last=True)
        position += 1
        for _ in range(value_width):
            score = logits[0, -1]
            allowed = torch.arange(256, device="cuda", dtype=torch.long)
            mask = torch.full_like(score, float("-inf"))
            mask[allowed] = score[allowed]
            token = int(mask.argmax().item())
            generated.append(token)
            if position >= 512:
                return generated
            token_tensor = torch.tensor([[token]], dtype=torch.long, device="cuda")
            position_tensor = torch.tensor([[position]], dtype=torch.long, device="cuda")
            logits, cache = model(token_tensor, cache, position_tensor, use_cache=True, last=True)
            position += 1
    generated.append(OUT_END)
    return generated
