"""One ChatGLM2 LoRA adapter for layouts, object values and inter-record times."""
from pathlib import Path

import torch
from torch import nn

from iec104_generation.trafficllm_backend import ChatGLM2Backend
from .data import GAP_BINS, MEASUREMENT_INPUTS, VALUE_BINS


class Adapter(nn.Module):
    def __init__(self, schema, model_path, rank=8):
        super().__init__()
        from peft import LoraConfig, inject_adapter_in_model

        backend = ChatGLM2Backend(str(model_path), pre_seq_len=None, dtype="bfloat16")
        backend._load()
        self.backbone = backend._model.transformer.requires_grad_(False)
        if rank:
            layers = self.backbone.num_layers
            targets = [f"encoder.layers.{i}.self_attention.query_key_value" for i in range(layers - 12, layers)]
            inject_adapter_in_model(LoraConfig(r=rank, lora_alpha=2 * rank, target_modules=targets), self.backbone)
        hidden = self.backbone.config.hidden_size
        width = 256
        self.layout = nn.Embedding(len(schema.layouts), width)
        self.station = nn.Embedding(len(schema.servers), width)
        self.numeric = nn.Linear(getattr(schema, "numeric_width", MEASUREMENT_INPUTS), width)
        self.embed = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden))
        self.readout = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width), nn.GELU())
        self.next_layout = nn.Linear(width, len(schema.layouts))
        self.next_gap = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, GAP_BINS))
        self.point = nn.Embedding(len(schema.keys), 64)
        self.next_value = nn.Sequential(nn.Linear(2 * width + 70, width), nn.GELU(),
                                        nn.Linear(width, VALUE_BINS))
        self.cuda()

    def hidden(self, ids, numeric, stations, cache=None, position=None):
        inp = self.embed(self.layout(ids) + self.numeric(numeric) + self.station(stations)[:, None])
        encoded = self.backbone(input_ids=ids, inputs_embeds=inp.transpose(0, 1).contiguous().bfloat16(),
                                past_key_values=cache, position_ids=position, use_cache=position is not None,
                                return_dict=True)
        return self.readout(encoded.last_hidden_state.transpose(0, 1).float()), encoded.past_key_values

    def conditioned(self, hidden, target):
        return torch.cat((hidden, self.layout(target.clamp_min(0))), dim=-1)

    def field_logits(self, condition, positions, point_ids, attributes):
        return self.next_value(torch.cat((condition.flatten(0, -2)[positions],
                                          self.point(point_ids), attributes), dim=-1))

    def adapter_state(self):
        return {name: param.detach().cpu() for name, param in self.named_parameters() if param.requires_grad}

    def restore(self, state):
        if set(state) != {name for name, p in self.named_parameters() if p.requires_grad}:
            raise ValueError("Incompatible SANDI adapter parameter set")
        self.load_state_dict(state, strict=False)


def load(path, model_path):
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    model = Adapter(ckpt["schema"], model_path, ckpt["rank"])
    model.restore(ckpt["weights"])
    return model.eval(), ckpt["schema"]
