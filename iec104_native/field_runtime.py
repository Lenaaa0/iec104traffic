"""Optional low-memory inference runtime shared by field generators."""
import os


def cpu_load_enabled():return os.environ.get('TRAFFICLLM_INFERENCE_INT8')=='1'


def finalize(model):
    """Quantize frozen linear weights only; adapters and checkpoint stay intact.

    Disabled by default. Comparisons must use the same runtime on both sides.
    """
    if not cpu_load_enabled():return model.cuda()
    import torch
    from torch import nn
    import bitsandbytes as bnb
    # Field inference supplies its own embeddings and output projection.
    if hasattr(model.backbone,'embedding'):model.backbone.embedding=nn.Identity()
    if hasattr(model.backbone,'output_layer'):model.backbone.output_layer=nn.Identity()
    def convert(parent):
        for name,child in list(parent.named_children()):
            if isinstance(child,nn.Linear) and not any(p.requires_grad for p in child.parameters()):
                q=bnb.nn.Linear8bitLt(child.in_features,child.out_features,bias=child.bias is not None,has_fp16_weights=False,threshold=6.0)
                q.weight=bnb.nn.Int8Params(child.weight.detach().to(torch.float16),requires_grad=False,has_fp16_weights=False)
                if child.bias is not None:q.bias=nn.Parameter(child.bias.detach().to(torch.float16),requires_grad=False)
                setattr(parent,name,q)
            else:convert(child)
    convert(model.backbone)
    model.inference_runtime='frozen_linear_int8_lora_float'
    return model.cuda()
