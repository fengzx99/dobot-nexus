"""Process-wide CUDA SDPA capability check for ACT attention widths."""

import logging
import threading

import torch
from torch.nn import functional as F

_LOCK = threading.Lock()
_CONFIGURED_HEAD_DIMS: set[int] = set()


def _probe_cuda_sdpa(head_dim: int):
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.no_grad():
        q = torch.zeros((1, 1, 4, head_dim), device="cuda", dtype=dtype)
        mask = torch.ones((1, 1, 4, 4), device=q.device, dtype=torch.bool)
        mask[..., -1] = False
        F.scaled_dot_product_attention(q, q, q)
        F.scaled_dot_product_attention(q, q, q, attn_mask=mask)

        if torch.backends.cudnn.is_available() and torch.cuda.get_device_capability() == (10, 3):
            cudnn_attention = getattr(torch.ops.aten, "_scaled_dot_product_cudnn_attention", None)
            if cudnn_attention is not None:
                # The direct backend takes the additive bias produced by SDPA from a bool mask.
                bias = torch.zeros_like(mask, dtype=dtype).masked_fill_(~mask, float("-inf"))
                cudnn_attention(q, q, q, None, False)
                cudnn_attention(q, q, q, bias, False)


def configure_cuda_sdpa_for_act(head_dim: int):
    if not torch.cuda.is_available():
        return
    with _LOCK:
        if head_dim in _CONFIGURED_HEAD_DIMS:
            return
        if torch.backends.cuda.cudnn_sdp_enabled():
            try:
                _probe_cuda_sdpa(head_dim)
            except RuntimeError as exc:
                message = str(exc).lower()
                if "cudnn" not in message or not (
                    "frontend" in message or "execution plan" in message
                ):
                    raise
                torch.backends.cuda.enable_cudnn_sdp(False)
                logging.getLogger(__name__).warning("Disabled cuDNN SDPA after ACT probe: %s", exc)
        _CONFIGURED_HEAD_DIMS.add(head_dim)
