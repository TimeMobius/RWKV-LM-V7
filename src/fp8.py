"""Native PyTorch FP8 (E4M3) linear path for Hopper, without extra packages.

Only the dense linear layers selected by ``--fp8_scope`` use this path.  The
RWKV recurrence, token-shift/value-residual/gate kernels and all layer norms
remain in their existing bf16/fp32 implementations.  An FP8 linear computes
the forward and (by default) both backward GEMMs with ``torch._scaled_mm``
using per-row activation scaling and per-row/per-column weight scaling.
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

FP8_MAX = 448.0
FP8_DTYPE = torch.float8_e4m3fn
FP8_BACKWARD = True


def configure_fp8(*, backward: bool = True, enabled: bool | None = None) -> None:
    """Set process-wide FP8 options used by subsequently built modules."""

    global FP8_BACKWARD
    if enabled is not None:
        os.environ["RWKV_FP8_ENABLED"] = "1" if enabled else "0"
    FP8_BACKWARD = bool(backward)


def _fp8_scope_enabled(args, scope: str) -> bool:
    if not getattr(args, "fp8", False):
        return False
    selected = getattr(args, "fp8_scope", "ffn")
    if selected not in ("ffn", "all"):
        raise ValueError(f"unknown fp8_scope={selected!r}; expected 'ffn' or 'all'")
    return selected == "all" or selected == scope


def fp8_linear_supported(x: torch.Tensor, weight: torch.Tensor) -> bool:
    if not x.is_cuda or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    if x.device != weight.device or x.shape[-1] != weight.shape[1]:
        return False
    try:
        major, minor = torch.cuda.get_device_capability(x.device)
    except Exception:
        return False
    if (major, minor) < (8, 9):
        return False
    # _scaled_mm's Hopper kernels expect multiples of 16 in N/K.
    if weight.shape[0] % 16 != 0 or weight.shape[1] % 16 != 0:
        return False
    return True


def _quantize_rows_eager(x: torch.Tensor):
    x32 = x.float()
    amax = x32.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    scale = amax / FP8_MAX
    q = (x32 / scale).clamp_(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
    return q, scale


def _quantize_cols_eager(x: torch.Tensor):
    x32 = x.float()
    amax = x32.abs().amax(dim=0, keepdim=True).clamp_min(1e-12)
    scale = amax / FP8_MAX
    q = (x32 / scale).clamp_(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
    return q, scale


# The eager sequence of cast/amax/divide/clamp is memory-bandwidth bound and
# costs more than the FP8 GEMM itself on Hopper.  Inductor fuses it into one
# kernel (about 8x faster in the probe).  Shapes are static per layer so the
# first-call compile cost is amortized; CPU fallback never reaches this code.
if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
    # A training step has several distinct [M, K] GEMM shapes (input, weight,
    # grad_x, grad_w, ...).  The default limit of 8 is too small for one
    # process; compilation is cached per shape after the first call.
    torch._dynamo.config.cache_size_limit = max(
        int(getattr(torch._dynamo.config, "cache_size_limit", 8)), 64
    )
_quantize_rows_compiled = torch.compile(_quantize_rows_eager, dynamic=False, fullgraph=True)
_quantize_cols_compiled = torch.compile(_quantize_cols_eager, dynamic=False, fullgraph=True)


def _quantize_rows(x: torch.Tensor):
    if x.is_cuda:
        return _quantize_rows_compiled(x)
    return _quantize_rows_eager(x)


def _quantize_cols(x: torch.Tensor):
    if x.is_cuda:
        return _quantize_cols_compiled(x)
    return _quantize_cols_eager(x)


class _FP8LinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, fp8_backward):
        x2 = x.reshape(-1, x.shape[-1]).contiguous()
        w2 = weight.contiguous()
        m = x2.shape[0]
        pad = (-m) % 16
        if pad:
            # Hopper _scaled_mm requires the GEMM reduction dims to be a
            # multiple of 16.  CMix with one boundary token has M=T_local+1
            # (e.g. 4097/2049), so zero-pad the token rows and slice them off.
            x2 = F.pad(x2, (0, 0, 0, pad))
        xq, sx = _quantize_rows(x2)
        wq, sw = _quantize_rows(w2)
        out = torch._scaled_mm(
            xq, wq.t(), scale_a=sx, scale_b=sw.t(), out_dtype=x.dtype
        )
        # Keep the public output contract independent of _scaled_mm's output
        # dtype handling across PyTorch point releases.
        out = out.to(x.dtype)[:m]
        if bias is not None:
            out = out + bias.to(out.dtype)
        ctx.save_for_backward(x2, w2)
        ctx.bias = bias
        ctx.orig_shape = x.shape
        ctx.m = m
        ctx.fp8_backward = bool(fp8_backward)
        return out.view(*x.shape[:-1], w2.shape[0])

    @staticmethod
    def backward(ctx, grad_out):
        x2, w2 = ctx.saved_tensors
        g = grad_out.reshape(-1, w2.shape[0]).to(x2.dtype).contiguous()
        if g.shape[0] < x2.shape[0]:
            g = F.pad(g, (0, 0, 0, x2.shape[0] - g.shape[0]))
        if ctx.fp8_backward:
            gq, sg = _quantize_rows(g)
            # grad_x = g @ w.  _scaled_mm requires B to be column-major;
            # quantize w.T row-wise and pass its transpose (stride(0)==1).
            wt = w2.t().contiguous()
            wtq, swt = _quantize_rows(wt)
            grad_x = torch._scaled_mm(
                gq, wtq.t(), scale_a=sg, scale_b=swt.t(), out_dtype=x2.dtype
            ).to(x2.dtype)
            gt = g.t().contiguous()
            gtq, sgt = _quantize_rows(gt)
            xt = x2.t().contiguous()
            xtq, sxt = _quantize_rows(xt)
            grad_w = torch._scaled_mm(
                gtq, xtq.t(), scale_a=sgt, scale_b=sxt.t(), out_dtype=w2.dtype
            ).to(w2.dtype)
        else:
            grad_x = g @ w2
            grad_w = g.t() @ x2
            grad_x = grad_x.to(x2.dtype)
            grad_w = grad_w.to(w2.dtype)
        grad_bias = None if ctx.bias is None else g.float().sum(dim=0).to(ctx.bias.dtype)
        return grad_x[:ctx.m].reshape(ctx.orig_shape), grad_w, grad_bias, None


class FP8Linear(nn.Linear):
    """Drop-in Linear whose CUDA/bf16 path uses FP8 E4M3 GEMMs."""

    def forward(self, x):
        if not fp8_linear_supported(x, self.weight):
            return F.linear(x, self.weight, self.bias)
        out = _FP8LinearFunction.apply(x, self.weight, self.bias, FP8_BACKWARD)
        return out


def apply_cmix(ffn, x):
    """Run a repo CMix module using FP8 linears when its args enable them."""

    if _fp8_scope_enabled(ffn.args, "ffn"):
        return _cmix_forward_bf16_reference(ffn, x)
    from .model import _CmixLayerV2Fn

    return _CmixLayerV2Fn.apply(
        x, ffn.x_k.view(-1), ffn.key.weight, ffn.value.weight
    )


def _cmix_forward_bf16_reference(ffn, x):
    """Unfused equivalent of the fused CMix kernel, routed through FP8Linear."""

    x_prev = torch.cat((torch.zeros_like(x[:, :1]), x[:, :-1]), dim=1)
    mixed = x + (x_prev - x) * ffn.x_k.view(1, 1, -1)
    hidden = F.relu(ffn.key(mixed))
    hidden = hidden * hidden
    return ffn.value(hidden)
