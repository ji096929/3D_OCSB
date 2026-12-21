"""Runtime acceleration helpers for PTv3 / spconv / training loop (zero changes to external GFS-VL)."""

import contextlib
import torch
import torch.nn.functional as F


def enable_tf32_and_spconv(allow_tf32: bool = True) -> dict:
    """Enables TF32 Tensor Core paths for matmul, cuDNN, and spconv (Blackwell sm_120 / Ampere+)."""
    torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
    torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
    spconv_tf32 = None
    try:
        import spconv.constants as sc

        sc.SPCONV_ALLOW_TF32 = bool(allow_tf32)
        spconv_tf32 = bool(sc.SPCONV_ALLOW_TF32)
    except Exception:
        pass
    return dict(
        matmul_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
        cudnn_tf32=bool(torch.backends.cudnn.allow_tf32),
        spconv_tf32=spconv_tf32,
    )


@contextlib.contextmanager
def sdpa_fp16_context(enabled: bool = False):
    """Casts FP32 CUDA Q/K/V inside F.scaled_dot_product_attention to FP16 to unlock Flash/CuDNN kernels.

    Leaves spconv / MLP / LayerNorm untouched in FP32 so spconv implicit_gemm remains fully supported.
    """
    if not enabled:
        yield
        return
    orig_sdpa = F.scaled_dot_product_attention

    def _fast_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None):
        if attn_mask is None and q.is_cuda and q.dtype == torch.float32:
            out = orig_sdpa(
                q.to(torch.float16),
                k.to(torch.float16),
                v.to(torch.float16),
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=scale,
            )
            return out.to(torch.float32)
        return orig_sdpa(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale)

    F.scaled_dot_product_attention = _fast_sdpa
    try:
        yield
    finally:
        F.scaled_dot_product_attention = orig_sdpa


def compute_grad_norm_gpu(model: torch.nn.Module) -> torch.Tensor:
    """Computes total L2 gradient norm purely on GPU via fused _foreach_norm (zero per-param .item() sync)."""
    grads = [p.grad.detach() for p in model.parameters() if p.grad is not None]
    if not grads:
        device = next(model.parameters()).device
        return torch.zeros((), device=device, dtype=torch.float32)
    norms = torch._foreach_norm(grads, 2)
    return torch.linalg.vector_norm(torch.stack([n.float() for n in norms]), 2)
