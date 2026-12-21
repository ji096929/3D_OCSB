"""Runtime acceleration helpers for PTv3 / spconv / training loop (zero changes to external GFS-VL)."""

import contextlib
import torch


def enable_tf32_and_spconv(allow_tf32: bool = True, cudnn_benchmark: bool = True) -> dict:
    """Enables TF32 Tensor Core paths for matmul, cuDNN, and spconv (Blackwell sm_120 / Ampere+)."""
    torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
    torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
    torch.backends.cudnn.benchmark = bool(cudnn_benchmark)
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
        cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
        spconv_tf32=spconv_tf32,
    )


@contextlib.contextmanager
def half_eval_context(model: torch.nn.Module, enabled: bool = False):
    """Switches model & spconv layers to pure FP16 + ConvAlgo.Native for fast eval without autocast overhead.

    Restores original FP32 parameters and spconv algorithms cleanly on exit.
    """
    if not enabled:
        yield
        return
    import spconv.pytorch as spconv
    from spconv.core import ConvAlgo

    saved_algos = []
    for mod in model.modules():
        if isinstance(mod, (spconv.SubMConv3d, spconv.SparseConv3d, spconv.SparseInverseConv3d)):
            saved_algos.append((mod, mod.algo))
            mod.algo = ConvAlgo.Native
    model.half()
    try:
        yield
    finally:
        model.float()
        for mod, algo in saved_algos:
            mod.algo = algo


def compute_grad_norm_gpu(model: torch.nn.Module) -> torch.Tensor:
    """Computes total L2 gradient norm purely on GPU via fused _foreach_norm (zero per-param .item() sync)."""
    grads = [p.grad.detach() for p in model.parameters() if p.grad is not None]
    if not grads:
        device = next(model.parameters()).device
        return torch.zeros((), device=device, dtype=torch.float32)
    norms = torch._foreach_norm(grads, 2)
    return torch.linalg.vector_norm(torch.stack([n.float() for n in norms]), 2)
