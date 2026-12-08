"""Unified training loss functions for WS-SS-FS3D (Pure-3D & Multimodal 3D-OCSB)."""

import math
import torch
import torch.nn.functional as F


def weighted_pointwise_ce(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Confidence-weighted pointwise cross-entropy over valid labeled points."""
    valid = (target >= 0) & (weight > 0)
    if not valid.any():
        return logits.sum() * 0.0
    ce = F.cross_entropy(logits[valid], target[valid], reduction="none")
    wt = weight[valid]
    return (ce * wt).sum() / wt.sum().clamp_min(1e-6)


def conf_balanced_weighted_ce(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor, num_novel: int) -> torch.Tensor:
    """Volume-balanced confidence-weighted CE preserving cross-class and intra-class confidence weights."""
    valid = (target >= 0) & (weight > 0)
    if not valid.any():
        return logits.sum() * 0.0
    lg, tg, wt = logits[valid], target[valid], weight[valid]
    ce = F.cross_entropy(lg, tg, reduction="none")
    num = logits.sum() * 0.0
    den = logits.sum() * 0.0
    for c in range(num_novel + 1):
        mc = tg == c
        if mc.any():
            num = num + (ce[mc] * wt[mc]).mean()
            den = den + wt[mc].mean()
    return num / den.clamp_min(1e-6)


def weighted_balanced_ce(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor, num_novel: int, cls_weights: torch.Tensor = None) -> torch.Tensor:
    """Class-balanced CE used on clean Support S and Oracle (0.5 * BG + 1.0 * mean(present FG))."""
    valid = (target >= 0) & (weight > 0)
    if not valid.any():
        return logits.sum() * 0.0
    lg, tg, wt = logits[valid], target[valid], weight[valid]
    ce = F.cross_entropy(lg, tg, reduction="none")
    losses = []
    m_bg = tg == 0
    if m_bg.any():
        losses.append((ce[m_bg] * wt[m_bg]).sum() / wt[m_bg].sum().clamp_min(1e-6))
    nv_losses = []
    for c in range(1, num_novel + 1):
        mc = tg == c
        if mc.any():
            wc = float(cls_weights[c - 1].item()) if cls_weights is not None else 1.0
            nv_losses.append(wc * (ce[mc] * wt[mc]).sum() / wt[mc].sum().clamp_min(1e-6))
    if nv_losses:
        losses.append(2.0 * torch.stack(nv_losses).mean())
    return sum(losses) / max(len(losses), 1)


def fg_bg_decoupled_weighted_ce(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Separately normalized FG and BG pointwise weighted CE (default for pure-3D unlabeled scenes)."""
    m_fg = (target > 0) & (weight > 0)
    m_bg = (target == 0) & (weight > 0)
    terms = []
    if m_fg.any():
        ce_fg = F.cross_entropy(logits[m_fg], target[m_fg], reduction="none")
        w_fg = weight[m_fg]
        terms.append((ce_fg * w_fg).sum() / w_fg.sum().clamp_min(1e-6))
    if m_bg.any():
        ce_bg = F.cross_entropy(logits[m_bg], target[m_bg], reduction="none")
        w_bg = weight[m_bg]
        terms.append((ce_bg * w_bg).sum() / w_bg.sum().clamp_min(1e-6))
    if not terms:
        return logits.sum() * 0.0
    return sum(terms) / float(len(terms))


def fg_class_balanced_weighted_ce(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor, num_novel: int) -> torch.Tensor:
    """Class-balanced weighted CE over present classes without 2x inflation when BG (class 0) is absent."""
    valid = (target >= 0) & (weight > 0)
    if not valid.any():
        return logits.sum() * 0.0
    lg, tg, wt = logits[valid], target[valid], weight[valid]
    ce = F.cross_entropy(lg, tg, reduction="none")
    nv_losses = []
    for c in range(1, num_novel + 1):
        mc = tg == c
        if mc.any():
            nv_losses.append((ce[mc] * wt[mc]).sum() / wt[mc].sum().clamp_min(1e-6))
    m_bg = tg == 0
    if m_bg.any() and nv_losses:
        bg_l = (ce[m_bg] * wt[m_bg]).sum() / wt[m_bg].sum().clamp_min(1e-6)
        return 0.5 * bg_l + torch.stack(nv_losses).mean()
    if nv_losses:
        return torch.stack(nv_losses).mean()
    if m_bg.any():
        return (ce[m_bg] * wt[m_bg]).sum() / wt[m_bg].sum().clamp_min(1e-6)
    return logits.sum() * 0.0


def early_learning_reg_loss(student_logits: torch.Tensor, teacher_probs: torch.Tensor, weight: torch.Tensor = None) -> torch.Tensor:
    """Early-Learning Regularization (ELR) with optional OCSB uncertainty weighting (1 - w_i)."""
    p_s = F.softmax(student_logits, dim=-1).clamp(1e-4, 1.0 - 1e-4)
    dot = (p_s * teacher_probs).sum(dim=-1)
    per_pt = torch.log((1.0 - dot).clamp_min(0.10)) + math.log(10.0)
    if weight is not None:
        return (weight * per_pt).mean()
    return per_pt.mean()


def head_orthogonality_loss(head_weight: torch.Tensor) -> torch.Tensor:
    """Encourages novel class prototypes in the classifier head (rows 1..N) to remain mutually orthogonal."""
    num_novel = head_weight.shape[0] - 1
    if num_novel <= 1:
        return head_weight.sum() * 0.0
    w_nv = F.normalize(head_weight[1:], dim=-1)
    eye_n = torch.eye(num_novel, device=w_nv.device, dtype=w_nv.dtype)
    return ((w_nv @ w_nv.T - eye_n).pow(2).sum()) / float(num_novel)


def base_bg_supervision_loss(
    logits_novel: torch.Tensor,
    logits_base_aux: torch.Tensor,
    base_targets: torch.Tensor,
    weight: float,
    focal: bool = True,
) -> torch.Tensor:
    """Clean 40% D_base background supervision (base classes -> class 0 in novel head + auxiliary base head)."""
    loss_baux = F.cross_entropy(logits_base_aux, base_targets)
    if focal:
        p_bg = F.softmax(logits_novel, dim=-1)[:, 0].clamp_min(1e-6)
        loss_bg0 = (((1.0 - p_bg) ** 2) * (-torch.log(p_bg))).mean()
        return weight * loss_bg0 + 0.25 * loss_baux
    loss_bg0 = F.cross_entropy(logits_novel, torch.zeros_like(base_targets))
    return weight * (loss_bg0 + 0.5 * loss_baux)


def joint_base_supervision_loss(
    logits_joint: torch.Tensor,
    base_targets: torch.Tensor,
    num_base: int,
    weight: float,
    focal: bool = True,
    balanced_base: bool = False,
) -> torch.Tensor:
    """Clean 40% D_base supervision for unified (B+N) head via exact decomposition:
    -log P(b|x) = -log P(B|x) [focalized when focal=True] + -log P(b|B, x).
    """
    if not focal:
        return weight * F.cross_entropy(logits_joint, base_targets)
    p_bg = F.softmax(logits_joint, dim=-1)[:, :num_base].sum(dim=-1).clamp_min(1e-6)
    loss_bg = (((1.0 - p_bg) ** 2) * (-torch.log(p_bg))).mean()
    lg_b = logits_joint[:, :num_base]
    loss_base = F.cross_entropy(lg_b, base_targets)
    if balanced_base:
        ce_pt = F.cross_entropy(lg_b, base_targets, reduction="none")
        cls_l = [ce_pt[base_targets == b].mean() for b in range(num_base) if (base_targets == b).any()]
        if cls_l:
            loss_base = 0.5 * loss_base + 0.5 * torch.stack(cls_l).mean()
    return weight * (loss_bg + loss_base)


def soft_balanced_joint_distill_loss(
    logits_joint: torch.Tensor,
    target_probs: torch.Tensor,
    num_base: int,
    num_novel: int,
    blind_novel_mask: torch.Tensor = None,
) -> torch.Tensor:
    """Class-balanced soft cross-entropy over (B + N)-class calibrated posteriors on unlabeled U.

    Groups voxels by their marginalized MAP class (zero-hyperparameter gating) so vast background
    softmax tails never dilute rare novel classes, while preserving full (B + N)-class soft targets.
    When blind_novel_mask ([N] bool) is provided, VLM-blind starved classes are excluded from U's
    background repulsion (preventing false-negative U labels from erasing support-learned 3D classes,
    while S and D_base still provide exact positive and negative supervision).
    """
    log_p = F.log_softmax(logits_joint, dim=-1)
    ce = -(target_probs * log_p).sum(dim=-1)
    q_bg = target_probs[:, :num_base].sum(dim=-1)
    p_marg = torch.cat([q_bg.unsqueeze(-1), target_probs[:, num_base:]], dim=-1)
    pred11 = p_marg.argmax(dim=-1)

    nv_losses = []
    for c in range(num_novel):
        mc = pred11 == (c + 1)
        if mc.any():
            wc = target_probs[mc, num_base + c]
            nv_losses.append((ce[mc] * wc).sum() / wc.sum().clamp_min(1e-6))
    m_bg = pred11 == 0
    if m_bg.any():
        w_bg = q_bg[m_bg]
        if blind_novel_mask is not None and blind_novel_mask.any():
            keep_cols = torch.cat([
                torch.ones((num_base,), dtype=torch.bool, device=logits_joint.device),
                ~blind_novel_mask.to(logits_joint.device),
            ])
            log_p_bg = F.log_softmax(logits_joint[m_bg][:, keep_cols], dim=-1)
            q_sub = target_probs[m_bg][:, keep_cols]
            q_sub = q_sub / q_sub.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            ce_bg = -(q_sub * log_p_bg).sum(dim=-1)
            bg_l = (ce_bg * w_bg).sum() / w_bg.sum().clamp_min(1e-6)
        else:
            bg_l = (ce[m_bg] * w_bg).sum() / w_bg.sum().clamp_min(1e-6)
        if nv_losses:
            return 0.5 * bg_l + torch.stack(nv_losses).mean()
        return bg_l
    if nv_losses:
        return torch.stack(nv_losses).mean()
    return logits_joint.sum() * 0.0


def centered_semantic_align_loss(
    z_sem: torch.Tensor,
    zv_t: torch.Tensor,
    sem_text: torch.Tensor = None,
    tau: float = 12.0,
) -> torch.Tensor:
    """Centered cross-modal direction cosine alignment (removes CLIP anisotropy cone)."""
    return (1.0 - (z_sem * zv_t).sum(dim=-1)).mean()
