from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn.functional as F

from src.engines.up_engine import forward_context, forward_target


def _predict(predictor, context, target_shape, context_idx, target_idx, num_blocks, valid_mask):
    return predictor(
        ctx_emb=context,
        tgt_shape=target_shape,
        ctx_idx=context_idx,
        tgt_idx=target_idx,
        repeat_num=num_blocks,
        valid_mask=valid_mask,
    )


@torch.no_grad()
def diagnose_jepa_batch(
    *,
    embedder,
    encoder,
    target_encoder,
    predictor,
    spectra: torch.Tensor,
    target_indices: torch.Tensor,
    context_indices: torch.Tensor,
    num_target_blocks: int,
) -> Dict[str, Any]:
    embedded, padding_mask = embedder(spectra)
    target, _, valid_mask = forward_target(
        target_encoder=target_encoder,
        x=embedded,
        mask=padding_mask,
        tgt_indices=target_indices,
        num_tgt_blk=num_target_blocks,
    )
    if target is None:
        raise RuntimeError("No valid target block in diagnostic batch")

    context, _ = forward_context(encoder=encoder, x=embedded, ctx_indices=context_indices)
    pred_normal = _predict(
        predictor,
        context,
        target.shape,
        context_indices,
        target_indices,
        num_target_blocks,
        valid_mask,
    )

    permutation = torch.roll(torch.arange(context.shape[0], device=context.device), shifts=1)
    shuffled_context = context[permutation]
    pred_shuffled = _predict(
        predictor,
        shuffled_context,
        target.shape,
        context_indices,
        target_indices,
        num_target_blocks,
        valid_mask,
    )

    zero_raw = torch.zeros_like(context)
    position_only = encoder.pos_encoder(zero_raw, context_indices)
    for block in encoder.layers:
        position_only = block(position_only)
    pred_position_only = _predict(
        predictor,
        position_only,
        target.shape,
        context_indices,
        target_indices,
        num_target_blocks,
        valid_mask,
    )

    full_representation = encoder(embedded, mask=padding_mask)
    pooled = full_representation.mean(dim=1)
    centered = pooled - pooled.mean(dim=0, keepdim=True)
    singular = torch.linalg.svdvals(centered.float())
    energy = singular.square()
    energy = energy / energy.sum().clamp_min(1e-12)
    effective_rank = torch.exp(-(energy * torch.log(energy.clamp_min(1e-12))).sum())
    normalized = F.normalize(pooled.float(), dim=1)
    similarity = normalized @ normalized.T
    off_diagonal = similarity[~torch.eye(similarity.shape[0], dtype=torch.bool, device=similarity.device)]

    normal_loss = F.smooth_l1_loss(pred_normal, target)
    shuffled_loss = F.smooth_l1_loss(pred_shuffled, target)
    position_loss = F.smooth_l1_loss(pred_position_only, target)
    context_sensitivity = (pred_normal - pred_shuffled).abs().mean()
    normal_advantage = min(
        float(shuffled_loss.item() - normal_loss.item()),
        float(position_loss.item() - normal_loss.item()),
    )
    first_pc = float(energy[0].item()) if energy.numel() else 1.0
    mean_cosine = float(off_diagonal.mean().item()) if off_diagonal.numel() else 1.0
    shortcut_warning = bool(
        normal_advantage <= max(1e-4, 0.02 * float(normal_loss.item()))
        or float(effective_rank.item()) < 2.0
        or mean_cosine > 0.995
        or first_pc > 0.98
    )

    return {
        "normal_context_loss": float(normal_loss.item()),
        "shuffled_context_loss": float(shuffled_loss.item()),
        "zero_context_loss": float(position_loss.item()),
        "position_only_loss": float(position_loss.item()),
        "context_sensitivity": float(context_sensitivity.item()),
        "token_feature_variance": float(full_representation.float().var(dim=(0, 1)).mean().item()),
        "pooled_feature_variance": float(pooled.float().var(dim=0).mean().item()),
        "effective_rank": float(effective_rank.item()),
        "mean_pairwise_cosine_similarity": mean_cosine,
        "first_principal_component_ratio": first_pc,
        "shortcut_warning": shortcut_warning,
    }
