# src/utils/tensors.py

import math
from logging import getLogger
from typing import List

import torch

logger = getLogger(__name__)


def _no_grad_trunc_normal_(tensor: torch.Tensor, mean: float, std: float, a: float, b: float) -> torch.Tensor:

    if std <= 0:
        raise ValueError("std must be positive")

    with torch.no_grad():

        max_tries = 32

        # 先用正态填充
        tensor.normal_(mean=mean, std=std)
        if a == -float("inf") and b == float("inf"):
            return tensor

        # 迭代把越界的重新采样
        for _ in range(max_tries):
            out_of_bounds = (tensor < a) | (tensor > b)
            if not out_of_bounds.any():
                break
            num = int(out_of_bounds.sum().item())
            # 仅对越界位置重新采样
            resample = torch.empty((num,), device=tensor.device, dtype=tensor.dtype).normal_(mean=mean, std=std)
            tensor[out_of_bounds] = resample
        # 最终确保在范围内（即使极少数仍越界也 clamp）
        tensor.clamp_(min=a, max=b)
        return tensor


def trunc_normal_(tensor: torch.Tensor, mean: float = 0.0, std: float = 1.0, a: float = -2.0, b: float = 2.0) -> torch.Tensor:
    # 维持与旧实现一致的函数签名与原位写入语义
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)


def apply_masks(x: torch.Tensor, masks: List[torch.Tensor]) -> torch.Tensor:

    if not isinstance(masks, (list, tuple)) or len(masks) == 0:
        raise ValueError("masks must be a non-empty list/tuple of index tensors")


    out_chunks = []
    for m in masks:
        if m.dim() != 2:
            raise ValueError("each mask must be 2D [B, K]")
        if m.size(0) != x.size(0):
            raise ValueError("mask batch size must match x batch size")

        idx = m.unsqueeze(-1).expand(-1, -1, x.size(-1))  # [B, K, D]
        out_chunks.append(torch.take_along_dim(x, idx, dim=1))

    return torch.cat(out_chunks, dim=0)


def repeat_interleave_batch(x: torch.Tensor, B: int, repeat: int) -> torch.Tensor:

    if B <= 0:
        raise ValueError("B must be positive")
    if repeat <= 0:
        raise ValueError("repeat must be positive")
    if x.size(0) % B != 0:
        raise ValueError("len(x) must be divisible by B")

    N = x.size(0) // B  # 组数
    # [N, B, ...]
    xg = x.reshape(N, B, *x.shape[1:])
    # 在 B 维之后插入 repeat 维 -> [N, repeat, B, ...]
    xr = xg.unsqueeze(1).expand(N, repeat, B, *x.shape[1:])
    # 合并前两维 -> [N*repeat*B, ...]
    return xr.reshape(N * repeat * B, *x.shape[1:])
