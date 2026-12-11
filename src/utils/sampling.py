# src/utils/sampling.py

from typing import List, Optional, Tuple

import numpy as np
import torch


def _mask_to_blocked(mask: Optional[np.ndarray], num_patches: int) -> np.ndarray:

    if mask is None:
        return np.zeros((num_patches,), dtype=bool)
    if mask.dtype != bool:
        mask = mask.astype(bool)
    if mask.shape[0] != num_patches:
        # 尽量兼容不规范输入
        mask = mask.reshape(-1)[:num_patches]
        if mask.shape[0] < num_patches:
            pad = np.zeros((num_patches - mask.shape[0],), dtype=bool)
            mask = np.concatenate([mask, pad], axis=0)
    return mask


def _contiguous_runs(valid_idx: np.ndarray) -> List[np.ndarray]:

    if valid_idx.size == 0:
        return []
    # 找断点
    breaks = np.where(np.diff(valid_idx) != 1)[0]
    # 分段
    starts = np.concatenate([[0], breaks + 1])
    ends = np.concatenate([breaks + 1, [valid_idx.size]])
    return [valid_idx[s:e] for s, e in zip(starts, ends)]


def sample_target_blocks(
    num_patches: int,
    tgt_p_len: int,
    ctx_p_len: int,
    num_blocks: int,
    mask: Optional[np.ndarray] = None
) -> List[List[int]]:

    blocked = _mask_to_blocked(mask, num_patches)
    used = blocked.copy()

    blocks: List[List[int]] = []


    for _ in range(num_blocks):
        valid = np.where(~used)[0]
        if valid.size == 0:
            break


        runs = _contiguous_runs(valid)
        long_runs = [r for r in runs if r.size >= tgt_p_len]

        if long_runs:
            r = long_runs[np.random.randint(0, len(long_runs))]
            start_max = r.size - tgt_p_len
            s = np.random.randint(0, start_max + 1) if start_max > 0 else 0
            block = r[s:s + tgt_p_len].tolist()
        else:

            take = min(tgt_p_len, valid.size)
            chosen = np.random.choice(valid, size=take, replace=False)
            chosen.sort()
            block = chosen.tolist()
            if len(block) < tgt_p_len:
                last = block[-1]
                block.extend([int(last)] * (tgt_p_len - len(block)))


        used[np.array(block, dtype=int)] = True
        blocks.append([int(x) for x in block])


    while len(blocks) < num_blocks:
        blocks.append([0] * tgt_p_len)

    return blocks


def sample_context_block(
    num_patches: int,
    patch_length: int,
    target_blocks: List[List[int]],
    mask: Optional[np.ndarray] = None
) -> List[int]:

    blocked = _mask_to_blocked(mask, num_patches)
    used = blocked.copy()

    for b in target_blocks:
        if not b:
            continue
        bi = np.array(b, dtype=int)
        bi = bi[(bi >= 0) & (bi < num_patches)]
        used[bi] = True

    valid = np.where(~used)[0]
    if valid.size == 0:
        return [0] * patch_length

    runs = _contiguous_runs(valid)
    long_runs = [r for r in runs if r.size >= patch_length]

    if long_runs:
        r = long_runs[np.random.randint(0, len(long_runs))]
        start_max = r.size - patch_length
        s = np.random.randint(0, start_max + 1) if start_max > 0 else 0
        ctx = r[s:s + patch_length].tolist()
        return [int(x) for x in ctx]


    take = min(patch_length, valid.size)
    chosen = np.random.choice(valid, size=take, replace=False)
    chosen.sort()
    ctx = chosen.tolist()
    if len(ctx) < patch_length:
        last = ctx[-1]
        ctx.extend([int(last)] * (patch_length - len(ctx)))
    return [int(x) for x in ctx]


def sample(
    batch_tensor: torch.Tensor,
    num_target_blocks: int,
    target_patch_length: int,
    context_patch_length: int,
    mask: Optional[torch.Tensor] = None,
    context_strategy: str = "paper_available_window",
    guard_size: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:

    B, num_patches, _ = batch_tensor.shape

    np_mask = None
    if mask is not None:
        np_mask = mask.detach().cpu().numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask)

    tgt_list = []
    ctx_list = []
    for i in range(B):
        mi = None if np_mask is None else np_mask[i]
        strategy = str(context_strategy).lower()
        if strategy in {"paper_available_window", "stratified_non_contiguous", "random_non_contiguous", "non_contiguous", "global", "global_random"}:
            tgt_blocks, ctx_block = sample_strict_spectral_partition(
                num_patches=num_patches,
                num_target_blocks=num_target_blocks,
                target_patch_length=target_patch_length,
                context_patch_length=context_patch_length,
                guard_size=int(guard_size),
                mask=mi,
                context_strategy=strategy,
            )
        else:
            tgt_blocks = sample_target_blocks(
                num_patches=num_patches,
                tgt_p_len=target_patch_length,
                ctx_p_len=context_patch_length,
                num_blocks=num_target_blocks,
                mask=mi
            )
            ctx_block = sample_context_block(
                num_patches=num_patches,
                patch_length=context_patch_length,
                target_blocks=tgt_blocks,
                mask=mi
            )
        tgt_list.append(tgt_blocks)
        ctx_list.append(ctx_block)

    target_block_indices_tensor = torch.tensor(tgt_list, dtype=torch.long).reshape(-1, target_patch_length)
    context_block_indices_tensor = torch.tensor(ctx_list, dtype=torch.long)
    return target_block_indices_tensor, context_block_indices_tensor


def _target_guard_mask(
    num_patches: int,
    target_blocks: List[List[int]],
    guard_size: int,
) -> np.ndarray:
    guard = np.zeros(num_patches, dtype=bool)
    for block in target_blocks:
        for index in block:
            lo = max(0, int(index) - guard_size)
            hi = min(num_patches, int(index) + guard_size + 1)
            guard[lo:hi] = True
    return guard


def _stratified_unique_sample(candidates: np.ndarray, count: int) -> List[int]:
    if candidates.size < count:
        raise ValueError(f"Need {count} unique context tokens, only {candidates.size} available")
    candidates = np.sort(candidates.astype(np.int64, copy=False))
    bins = np.array_split(candidates, count)
    if any(len(part) == 0 for part in bins):
        raise ValueError("Unable to create non-empty context strata")
    selected = [int(part[np.random.randint(0, len(part))]) for part in bins]
    if len(set(selected)) != count:
        raise RuntimeError("Stratified context sampler produced duplicate indices")
    return selected


def _random_unique_sample(candidates: np.ndarray, count: int) -> List[int]:
    """Draw context uniformly without replacement from non-target positions."""
    if candidates.size < count:
        raise ValueError(f"Need {count} unique context tokens, only {candidates.size} available")
    return sorted(int(index) for index in np.random.choice(candidates, size=count, replace=False))


def _paper_available_window_sample(candidates: np.ndarray, count: int) -> List[int]:
    """Take a random consecutive slice of the sorted non-target indices."""
    if candidates.size < count:
        raise ValueError(f"Need {count} context tokens, only {candidates.size} available")
    available = np.sort(candidates.astype(np.int64, copy=False))
    start = int(np.random.randint(0, available.size - count + 1))
    return available[start:start + count].tolist()


def sample_strict_spectral_partition(
    *,
    num_patches: int,
    num_target_blocks: int,
    target_patch_length: int,
    context_patch_length: int,
    guard_size: int = 0,
    mask: Optional[np.ndarray] = None,
    max_attempts: int = 1000,
    context_strategy: str = "paper_available_window",
) -> Tuple[List[List[int]], List[int]]:
    """Sample contiguous targets and unique non-overlapping context tokens.

    The sampler never pads with duplicate indices. If target placement leaves
    too few context candidates after guard exclusion, targets are resampled.
    """

    num_patches = int(num_patches)
    num_target_blocks = int(num_target_blocks)
    target_patch_length = int(target_patch_length)
    context_patch_length = int(context_patch_length)
    guard_size = int(guard_size)
    context_strategy = str(context_strategy).lower()
    if context_strategy == "non_contiguous":
        context_strategy = "paper_available_window"
    elif context_strategy in {"global", "global_random"}:
        context_strategy = "random_non_contiguous"
    if context_strategy not in {"paper_available_window", "stratified_non_contiguous", "random_non_contiguous"}:
        raise ValueError(f"Unknown context strategy: {context_strategy}")
    if guard_size < 0:
        raise ValueError("guard_size must be non-negative")
    target_count = num_target_blocks * target_patch_length
    if target_count + context_patch_length >= num_patches:
        raise ValueError(
            "Strict JEPA partition requires unused tokens: "
            f"target={target_count} + context={context_patch_length} must be < num_patches={num_patches}"
        )
    blocked = _mask_to_blocked(mask, num_patches)
    valid = ~blocked
    if int(valid.sum()) < target_count + context_patch_length + 1:
        raise ValueError("Not enough valid tokens for strict target/context/unused partition")

    possible_starts = np.arange(0, num_patches - target_patch_length + 1, dtype=np.int64)
    for _ in range(int(max_attempts)):
        starts = np.random.permutation(possible_starts)
        targets: List[List[int]] = []
        occupied = blocked.copy()
        for start in starts:
            block = np.arange(start, start + target_patch_length, dtype=np.int64)
            if bool(occupied[block].any()):
                continue
            targets.append(block.tolist())
            occupied[block] = True
            if len(targets) == num_target_blocks:
                break
        if len(targets) != num_target_blocks:
            continue

        guard = _target_guard_mask(num_patches, targets, guard_size)
        candidates = np.where(valid & ~guard)[0]
        if candidates.size < context_patch_length:
            continue
        if context_strategy == "paper_available_window":
            context = _paper_available_window_sample(candidates, context_patch_length)
        elif context_strategy == "random_non_contiguous":
            context = _random_unique_sample(candidates, context_patch_length)
        else:
            context = _stratified_unique_sample(candidates, context_patch_length)
        target_flat = [index for block in targets for index in block]
        if len(target_flat) != len(set(target_flat)):
            raise RuntimeError("Target blocks overlap")
        if set(target_flat).intersection(context):
            raise RuntimeError("Target/context overlap")
        return targets, context

    raise RuntimeError(
        f"Could not sample strict spectral partition after {max_attempts} attempts; "
        "reduce guard_size or mask sizes"
    )


def audit_strict_sampling(
    *,
    num_patches: int,
    num_target_blocks: int,
    target_patch_length: int,
    context_patch_length: int,
    guard_size: int,
    trials: int = 10000,
    seed: int = 42,
    context_strategy: str = "paper_available_window",
) -> dict:
    state = np.random.get_state()
    np.random.seed(int(seed))
    target_frequency = np.zeros(num_patches, dtype=np.int64)
    context_frequency = np.zeros(num_patches, dtype=np.int64)
    overlaps = duplicates = guard_violations = invalid_blocks = 0
    unused_counts: List[int] = []
    try:
        for _ in range(int(trials)):
            targets, context = sample_strict_spectral_partition(
                num_patches=num_patches,
                num_target_blocks=num_target_blocks,
                target_patch_length=target_patch_length,
                context_patch_length=context_patch_length,
                guard_size=guard_size,
                context_strategy=context_strategy,
            )
            flat = [index for block in targets for index in block]
            for block in targets:
                if len(block) != target_patch_length or len(set(block)) != target_patch_length:
                    invalid_blocks += 1
                if any(b != a + 1 for a, b in zip(block, block[1:])):
                    invalid_blocks += 1
            overlaps += int(bool(set(flat).intersection(context)))
            duplicates += int(len(set(context)) != context_patch_length)
            guard = _target_guard_mask(num_patches, targets, guard_size)
            guard_violations += int(any(guard[index] for index in context))
            target_frequency[flat] += 1
            context_frequency[context] += 1
            unused_counts.append(num_patches - len(set(flat)) - len(set(context)))
    finally:
        np.random.set_state(state)
    return {
        "trials": int(trials),
        "num_patches": int(num_patches),
        "context_strategy": str(context_strategy),
        "guard_size": int(guard_size),
        "target_overlap_rate": overlaps / float(trials),
        "context_duplicate_rate": duplicates / float(trials),
        "guard_violation_rate": guard_violations / float(trials),
        "invalid_target_block_rate": invalid_blocks / float(trials * num_target_blocks),
        "unused_count_min": int(min(unused_counts)),
        "unused_count_max": int(max(unused_counts)),
        "target_frequency": target_frequency.tolist(),
        "context_frequency": context_frequency.tolist(),
    }


def generate_sampling_mask(target_block_indices: torch.Tensor) -> torch.Tensor:

    B, P = target_block_indices.shape
    # 用向量化替代逐行 python all()
    is_all_zero = (target_block_indices == 0).all(dim=1)
    padding_mask = ~is_all_zero
    return padding_mask
