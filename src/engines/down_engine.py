from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, Callable

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class DownTrainState:
    """下游任务训练状态容器"""
    up_model: torch.nn.Module
    down_model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    scaler: Optional[torch.amp.GradScaler]
    scheduler: Any
    wd_scheduler: Any
    device: torch.device
    use_bfloat16: bool
    cache_feature: bool
    train_upstream: bool = False

    supervised_loss: str = "mse"
    huber_beta: float = 0.5


class DownCheckpointer:
    """保存下游微调的 Checkpoint"""

    def __init__(self, latest_path: Path, best_path: Path, up_model: Optional[torch.nn.Module] = None):
        self.latest_path = Path(latest_path)
        self.up_model = up_model
        self.best_path = Path(best_path)
        self.best_loss = float("inf")

    def save(self, down_model: torch.nn.Module, avg_loss: float) -> None:
        save_dict = {"down_model": down_model.state_dict()}
        if self.up_model is not None:
            save_dict["up_model"] = self.up_model.state_dict()
        # 确保目录存在
        if not self.latest_path.parent.exists():
            self.latest_path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(save_dict, self.latest_path)

        if avg_loss < self.best_loss:
            self.best_loss = float(avg_loss)
            torch.save(save_dict, self.best_path)


def _supervised_loss(
        pred: torch.Tensor,
        target: torch.Tensor,
        *,
        sample_weight: Optional[torch.Tensor] = None,
        loss_name: str = "mse",
        huber_beta: float = 0.5,
) -> torch.Tensor:
    if loss_name in {"smooth_l1", "huber"}:
        per_item = F.smooth_l1_loss(pred, target, reduction="none", beta=float(huber_beta))
    else:
        per_item = F.mse_loss(pred, target, reduction="none")

    if sample_weight is not None:
        w = sample_weight.to(dtype=per_item.dtype, device=per_item.device)
        while w.ndim < per_item.ndim:
            w = w.unsqueeze(-1)
        per_item = per_item * w
    return per_item.mean()


def train_step(
        state: DownTrainState,
        spec: torch.Tensor,
        trait: torch.Tensor,
        trait_name: str,
        sample_weight: Optional[torch.Tensor] = None,
) -> Tuple[float, float, float]:
    """单步优化函数。"""

    new_lr = float(state.scheduler.step())
    new_wd = float(state.wd_scheduler.step())

    # 确定 AMP 数据类型
    amp_dtype = torch.bfloat16 if state.use_bfloat16 else torch.float16

    with torch.amp.autocast(device_type="cuda" if torch.cuda.is_available() else "cpu",
                            dtype=amp_dtype,
                            enabled=state.use_bfloat16):
        # 1. 特征提取
        # 如果 state.cache_feature 为 True，假设 input 'spec' 已经是缓存好的 UpModel 输出特征
        # 否则，实时运行 up_model
        if state.cache_feature:
            x = spec
        else:
            # 新的 UpModel 输出 [Batch, Length, Dim + 1]
            x = state.up_model(spec)

        # 2. 下游任务预测
        # 新的 DownModel 会自动处理 x 中的 mask token
        out = state.down_model(x, trait_name=trait_name)

        # 3. 监督 Loss
        loss = _supervised_loss(
            out,
            trait,
            sample_weight=sample_weight,
            loss_name=state.supervised_loss,
            huber_beta=state.huber_beta,
        )

    # Backward
    state.optimizer.zero_grad(set_to_none=True)

    if state.scaler is not None:
        state.scaler.scale(loss).backward()
        state.scaler.step(state.optimizer)
        state.scaler.update()
    else:
        loss.backward()
        state.optimizer.step()

    return float(loss.item()), new_lr, new_wd


def train_one_epoch(
        state: DownTrainState,
        train_loader,
        epoch: int,
        trait_name: str,
        log_freq: int,
        log_cb: Callable[[Dict[str, Any]], None],
        gpu_timer: Callable[[Callable[[], Tuple[float, float, float]]], Tuple[Tuple[float, float, float], float]],
) -> float:
    """训练一个 Epoch"""
    loss_sum = 0.0
    n = 0

    state.down_model.train()
    # 如果不缓存特征，通常 UpModel 处于 Eval 模式 (作为特征提取器)
    if not state.cache_feature:
        if state.train_upstream:
            state.up_model.train()
        else:
            state.up_model.eval()

    for itr, batch in enumerate(train_loader):
        if not isinstance(batch, (list, tuple)):
            raise ValueError("Unexpected batch format")

        spec, trait = batch[0], batch[1]
        sample_weight = None
        for extra in batch[2:]:
            if torch.is_tensor(extra) and extra.ndim <= 2 and extra.shape[-1] == 1:
                sample_weight = extra

        spec = spec.to(state.device)
        trait = trait.to(state.device)
        if sample_weight is not None:
            sample_weight = sample_weight.to(state.device)

        def _step():
            return train_step(
                state,
                spec=spec,
                trait=trait,
                trait_name=trait_name,
                sample_weight=sample_weight,
            )

        (loss, new_lr, new_wd), etime = gpu_timer(_step)

        loss_sum += float(loss)
        n += 1

        if (itr % max(int(log_freq), 1)) == 0:
            log_cb(
                {
                    "epoch": epoch + 1,
                    "itr": itr,
                    "loss": float(loss_sum / max(n, 1)),
                    "lr": float(new_lr),
                    "wd": float(new_wd),
                    "time_ms": float(etime),
                }
            )

        if np.isnan(loss):
            pass

    return float(loss_sum / max(n, 1))
