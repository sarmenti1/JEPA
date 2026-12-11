from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple, Any

import copy
import logging
import inspect
from functools import lru_cache

import torch
import torch.nn.functional as F

# 假设 generate_sampling_mask 仍然可用
from src.utils.sampling import generate_sampling_mask

logger = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _forward_accepts_kwarg(module_type: type, kw: str) -> bool:
    """检查模型的 forward 方法是否接受特定关键字参数。"""
    try:
        sig = inspect.signature(module_type.forward)
    except (TypeError, ValueError):
        return False
    # 支持 **kwargs 的情况
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return kw in sig.parameters


def _gather_by_indices(x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """
    根据 indices 从序列中提取子集。
    适配 [Batch, Length, Dim] 或 [Length, Batch, Dim] 格式。
    """
    if indices is None:
        return x

    if x.dim() != 3:
        raise ValueError(f"Expected x to be 3D, got shape {tuple(x.shape)}")

    B = indices.shape[0]

    # Case A: x is [Batch, Length, Dim]
    if x.shape[0] == B:
        # 扩展 indices 维度以匹配 gather 需求: [B, K] -> [B, K, D]
        idx = indices.unsqueeze(-1).expand(-1, -1, x.size(-1))
        return x.gather(dim=1, index=idx.to(x.device))

    # Case B: x is [Length, Batch, Dim]
    if x.shape[1] == B:
        x_bld = x.transpose(0, 1)  # -> [B, L, D]
        idx = indices.unsqueeze(-1).expand(-1, -1, x_bld.size(-1))
        out_bkd = x_bld.gather(dim=1, index=idx.to(x.device))
        return out_bkd.transpose(0, 1)  # -> [K, B, D]

    raise ValueError(
        f"indices batch size {B} doesn't match x layout: x.shape={tuple(x.shape)}"
    )


@dataclass
class UpTrainState:
    """
    上游预训练状态容器。
    注意：model_up 重写后，encoder 是 TransformerEncoder，embedder 是 SpectralEmbedder。
    """
    encoder: torch.nn.Module
    embedder: torch.nn.Module
    predictor: torch.nn.Module
    target_encoder: torch.nn.Module
    optimizer: torch.optim.Optimizer
    scheduler: Any
    wd_scheduler: Any
    scaler: Optional[torch.amp.GradScaler]
    momentum_scheduler: Iterable[float]
    use_bfloat16: bool
    num_tgt_blk: int
    optimizer_step: int = 0
    current_lr: float = 0.0
    current_wd: float = 0.0
    current_ema: float = 0.0


@dataclass
class UpStepOutput:
    loss: float
    lr: float
    wd: float
    grad_stats: Dict
    optimizer_stepped: bool = False
    ema: float = 0.0


class UpCheckpointer:
    """保存上游预训练的 Checkpoint。"""

    def __init__(
            self,
            *,
            embedder: torch.nn.Module,
            encoder: torch.nn.Module,
            predictor: torch.nn.Module,
            target_encoder: torch.nn.Module,
            latest_path: str,
            best_path: str,
            save_path_tmpl: str,
            checkpoint_freq: int,
            optimizer: Optional[torch.optim.Optimizer] = None,
            scaler: Any = None,
            scheduler: Any = None,
            wd_scheduler: Any = None,
            momentum_scheduler: Any = None,
            config: Optional[dict] = None,
            metadata: Optional[dict] = None,
    ) -> None:
        self.embedder = embedder
        self.encoder = encoder
        self.predictor = predictor
        self.target_encoder = target_encoder
        self.latest_path = latest_path
        self.best_path = best_path
        self.save_path_tmpl = save_path_tmpl
        self.checkpoint_freq = int(checkpoint_freq)
        self.best_loss = float("inf")
        self.optimizer = optimizer
        self.scaler = scaler
        self.scheduler = scheduler
        self.wd_scheduler = wd_scheduler
        self.momentum_scheduler = momentum_scheduler
        self.config = copy.deepcopy(config or {})
        self.metadata = copy.deepcopy(metadata or {})

    def state_dict(self, *, epoch: int, avg_loss: float, optimizer_step: int) -> dict:
        output = {
            "embedder": self.embedder.state_dict(),
            "encoder": self.encoder.state_dict(),
            "predictor": self.predictor.state_dict(),
            "target_encoder": self.target_encoder.state_dict(),
            "epoch": int(epoch),
            "loss": float(avg_loss),
            "optimizer_step": int(optimizer_step),
            "best_loss": float(self.best_loss),
            "config": copy.deepcopy(self.config),
            "metadata": copy.deepcopy(self.metadata),
        }
        if self.optimizer is not None:
            output["optimizer"] = self.optimizer.state_dict()
        if self.scaler is not None:
            output["scaler"] = self.scaler.state_dict()
        if self.scheduler is not None:
            output["scheduler_step"] = int(getattr(self.scheduler, "_step", 0))
        if self.wd_scheduler is not None:
            output["wd_scheduler_step"] = int(getattr(self.wd_scheduler, "_step", 0))
        if self.momentum_scheduler is not None:
            output["momentum_scheduler_step"] = int(getattr(self.momentum_scheduler, "step_index", 0))
        return output

    def save(self, *, epoch: int, avg_loss: float, optimizer_step: int) -> None:
        is_best = avg_loss < self.best_loss
        if is_best:
            self.best_loss = float(avg_loss)
        sd = self.state_dict(epoch=epoch, avg_loss=avg_loss, optimizer_step=optimizer_step)
        torch.save(sd, self.latest_path)

        if is_best:
            torch.save(sd, self.best_path)
            logger.info(
                "New best model saved with loss %.6f at epoch %d",
                self.best_loss,
                epoch + 1,
            )

        if self.checkpoint_freq > 0 and (epoch + 1) % self.checkpoint_freq == 0:
            torch.save(sd, self.save_path_tmpl.format(epoch=f"{epoch + 1}"))


def build_target_encoder(encoder: torch.nn.Module) -> torch.nn.Module:
    """构建用于计算目标的动量编码器 (EMA Target)。"""
    target = copy.deepcopy(encoder)
    for p in target.parameters():
        p.requires_grad = False
    return target


@torch.no_grad()
def ema_update(online: torch.nn.Module, target: torch.nn.Module, m: float) -> None:
    """Exponential Moving Average update."""
    for param_q, param_k in zip(online.parameters(), target.parameters()):
        param_k.data.mul_(m).add_((1.0 - m) * param_q.detach().data)


def forward_target(
        *,
        target_encoder: torch.nn.Module,
        x: torch.Tensor,
        mask: torch.Tensor,
        tgt_indices: torch.Tensor,
        num_tgt_blk: int,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
    """
    使用冻结的 Target Encoder 编码全序列，并提取目标 Block 的特征。
    """
    with torch.no_grad():
        # Target Encoder (Teacher) 看到的是完整的 mask 信息
        all_rep = target_encoder(x, mask=mask)

        # 复制以匹配多目标预测 (Multi-Target Block)
        all_rep = all_rep.repeat_interleave(num_tgt_blk, dim=0)

        # 生成采样 Mask (排除无效区域)
        sampling_mask = generate_sampling_mask(tgt_indices)
        if sampling_mask.sum() == 0:
            return None, None, sampling_mask

        # 筛选有效数据
        all_rep = all_rep[sampling_mask]
        tgt_indices_filter = tgt_indices[sampling_mask]

        # Gather targets
        tgt_indices_ = tgt_indices_filter.unsqueeze(-1).expand(-1, -1, all_rep.size(-1))
        tgt_rep = torch.gather(all_rep, 1, tgt_indices_.to(all_rep.device))

    return tgt_rep, tgt_indices_, sampling_mask


def forward_context(
        *,
        encoder: torch.nn.Module,
        x: torch.Tensor,
        ctx_indices: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    编码 Context 分支。
    适配逻辑：如果 Encoder 不支持直接传入 indices (如新版 TransformerEncoder)，
    则先 gather 输入 tensor，再进行 forward。
    """
    # 准备 gather 用的索引
    ctx_indices_ = ctx_indices.unsqueeze(-1).expand(-1, -1, x.size(-1))

    # 检查 Encoder 是否原生支持稀疏/Masked forward
    if _forward_accepts_kwarg(type(encoder), "indices"):
        # 提取 Context 对应的原始特征
        ctx_rep_raw = torch.gather(x, 1, ctx_indices_.to(x.device))
        ctx_rep = encoder(ctx_rep_raw, indices=ctx_indices)
    else:
        # 新版 TransformerEncoder 逻辑：
        # 1. Gather (Input Selection)
        ctx_rep_raw = _gather_by_indices(x, ctx_indices)
        # 2. Forward (Transformer)
        # 注意：这里我们通常不需要再传 mask，因为 ctx_rep 已经是筛选过的有效 tokens
        ctx_rep = encoder(ctx_rep_raw)

    return ctx_rep, ctx_indices_


def loss_fn(pred_rep: torch.Tensor, tgt_rep: torch.Tensor) -> torch.Tensor:
    return F.smooth_l1_loss(pred_rep, tgt_rep)


def _autocast_kwargs(use_bfloat16: bool) -> dict:
    autocast_device = "cuda" if torch.cuda.is_available() else "cpu"
    return {
        "device_type": autocast_device,
        "dtype": torch.bfloat16 if use_bfloat16 else torch.float16,
        "enabled": True,
        # Always enable if calling this function, actual toggle controlled by use_bfloat16 logic outside or param
    }


def train_step(
        *,
        state: UpTrainState,
        x: torch.Tensor,  # Embedding 后的特征 (output of embedder)
        mask: torch.Tensor,  # Patch Mask
        tgt_indices: torch.Tensor,
        ctx_indices: torch.Tensor,
        predictor: torch.nn.Module,  # MaskPredictor 实例
        grad_logger_fn: Any,
        loss_scale: float = 1.0,
        begin_accumulation: bool = True,
        do_optimizer_step: bool = True,
) -> Optional[UpStepOutput]:
    """
    执行单步优化。
    x 应该是 Embedder 的输出 (Batch, Length, Dim)。
    """

    if begin_accumulation:
        state.optimizer.zero_grad(set_to_none=True)
        state.current_lr = float(state.scheduler.step())
        state.current_wd = float(state.wd_scheduler.step())

    # 混合精度上下文
    # 注意：这里为了兼容性，依然使用 float16 或 bfloat16
    amp_dtype = torch.bfloat16 if state.use_bfloat16 else torch.float16

    with torch.amp.autocast(device_type="cuda" if torch.cuda.is_available() else "cpu", dtype=amp_dtype, enabled=True):
        # 1. 计算 Target
        tgt_rep, _, sampling_mask = forward_target(
            target_encoder=state.target_encoder,
            x=x,
            mask=mask,
            tgt_indices=tgt_indices,
            num_tgt_blk=state.num_tgt_blk,
        )
        if tgt_rep is None:
            return None

        # 2. 计算 Context
        ctx_rep, _ = forward_context(encoder=state.encoder, x=x, ctx_indices=ctx_indices)

        # 3. Predictor 前向
        pred_rep = predictor(
            ctx_emb=ctx_rep,
            tgt_shape=tgt_rep.shape,
            ctx_idx=ctx_indices,
            tgt_idx=tgt_indices,
            repeat_num=state.num_tgt_blk,
            valid_mask=sampling_mask,
        )

        # 4. Loss
        raw_loss = loss_fn(pred_rep, tgt_rep)
        loss = raw_loss * float(loss_scale)

    if state.scaler is not None:
        state.scaler.scale(loss).backward()
    else:
        loss.backward()

    grad_stats = None
    if do_optimizer_step:
        if state.scaler is not None:
            state.scaler.unscale_(state.optimizer)
        torch.nn.utils.clip_grad_norm_(
            list(state.embedder.parameters())
            + list(state.encoder.parameters())
            + list(state.predictor.parameters()),
            max_norm=1.0,
        )
        grad_stats = grad_logger_fn(state.encoder.named_parameters())
        if state.scaler is not None:
            state.scaler.step(state.optimizer)
            state.scaler.update()
        else:
            state.optimizer.step()
        with torch.no_grad():
            state.current_ema = float(next(state.momentum_scheduler))
            ema_update(state.encoder, state.target_encoder, state.current_ema)
        state.optimizer_step += 1

    return UpStepOutput(
        loss=float(raw_loss.item()),
        lr=state.current_lr,
        wd=state.current_wd,
        grad_stats=grad_stats,
        optimizer_stepped=bool(do_optimizer_step),
        ema=state.current_ema,
    )
