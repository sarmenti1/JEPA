# src/utils/helper.py

import copy
import logging
import sys
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import torch

# [修改点1] 确保导入的是重构后的新模型文件
from src.models.neural.model_down import DownModel
from src.models.neural.model_up import UpModel

from src.utils.schedulers import CosineWDSchedule, WarmupCosineSchedule
from src.utils.tensors import trunc_normal_

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger(__name__)


def init_model(
        device,
        model_size: str = "large",
        pred_depth: int = 4,
        pred_emb_dim: int = 96,
        patch_size: int = 10,
        input_length: int = 510,
        derivative_orders=None,
        cross_attention: bool = True,
        task_configs=None,
        **kwargs
):
    """
    初始化 UpModel 和可选的 DownModel。
    适配新版代码结构。
    """

    # 权重初始化函数 (新模型类中已有 _init_weights，但保留此逻辑用于统一控制或额外初始化)
    def _init_module(m: torch.nn.Module):
        if isinstance(m, torch.nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                torch.nn.init.zeros_(m.bias)
        elif isinstance(m, torch.nn.LayerNorm):
            torch.nn.init.zeros_(m.bias)
            torch.nn.init.ones_(m.weight)

    # 1. 初始化 UpModel
    up_model = UpModel(
        model_size=model_size,
        patch_size=patch_size,
        pred_depth=pred_depth,
        pred_emb_dim=pred_emb_dim,
        input_length=input_length,
        derivative_orders=derivative_orders,
    )
    # up_model.apply(_init_module) # 新版模型在__init__中已经调用了初始化，这里可加可不加
    up_model.to(device)

    down_model = None
    if task_configs is not None:
        # [修改点2] 获取维度的适配逻辑
        # 新版 UpModel 的维度信息存储在 encoder 属性中
        if hasattr(up_model, "embed_dim"):
            embed_dim = up_model.embed_dim
        else:
            embed_dim = up_model.encoder.dim

        # 获取 num_heads
        if hasattr(up_model, "num_heads"):
            num_heads = up_model.num_heads
        else:
            # 尝试从新版 TransformerEncoder 的第一层获取 heads 数
            try:
                num_heads = up_model.encoder.layers[0].attn.num_heads
            except AttributeError:
                # 如果获取失败（例如结构极度简化），回退默认值，通常是 6 或 12
                # 根据 model_size 猜测
                logger.warning("Could not auto-detect num_heads from UpModel, using default logic.")
                specs = {'tiny': 3, 'small': 6, 'base': 6, 'large': 12}
                num_heads = specs.get(model_size, 6)

        # 2. 初始化 DownModel
        down_model = DownModel(embed_dim, num_heads, task_configs, cross_attention=cross_attention)
        down_model.apply(_init_module)
        down_model.to(device)

    return up_model, down_model


def _iter_named_params(modules: Iterable[torch.nn.Module]):
    for module in modules:
        for n, p in module.named_parameters(recurse=True):
            if p is None or (hasattr(p, "requires_grad") and not p.requires_grad):
                continue
            yield n, p


def _build_param_groups(modules: List[torch.nn.Module]) -> List[Dict[str, Any]]:
    decay: List[torch.nn.Parameter] = []
    no_decay: List[torch.nn.Parameter] = []

    seen = set()
    for name, p in _iter_named_params(modules):
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)

        if name.endswith(".bias") or (hasattr(p, "shape") and len(p.shape) == 1) or ("bias" in name):
            no_decay.append(p)
        else:
            decay.append(p)

    return [
        {"params": decay},
        {"params": no_decay, "WD_exclude": True, "weight_decay": 0.0},
    ]


def init_opt(
        module_list: List[torch.nn.Module],
        iterations_per_epoch: int,
        start_lr: float,
        ref_lr: float,
        warmup: float,
        num_epochs: int,
        wd: float = 1e-6,
        final_wd: float = 1e-6,
        final_lr: float = 0.0,
        use_bfloat16: bool = False,
        ipe_scale: float = 1.25,
):
    param_groups = _build_param_groups(module_list)

    logger.info("Using AdamW")
    optimizer = torch.optim.AdamW(param_groups)

    total_steps = int(ipe_scale * num_epochs * iterations_per_epoch)
    warmup_steps = int(warmup * iterations_per_epoch)

    scheduler = WarmupCosineSchedule(
        optimizer,
        warmup_steps=warmup_steps,
        start_lr=start_lr,
        ref_lr=ref_lr,
        final_lr=final_lr,
        T_max=total_steps,
    )
    wd_scheduler = CosineWDSchedule(
        optimizer,
        ref_wd=wd,
        final_wd=final_wd,
        T_max=total_steps,
    )

    scaler = None
    if use_bfloat16:
        # 兼容不同 PyTorch 版本的 AMP 写法
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            scaler = torch.amp.GradScaler("cuda")
        else:
            scaler = torch.cuda.amp.GradScaler()

    return optimizer, scaler, scheduler, wd_scheduler


def _torch_load_compat(path: str):
    try:
        return torch.load(path, map_location=torch.device("cpu"), weights_only=True)
    except TypeError:
        return torch.load(path, map_location=torch.device("cpu"))


def load_checkpoint(
        up_path: Optional[str] = None,
        up_model: Optional[torch.nn.Module] = None,
        down_path: Optional[Union[str, Dict[str, str]]] = None,
        down_model: Optional[torch.nn.Module] = None,
):
    """
    加载权重。
    假设 Upstream 权重是由新版代码训练的（Keys 已匹配）。
    假设 Downstream 模型使用 self.heads (ModuleDict)。
    """

    # --- 1. 加载 Upstream ---
    if up_path is not None and up_model is not None:
        checkpoint = _torch_load_compat(up_path)
        model_patch = int(getattr(getattr(up_model, "embedder", None), "patch_size", 0) or 0)
        metadata = checkpoint.get("metadata", {}) if isinstance(checkpoint, dict) else {}
        saved_patch = metadata.get("patch_size") if isinstance(metadata, dict) else None
        if saved_patch is not None and model_patch and int(saved_patch) != model_patch:
            raise RuntimeError(
                f"Checkpoint patch_size={saved_patch} is incompatible with model patch_size={model_patch}. "
                "Patch-30 JEPA checkpoints cannot initialize corrected Patch-10 JEPA."
            )

        # 尝试整模型加载
        if isinstance(checkpoint, dict) and "up_model" in checkpoint:
            msg = up_model.load_state_dict(checkpoint["up_model"])
            logger.info(f"loaded up_model with msg: {msg}")
        else:
            # 分模块加载 (train_up.py 的默认保存方式)
            encoder = getattr(up_model, "encoder", None)
            embedder = getattr(up_model, "embedder", None)
            predictor = getattr(up_model, "predictor", None)

            # 加载 Embedder
            if embedder is not None and isinstance(checkpoint, dict) and "embedder" in checkpoint:
                try:
                    msg = embedder.load_state_dict(checkpoint["embedder"], strict=True)
                except RuntimeError as exc:
                    if "size mismatch" in str(exc) and model_patch == 10:
                        raise RuntimeError(
                            "Incompatible upstream embedder checkpoint. The corrected Patch-10 model "
                            "requires a newly pretrained Patch-10 checkpoint; Patch-30 weights are rejected."
                        ) from exc
                    raise
                logger.info(f"loaded embedder with msg: {msg}")

            # 加载 Encoder
            if encoder is not None and isinstance(checkpoint, dict) and "encoder" in checkpoint:
                msg = encoder.load_state_dict(checkpoint["encoder"], strict=True)
                logger.info(f"loaded encoder with msg: {msg}")

            # 加载 Target Encoder (通常用于断点续训，推理时不需要)
            if encoder is not None and isinstance(checkpoint, dict) and "target_encoder" in checkpoint:
                # 如果 UpModel 没显式暴露 target_encoder 属性，这里可以跳过，
                # 或者如果它是 helper 外部维护的对象。
                pass

            # 加载 Predictor (仅用于预训练恢复，下游任务通常不需要)
            if predictor is not None and isinstance(checkpoint, dict) and "predictor" in checkpoint:
                try:
                    msg = predictor.load_state_dict(checkpoint["predictor"], strict=False)
                    logger.info(f"loaded predictor (non-strict) with msg: {msg}")
                except RuntimeError as e:
                    logger.warning(f"Predictor partial load, mismatch ignored: {e}")

    # --- 2. 加载 Downstream ---
    if down_path is not None and down_model is not None:
        if not isinstance(down_path, dict):
            # 路径是字符串 -> 单一文件
            checkpoint = _torch_load_compat(down_path)
            if not (isinstance(checkpoint, dict) and "down_model" in checkpoint):
                raise KeyError("down checkpoint must contain key 'down_model'")
            if up_model is not None and "up_model" in checkpoint:
                msg_up = up_model.load_state_dict(checkpoint["up_model"], strict=False)
                logger.info(f"loaded fine-tuned up_model from down checkpoint with msg: {msg_up}")
            msg = down_model.load_state_dict(checkpoint["down_model"], strict=False)
            logger.info(f"loaded down_model with msg: {msg}")
        else:
            # 路径是字典 {trait: path} -> 针对每个任务分别加载
            for trait, trait_ckpt in down_path.items():
                checkpoint = _torch_load_compat(trait_ckpt)
                if not (isinstance(checkpoint, dict) and "down_model" in checkpoint):
                    raise KeyError(f"down checkpoint for trait '{trait}' must contain key 'down_model'")
                if up_model is not None and "up_model" in checkpoint:
                    msg_up = up_model.load_state_dict(checkpoint["up_model"], strict=False)
                    logger.info(f"loaded fine-tuned up_model from trait checkpoint '{trait}' with msg: {msg_up}")

                pretrained = checkpoint["down_model"]

                # [修改点3] DownModel 结构适配：tasks_modules -> heads
                # 新版 model_down 使用 self.heads = ModuleDict(...)
                # 所以前缀应该是 "heads.{trait}."

                prefix_new = f"heads.{trait}."
                prefix_old = f"tasks_modules.{trait}."  # 兼容旧权重

                # 尝试匹配新前缀
                filtered = {
                    k[len(prefix_new):]: v
                    for k, v in pretrained.items()
                    if isinstance(k, str) and k.startswith(prefix_new)
                }

                target_module_container = getattr(down_model, "heads", None)
                if target_module_container is None:
                    # 兼容旧版属性名
                    target_module_container = getattr(down_model, "tasks_modules", None)

                if not filtered:
                    # 如果找不到新前缀，尝试旧前缀 (用于加载旧版 train_down 跑出来的权重)
                    filtered = {
                        k[len(prefix_old):]: v
                        for k, v in pretrained.items()
                        if isinstance(k, str) and k.startswith(prefix_old)
                    }

                if not filtered:
                    logger.warning(
                        f"[load_checkpoint] No keys with prefix '{prefix_new}' or '{prefix_old}' found for trait '{trait}'. "
                        f"Assuming this is a single-trait checkpoint, loading full state_dict into module."
                    )
                    # 直接加载
                    msg = target_module_container[trait].load_state_dict(pretrained, strict=False)
                else:
                    # 加载过滤后的子集
                    msg = target_module_container[trait].load_state_dict(filtered, strict=False)

                logger.info(f"loaded down_model for {trait} with msg: {msg}")

    return up_model, down_model
