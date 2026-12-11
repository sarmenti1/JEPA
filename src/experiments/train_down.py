import sys
import os
import argparse
import copy
from dataclasses import dataclass
from pathlib import Path
import logging
import yaml

# 添加项目根目录到 Python 路径
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import torch

from src.models.neural.model_down import DownModel
from src.models.neural.model_up import UpModel
from src.data.splits import split_tag

from src.utils.helper import init_opt, load_checkpoint
from src.utils.logging import gpu_timer, CSVLogger, AverageMeter
from src.data import create_dataset_down

current_dir = Path(__file__).resolve().parent
project_root = current_dir.parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


def setup_args():
    parser = argparse.ArgumentParser(
        "S-JEPA Downstream Training (train_down.py)",
        description="Script for fine-tuning or linear probing S-JEPA features on downstream tasks.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # --- Configuration File ---
    parser.add_argument("--config_file", default=str(project_root / "src" / "configs" / "train.yaml"), type=str)

    # --- Meta Parameters ---
    g_meta = parser.add_argument_group("Meta Parameters")
    g_meta.add_argument("--seed", type=int, default=None)
    g_meta.add_argument("--use_bfloat16", action=argparse.BooleanOptionalAction, default=None)
    g_meta.add_argument("--model_size", type=str, default="large", choices=["tiny", "small", "base", "large"])
    g_meta.add_argument("--patch_size", type=int, default=None)
    g_meta.add_argument("--up_checkpoint_path", type=str, default=None)
    g_meta.add_argument("--cache_feature", action=argparse.BooleanOptionalAction, default=None)

    # --- Data Parameters ---
    g_data = parser.add_argument_group("Data Parameters")
    g_data.add_argument("--batch_size", type=int, default=None)
    g_data.add_argument("--num_workers", type=int, default=None)
    g_data.add_argument("--pin_memory", action=argparse.BooleanOptionalAction, default=None)
    g_data.add_argument("--trait_name", type=str, default=None)
    g_data.add_argument("--proportion", type=int, default=None)
    g_data.add_argument("--fold_idx", type=int)
    g_data.add_argument("--n_splits", type=int, default=5)
    g_data.add_argument("--use_group_kfold", action=argparse.BooleanOptionalAction, default=None)
    g_data.add_argument("--repeats_per_group", type=int, default=None)
    g_data.add_argument("--spec_path", type=str, default=None)
    g_data.add_argument("--trait_path", type=str, default=None)

    # --- Optimization Parameters ---
    g_opt = parser.add_argument_group("Optimization Parameters")
    g_opt.add_argument("--epochs", type=int, default=None)
    g_opt.add_argument("--lr", type=float, default=0.0001)
    g_opt.add_argument("--wd", type=float, default=0.02)
    g_opt.add_argument("--start_lr", type=float, default=0.00002)
    g_opt.add_argument("--final_lr", type=float, default=1.0e-06)
    g_opt.add_argument("--final_wd", type=float, default=0.4)
    g_opt.add_argument("--warmup_epochs", type=int, default=10)
    g_opt.add_argument("--ipe_scale", type=float, default=1.0)

    # --- Logging Parameters ---
    g_log = parser.add_argument_group("Logging Parameters")
    g_log.add_argument("--log_freq", type=int, default=1)
    g_log.add_argument("--checkpoint_freq", type=int, default=500)

    # --- Teacher / Distillation ---

    # --- Robust Field-Water Training ---
    g_robust = parser.add_argument_group("Robust Field-Water Training")
    g_robust.add_argument("--robust", action=argparse.BooleanOptionalAction, default=None)
    g_robust.add_argument("--input_preprocess", type=str, default=None, choices=["raw", "snv", "center_l2"])
    g_robust.add_argument("--target_transform", type=str, default=None, choices=["legacy", "auto", "raw", "sqrt", "log1p"])
    g_robust.add_argument("--weight_mode", type=str, default=None, choices=["none", "tail", "stratified"])
    g_robust.add_argument("--robust_loss", type=str, default=None, choices=["mse", "smooth_l1", "huber"])
    g_robust.add_argument("--huber_beta", type=float, default=None)
    g_robust.add_argument("--tail_power", type=float, default=None)
    g_robust.add_argument("--weight_cap", type=float, default=None)
    g_robust.add_argument("--n_bins", type=int, default=None)

    cli_params = parser.parse_args()

    try:
        with open(cli_params.config_file, "r") as y_file:
            args_from_yaml = yaml.load(y_file, Loader=yaml.FullLoader) or {}
    except FileNotFoundError:
        args_from_yaml = {}

    final_args = copy.deepcopy(args_from_yaml)
    final_args.setdefault("meta", {})
    final_args.setdefault("data", {})
    final_args.setdefault("optimization", {})
    final_args.setdefault("logging", {})
    final_args.setdefault("robust", {})

    def _set_if_not_none(dst: dict, key: str, value):
        if value is not None: dst[key] = value

    _set_if_not_none(final_args["meta"], "seed", cli_params.seed)
    _set_if_not_none(final_args["meta"], "use_bfloat16", cli_params.use_bfloat16)
    _set_if_not_none(final_args["meta"], "model_size", cli_params.model_size)
    _set_if_not_none(final_args["meta"], "patch_size", cli_params.patch_size)
    if cli_params.up_checkpoint_path is not None:
        final_args["meta"]["up_checkpoint"] = cli_params.up_checkpoint_path
    _set_if_not_none(final_args["meta"], "cache_feature", cli_params.cache_feature)

    _set_if_not_none(final_args["data"], "batch_size", cli_params.batch_size)
    _set_if_not_none(final_args["data"], "num_workers", cli_params.num_workers)
    _set_if_not_none(final_args["data"], "pin_mem", cli_params.pin_memory)
    _set_if_not_none(final_args["data"], "trait_name", cli_params.trait_name)
    _set_if_not_none(final_args["data"], "proportion", cli_params.proportion)
    _set_if_not_none(final_args["data"], "fold_idx", cli_params.fold_idx)
    _set_if_not_none(final_args["data"], "n_splits", cli_params.n_splits)
    _set_if_not_none(final_args["data"], "use_group_kfold", cli_params.use_group_kfold)
    _set_if_not_none(final_args["data"], "repeats_per_group", cli_params.repeats_per_group)
    _set_if_not_none(final_args["data"], "spec_path", cli_params.spec_path)
    _set_if_not_none(final_args["data"], "trait_path", cli_params.trait_path)

    if cli_params.epochs is not None: final_args["optimization"]["epochs_down"] = cli_params.epochs
    _set_if_not_none(final_args["optimization"], "lr", cli_params.lr)
    _set_if_not_none(final_args["optimization"], "weight_decay", cli_params.wd)
    _set_if_not_none(final_args["optimization"], "start_lr", cli_params.start_lr)
    _set_if_not_none(final_args["optimization"], "final_lr", cli_params.final_lr)
    _set_if_not_none(final_args["optimization"], "final_weight_decay", cli_params.final_wd)
    if cli_params.warmup_epochs is not None: final_args["optimization"]["warmup_epochs"] = cli_params.warmup_epochs
    _set_if_not_none(final_args["optimization"], "ipe_scale", cli_params.ipe_scale)

    _set_if_not_none(final_args["logging"], "log_freq", cli_params.log_freq)
    _set_if_not_none(final_args["logging"], "checkpoint_freq", cli_params.checkpoint_freq)


    _set_if_not_none(final_args["robust"], "enabled", cli_params.robust)
    _set_if_not_none(final_args["robust"], "input_preprocess", cli_params.input_preprocess)
    _set_if_not_none(final_args["robust"], "target_transform", cli_params.target_transform)
    _set_if_not_none(final_args["robust"], "weight_mode", cli_params.weight_mode)
    _set_if_not_none(final_args["robust"], "loss", cli_params.robust_loss)
    _set_if_not_none(final_args["robust"], "huber_beta", cli_params.huber_beta)
    _set_if_not_none(final_args["robust"], "tail_power", cli_params.tail_power)
    _set_if_not_none(final_args["robust"], "weight_cap", cli_params.weight_cap)
    _set_if_not_none(final_args["robust"], "n_bins", cli_params.n_bins)

    return final_args


@dataclass
class _RunPaths:
    folder: Path
    log_file: str
    save_path_tpl: str
    latest_path: str
    best_path: str
    dump_yaml: str
    up_ckpt_path: Path


class _IterLogger:
    def __init__(self, csv_logger: CSVLogger, log_freq: int, logger: logging.Logger):
        self.csv_logger = csv_logger
        self.log_freq = max(int(log_freq), 1)
        self.logger = logger
        self.loss_meter = AverageMeter()
        self.time_meter = AverageMeter()

    def __call__(self, stats: dict):
        self.loss_meter.update(stats["loss"])
        self.time_meter.update(stats["time_ms"])
        self.csv_logger.log(stats["epoch"] - 1, stats["itr"], stats["loss"], stats["time_ms"])

        if (stats["itr"] % self.log_freq) == 0:
            mem = 0.0
            if torch.cuda.is_available():
                mem = torch.cuda.max_memory_allocated() / 1024.0 ** 2
            self.logger.info(
                "[%d, %5d] loss: %.6f [wd: %.2e] [lr: %.2e] [mem: %.2e] (%.1f ms)"
                % (stats["epoch"], stats["itr"], self.loss_meter.avg, stats["wd"], stats["lr"], mem,
                   self.time_meter.avg)
            )


def _resolve_paths(args: dict) -> _RunPaths:
    model_size = args["meta"]["model_size"]
    output_tag = str(args["meta"].get("output_tag", model_size))
    trait_name = args["data"]["trait_name"]
    fold_idx = int(args["data"]["fold_idx"])
    proportion = args["data"]["proportion"]
    up_checkpoint = args["meta"]["up_checkpoint"]
    split_id = split_tag(args, fold_idx)

    robust_enabled = bool((args.get("robust", {}) or {}).get("enabled", False))
    robust_prefix = "Robust_" if robust_enabled else ""
    tag = f"{output_tag}_{robust_prefix}{trait_name}_{split_id}_ppt{proportion}"
    log_root = Path((args.get("logging", {}) or {}).get("log_root") or project_root / "log")
    folder = log_root / "log_down"
    log_root.mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True, exist_ok=True)

    base_up_dir = log_root / "log_up"

    up_ckpt_path = base_up_dir / up_checkpoint

    if not up_ckpt_path.exists():
        alt_path = base_up_dir / model_size / "best.pth.tar"

        alt_path_latest = base_up_dir / model_size / "latest.pth.tar"

        if alt_path.exists():
            print(f"WARNING: Specified checkpoint '{up_ckpt_path}' not found.")
            print(f"INFO: Auto-detected correct checkpoint at: '{alt_path}'")
            up_ckpt_path = alt_path
        elif alt_path_latest.exists():
            print(f"WARNING: Specified checkpoint '{up_ckpt_path}' not found.")
            print(f"INFO: Auto-detected correct checkpoint at: '{alt_path_latest}'")
            up_ckpt_path = alt_path_latest
        else:
            # 如果都不存在，打印调试信息帮助定位
            print(f"ERROR: Could not find checkpoint.")
            print(f"  - Searched: {up_ckpt_path}")
            print(f"  - Searched: {alt_path}")
            print(f"  - Searched: {alt_path_latest}")

    return _RunPaths(
        folder=folder,
        log_file=str(folder / f"{tag}.csv"),
        save_path_tpl=str(folder / f"{tag}-ep{{epoch}}.pth.tar"),
        latest_path=str(folder / f"{tag}-latest.pth.tar"),
        best_path=str(folder / f"{tag}-best.pth.tar"),
        dump_yaml=str(folder / f"params_{tag}.yaml"),
        up_ckpt_path=up_ckpt_path,
    )

def _set_global_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True


def _pick_robust_value(cfg: dict, key: str, trait_name: str, default):
    by_trait = cfg.get(f"{key}_by_trait", {}) or {}
    if isinstance(by_trait, dict) and trait_name in by_trait:
        return by_trait[trait_name]
    return cfg.get(key, default)


def _resolve_robust_cfg(args: dict, trait_name: str) -> dict:
    cfg = args.get("robust", {}) or {}
    enabled = bool(cfg.get("enabled", False))
    target_transform = str(_pick_robust_value(cfg, "target_transform", trait_name, "legacy"))
    if target_transform == "auto":
        target_transform = "raw" if trait_name == "Turb" else "sqrt"
    input_preprocess = str(_pick_robust_value(cfg, "input_preprocess", trait_name, "raw"))
    weight_mode = str(_pick_robust_value(cfg, "weight_mode", trait_name, "none"))

    if not enabled:
        return {
            "enabled": False,
            "input_preprocess": "raw",
            "target_transform": "legacy",
            "weight_mode": "none",
            "loss": "mse",
            "huber_beta": 0.5,
            "tail_power": 2.0,
            "weight_cap": 3.0,
            "n_bins": 5,
        }

    return {
        "enabled": True,
        "input_preprocess": input_preprocess,
        "target_transform": target_transform,
        "weight_mode": weight_mode,
        "loss": str(cfg.get("loss", "smooth_l1")),
        "huber_beta": float(cfg.get("huber_beta", 0.5)),
        "tail_power": float(cfg.get("tail_power", 2.0)),
        "weight_cap": float(cfg.get("weight_cap", 3.0)),
        "n_bins": int(cfg.get("n_bins", 5)),
    }


def _select_device() -> torch.device:
    if not torch.cuda.is_available(): return torch.device("cpu")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    return device


def main(args: dict):
    logging.basicConfig(stream=sys.stdout, level=logging.INFO)
    logger = logging.getLogger()

    # ---- unpack config ----
    seed = int(args["meta"]["seed"])
    use_bfloat16 = bool(args["meta"]["use_bfloat16"])
    model_size = args["meta"]["model_size"]
    patch_size = int(args["meta"]["patch_size"])
    up_checkpoint = args["meta"]["up_checkpoint"]
    freeze_upstream = bool(args["meta"].get("freeze_upstream", True))
    cache_feature = bool(args["meta"]["cache_feature"])
    if not freeze_upstream:
        cache_feature = False
        logger.info(">>> full upstream fine-tuning enabled; forcing cache_feature=false")
    preprocessing_cfg = args.get("preprocessing", {}) or {}
    input_length = int(preprocessing_cfg.get("padded_length", 510))

    batch_size = int(args["data"]["batch_size"])
    num_workers = int(args["data"]["num_workers"])
    pin_mem = bool(args["data"]["pin_mem"])
    trait_name = args["data"]["trait_name"]
    proportion = args["data"]["proportion"]
    fold_idx = int(args["data"]["fold_idx"])
    n_splits = int(args["data"]["n_splits"])
    use_group_kfold = bool(args["data"].get("use_group_kfold", False))
    repeats_per_group = int(args["data"].get("repeats_per_group", 5))
    spec_path = args["data"].get("spec_path", "spec_demo.csv")
    trait_path = args["data"].get("trait_path", "trait_demo.csv")
    validation_cfg = args["data"].get("validation", {}) or {}
    domain_cfg = args["data"].get("domain_generalization", {}) or {}

    ipe_scale = float(args["optimization"]["ipe_scale"])
    warmup_epochs = int(args["optimization"].get("downstream_warmup_epochs", args["optimization"].get("warmup_epochs", 10)))
    start_lr = float(args["optimization"].get("downstream_start_lr", args["optimization"]["start_lr"]))
    lr = float(args["optimization"].get("downstream_lr", args["optimization"]["lr"]))
    final_lr = float(args["optimization"].get("downstream_final_lr", args["optimization"]["final_lr"]))
    wd = float(args["optimization"].get("downstream_weight_decay", args["optimization"]["weight_decay"]))
    final_wd = float(args["optimization"].get("downstream_final_weight_decay", args["optimization"]["final_weight_decay"]))
    num_epochs = int(args["optimization"]["epochs_down"])

    log_freq = int(args["logging"]["log_freq"])
    checkpoint_freq = int(args["logging"]["checkpoint_freq"])

    robust_cfg = _resolve_robust_cfg(args, trait_name)
    logger.info(f">>> robust downstream config: {robust_cfg}")

    # ---- runtime init ----
    device = _select_device()
    _set_global_seed(seed)
    paths = _resolve_paths(args)
    with open(paths.dump_yaml, "w") as f:
        yaml.dump(args, f)
    csv_logger = CSVLogger(paths.log_file, ("%d", "epoch"), ("%d", "itr"), ("%.6f", "loss"), ("%.3f", "time (ms)"))

    # ---- build upstream model (手动实例化) ----
    logger.info(f">>> loading up_checkpoint from: {paths.up_ckpt_path}")
    # 不使用 init_model，直接用新的 UpModel
    up_model = UpModel(
        model_size=model_size,
        patch_size=patch_size,
        input_length=input_length,
        derivative_orders=(args.get("ablation", {}) or {}).get("derivative_orders"),
    )
    up_model.to(device)

    up_model, _ = load_checkpoint(paths.up_ckpt_path, up_model)
    up_model.predictor.eval()
    for p in up_model.predictor.parameters():
        p.requires_grad = False
    if freeze_upstream:
        up_model.eval()
        for p in up_model.embedder.parameters():
            p.requires_grad = False
        for p in up_model.encoder.parameters():
            p.requires_grad = False
    else:
        up_model.train()

    # ---- build dataloaders ----
    up_model_for_cache = up_model if cache_feature else None

    dataset, train_loader, _test_loader = create_dataset_down(
        trait_name=trait_name,
        up_model=up_model_for_cache,
        return_uid=False,
        return_sample_weight=robust_cfg["weight_mode"] != "none",
        norm_scaler=None,
        batch_size=batch_size,
        proportion=proportion,
        fold_idx=fold_idx,
        n_splits=n_splits,
        use_group_kfold=use_group_kfold,
        repeats_per_group=repeats_per_group,
        random_state=seed,
        pin_mem=pin_mem,
        num_workers=num_workers,
        spec_path=spec_path,
        trait_path=trait_path,
        validation=validation_cfg,
        domain_generalization=domain_cfg,
        input_preprocess=robust_cfg["input_preprocess"],
        target_transform=robust_cfg["target_transform"],
        sample_weight_mode=robust_cfg["weight_mode"],
        tail_power=robust_cfg["tail_power"],
        weight_cap=robust_cfg["weight_cap"],
        n_bins=robust_cfg["n_bins"],
        jepa_preprocessing=preprocessing_cfg,
    )
    norm_scaler = getattr(dataset, "norm_scaler", None)

    # ---- downstream head (手动实例化) ----
    task_configs = [{"name": trait_name, "norm_scaler": norm_scaler}]

    # 从 up_model 中获取维度参数
    embed_dim = up_model.encoder.dim
    num_heads = up_model.encoder.pos_encoder.embedding.shape[-1] // 64  # 这里的head数其实可以自定义，或者沿用encoder的head配置
    try:
        num_heads = up_model.encoder.layers[0].attn.num_heads
    except:
        num_heads = 6  # fallback

    down_model = DownModel(embed_dim=embed_dim, num_heads=num_heads, task_configs=task_configs,
                           cross_attention=(args.get("ablation", {}) or {}).get("cross_attention", True))
    down_model.to(device)

    # ---- optimizer/schedulers ----
    ipe = len(train_loader)
    warmup = float(warmup_epochs) / float(max(num_epochs, 1))
    modules_to_opt = [down_model] if freeze_upstream else [up_model.embedder, up_model.encoder, down_model]
    optimizer, scaler, scheduler, wd_scheduler = init_opt(
        module_list=modules_to_opt,
        iterations_per_epoch=ipe,
        start_lr=start_lr,
        ref_lr=lr,
        warmup=warmup,
        num_epochs=num_epochs,
        wd=wd,
        final_wd=final_wd,
        final_lr=final_lr,
        use_bfloat16=use_bfloat16,
        ipe_scale=ipe_scale,
    )

    # ---- training engine ----
    from src.engines.down_engine import DownTrainState, DownCheckpointer, train_one_epoch

    checkpointer = DownCheckpointer(
        latest_path=paths.latest_path,
        best_path=paths.best_path,
        up_model=None if freeze_upstream else up_model,
    )

    state = DownTrainState(
        up_model=up_model,
        down_model=down_model,
        optimizer=optimizer,
        scaler=scaler,
        scheduler=scheduler,
        wd_scheduler=wd_scheduler,
        device=device,
        use_bfloat16=use_bfloat16,
        cache_feature=cache_feature,
        train_upstream=not freeze_upstream,
        supervised_loss=robust_cfg["loss"],
        huber_beta=robust_cfg["huber_beta"],
    )

    iter_logger = _IterLogger(csv_logger=csv_logger, log_freq=log_freq, logger=logger)

    for epoch in range(0, num_epochs):
        logger.info(f"Epoch {epoch + 1}")
        iter_logger.loss_meter = AverageMeter()
        iter_logger.time_meter = AverageMeter()

        avg_loss = train_one_epoch(
            state=state,
            train_loader=train_loader,
            epoch=epoch,
            trait_name=trait_name,
            log_freq=log_freq,
            log_cb=iter_logger,
            gpu_timer=gpu_timer,
        )

        logger.info("avg. loss %.6f" % avg_loss)
        checkpointer.save(down_model, avg_loss)

        if (epoch + 1) % checkpoint_freq == 0:
            save_dict = {"down_model": down_model.state_dict()}
            torch.save(save_dict, paths.save_path_tpl.format(epoch=f"{epoch + 1}"))


if __name__ == "__main__":
    args = setup_args()
    main(args)
