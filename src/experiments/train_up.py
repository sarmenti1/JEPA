import sys
import os
import argparse
from pathlib import Path
import copy
import logging
import yaml
import math
import json
import hashlib
import time
import csv
from pprint import pprint

import numpy as np
import torch
import torch.multiprocessing as mp

current_dir = Path(__file__).resolve().parent
project_root = current_dir.parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.utils.helper import load_checkpoint, init_model, init_opt
from src.data import create_dataset_up
from src.utils.logging import (
    gpu_timer,
    grad_logger,
    CSVLogger,
    AverageMeter,
)
from src.utils.sampling import sample, audit_strict_sampling
from src.models.neural.spectral_preprocess import JEPASpectralPreprocessConfig
from src.diagnostics.jepa_diagnostics import diagnose_jepa_batch
from src.engines.up_engine import (
    UpTrainState,
    UpCheckpointer,
    build_target_encoder,
    train_step as engine_train_step,
)


def _safe_set_start_method():
    try:
        mp.set_start_method("spawn")
    except RuntimeError:
        pass


def _seed_everything(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _read_yaml(path: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.load(f, Loader=yaml.FullLoader)
        if cfg is None:
            cfg = {}
        print(f"INFO: Loaded base configuration from: {path}")
        return cfg
    except FileNotFoundError:
        print(f"WARNING: Configuration file {path} not found. Using command-line defaults or script defaults.")
        return {}


def _ensure_sections(cfg: dict) -> dict:
    cfg = {} if cfg is None else dict(cfg)
    cfg.setdefault("meta", {})
    cfg.setdefault("data", {})
    cfg.setdefault("mask", {})
    cfg.setdefault("optimization", {})
    cfg.setdefault("logging", {})
    return cfg


def _apply_overrides(cfg: dict, cli: argparse.Namespace) -> dict:
    cfg = _ensure_sections(cfg)
    # Meta
    if cli.seed is not None:
        cfg["meta"]["seed"] = cli.seed
    if cli.use_bfloat16 is not None:
        cfg["meta"]["use_bfloat16"] = cli.use_bfloat16
    if cli.model_size is not None:
        cfg["meta"]["model_size"] = cli.model_size
    if cli.patch_size is not None:
        cfg["meta"]["patch_size"] = cli.patch_size
    if cli.pred_depth is not None:
        cfg["meta"]["pred_depth"] = cli.pred_depth
    if cli.pred_emb_dim is not None:
        cfg["meta"]["pred_emb_dim"] = cli.pred_emb_dim

    if cli.up_checkpoint_path is not None:
        cfg["meta"]["load_up_checkpoint"] = True
        cfg["meta"]["up_checkpoint"] = cli.up_checkpoint_path
    if cli.load_optimizer_state is not None:
        cfg["meta"]["load_opt_up"] = cli.load_optimizer_state

    # Data
    if cli.batch_size is not None:
        cfg["data"]["batch_size"] = cli.batch_size
    if cli.pin_memory is not None:
        cfg["data"]["pin_mem"] = cli.pin_memory
    if cli.num_workers is not None:
        cfg["data"]["num_workers"] = cli.num_workers
    if cli.spec_path is not None:
        cfg["data"]["spec_path"] = cli.spec_path

    # Mask
    if cli.num_tgt_blk is not None:
        cfg["mask"]["num_tgt_blk"] = cli.num_tgt_blk
    if cli.tgt_p_len is not None:
        cfg["mask"]["tgt_p_len"] = cli.tgt_p_len
    if cli.ctx_p_len is not None:
        cfg["mask"]["ctx_p_len"] = cli.ctx_p_len
    if cli.context_strategy is not None:
        cfg["mask"]["context_strategy"] = cli.context_strategy
    if cli.guard_size is not None:
        cfg["mask"]["guard_size"] = cli.guard_size

    # Optimization
    if cli.epochs is not None:
        cfg["optimization"]["epochs_up"] = cli.epochs
    if cli.ema is not None:
        cfg["optimization"]["ema"] = cli.ema
    if cli.ipe_scale is not None:
        cfg["optimization"]["ipe_scale"] = cli.ipe_scale
    if cli.wd is not None:
        cfg["optimization"]["weight_decay"] = cli.wd
    if cli.final_wd is not None:
        cfg["optimization"]["final_weight_decay"] = cli.final_wd
    if cli.warmup_epochs is not None:
        cfg["optimization"]["warmup"] = cli.warmup_epochs
    if cli.start_lr is not None:
        cfg["optimization"]["start_lr"] = cli.start_lr
    if cli.lr is not None:
        cfg["optimization"]["lr"] = cli.lr
    if cli.final_lr is not None:
        cfg["optimization"]["final_lr"] = cli.final_lr
    if cli.gradient_accumulation_steps is not None:
        cfg["optimization"]["gradient_accumulation_steps"] = cli.gradient_accumulation_steps

    # Logging
    if cli.log_freq is not None:
        cfg["logging"]["log_freq"] = cli.log_freq
    if cli.checkpoint_freq is not None:
        cfg["logging"]["checkpoint_freq"] = cli.checkpoint_freq

    return cfg


def setup_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- Configuration File ---
    parser.add_argument(
        "--config_file",
        default=str(project_root / "src" / "configs" / "train.yaml"),
        type=str,
        help="Path to the YAML configuration file.",
    )
    # --- Meta Parameters ---
    g_meta = parser.add_argument_group("Meta Parameters")
    g_meta.add_argument("--seed", type=int, default=None, help="Global random seed.")
    g_meta.add_argument("--use_bfloat16", action=argparse.BooleanOptionalAction, default=None)
    g_meta.add_argument("--model_size", type=str, default="large", choices=["tiny", "small", "base", "large"])
    g_meta.add_argument("--patch_size", type=int, default=None)
    g_meta.add_argument("--pred_depth", type=int, default=2)
    g_meta.add_argument("--pred_emb_dim", type=int, default=96)
    g_meta.add_argument("--up_checkpoint_path", type=str, default=None)
    g_meta.add_argument("--load_optimizer_state", action=argparse.BooleanOptionalAction, default=False)
    # --- Data Parameters ---
    g_data = parser.add_argument_group("Data Parameters")
    g_data.add_argument("--batch_size", type=int, default=None)
    g_data.add_argument("--pin_memory", action=argparse.BooleanOptionalAction, default=None)
    g_data.add_argument("--num_workers", type=int, default=None)
    g_data.add_argument("--spec_path", type=str, default=None)
    # --- Mask Parameters ---
    g_mask = parser.add_argument_group("Mask Parameters")
    g_mask.add_argument("--num_tgt_blk", type=int, default=None)
    g_mask.add_argument("--tgt_p_len", type=int, default=None)
    g_mask.add_argument("--ctx_p_len", type=int, default=None)
    g_mask.add_argument("--context_strategy", type=str, default=None)
    g_mask.add_argument("--guard_size", type=int, default=None)
    # --- Optimization Parameters ---
    g_opt = parser.add_argument_group("Optimization Parameters")
    g_opt.add_argument("--epochs", type=int, default=None)
    g_opt.add_argument("--ema", type=float, nargs=2, default=None)
    g_opt.add_argument("--ipe_scale", type=float, default=None)
    g_opt.add_argument("--wd", type=float, default=None)
    g_opt.add_argument("--final_wd", type=float, default=None)
    g_opt.add_argument("--warmup_epochs", type=float, default=None)
    g_opt.add_argument("--start_lr", type=float, default=None)
    g_opt.add_argument("--lr", type=float, default=None)
    g_opt.add_argument("--final_lr", type=float, default=None)
    g_opt.add_argument("--gradient_accumulation_steps", type=int, default=None)
    # --- Logging Parameters ---
    g_log = parser.add_argument_group("Logging Parameters")
    g_log.add_argument("--log_freq", type=int, default=None)
    g_log.add_argument("--checkpoint_freq", type=int, default=None)

    cli_params = parser.parse_args()
    base = _read_yaml(cli_params.config_file)
    final_args = _apply_overrides(copy.deepcopy(base), cli_params)
    print("--- Effective Configuration ---")
    pprint(final_args)
    return final_args


def _build_logger_and_csv(tag: str, log_freq: int, log_root=None):
    folder = Path(log_root or project_root / "log") / "log_up" / tag
    (project_root / "log").mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("train_up")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    sh = logging.StreamHandler(stream=sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(sh)

    fh = logging.FileHandler(str(folder / "log.txt"), mode="w")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(fh)

    csv_logger = CSVLogger(
        str(folder / "log.csv"),
        ("%d", "epoch"),
        ("%d", "itr"),
        ("%.6f", "loss"),
        ("%d", "time (ms)"),
        mode="w",
    )
    return logger, csv_logger, folder


class MomentumSchedule:
    def __init__(self, ema_range, ipe: int, num_epochs: int, ipe_scale: float):
        self.m0, self.m1 = float(ema_range[0]), float(ema_range[1])
        self.total = max(1, int(ipe * num_epochs * ipe_scale))
        self.step_index = 0

    def __iter__(self):
        return self

    def __next__(self):
        index = min(self.step_index, self.total)
        value = self.m0 + (self.m1 - self.m0) * (float(index) / float(self.total))
        self.step_index += 1
        return value


def _make_momentum_scheduler(ema_range, ipe: int, num_epochs: int, ipe_scale: float):
    return MomentumSchedule(ema_range, ipe=ipe, num_epochs=num_epochs, ipe_scale=ipe_scale)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_one_iter(
        *,
        train_state: UpTrainState,
        predictor,
        x: torch.Tensor,
        mask: torch.Tensor,
        tgt_indices: torch.Tensor,
        ctx_indices: torch.Tensor,
        logger: logging.Logger,
        epoch: int,
        itr: int,
        loss_scale: float,
        begin_accumulation: bool,
        do_optimizer_step: bool,
):
    out = engine_train_step(
        state=train_state,
        x=x,
        mask=mask,
        tgt_indices=tgt_indices,
        ctx_indices=ctx_indices,
        predictor=predictor,
        grad_logger_fn=grad_logger,
        loss_scale=loss_scale,
        begin_accumulation=begin_accumulation,
        do_optimizer_step=do_optimizer_step,
    )
    if out is None:
        logger.warning(f"[epoch {epoch} itr {itr}] no valid target blocks, skip update")
        return 0.0, float("nan"), float("nan"), None
    return out.loss, out.lr, out.wd, out.grad_stats


def main(args):
    _safe_set_start_method()

    # ---- meta / device
    seed = int(args["meta"]["seed"])
    use_bfloat16 = bool(args["meta"]["use_bfloat16"])
    model_size = args["meta"]["model_size"]
    patch_size = int(args["meta"]["patch_size"])
    pred_depth = int(args["meta"]["pred_depth"])
    pred_emb_dim = int(args["meta"]["pred_emb_dim"])
    preprocessing_cfg = JEPASpectralPreprocessConfig.from_mapping(args.get("preprocessing", {}))
    preprocessing_cfg.validate()
    input_length = int(preprocessing_cfg.padded_length)
    load_model = bool(args["meta"].get("load_up_checkpoint", False))
    up_path = args["meta"].get("up_checkpoint", None)

    _seed_everything(seed)

    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    # ---- data
    batch_size = int(args["data"]["batch_size"])
    pin_mem = bool(args["data"]["pin_mem"])
    num_workers = int(args["data"]["num_workers"])
    spec_path = args["data"]["spec_path"]
    trait_path = args["data"].get("trait_path")
    domain_cfg = args["data"].get("domain_generalization", {}) or {}

    # ---- mask
    num_tgt_blk = int(args["mask"]["num_tgt_blk"])
    tgt_p_len = int(args["mask"]["tgt_p_len"])
    ctx_p_len = int(args["mask"]["ctx_p_len"])
    context_strategy = str(args["mask"].get("context_strategy", "paper_available_window"))
    guard_size = int(args["mask"].get("guard_size", 0))

    # ---- optimization
    ema = args["optimization"]["ema"]
    ipe_scale = float(args["optimization"]["ipe_scale"])
    wd = float(args["optimization"].get("pretrain_weight_decay", args["optimization"]["weight_decay"]))
    final_wd = float(args["optimization"].get("pretrain_final_weight_decay", args["optimization"]["final_weight_decay"]))
    num_epochs = int(args["optimization"]["epochs_up"])
    warmup = float(args["optimization"].get("pretrain_warmup", args["optimization"]["warmup"]))
    start_lr = float(args["optimization"].get("pretrain_start_lr", args["optimization"]["start_lr"]))
    lr = float(args["optimization"].get("pretrain_lr", args["optimization"]["lr"]))
    final_lr = float(args["optimization"].get("pretrain_final_lr", args["optimization"]["final_lr"]))
    early_stop_patience = int(args["optimization"].get("early_stop_patience", 50))
    accumulation_steps = max(1, int(args["optimization"].get("gradient_accumulation_steps", 1)))

    # ---- logging
    tag = str(args["logging"].get("tag", f"{model_size}_patch{patch_size}_corrected"))
    log_freq = int(args["logging"]["log_freq"])
    checkpoint_freq = int(args["logging"]["checkpoint_freq"])

    logger, csv_logger, folder = _build_logger_and_csv(tag, log_freq, (args.get("logging", {}) or {}).get("log_root"))

    logger.info(f"device={device} seed={seed} use_bfloat16={use_bfloat16}")
    logger.info(
        "model_size=%s patch_size=%d input_length=%d num_patches=%d pred_depth=%d pred_emb_dim=%d",
        model_size,
        patch_size,
        input_length,
        input_length // patch_size,
        pred_depth,
        pred_emb_dim,
    )

    # ---- model
    up_model, _ = init_model(
        device=device,
        pred_depth=pred_depth,
        pred_emb_dim=pred_emb_dim,
        model_size=model_size,
        patch_size=patch_size,
        input_length=input_length,
        derivative_orders=(args.get("ablation", {}) or {}).get("derivative_orders"),
    )
    encoder, embedder, predictor = up_model.encoder, up_model.embedder, up_model.predictor
    target_encoder = build_target_encoder(encoder)

    resume_checkpoint = None
    if load_model and up_path is not None:
        try:
            resume_checkpoint = torch.load(up_path, map_location="cpu", weights_only=False)
        except TypeError:
            resume_checkpoint = torch.load(up_path, map_location="cpu")
        saved_patch = (resume_checkpoint.get("metadata", {}) or {}).get("patch_size") if isinstance(resume_checkpoint, dict) else None
        if saved_patch is not None and int(saved_patch) != patch_size:
            raise RuntimeError(
                f"Checkpoint patch_size={saved_patch} is incompatible with model patch_size={patch_size}. "
                "A new upstream pretraining run is required."
            )
        try:
            up_model, _ = load_checkpoint(up_path=up_path, up_model=up_model)
        except RuntimeError as exc:
            if "size mismatch" in str(exc) and patch_size == 10:
                raise RuntimeError(
                    "The requested checkpoint is incompatible with corrected Patch-10 JEPA. "
                    "Patch-30 checkpoints cannot initialize the new embedder; start a fresh run."
                ) from exc
            raise

    # ---- data loader
    csv_file = project_root / "data" / spec_path
    dataset, dataloader = create_dataset_up(
        csv_file,
        batch_size,
        pin_mem=pin_mem,
        num_workers=num_workers,
        use_filter=False,
        trait_path=trait_path,
        domain_generalization=domain_cfg,
        jepa_preprocessing=preprocessing_cfg.as_dict(),
    )
    print(">>> UpDataset size =", len(dataset))
    micro_batches_per_epoch = len(dataloader)
    optimizer_steps_per_epoch = max(1, math.ceil(micro_batches_per_epoch / accumulation_steps))
    logger.info(
        "physical_batch=%d accumulation_steps=%d effective_batch=%d micro_batches/epoch=%d optimizer_steps/epoch=%d",
        batch_size,
        accumulation_steps,
        batch_size * accumulation_steps,
        micro_batches_per_epoch,
        optimizer_steps_per_epoch,
    )

    sampling_audit = audit_strict_sampling(
        num_patches=input_length // patch_size,
        num_target_blocks=num_tgt_blk,
        target_patch_length=tgt_p_len,
        context_patch_length=ctx_p_len,
        guard_size=guard_size,
        context_strategy=context_strategy,
        trials=int(args["mask"].get("audit_trials", 10000)),
        seed=seed,
    )
    (folder / "sampling_audit.json").write_text(
        json.dumps(sampling_audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if any(
        sampling_audit[key] != 0.0
        for key in (
            "target_overlap_rate",
            "context_duplicate_rate",
            "guard_violation_rate",
            "invalid_target_block_rate",
        )
    ):
        raise RuntimeError(f"Strict sampling audit failed: {sampling_audit}")

    # ---- optimizer & schedulers
    optimizer, scaler, scheduler, wd_scheduler = init_opt(
        module_list=[embedder, encoder, predictor],
        iterations_per_epoch=optimizer_steps_per_epoch,
        wd=wd,
        final_wd=final_wd,
        start_lr=start_lr,
        ref_lr=lr,
        warmup=warmup,
        num_epochs=num_epochs,
        final_lr=final_lr,
        ipe_scale=ipe_scale,
        use_bfloat16=use_bfloat16,
    )

    momentum_scheduler = _make_momentum_scheduler(
        ema,
        ipe=optimizer_steps_per_epoch,
        num_epochs=num_epochs,
        ipe_scale=ipe_scale,
    )

    # ---- checkpointer
    checkpointer = UpCheckpointer(
        embedder=embedder,
        encoder=encoder,
        predictor=predictor,
        target_encoder=target_encoder,
        latest_path=str(folder / "latest.pth.tar"),
        best_path=str(folder / "best.pth.tar"),
        save_path_tmpl=str(folder / "checkpoint-epoch{epoch}.pth.tar"),
        checkpoint_freq=checkpoint_freq,
        optimizer=optimizer,
        scaler=scaler,
        scheduler=scheduler,
        wd_scheduler=wd_scheduler,
        momentum_scheduler=momentum_scheduler,
        config=args,
        metadata={
            "patch_size": patch_size,
            "input_length": preprocessing_cfg.original_length,
            "padded_length": input_length,
            "num_patches": input_length // patch_size,
            "spectra_sha256": _sha256(Path(csv_file)),
            "model_up_sha256": _sha256(project_root / "src" / "models" / "neural" / "model_up.py"),
            "sampling_sha256": _sha256(project_root / "src" / "utils" / "sampling.py"),
        },
    )

    # ---- train state
    train_state = UpTrainState(
        encoder=encoder,
        embedder=embedder,
        predictor=predictor,
        target_encoder=target_encoder,
        optimizer=optimizer,
        scheduler=scheduler,
        wd_scheduler=wd_scheduler,
        scaler=scaler,
        momentum_scheduler=momentum_scheduler,
        use_bfloat16=use_bfloat16,
        num_tgt_blk=num_tgt_blk,
    )

    start_epoch = 0
    if isinstance(resume_checkpoint, dict):
        if isinstance(resume_checkpoint.get("target_encoder"), dict):
            target_encoder.load_state_dict(resume_checkpoint["target_encoder"], strict=True)
        if bool(args["meta"].get("load_opt_up", False)):
            if isinstance(resume_checkpoint.get("optimizer"), dict):
                optimizer.load_state_dict(resume_checkpoint["optimizer"])
            if scaler is not None and isinstance(resume_checkpoint.get("scaler"), dict):
                scaler.load_state_dict(resume_checkpoint["scaler"])
            scheduler._step = int(resume_checkpoint.get("scheduler_step", 0))
            wd_scheduler._step = int(resume_checkpoint.get("wd_scheduler_step", 0))
            momentum_scheduler.step_index = int(resume_checkpoint.get("momentum_scheduler_step", 0))
            train_state.optimizer_step = int(resume_checkpoint.get("optimizer_step", 0))
            start_epoch = int(resume_checkpoint.get("epoch", -1)) + 1
            checkpointer.best_loss = float(resume_checkpoint.get("best_loss", float("inf")))
            logger.info("Resuming full training state from epoch %d", start_epoch + 1)

    diagnostic_every = max(1, int(args.get("diagnostics", {}).get("every_epochs", 10)))
    diagnostic_size = min(int(args.get("diagnostics", {}).get("batch_size", 64)), len(dataset))
    diagnostic_spectra = torch.stack([dataset[i] for i in range(diagnostic_size)]).to(device)
    numpy_state = np.random.get_state()
    np.random.seed(seed + 991)
    with torch.no_grad():
        diagnostic_embedded, diagnostic_mask = embedder(diagnostic_spectra)
        diagnostic_targets, diagnostic_context = sample(
            diagnostic_embedded,
            num_tgt_blk,
            tgt_p_len,
            ctx_p_len,
            diagnostic_mask,
            context_strategy=context_strategy,
            guard_size=guard_size,
        )
    np.random.set_state(numpy_state)
    diagnostic_targets = diagnostic_targets.to(device)
    diagnostic_context = diagnostic_context.to(device)
    diagnostic_path = folder / "shortcut_diagnostics.csv"
    diagnostic_fields = [
        "epoch",
        "normal_context_loss",
        "shuffled_context_loss",
        "zero_context_loss",
        "position_only_loss",
        "context_sensitivity",
        "token_feature_variance",
        "pooled_feature_variance",
        "effective_rank",
        "mean_pairwise_cosine_similarity",
        "first_principal_component_ratio",
        "shortcut_warning",
    ]
    if not diagnostic_path.exists() or start_epoch == 0:
        with diagnostic_path.open("w", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=diagnostic_fields).writeheader()

    # ---- training loop
    best_epoch_loss = float("inf")
    early_stop_counter = 0

    final_loss = float("nan")
    final_epoch = start_epoch - 1
    for epoch in range(start_epoch, num_epochs):
        logger.info("Epoch %d", epoch + 1)

        loss_meter = AverageMeter()
        time_meter = AverageMeter()

        epoch_start = time.perf_counter()
        for itr, x in enumerate(dataloader):
            x = x.to(device)
            # Embedder pass
            x, mask = embedder(x)

            # Sample indices (CPU)
            tgt_indices, ctx_indices = sample(
                x,
                num_tgt_blk,
                tgt_p_len,
                ctx_p_len,
                mask,
                context_strategy=context_strategy,
                guard_size=guard_size,
            )

            tgt_indices = tgt_indices.to(device, non_blocking=True)
            ctx_indices = ctx_indices.to(device, non_blocking=True)

            # ============================================

            group_start = (itr // accumulation_steps) * accumulation_steps
            group_size = min(accumulation_steps, micro_batches_per_epoch - group_start)
            group_position = itr - group_start
            final_group = group_start + group_size == micro_batches_per_epoch
            if final_group:
                final_batch_size = len(dataloader.dataset) % batch_size or batch_size
                group_sample_count = (group_size - 1) * batch_size + final_batch_size
            else:
                group_sample_count = group_size * batch_size
            loss_scale = float(x.shape[0]) / float(group_sample_count)

            def timed_call():
                return _run_one_iter(
                    train_state=train_state,
                    predictor=predictor,
                    x=x,
                    mask=mask,
                    tgt_indices=tgt_indices,
                    ctx_indices=ctx_indices,
                    logger=logger,
                    epoch=epoch,
                    itr=itr,
                    loss_scale=loss_scale,
                    begin_accumulation=group_position == 0,
                    do_optimizer_step=group_position == group_size - 1,
                )

            (loss, new_lr, new_wd, grad_stats), etime = gpu_timer(timed_call)

            loss_meter.update(loss if np.isfinite(loss) else 0.0)
            time_meter.update(etime)

            csv_logger.log(epoch + 1, itr, loss, int(etime))

            if (itr % log_freq) == 0:
                mem_mb = (torch.cuda.max_memory_allocated() / 1024.0 ** 2) if torch.cuda.is_available() else 0.0
                logger.info(
                    "[%d, %5d] loss: %.6f [wd: %.2e] [lr: %.2e] [mem: %.2e] (%.1f ms)",
                    epoch + 1,
                    itr,
                    loss_meter.avg,
                    new_wd,
                    new_lr,
                    mem_mb,
                    time_meter.avg,
                )
                if grad_stats is not None:
                    logger.info(
                        "[%d, %5d] grad_stats: [%.2e %.2e] (%.2e, %.2e)",
                        epoch + 1,
                        itr,
                        grad_stats.first_layer,
                        grad_stats.last_layer,
                        grad_stats.min,
                        grad_stats.max,
                    )

            assert not np.isnan(loss), "loss is nan"

        epoch_seconds = time.perf_counter() - epoch_start
        logger.info(
            "avg. loss %.6f epoch_seconds=%.2f optimizer_steps=%d",
            loss_meter.avg,
            epoch_seconds,
            train_state.optimizer_step,
        )
        final_loss = float(loss_meter.avg)
        final_epoch = int(epoch)
        checkpointer.save(
            epoch=epoch,
            avg_loss=loss_meter.avg,
            optimizer_step=train_state.optimizer_step,
        )

        if (epoch + 1) % diagnostic_every == 0 or epoch == start_epoch:
            encoder_was_training = encoder.training
            predictor_was_training = predictor.training
            encoder.eval()
            target_encoder.eval()
            predictor.eval()
            diagnostics = diagnose_jepa_batch(
                embedder=embedder,
                encoder=encoder,
                target_encoder=target_encoder,
                predictor=predictor,
                spectra=diagnostic_spectra,
                target_indices=diagnostic_targets,
                context_indices=diagnostic_context,
                num_target_blocks=num_tgt_blk,
            )
            if encoder_was_training:
                encoder.train()
            if predictor_was_training:
                predictor.train()
            row = {"epoch": epoch + 1, **diagnostics}
            with diagnostic_path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=diagnostic_fields)
                writer.writerow(row)
            logger.info("JEPA diagnostics: %s", diagnostics)

        if loss_meter.avg < best_epoch_loss:
            best_epoch_loss = float(loss_meter.avg)
            early_stop_counter = 0
        elif early_stop_patience > 0:
            early_stop_counter += 1
            logger.info("early stopping counter: %d/%d", early_stop_counter, early_stop_patience)
            if early_stop_counter >= early_stop_patience:
                logger.info("Early stopping at epoch %d; best avg. loss %.6f", epoch + 1, best_epoch_loss)
                break

    if final_epoch >= 0:
        torch.save(
            checkpointer.state_dict(
                epoch=final_epoch,
                avg_loss=final_loss,
                optimizer_step=train_state.optimizer_step,
            ),
            folder / "final.pth.tar",
        )


if __name__ == "__main__":
    args = setup_args()
    main(args)
