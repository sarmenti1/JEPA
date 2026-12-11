from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import torch

from src.utils.helper import init_model, load_checkpoint
from src.data import create_dataset_up, create_dataset_down
from src.inverse.export import save_results
from src.models.neural.model_up import UpModel
from src.models.neural.model_down import DownModel


def get_norm_placeholder(trait_name: str, target_transform: str = "legacy") -> Tuple[float, ...]:
    if target_transform in {"raw", "sqrt", "log1p"}:
        code = {"raw": 0.0, "sqrt": 1.0, "log1p": 2.0}[target_transform]
        eps = 1e-6 if target_transform == "log1p" else 0.0
        return (code, 0.0, 1.0, eps)
    return (0.0, 1.0)  # RobustScaler: (median, IQR)


def denorm_observed(trait_norm: torch.Tensor, norm_scaler: torch.Tensor) -> torch.Tensor:
    t = trait_norm.squeeze(1)
    if norm_scaler.numel() == 4:
        code = int(torch.round(norm_scaler[0]).item())
        transformed = t * norm_scaler[2] + norm_scaler[1]
        if code == 0:
            return torch.clamp(transformed, min=0.0)
        if code == 1:
            return torch.clamp(transformed, min=0.0).pow(2)
        if code == 2:
            return torch.clamp(torch.expm1(transformed), min=0.0)
        raise RuntimeError(f"Unexpected robust target-transform code: {code}")
    if norm_scaler.numel() == 2:
        median = norm_scaler[0]
        iqr = norm_scaler[1]
        o = t * iqr + median
        return torch.clamp(o, min=0.0)
    if norm_scaler.numel() >= 3:
        mean = norm_scaler[0]
        std = norm_scaler[1]
        eps = norm_scaler[2]
        log_o = t * std + mean
        o = torch.exp(log_o) - eps
        return torch.clamp(o, min=0.0)
    raise RuntimeError(f"Unexpected norm_scaler shape: {norm_scaler.shape}")


@dataclass
class SingleInverseOutputs:
    uid_list: List[str]
    observed: np.ndarray
    predicted: np.ndarray
    raw_spectra: Optional[np.ndarray] = None


def run_inverse_single(
        *,
        device: torch.device,
        model_size: str,
        patch_size: int,
        trait_name: str,
        fold_idx: int,
        proportion: int,
        n_splits: int,
        seed: int,
        batch_size: int,
        pin_mem: bool,
        num_workers: int,
        spec_path: str,
        trait_path: str,
        up_checkpoint_path: Path,
        down_checkpoint_path: Path,
        input_preprocess: str = "raw",
        target_transform: str = "legacy",
        use_group_kfold: bool = False,
        repeats_per_group: int = 5,
        validation=None,
        domain_generalization=None,
        jepa_preprocessing=None,
        ablation=None,
) -> SingleInverseOutputs:

    task_configs = [{"name": trait_name, "norm_scaler": get_norm_placeholder(trait_name, target_transform)}]


    up_model, down_model = init_model(
        device=device,
        model_size=model_size,
        patch_size=patch_size,
        input_length=int((jepa_preprocessing or {}).get("padded_length", 510)),
        task_configs=task_configs,
        derivative_orders=(ablation or {}).get("derivative_orders"),
        cross_attention=(ablation or {}).get("cross_attention", True),
    )


    up_model, down_model = load_checkpoint(
        up_path=up_checkpoint_path,
        up_model=up_model,
        down_path=down_checkpoint_path,
        down_model=down_model,
    )
    up_model.eval()
    down_model.eval()


    try:

        decoder = down_model.heads[trait_name]
        norm_scaler_tensor = decoder.norm_params
    except (AttributeError, KeyError):

        try:
            decoder = down_model.tasks_modules[trait_name]
            norm_scaler_tensor = getattr(decoder, "norm_params", getattr(decoder, "norm_scaler", None))
        except AttributeError:
            raise RuntimeError(f"Could not find decoder or norm_params for trait {trait_name}")

    norm_scaler = None
    if norm_scaler_tensor is not None:
        norm_scaler = norm_scaler_tensor.detach().cpu().tolist()

    # 4. Create Dataset
    dataset, train_loader, test_loader = create_dataset_down(
        trait_name=trait_name,
        up_model=up_model,  # cache features inside dataset
        return_uid=True,
        return_raw_spec=True,
        norm_scaler=norm_scaler,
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
        validation=validation,
        domain_generalization=domain_generalization,
        input_preprocess=input_preprocess,
        target_transform=target_transform,
        jepa_preprocessing=jepa_preprocessing,
    )

    uid_list: List[str] = []
    ob_list: List[torch.Tensor] = []
    pr_list: List[torch.Tensor] = []
    raw_list: List[np.ndarray] = []

    with torch.no_grad():
        for batch in test_loader:
            if len(batch) == 4:
                spec_feat, trait, raw_spec, uid = batch
            elif len(batch) == 3:
                spec_feat, trait, uid = batch
                raw_spec = None
            else:
                raise ValueError(f"Unexpected batch size: {len(batch)}")

            spec_feat = spec_feat.to(device)
            trait = trait.to(device)

            # DownModel.forward 支持 denorm=True 参数，会自动应用 norm_params
            p = down_model(spec_feat, trait_name=trait_name, denorm=True).squeeze(1)

            if norm_scaler_tensor is None:
                o = trait.squeeze(1)
            else:
                o = denorm_observed(trait, norm_scaler_tensor.to(device))

            pr_list.append(p)
            ob_list.append(o)

            # uid handling
            if isinstance(uid, (list, tuple)):
                uid_list.extend([str(x) for x in uid])
            elif isinstance(uid, torch.Tensor):
                uid_list.extend([str(x.item()) for x in uid])
            else:
                uid_list.extend([str(x) for x in uid])

            if raw_spec is not None:
                raw_list.append(raw_spec.cpu().numpy())

    observed = torch.cat(ob_list).detach().cpu().numpy()
    predicted = torch.cat(pr_list).detach().cpu().numpy()
    raw_spectra = np.concatenate(raw_list, axis=0) if raw_list else None

    return SingleInverseOutputs(uid_list=uid_list, observed=observed, predicted=predicted, raw_spectra=raw_spectra)


def export_raw_spectra_csv(
        *,
        raw_spectra: np.ndarray,
        uid_list: List[str],
        export_folder: Path,
        trait_name: str,
        fold_idx: int,
        proportion: int,
        spec_csv_path: Path,
        split_id: Optional[str] = None,
) -> Path:
    export_folder.mkdir(parents=True, exist_ok=True)

    try:
        # 尝试只读 header 来获取波段名
        header_df = pd.read_csv(spec_csv_path, nrows=0)
        # 排除非波段列
        band_cols = [c for c in header_df.columns if c.lower() not in ["uid", "id", "sample_id"]]
    except Exception:
        band_cols = [f"band_{i}" for i in range(raw_spectra.shape[1])]

    # Double check dim
    if raw_spectra.shape[1] != len(band_cols):
        band_cols = [f"band_{i}" for i in range(raw_spectra.shape[1])]

    raw_df = pd.DataFrame(raw_spectra, columns=band_cols)
    raw_df.insert(0, "uid", uid_list)
    raw_df["trait"] = trait_name
    raw_df["fold"] = fold_idx
    raw_df["ppt"] = proportion

    split_name = split_id if split_id is not None else f"fid{fold_idx}"
    raw_df["split"] = split_name
    out = export_folder / f"test_rawspec_{trait_name}_{split_name}_ppt{proportion}.csv"
    raw_df.to_csv(out, index=False, encoding="utf-8-sig")
    return out


def run_inverse_integrated(
        *,
        device: torch.device,
        model_size: str,
        patch_size: int,
        trait_name_list: List[str],
        batch_size: int,
        num_workers: int,
        pin_mem: bool,
        spec_path: str,
        up_checkpoint_path: Path,
        down_checkpoint_dict: Dict[str, Path],
        jepa_preprocessing=None,
) -> pd.DataFrame:
    # 1. Init
    task_configs = [
        {"name": t, "norm_scaler": get_norm_placeholder(t)}
        for t in trait_name_list
    ]

    up_model, down_model = init_model(
        device=device,
        model_size=model_size,
        patch_size=patch_size,
        task_configs=task_configs,
        input_length=int((jepa_preprocessing or {}).get("padded_length", 510)),
    )

    # 2. Load
    up_model, down_model = load_checkpoint(
        up_path=up_checkpoint_path,
        up_model=up_model,
        down_path=down_checkpoint_dict,
        down_model=down_model,
    )

    up_model.eval()
    down_model.eval()


    dataset, dataloader = create_dataset_up(
        csv_file=spec_path,  # 传递路径字符串或Path
        batch_size=batch_size,
        num_workers=num_workers,
        pin_mem=pin_mem,
        shuffle=False,
        use_filter=False,  # 预测全部
        jepa_preprocessing=jepa_preprocessing,
    )

    # 获取 UID 列表
    if hasattr(dataset, "uid_list"):
        uid_list = dataset.uid_list
    elif hasattr(dataset, "data"):
        # 尝试从 dataframe 拿
        uid_list = dataset.data.iloc[:, 0].tolist()  # 假设第一列是UID
    else:
        uid_list = [str(i) for i in range(len(dataset))]

    all_outputs: Dict[str, List[torch.Tensor]] = {t: [] for t in trait_name_list}

    with torch.no_grad():
        for spec in dataloader:
            spec = spec.to(device)
            # UpModel Forward
            x = up_model(spec)
            # DownModel Forward (returns dict because trait_name=None)
            outputs = down_model(x, denorm=True)

            for t in trait_name_list:
                all_outputs[t].append(outputs[t])

    out_np = {t: torch.cat(v).reshape(-1).detach().cpu().numpy() for t, v in all_outputs.items()}

    # Ensure uid_list is list
    if not isinstance(uid_list, list):
        uid_list = list(uid_list)

    output_df = pd.DataFrame({"uid": uid_list})
    for t in trait_name_list:
        output_df[t] = out_np[t]

    return output_df
