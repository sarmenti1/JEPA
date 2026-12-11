import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, random_split

from .dataset_classes import UpDataset, DownDataset, normalize_uid_series, read_table


def _ensure_project_root_on_path():

    current_dir = Path(__file__).resolve().parent
    project_root = current_dir.parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    return project_root



import pandas as pd
from pathlib import Path
import pandas as pd
from torch.utils.data import DataLoader
from src.data.splits import resolve_domain_generalization_cfg, resolve_validation_cfg, train_indices_with_proportion

def create_dataset_up(
    csv_file=None,
    batch_size=400,
    pin_mem=True,
    num_workers=0,
    shuffle=True,
    use_filter: bool = False,
    spec_path=None,
    return_uid: bool = False,
    trait_path=None,
    domain_generalization=None,
    jepa_preprocessing=None,
):

    if csv_file is None and spec_path is not None:
        csv_file = spec_path

    if csv_file is None:
        raise ValueError("create_dataset_up: must provide csv_file or spec_path")


    p = Path(csv_file)

    if not p.is_absolute():

        project_root = Path(__file__).resolve().parents[2]

        p = project_root / "data" / csv_file

    if not p.exists():
        raise FileNotFoundError(f"CSV not found: {p}")

    csv_file = str(p)  #


    domain_cfg = resolve_domain_generalization_cfg({"data": {"domain_generalization": domain_generalization or {}}})
    allowed_uids = None
    if domain_cfg["enabled"]:
        if not trait_path:
            raise ValueError("trait_path is required when domain_generalization.test_region is set")
        trait_p = Path(trait_path)
        if not trait_p.is_absolute():
            trait_p = Path(__file__).resolve().parents[2] / "data" / trait_p
        trait_df = read_table(trait_p)
        region = trait_df[domain_cfg["region_column"]].astype("string").str.strip().str.upper()
        source_rows = region.notna() & region.ne("") & region.ne(domain_cfg["test_region"])
        allowed_uids = set(normalize_uid_series(trait_df.loc[source_rows, "uid"]).tolist())
        print(">>> Upstream domain split: " f"test_region={domain_cfg['test_region']}")
    dataset = UpDataset(
        csv_file,
        use_filter=use_filter,
        allowed_uids=allowed_uids,
        jepa_preprocessing=jepa_preprocessing,
    )
    uid_list = dataset.uid_list if return_uid else None
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=pin_mem,
        num_workers=num_workers,
    )

    if return_uid:
        return dataset, loader, uid_list
    return dataset, loader



def _groups_from_uid(uid, repeats_per_group: int = 5):
    uid_arr = np.asarray(uid)
    try:
        uid_num = pd.to_numeric(pd.Series(uid_arr), errors="raise").to_numpy(dtype=np.int64)
        return (uid_num - int(uid_num.min())) // int(repeats_per_group)
    except Exception:
        return np.arange(len(uid_arr), dtype=np.int64) // int(repeats_per_group)


def _kfold_indices(n: int, n_splits: int, seed: int, groups=None):

    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    if n < n_splits:
        raise ValueError(f"n_samples={n} must be >= n_splits={n_splits}")

    if groups is not None:
        groups = np.asarray(groups)
        if len(groups) != n:
            raise ValueError(f"groups length must match n_samples: {len(groups)} != {n}")
        unique_groups = np.unique(groups)
        if len(unique_groups) < n_splits:
            raise ValueError(f"n_groups={len(unique_groups)} must be >= n_splits={n_splits}")
        rng = np.random.RandomState(seed)
        perm_groups = rng.permutation(unique_groups)
        fold_groups = [set() for _ in range(n_splits)]
        for i, group in enumerate(perm_groups):
            fold_groups[i % n_splits].add(group)
        folds = [np.where(np.isin(groups, list(fold_group)))[0].astype(np.int64) for fold_group in fold_groups]
    else:
        rng = np.random.RandomState(seed)
        perm = rng.permutation(n)

        folds = [[] for _ in range(n_splits)]
        for i, idx in enumerate(perm):
            folds[i % n_splits].append(int(idx))

        folds = [np.asarray(f, dtype=np.int64) for f in folds]
    all_idx = np.arange(n, dtype=np.int64)

    out = []
    for k in range(n_splits):
        test_idx = np.sort(folds[k])
        train_mask = np.ones(n, dtype=bool)
        train_mask[test_idx] = False
        train_idx = all_idx[train_mask]
        out.append((train_idx, test_idx))
    return out


def create_dataset_down(
    trait_name,
    up_model=None,
    return_uid=False,
    return_raw_spec=False,
    return_sample_weight=False,
    norm_scaler=None,
    batch_size=400,
    proportion=100,
    fold_idx=0,
    n_splits=5,
    random_state=42,
    pin_mem=True,
    num_workers=0,
    spec_path="spec_demo.csv",
    trait_path="trait_demo.csv",
    input_preprocess: str = "raw",
    target_transform: str = "legacy",
    sample_weight_mode: str = "none",
    tail_power: float = 2.0,
    weight_cap: float = 3.0,
    n_bins: int = 5,
    use_group_kfold: bool = False,
    repeats_per_group: int = 5,
    validation=None,
    domain_generalization=None,
    jepa_preprocessing=None,
):
    project_root = _ensure_project_root_on_path()
    spec_csv = project_root / "data" / spec_path
    trait_csv = project_root / "data" / trait_path
    validation_cfg = resolve_validation_cfg({"data": {"validation": validation or {}}})
    domain_cfg = resolve_domain_generalization_cfg({"data": {"domain_generalization": domain_generalization or {}}})

    dataset = DownDataset(
        spec_csv,
        trait_csv,
        trait_name,
        up_model=up_model,
        return_uid=return_uid,
        norm_scaler=norm_scaler,
        return_raw_spec=return_raw_spec,
        return_sample_weight=return_sample_weight,
        input_preprocess=input_preprocess,
        target_transform=target_transform,
        sample_weight_mode=sample_weight_mode,
        tail_power=tail_power,
        weight_cap=weight_cap,
        n_bins=n_bins,
        region_column=domain_cfg["region_column"] if domain_cfg["enabled"] else None,
        jepa_preprocessing=jepa_preprocessing,
    )

    proportion = float(proportion)
    proportion = max(0.0, min(100.0, proportion))

    if domain_cfg["enabled"]:
        regions = pd.Series(dataset.region, dtype="string").str.strip().str.upper().to_numpy(dtype=str)
        test_region = domain_cfg["test_region"]
        test_idx = np.flatnonzero(regions == test_region).astype(np.int64)
        train_full_idx = np.flatnonzero(regions != test_region).astype(np.int64)
        if len(train_full_idx) == 0 or len(test_idx) == 0:
            raise ValueError(f"Invalid domain split: train={len(train_full_idx)}, test={len(test_idx)}")
        train_size = max(1, int(len(train_full_idx) * proportion * 0.01))
        if train_size < len(train_full_idx):
            g = torch.Generator(); g.manual_seed(int(random_state))
            keep_pos = torch.randperm(len(train_full_idx), generator=g)[:train_size].cpu().numpy()
            train_idx = train_full_idx[np.asarray(keep_pos, dtype=np.int64)]
        else:
            train_idx = train_full_idx
        dataset.configure_supervision(fit_indices=train_idx, norm_scaler=norm_scaler)
        train_dataset = Subset(dataset, train_idx)
        test_dataset = Subset(dataset, test_idx)
        print(">>> Domain generalization split: " f"train_samples={len(train_idx)}, test_region={test_region}, test_samples={len(test_idx)}")
    elif bool(validation_cfg.get("external", False)):
        train_full_idx = np.arange(len(dataset), dtype=np.int64)
        train_size = int(len(train_full_idx) * proportion * 0.01)
        train_size = max(1, train_size) if len(train_full_idx) > 0 else 0
        if train_size < len(train_full_idx):
            g = torch.Generator()
            g.manual_seed(int(validation_cfg.get("seed", random_state)))
            keep_pos = torch.randperm(len(train_full_idx), generator=g)[:train_size].cpu().numpy()
            train_idx = train_full_idx[np.asarray(keep_pos, dtype=np.int64)]
        else:
            train_idx = train_full_idx

        val_spec_csv = validation_cfg["spec_path"]
        val_trait_csv = validation_cfg["trait_path"]
        val_spec_path = Path(val_spec_csv)
        val_trait_path = Path(val_trait_csv)
        if not val_spec_path.is_absolute():
            val_spec_path = project_root / "data" / val_spec_path
        if not val_trait_path.is_absolute():
            val_trait_path = project_root / "data" / val_trait_path

        dataset.configure_supervision(fit_indices=train_idx, norm_scaler=norm_scaler)
        eval_dataset = DownDataset(
            val_spec_path,
            val_trait_path,
            trait_name,
            up_model=up_model,
            return_uid=return_uid,
            norm_scaler=dataset.norm_scaler,
            return_raw_spec=return_raw_spec,
            return_sample_weight=return_sample_weight,
            input_preprocess=input_preprocess,
            target_transform=target_transform,
            sample_weight_mode=sample_weight_mode,
            tail_power=tail_power,
            weight_cap=weight_cap,
            n_bins=n_bins,
            jepa_preprocessing=jepa_preprocessing,
        )
        eval_dataset.configure_supervision(fit_indices=None, norm_scaler=dataset.norm_scaler)

        train_dataset = Subset(dataset, train_idx)
        test_dataset = eval_dataset
    else:
        groups = _groups_from_uid(dataset.uid, repeats_per_group) if use_group_kfold else None
        if bool(validation_cfg.get("enabled", False)):
            seed = int(validation_cfg.get("seed", random_state))
            ratio = float(validation_cfg.get("ratio", 0.2))
            if not (0.0 < ratio < 1.0):
                raise ValueError("validation.ratio must be in (0, 1) when no external validation set is provided")
            rng = np.random.RandomState(seed)
            if groups is not None:
                unique_groups = rng.permutation(np.unique(groups))
                n_val_groups = max(1, int(len(unique_groups) * ratio))
                n_val_groups = min(n_val_groups, len(unique_groups) - 1)
                val_groups = set(unique_groups[:n_val_groups])
                test_idx = np.where(np.isin(groups, list(val_groups)))[0].astype(np.int64)
                train_idx = np.where(~np.isin(groups, list(val_groups)))[0].astype(np.int64)
            else:
                perm = rng.permutation(len(dataset))
                val_size = max(1, int(len(dataset) * ratio))
                val_size = min(val_size, len(dataset) - 1)
                test_idx = np.sort(perm[:val_size].astype(np.int64))
                train_idx = np.sort(perm[val_size:].astype(np.int64))
        else:
            folds = _kfold_indices(len(dataset), n_splits=n_splits, seed=random_state, groups=groups)
            if fold_idx < 0 or fold_idx >= len(folds):
                raise ValueError(f"fold_idx must be in [0, {len(folds) - 1}], got {fold_idx}")
            train_idx, test_idx = folds[fold_idx]

        # Preserve complete groups when applying the label budget.
        if groups is not None:
            train_idx = train_indices_with_proportion(
                train_idx, proportion=proportion,
                seed=int(validation_cfg.get("seed", random_state) if bool(validation_cfg.get("enabled", False)) else random_state),
                groups=groups,
            )
        else:
            # "proportion" is percent of the training fold or train split
            train_size = int(len(train_idx) * proportion * 0.01)
            train_size = max(1, train_size) if len(train_idx) > 0 else 0
            shelved_size = len(train_idx) - train_size

            if shelved_size > 0:
                g = torch.Generator()
                g.manual_seed(int(validation_cfg.get("seed", random_state) if bool(validation_cfg.get("enabled", False)) else random_state))
                keep_pos = torch.randperm(len(train_idx), generator=g)[:train_size].cpu().numpy()
                train_idx = train_idx[np.asarray(keep_pos, dtype=np.int64)]

        dataset.configure_supervision(fit_indices=train_idx, norm_scaler=norm_scaler)

        train_dataset = Subset(dataset, train_idx)
        test_dataset = Subset(dataset, test_idx)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=pin_mem,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=pin_mem,
        num_workers=num_workers,
    )

    return dataset, train_loader, test_loader
