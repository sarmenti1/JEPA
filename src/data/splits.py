from typing import Any, Dict, Mapping, Optional

import numpy as np


def _cfg_data_section(cfg: Mapping[str, Any]) -> Mapping[str, Any]:
    data = cfg.get("data", {}) if isinstance(cfg, Mapping) else {}
    if isinstance(data, Mapping):
        return data
    return cfg


def resolve_domain_generalization_cfg(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    data = _cfg_data_section(cfg)
    raw = data.get("domain_generalization", {}) if isinstance(data, Mapping) else {}
    if not isinstance(raw, Mapping):
        raw = {}
    test_region = raw.get("test_region", data.get("test_region"))
    if isinstance(test_region, (list, tuple, set)):
        values = [str(value).strip().upper() for value in test_region if str(value).strip()]
        if len(values) > 1:
            raise ValueError(
                "Specify a single test_region for each JEPA run."
            )
        test_region = values[0] if values else None
    if test_region is not None:
        test_region = str(test_region).strip().upper()
    if not test_region:
        test_region = None
    region_column = str(raw.get("region_column", data.get("region_column", "region")) or "region").strip()
    if not region_column:
        raise ValueError("domain_generalization.region_column must not be empty")
    return {"enabled": test_region is not None, "test_region": test_region, "region_column": region_column}


def resolve_validation_cfg(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the optional non-KFold validation protocol.

    Expected YAML shape:

      data:
        validation:
          enabled: false
          spec_path: null      # optional external validation spectra
          trait_path: null     # optional external validation labels
          ratio: 0.2           # used only when external files are omitted
          seed: 42
          tag: val
    """
    data = _cfg_data_section(cfg)
    raw = data.get("validation", {}) if isinstance(data, Mapping) else {}
    if not isinstance(raw, Mapping):
        raw = {}

    enabled = bool(raw.get("enabled", data.get("use_validation_set", False)))
    spec_path = raw.get("spec_path", raw.get("val_spec_path", data.get("validation_spec_path")))
    trait_path = raw.get("trait_path", raw.get("val_trait_path", data.get("validation_trait_path")))
    ratio = float(raw.get("ratio", raw.get("val_ratio", data.get("validation_ratio", 0.2))))
    ratio = max(0.0, min(0.9, ratio))
    seed = raw.get("seed", data.get("validation_seed", None))
    if seed is None:
        meta = cfg.get("meta", {}) if isinstance(cfg, Mapping) else {}
        seed = meta.get("seed", data.get("seed", 42)) if isinstance(meta, Mapping) else data.get("seed", 42)
    tag = str(raw.get("tag", data.get("validation_tag", "val")) or "val").strip()
    tag = tag.replace(" ", "_")
    if not tag:
        tag = "val"

    return {
        "enabled": enabled,
        "spec_path": spec_path,
        "trait_path": trait_path,
        "ratio": ratio,
        "seed": int(seed),
        "tag": tag,
        "external": enabled and bool(spec_path) and bool(trait_path),
    }


def split_tag(cfg: Mapping[str, Any], fold_idx: Optional[int]) -> str:
    domain_cfg = resolve_domain_generalization_cfg(cfg)
    if domain_cfg["enabled"]:
        return f"region_{domain_cfg['test_region']}"
    val_cfg = resolve_validation_cfg(cfg)
    if bool(val_cfg.get("enabled", False)):
        return str(val_cfg.get("tag", "val"))
    return f"fid{int(0 if fold_idx is None else fold_idx)}"


def train_indices_with_proportion(
    indices: np.ndarray,
    *,
    proportion: Optional[float],
    seed: Optional[int] = None,
    random_state: int = 42,
    groups: Optional[np.ndarray] = None,
) -> np.ndarray:
    tr_idx = np.asarray(indices, dtype=np.int64)
    if proportion is None:
        return tr_idx

    p = float(proportion)
    if not (0.0 <= p <= 100.0):
        raise ValueError("proportion must be a percent value in [0, 100]")
    p = p / 100.0

    if groups is not None:
        group_labels = np.asarray(groups)
        if group_labels.ndim != 1 or (len(tr_idx) and (tr_idx.min() < 0 or tr_idx.max() >= len(group_labels))):
            raise ValueError("groups must contain a group label for every training index")
        train_groups = group_labels[tr_idx]
        unique_groups = np.unique(train_groups)
        n_keep_groups = int(len(unique_groups) * p)
        n_keep_groups = max(1, n_keep_groups) if len(unique_groups) else 0
        if n_keep_groups >= len(unique_groups):
            return tr_idx
        rs = int(seed if seed is not None else random_state)
        try:
            import torch

            g = torch.Generator()
            g.manual_seed(rs)
            keep_pos = torch.randperm(len(unique_groups), generator=g)[:n_keep_groups].cpu().numpy()
        except Exception:
            keep_pos = np.random.RandomState(rs).permutation(len(unique_groups))[:n_keep_groups]
        selected_groups = unique_groups[np.asarray(keep_pos, dtype=np.int64)]
        return tr_idx[np.isin(train_groups, selected_groups)]

    n_keep = int(len(tr_idx) * p)
    n_keep = max(1, n_keep) if len(tr_idx) > 0 else 0
    if n_keep >= len(tr_idx):
        return tr_idx

    rs = int(seed if seed is not None else random_state)
    try:
        import torch

        g = torch.Generator()
        g.manual_seed(rs)
        keep_pos = torch.randperm(len(tr_idx), generator=g)[:n_keep].cpu().numpy()
    except Exception:
        keep_pos = np.random.RandomState(rs).permutation(len(tr_idx))[:n_keep]
    return tr_idx[np.asarray(keep_pos, dtype=np.int64)]
