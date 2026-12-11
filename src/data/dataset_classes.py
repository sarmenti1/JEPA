import numpy as np
import pandas as pd
import torch
import warnings
from pathlib import Path
from torch.utils.data import Dataset

from src.models import FilterResampler
from src.models.neural.spectral_preprocess import (
    JEPASpectralPreprocessConfig,
    preprocess_jepa_spectra,
)


def read_table(path) -> pd.DataFrame:
    path = str(path)
    if Path(path).suffix.lower() in {".xlsx", ".xls", ".xlsm"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
        if len(df.columns) == 1:
            col0 = str(df.columns[0])
            if "," in col0:
                df = pd.read_csv(path, sep=",", encoding="utf-8-sig")
            elif "\t" in col0:
                df = pd.read_csv(path, sep="\t", encoding="utf-8-sig")
            elif ";" in col0:
                df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    df.columns = df.columns.astype(str).str.replace("\ufeff", "", regex=False).str.strip()
    return df


def normalize_uid_series(series: pd.Series) -> pd.Series:
    normalized = series.astype(str).str.strip()
    numeric = pd.to_numeric(normalized, errors="coerce")
    is_numeric = numeric.notna()
    numeric_text = numeric[is_numeric].astype("Int64").astype(str)
    return normalized.where(~is_numeric, numeric_text)


def _has_meta(df: pd.DataFrame) -> bool:
    return {"start", "end", "length"}.issubset(df.columns)


def _parse_wavelengths(columns):

    try:
        return np.asarray([float(c) for c in columns], dtype=np.float32)
    except Exception:
        return np.arange(len(columns), dtype=np.float32)


def _to_meta_plus_refl(df: pd.DataFrame):

    if _has_meta(df):
        meta_cols = ["start", "end", "length"]
        refl_cols = [c for c in df.columns if c not in (["uid"] + meta_cols)]
        meta = df[meta_cols].to_numpy(dtype=np.float32, copy=False)
        refl = df[refl_cols].to_numpy(dtype=np.float32, copy=False)
        meta[:, 2] = np.float32(refl.shape[1])
        start = float(meta[0, 0])
        end = float(meta[0, 1])
        return np.concatenate([meta, refl], axis=1), int(refl.shape[1]), start, end

    refl_cols = [c for c in df.columns if c != "uid"]
    wavelengths = _parse_wavelengths(refl_cols)
    start = float(np.nanmin(wavelengths))
    end = float(np.nanmax(wavelengths))
    refl = df[refl_cols].to_numpy(dtype=np.float32, copy=False)
    spec_len = int(refl.shape[1])

    meta = np.column_stack(
        [
            np.full(len(df), start, dtype=np.float32),
            np.full(len(df), end, dtype=np.float32),
            np.full(len(df), spec_len, dtype=np.float32),
        ]
    )
    return np.concatenate([meta, refl], axis=1), spec_len, start, end


def _refl_only(x: np.ndarray) -> np.ndarray:

    x = np.asarray(x)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {x.shape}")
    if x.shape[1] >= 4 and np.isfinite(x[:, :3]).all():
        return x[:, 3:].astype(np.float32, copy=False)
    return x.astype(np.float32, copy=False)


def _preprocess_refl(x: np.ndarray, mode: str = "raw") -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    mode = str(mode or "raw")
    if mode in {"raw", "none", "legacy"}:
        return x
    if mode == "snv":
        return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-6)
    if mode == "center_l2":
        centered = x - x.mean(axis=1, keepdims=True)
        return centered / (np.linalg.norm(centered, axis=1, keepdims=True) + 1e-6)
    raise ValueError(f"Unknown input_preprocess: {mode}")


def _target_code(mode: str) -> float:
    codes = {"raw": 0.0, "sqrt": 1.0, "log1p": 2.0}
    if mode not in codes:
        raise ValueError(f"Unknown robust target transform: {mode}")
    return codes[mode]


def _target_mode_from_code(code: float) -> str:
    idx = int(round(float(code)))
    if idx == 0:
        return "raw"
    if idx == 1:
        return "sqrt"
    if idx == 2:
        return "log1p"
    raise ValueError(f"Unknown target transform code: {code}")


class UpDataset(Dataset):
    def __init__(
        self,
        csv_file,
        preprocess=None,
        use_filter: bool = True,
        allowed_uids=None,
        jepa_preprocessing=None,
    ):
        df = read_table(csv_file)
        # Spreadsheet exports can append comma-only records. They contain no
        # spectrum to impute and must not enter unlabeled pretraining.
        empty_rows = df.isna().all(axis=1)
        if bool(empty_rows.any()):
            count = int(empty_rows.sum())
            df = df.loc[~empty_rows].reset_index(drop=True)
            warnings.warn(
                f"Skipped {count} fully empty spectrum rows in {csv_file}",
                RuntimeWarning,
                stacklevel=2,
            )
        if df.empty:
            raise ValueError(f"No non-empty spectra found in {csv_file}")
        self.uid_list = None
        if "uid" in df.columns:
            normalized_uid = normalize_uid_series(df["uid"])
            if allowed_uids is not None:
                keep = normalized_uid.isin({str(uid) for uid in allowed_uids})
                df = df.loc[keep].reset_index(drop=True)
                normalized_uid = normalized_uid.loc[keep].reset_index(drop=True)
            self.uid_list = normalized_uid.astype(str).tolist()

        arr, spec_len, start, end = _to_meta_plus_refl(df)

        if jepa_preprocessing is not None:
            cfg = JEPASpectralPreprocessConfig.from_mapping(jepa_preprocessing)
            preprocess = lambda values: preprocess_jepa_spectra(_refl_only(values), cfg)
        elif preprocess is None:
            if use_filter:
                preprocess = FilterResampler(
                    spec_len=int(spec_len),
                    front_endpoint=int(np.floor(start)),
                    back_endpoint=int(np.ceil(end)),
                )
            else:
                preprocess = _refl_only

        self.preprocess = preprocess

        out = self.preprocess(arr)
        if isinstance(out, torch.Tensor):
            self.data = out.float()
        else:
            self.data = torch.tensor(np.asarray(out, dtype=np.float32), dtype=torch.float32)

    def __len__(self):
        return int(self.data.shape[0])

    def __getitem__(self, idx):
        if isinstance(idx, torch.Tensor):
            idx = int(idx.item())
        return self.data[idx]


class DownDataset(Dataset):


    def __init__(
        self,
        spec_csv,
        trait_csv,
        trait_name,
        up_model=None,
        return_uid=False,
        norm_scaler=None,
        return_raw_spec: bool = False,
        use_filter_when_no_up: bool = True,
        input_preprocess: str = "raw",
        target_transform: str = "legacy",
        return_sample_weight: bool = False,
        sample_weight_mode: str = "none",
        tail_power: float = 2.0,
        weight_cap: float = 3.0,
        n_bins: int = 5,
        region_column: str | None = None,
        jepa_preprocessing=None,
    ):
        self.trait_name = str(trait_name)
        self.return_uid = bool(return_uid)
        self.return_raw_spec = bool(return_raw_spec)
        self.return_sample_weight = bool(return_sample_weight)
        self.input_preprocess = str(input_preprocess or "raw")
        self.target_transform = str(target_transform or "legacy")
        self.sample_weight_mode = str(sample_weight_mode or "none")
        self.tail_power = float(tail_power)
        self.weight_cap = float(weight_cap)
        self.n_bins = int(n_bins)
        self.region_column = str(region_column).strip() if region_column else None
        self.jepa_preprocessing = (
            JEPASpectralPreprocessConfig.from_mapping(jepa_preprocessing)
            if jepa_preprocessing is not None
            else None
        )
        spec_df = read_table(spec_csv)
        trait_df = read_table(trait_csv)

        need = {"uid", self.trait_name}
        if self.region_column:
            need.add(self.region_column)
        missing = need - set(trait_df.columns)
        if missing:
            raise ValueError(
                f"trait_csv 缺少列: {sorted(missing)}；实际列名: {list(trait_df.columns)}。"
                f"请检查 trait_csv 是否为 Tab 分隔/是否有 BOM/是否列名拼写不同。"
            )

        trait_columns = ["uid", self.trait_name] + ([self.region_column] if self.region_column else [])
        trait_df = trait_df[trait_columns].dropna(subset=[self.trait_name]).copy()
        trait_df["uid"] = normalize_uid_series(trait_df["uid"])
        label_map = dict(zip(trait_df["uid"].values, trait_df[self.trait_name].values))
        region_map = None
        if self.region_column:
            region_values = trait_df[self.region_column].astype("string").str.strip().str.upper()
            region_map = dict(zip(trait_df["uid"].values, region_values.values))

        # 2) filter spectra rows that have labels (preserve spectra order)
        uid_all = normalize_uid_series(spec_df["uid"])
        keep = uid_all.isin(label_map)
        spec_df = spec_df.loc[keep].reset_index(drop=True)
        uid_all = uid_all.loc[keep].reset_index(drop=True)

        self.uid = uid_all.values
        self.region = None if region_map is None else np.asarray([region_map[u] for u in self.uid], dtype=object)
        raw_labels = np.asarray([label_map[u] for u in self.uid], dtype=np.float32)

        # === THIS FIX IS WHAT YOUR train_down NEEDS ===
        # train_down.py expects dataset.trait to exist and be numpy-like
        self.trait = raw_labels.astype(np.float32, copy=False)

        # 3) build spectra arrays
        if _has_meta(spec_df):
            meta_cols = ["start", "end", "length"]
            refl_cols = [c for c in spec_df.columns if c not in (["uid"] + meta_cols)]
            self.raw_spec = spec_df[refl_cols].to_numpy(dtype=np.float32, copy=False)
            meta = spec_df[meta_cols].to_numpy(dtype=np.float32, copy=False)
            meta[:, 2] = np.float32(self.raw_spec.shape[1])
            self._meta_refl = np.concatenate([meta, self.raw_spec], axis=1)
        else:
            refl_cols = [c for c in spec_df.columns if c != "uid"]
            self.raw_spec = spec_df[refl_cols].to_numpy(dtype=np.float32, copy=False)

            wavelengths = _parse_wavelengths(refl_cols)
            start = float(np.nanmin(wavelengths))
            end = float(np.nanmax(wavelengths))
            meta = np.column_stack(
                [
                    np.full(len(spec_df), start, dtype=np.float32),
                    np.full(len(spec_df), end, dtype=np.float32),
                    np.full(len(spec_df), self.raw_spec.shape[1], dtype=np.float32),
                ]
            )
            self._meta_refl = np.concatenate([meta, self.raw_spec], axis=1)

        # 4) normalize labels (tensor, used by training). create_dataset_down
        # will re-fit this on the actual training subset after KFold/proportion
        # is known; this all-data initialization is only a safe fallback.
        self.normalized_trait, self.norm_scaler = self._normalize_labels(
            self.trait,
            norm_scaler=norm_scaler,
            fit_indices=None,
            target_transform=self.target_transform,
        )
        self.sample_weight = torch.ones((len(self.trait), 1), dtype=torch.float32)

        # 5) spectra feature extraction
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.up_model = up_model.to(self.device) if up_model is not None else None
        self.preprocess = FilterResampler() if (self.up_model is None and use_filter_when_no_up and self.jepa_preprocessing is None) else None

        self.spec = self._build_spec_features()

    def _normalize_labels(
        self,
        y: np.ndarray,
        norm_scaler=None,
        fit_indices=None,
        target_transform: str = "legacy",
    ):
        y = np.asarray(y, dtype=np.float32)
        target_transform = str(target_transform or "legacy")
        fit_y = y if fit_indices is None else y[np.asarray(fit_indices, dtype=np.int64)]

        if norm_scaler is not None and len(norm_scaler) == 4:
            mode = _target_mode_from_code(float(norm_scaler[0]))
            mean = float(norm_scaler[1])
            std = float(norm_scaler[2])
            eps = float(norm_scaler[3])
            std = std if std > 0 else 1e-5
            if mode == "raw":
                yt = y
            elif mode == "sqrt":
                yt = np.sqrt(np.clip(y, 0.0, None))
            elif mode == "log1p":
                yt = np.log1p(np.clip(y, 0.0, None))
            else:
                raise ValueError(f"Unsupported target transform: {mode}")
            z = (yt - mean) / std
            return torch.tensor(z, dtype=torch.float32).unsqueeze(1), (float(norm_scaler[0]), mean, std, eps)

        if target_transform in {"raw", "sqrt", "log1p"}:
            if norm_scaler is None:
                if target_transform == "raw":
                    fit_t = fit_y
                    eps = 0.0
                elif target_transform == "sqrt":
                    fit_t = np.sqrt(np.clip(fit_y, 0.0, None))
                    eps = 0.0
                else:
                    fit_t = np.log1p(np.clip(fit_y, 0.0, None))
                    eps = 1e-6
                mean = float(np.nanmean(fit_t))
                std = float(np.nanstd(fit_t))
                std = std if std > 0 else 1e-5
                norm_scaler = (_target_code(target_transform), mean, std, eps)
            mode = _target_mode_from_code(float(norm_scaler[0]))
            if mode == "raw":
                yt = y
            elif mode == "sqrt":
                yt = np.sqrt(np.clip(y, 0.0, None))
            else:
                yt = np.log1p(np.clip(y, 0.0, None))
            z = (yt - float(norm_scaler[1])) / float(norm_scaler[2])
            return torch.tensor(z, dtype=torch.float32).unsqueeze(1), tuple(float(v) for v in norm_scaler)

        # Paper protocol: RobustScaler using training-set median and IQR.
        fit_valid = fit_y[np.isfinite(fit_y)]
        if fit_valid.size == 0:
            median, iqr = 0.0, 1.0
        else:
            median = float(np.nanmedian(fit_valid))
            q25, q75 = np.nanpercentile(fit_valid, [25.0, 75.0])
            iqr = float(q75 - q25)
            iqr = iqr if iqr > 1e-5 else 1e-5
        if norm_scaler is not None:
            median = float(norm_scaler[0])
            iqr = float(norm_scaler[1]) if len(norm_scaler) >= 2 else 1e-5
            iqr = iqr if iqr > 1e-5 else 1e-5
        norm_scaler = (median, iqr)
        z = (y - median) / iqr
        return torch.tensor(z, dtype=torch.float32).unsqueeze(1), norm_scaler

    def _make_sample_weight(self, fit_indices=None):
        y = np.asarray(self.trait, dtype=np.float32)
        fit_y = y if fit_indices is None else y[np.asarray(fit_indices, dtype=np.int64)]
        mode = str(self.sample_weight_mode or "none")
        weights = np.ones(len(y), dtype=np.float32)
        if mode == "none":
            return torch.tensor(weights, dtype=torch.float32).unsqueeze(1)

        if mode == "tail":
            iqr = np.subtract(*np.percentile(fit_y, [75, 25]))
            robust_z = np.abs((y - np.median(fit_y)) / (iqr + 1e-6))
            weights = 1.0 + np.minimum(robust_z, self.weight_cap) ** self.tail_power
        elif mode == "stratified":
            q = np.unique(np.quantile(fit_y, np.linspace(0.0, 1.0, self.n_bins + 1)))
            bins = np.digitize(y, q[1:-1], right=True)
            fit_bins = np.digitize(fit_y, q[1:-1], right=True)
            counts = np.bincount(fit_bins, minlength=max(len(q), 1))
            denom = max(len(np.unique(fit_bins)), 1)
            weights = np.asarray([len(fit_y) / (max(counts[b], 1) * denom) for b in bins], dtype=np.float32)
        else:
            raise ValueError(f"Unknown sample_weight_mode: {mode}")

        weights = weights / max(float(np.mean(weights)), 1e-12)
        weights = np.clip(weights, 1.0 / self.weight_cap, self.weight_cap).astype(np.float32)
        return torch.tensor(weights, dtype=torch.float32).unsqueeze(1)

    def configure_supervision(self, *, fit_indices=None, norm_scaler=None):
        self.normalized_trait, self.norm_scaler = self._normalize_labels(
            self.trait,
            norm_scaler=norm_scaler,
            fit_indices=fit_indices,
            target_transform=self.target_transform,
        )
        self.sample_weight = self._make_sample_weight(fit_indices=fit_indices)

    def _build_spec_features(self):
        model_spec = _preprocess_refl(self.raw_spec, self.input_preprocess)
        if self.jepa_preprocessing is not None:
            model_spec = preprocess_jepa_spectra(model_spec, self.jepa_preprocessing)
        if self.up_model is not None:
            with torch.no_grad():
                x = torch.tensor(model_spec, dtype=torch.float32, device=self.device)
                feat = self.up_model(x)
            return feat.detach().cpu()

        if self.preprocess is not None:
            meta_refl = self._meta_refl.copy()
            meta_refl[:, 3:] = model_spec
            filtered = self.preprocess(meta_refl)
            return torch.tensor(np.asarray(filtered, dtype=np.float32), dtype=torch.float32)

        return torch.tensor(model_spec, dtype=torch.float32)

    def __len__(self):
        return int(len(self.uid))

    def __getitem__(self, idx):
        if isinstance(idx, torch.Tensor):
            idx = int(idx.item())

        out = [self.spec[idx], self.normalized_trait[idx]]

        if self.return_sample_weight:
            out.append(self.sample_weight[idx])

        if self.return_raw_spec:
            out.append(torch.tensor(self.raw_spec[idx], dtype=torch.float32))

        if self.return_uid:
            out.append(self.uid[idx])

        return tuple(out)
