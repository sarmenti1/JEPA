"""Shared preprocessing for the corrected 200--708 nm JEPA pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from scipy.signal import savgol_filter


@dataclass(frozen=True)
class JEPASpectralPreprocessConfig:
    wavelength_start: int = 200
    wavelength_end: int = 708
    original_length: int = 509
    padded_length: int = 510
    padding_mode: str = "replicate_last"
    sg_enabled: bool = True
    sg_window_length: int = 11
    sg_polyorder: int = 2
    sg_mode: str = "interp"
    apply_sg_before_derivatives: bool = True

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None) -> "JEPASpectralPreprocessConfig":
        raw = dict(value or {})
        known = {field.name for field in cls.__dataclass_fields__.values()}
        return cls(**{key: raw[key] for key in raw if key in known})

    def validate(self) -> None:
        expected = self.wavelength_end - self.wavelength_start + 1
        if self.original_length != expected:
            raise ValueError(
                f"original_length={self.original_length} does not match wavelength range "
                f"{self.wavelength_start}-{self.wavelength_end} ({expected} points)"
            )
        if self.padding_mode != "replicate_last":
            raise ValueError("Only padding_mode='replicate_last' is supported")
        if self.padded_length < self.original_length:
            raise ValueError("padded_length must be >= original_length")
        if self.sg_window_length % 2 != 1 or self.sg_window_length <= self.sg_polyorder:
            raise ValueError("SG window must be odd and larger than polyorder")
        if self.sg_mode != "interp":
            raise ValueError("Corrected JEPA requires sg_mode='interp'")
        if not self.apply_sg_before_derivatives:
            raise ValueError("Corrected JEPA requires SG filtering before derivatives")

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def preprocess_jepa_spectra(
    spectra: np.ndarray,
    config: JEPASpectralPreprocessConfig | Mapping[str, Any] | None = None,
    *,
    already_preprocessed: bool = False,
) -> np.ndarray:
    """Return float32 spectra with shape [N, 510].

    Raw inputs must contain exactly 509 points. Preprocessed inputs must be
    explicitly marked and contain exactly 510 points; length is never guessed.
    """

    cfg = config if isinstance(config, JEPASpectralPreprocessConfig) else JEPASpectralPreprocessConfig.from_mapping(config)
    cfg.validate()
    array = np.asarray(spectra, dtype=np.float32)
    was_1d = array.ndim == 1
    if was_1d:
        array = array[None, :]
    if array.ndim != 2:
        raise ValueError(f"Expected 1D or 2D spectra, got shape {array.shape}")

    if already_preprocessed:
        if array.shape[1] != cfg.padded_length:
            raise ValueError(
                f"Preprocessed JEPA spectra must have length {cfg.padded_length}, got {array.shape[1]}"
            )
        output = array.astype(np.float32, copy=False)
    else:
        if array.shape[1] != cfg.original_length:
            raise ValueError(
                f"Raw JEPA spectra must have length {cfg.original_length}, got {array.shape[1]}"
            )
        if not np.isfinite(array).all():
            raise ValueError("JEPA spectra contain NaN or infinite values")
        output = array
        if cfg.sg_enabled:
            output = savgol_filter(
                output,
                window_length=cfg.sg_window_length,
                polyorder=cfg.sg_polyorder,
                axis=-1,
                mode=cfg.sg_mode,
            ).astype(np.float32, copy=False)
        pad = cfg.padded_length - cfg.original_length
        if pad > 0:
            output = np.pad(output, ((0, 0), (0, pad)), mode="edge")
        output = output.astype(np.float32, copy=False)

    if output.shape[1] != cfg.padded_length or not np.isfinite(output).all():
        raise RuntimeError(f"Invalid corrected JEPA preprocessing output: {output.shape}")
    return output[0] if was_1d else output
