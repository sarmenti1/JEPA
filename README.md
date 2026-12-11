# W-JEPA for UV–Vis water-quality estimation

W-JEPA is a self-supervised joint-embedding predictive architecture for estimating chemical oxygen demand (COD), total nitrogen (TN), and turbidity from UV–Vis absorbance spectra. It pretrains a spectral encoder on unlabeled inputs by predicting the latent representations of masked wavelength regions. Downstream, three parameter-specific decoders use the shared encoder to estimate water quality.

This implementation accompanies *From unlabeled UV-Vis spectra to water quality information: Self-supervised latent predictive learning for multi-parameter estimation*.

## Installation

Use Python 3.12. From the repository root, install the dependencies:

```shell
python -m pip install -r requirements.txt
```

## Demo data

Extract `W-JEPA-demo-data.zip` in the repository root. Each folder contains 1,000 paired samples in `spec_demo.csv` and `trait_demo.csv`. The `uid` column connects each spectrum to its reference measurements.

| Folder | Samples |
| --- | --- |
| `data/laboratory/` | 1,000 measured laboratory samples |
| `data/field/` | 1,000 measured field samples, 250 from each of the four sampling regions |

| File | Columns |
| --- | --- |
| `spec_demo.csv` | `uid` and 509 absorbance values on the 200–708 nm grid at 1 nm intervals |
| `trait_demo.csv` | `uid`, `COD` (mg/L), `TN` (mg/L), and `Turb` (NTU). The field table also includes `region`. |

Keep the wavelengths in ascending order. Unlabeled input for pretraining uses the spectra format. For supervised training and evaluation, use the same `uid` in both CSV files.

## Run the demo

The commands below use the laboratory samples. For the field samples, use `src/configs/field_train.yaml` and `src/configs/field_inverse.yaml`.

### Pretrain the encoder

```shell
python -m src.experiments.train_up --config_file src/configs/train.yaml --model_size tiny
```

### Train the decoders

```shell
python -m src.experiments.train_down --config_file src/configs/train.yaml --model_size tiny --trait_name COD
python -m src.experiments.train_down --config_file src/configs/train.yaml --model_size tiny --trait_name TN
python -m src.experiments.train_down --config_file src/configs/train.yaml --model_size tiny --trait_name Turb
```

The demo runs one training epoch per stage. Checkpoints are written to `log/log_up/` and `log/log_down/`.

### Evaluate and predict

```shell
python -m src.inverse.inverse_single --config_file src/configs/inverse.yaml --model_size tiny --trait_name TN
python -m src.inverse.inverse_integrated --config_file src/configs/inverse.yaml
```

Single-parameter evaluation writes the reference values and predictions for the held-out samples. Integrated inference writes `log/results/integrated_output.csv` with the `uid` and all three predictions. To run integrated inference on another spectral CSV in `data/`, add `--spec_path YOUR_SPECTRA.csv`.
