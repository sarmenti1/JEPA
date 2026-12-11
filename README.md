# W-JEPA

## Introduction

W-JEPA is a self-supervised joint-embedding predictive architecture for estimating chemical oxygen demand (COD), total nitrogen (TN), and turbidity from ultraviolet–visible (UV–Vis) absorbance spectra. The model learns a shared spectral representation by predicting the latent representations of masked wavelength regions in unlabeled spectra. Three parameter-specific decoders then use the shared representation to estimate COD, TN, and turbidity.

This repository accompanies the manuscript *From unlabeled UV-Vis spectra to water quality information: Self-supervised latent predictive learning for multi-parameter estimation*.

## Key features

- **Self-supervised spectral pretraining.** The encoder learns from unlabeled UV–Vis spectra before it is used for supervised water-quality estimation.
- **Wavelength-ordered spectral tokens.** The model combines absorbance and its first- and second-order differences in 10-point spectral patches.
- **Parameter-specific decoding.** Each decoder uses cross-attention to estimate one water-quality parameter. Integrated inference produces all three estimates from a single encoder pass.

## Installation

Clone or download this repository. From the repository root, use Python 3.12 and install the dependencies:

```shell
python -m pip install -r requirements.txt
```

The demo can run on CPU or on a CUDA-enabled GPU.

## Dataset Setup

Download `W-JEPA-demo-data.zip` from the [Releases page](https://github.com/sarmenti1/JEPA/releases) and extract it into the repository root.

### Data Format

Use the same CSV format for your own data.

**Spectra file (`spec_demo.csv`).** Each row contains a unique sample ID (`uid`) followed by absorbance values at 1 nm intervals from 200 to 708 nm. The column names are the wavelengths in nanometers, ordered from `200` to `708`.

| uid | 200 | 201 | 202 | … | 708 |
| --- | ---: | ---: | ---: | :---: | ---: |
| field-0001 | 0.102218 | 0.118315464 | 0.121420868 | … | -0.0306 |
| field-0002 | 0.719614045 | 0.733251415 | 0.699205083 | … | 0.162811228 |

**Water-quality measurements file (`trait_demo.csv`).** Each row contains the matching `uid` and reference measurements for chemical oxygen demand (`COD`, mg/L), total nitrogen (`TN`, mg/L), and turbidity (`Turb`, NTU). The field measurements file also includes a `region` column.

| uid | COD | TN | Turb | region |
| --- | ---: | ---: | ---: | --- |
| field-0001 | 9.047 | 0.320 | 0.782 | EL |
| field-0002 | 15.099 | 8.149 | 9.921 | EL |

Use the same `uid` in both files to match each spectrum to its reference measurements. Only the spectra file is needed for self-supervised pretraining.

## Usage

Run the commands below from the repository root.

| Dataset | Training configuration | Evaluation and inference configuration |
| --- | --- | --- |
| Laboratory | `src/configs/train.yaml` | `src/configs/inverse.yaml` |
| Field | `src/configs/field_train.yaml` | `src/configs/field_inverse.yaml` |

The examples below use the laboratory subset. Use the corresponding field configurations to run the same workflow on field samples. Each demo configuration runs one epoch at each training stage.

### 1. Pretrain the spectral encoder

```shell
python -m src.experiments.train_up --config_file src/configs/train.yaml --model_size tiny
```

The laboratory checkpoint is saved to `log/log_up/demo_tiny/final.pth.tar`. The field configuration saves its checkpoint to `log/log_up/field_demo_tiny/final.pth.tar`.

### 2. Train the parameter-specific decoders

```shell
python -m src.experiments.train_down --config_file src/configs/train.yaml --model_size tiny --trait_name COD
python -m src.experiments.train_down --config_file src/configs/train.yaml --model_size tiny --trait_name TN
python -m src.experiments.train_down --config_file src/configs/train.yaml --model_size tiny --trait_name Turb
```

The commands load the pretrained encoder and save the decoder checkpoints under `log/log_down/`.

### 3. Evaluate a single parameter

```shell
python -m src.inverse.inverse_single --config_file src/configs/inverse.yaml --model_size tiny --trait_name TN
```

The evaluation writes reference values and predictions for the held-out samples to `log/results/`. Replace `TN` with `COD` or `Turb` to evaluate the corresponding decoder.

### 4. Predict all three parameters

```shell
python -m src.inverse.inverse_integrated --config_file src/configs/inverse.yaml
```

The output file, `log/results/integrated_output.csv`, contains `uid`, `COD`, `TN`, and `Turb`.

To predict from a new spectra file, place the CSV in `data/` and specify its filename:

```shell
python -m src.inverse.inverse_integrated --config_file src/configs/inverse.yaml --spec_path my_spectra.csv
```
