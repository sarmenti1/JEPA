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

## Dataset setup

1. Download `W-JEPA-demo-data.zip` from the [Releases page](https://github.com/sarmenti1/JEPA/releases).
2. Extract the archive into the repository root. It contains `data/laboratory/` and `data/field/`, with 1,000 paired spectra and water-quality measurements in each folder.

```text
data/
├── laboratory/
│   ├── spec_demo.csv
│   └── trait_demo.csv
└── field/
    ├── spec_demo.csv
    └── trait_demo.csv
```

| Subset | Paired samples | Contents |
| --- | ---: | --- |
| Laboratory | 1,000 | Laboratory spectra and reference measurements |
| Field | 1,000 | Field spectra and reference measurements, with 250 samples from each of four regions |

- **Spectra (`spec_demo.csv`).** Each row contains a unique `uid` and 509 absorbance values. Column names are wavelengths from `200` to `708` nm in ascending order at 1 nm intervals.
- **Reference measurements (`trait_demo.csv`).** Each row contains the matching `uid`, `COD` (mg/L), `TN` (mg/L), and `Turb` (NTU). The field file also contains a `region` column.

For pretraining, supply the spectra CSV. For supervised training and evaluation, use the same `uid` for each spectrum and its corresponding reference measurements.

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
