import os.path
import sys
import argparse
import copy
from pathlib import Path
from pprint import pprint
import yaml
import numpy as np
import pandas as pd
import torch

current_dir = Path(__file__).resolve().parent
project_root = current_dir.parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.utils.helper import load_checkpoint
from src.models.neural.model_up import UpModel
from src.models.neural.model_down import DownModel
from src.data import create_dataset_down
from src.data.splits import split_tag
from src.inverse.export import save_results  # 假设 save_results 在 export.py

from src.inverse.inverse_engine import run_inverse_single, export_raw_spectra_csv


def setup_args():
    parser = argparse.ArgumentParser(
        'S-JEPA Single-Trait Evaluation (inverse_single.py)',
        description='Script for evaluating a pre-trained S-JEPA model on a single downstream trait.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument('--config_file', default=str(project_root / 'src' / 'configs' / 'inverse.yaml'), type=str,
                        help='Path to the YAML configuration file for evaluation.')

    g_meta = parser.add_argument_group('Meta Parameters')
    g_meta.add_argument('--seed', type=int, default=None, help='Global random seed.')
    g_meta.add_argument('--model_size', type=str, default='large', choices=['tiny', 'small', 'base', 'large'],
                        help='Base model size.')
    g_meta.add_argument('--patch_size', type=int, default=None, help='Patch size.')

    g_data = parser.add_argument_group('Data Parameters')
    g_data.add_argument('--batch_size', type=int, default= None, help='Batch size for evaluation.')
    g_data.add_argument('--num_workers', type=int, default=0, help='Number of data loading workers.')
    g_data.add_argument('--pin_memory', action=argparse.BooleanOptionalAction, default=False,
                        help='Enable/disable pinning CPU memory.')
    g_data.add_argument('--trait_name', type=str, default=None,
                        help='Name of the trait to evaluate (e.g., COD, TN).')
    g_data.add_argument('--proportion', type=int, default=None,
                        help='Percentage of training data used for the model being evaluated.')
    g_data.add_argument('--fold_idx', type=int, help='Fold index.')
    g_data.add_argument('--n_splits', type=int, default=5, help='Total number of splits.')
    g_data.add_argument('--use_group_kfold', action=argparse.BooleanOptionalAction, default=None)
    g_data.add_argument('--repeats_per_group', type=int, default=None)

    # 增加 spec_path / trait_path 参数，以便灵活指定
    g_data.add_argument('--spec_path', type=str, default=None)
    g_data.add_argument('--trait_path', type=str, default=None)

    g_ckpt = parser.add_argument_group('Checkpoint Parameters')
    g_ckpt.add_argument('--up_checkpoint_path', type=str, default=None,
                        help='Path/filename of the pretrained upstream model checkpoint.')
    g_ckpt.add_argument('--down_checkpoint_path', type=str, default=None,
                        help='Path/filename of the downstream model checkpoint.')

    g_robust = parser.add_argument_group('Robust Field-Water Evaluation')
    g_robust.add_argument('--robust', action=argparse.BooleanOptionalAction, default=None)
    g_robust.add_argument('--input_preprocess', type=str, default=None, choices=['raw', 'snv', 'center_l2'])

    cli_params = parser.parse_args()

    try:
        with open(cli_params.config_file, 'r') as y_file:
            args_from_yaml = yaml.load(y_file, Loader=yaml.FullLoader)
        print(f"INFO: Loaded base configuration from: {cli_params.config_file}")
    except FileNotFoundError:
        print(f"WARNING: Configuration file {cli_params.config_file} not found. Using defaults.")
        args_from_yaml = {}

    final_args = copy.deepcopy(args_from_yaml)
    final_args.setdefault('meta', {})
    final_args.setdefault('data', {})
    final_args.setdefault('ckpt', {})
    final_args.setdefault('robust', {})

    def _set_if_not_none(dst, key, val):
        if val is not None: dst[key] = val

    _set_if_not_none(final_args['meta'], 'seed', cli_params.seed)
    _set_if_not_none(final_args['meta'], 'model_size', cli_params.model_size)
    _set_if_not_none(final_args['meta'], 'patch_size', cli_params.patch_size)

    _set_if_not_none(final_args['data'], 'batch_size', cli_params.batch_size)
    _set_if_not_none(final_args['data'], 'num_workers', cli_params.num_workers)
    _set_if_not_none(final_args['data'], 'pin_mem', cli_params.pin_memory)
    _set_if_not_none(final_args['data'], 'trait_name', cli_params.trait_name)
    _set_if_not_none(final_args['data'], 'proportion', cli_params.proportion)
    _set_if_not_none(final_args['data'], 'fold_idx', cli_params.fold_idx)
    _set_if_not_none(final_args['data'], 'n_splits', cli_params.n_splits)
    _set_if_not_none(final_args['data'], 'use_group_kfold', cli_params.use_group_kfold)
    _set_if_not_none(final_args['data'], 'repeats_per_group', cli_params.repeats_per_group)
    _set_if_not_none(final_args['data'], 'spec_path', cli_params.spec_path)
    _set_if_not_none(final_args['data'], 'trait_path', cli_params.trait_path)

    _set_if_not_none(final_args['ckpt'], 'up_checkpoint', cli_params.up_checkpoint_path)
    _set_if_not_none(final_args['ckpt'], 'down_checkpoint', cli_params.down_checkpoint_path)
    _set_if_not_none(final_args['robust'], 'enabled', cli_params.robust)
    _set_if_not_none(final_args['robust'], 'input_preprocess', cli_params.input_preprocess)

    if final_args['data'].get('trait_name') and not final_args['ckpt'].get('down_checkpoint'):
        trait = final_args['data']['trait_name']
        ckpt_dict = final_args['ckpt'].get('down_checkpoint_dict', {})
        if trait in ckpt_dict:
            final_args['ckpt']['down_checkpoint'] = ckpt_dict[trait]
            print(f"INFO: Auto-selected downstream checkpoint: {ckpt_dict[trait]}")
        else:
            print(f"WARNING: No downstream checkpoint found for trait '{trait}'")

    if final_args['data'].get('trait_name') and str(final_args['ckpt'].get('down_checkpoint', '')).lower() == 'auto':
        trait = str(final_args['data']['trait_name'])
        model_size = str(final_args['meta'].get('model_size', 'large'))
        output_tag = str(final_args['meta'].get('output_tag', model_size))
        proportion = int(final_args['data'].get('proportion', 100))
        fold_idx = int(final_args['data'].get('fold_idx', 0))
        split_id = split_tag(final_args, fold_idx)
        robust_prefix = 'Robust_' if bool((final_args.get('robust', {}) or {}).get('enabled', False)) else ''
        final_args['ckpt']['down_checkpoint'] = f"{output_tag}_{robust_prefix}{trait}_{split_id}_ppt{proportion}-best.pth.tar"
        print(f"INFO: Auto-selected downstream checkpoint: {final_args['ckpt']['down_checkpoint']}")

    print("--- Effective Configuration (inverse_single.py) ---")
    pprint(final_args)
    return final_args


def main(args):
    _GLOBAL_SEED = int(args['meta']['seed'])
    model_size = args['meta']['model_size']
    output_tag = str(args['meta'].get('output_tag', model_size))
    patch_size = int(args['meta']['patch_size'])

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    torch.manual_seed(_GLOBAL_SEED)
    np.random.seed(_GLOBAL_SEED)

    trait_name = args['data']['trait_name']
    fold_idx = int(args['data']['fold_idx'])
    proportion = int(args['data']['proportion'])
    n_splits = int(args['data']['n_splits'])
    use_group_kfold = bool(args['data'].get('use_group_kfold', False))
    repeats_per_group = int(args['data'].get('repeats_per_group', 5))

    batch_size = int(args['data']['batch_size'])
    num_workers = int(args['data']['num_workers'])
    pin_mem = bool(args['data']['pin_mem'])

    # Defaults if missing
    spec_path = args['data'].get('spec_path', 'spec_demo.csv')
    trait_path = args['data'].get('trait_path', 'trait_demo.csv')
    validation_cfg = args['data'].get('validation', {}) or {}
    domain_cfg = args['data'].get('domain_generalization', {}) or {}
    split_id = split_tag(args, fold_idx)

    up_checkpoint = args['ckpt']['up_checkpoint']
    down_checkpoint = args['ckpt']['down_checkpoint']
    robust_cfg = args.get('robust', {}) or {}
    preprocessing_cfg = args.get('preprocessing', {}) or {}
    robust_enabled = bool(robust_cfg.get('enabled', False))
    input_preprocess = robust_cfg.get('input_preprocess', 'raw') if robust_enabled else 'raw'
    target_transform = robust_cfg.get('target_transform', 'legacy') if robust_enabled else 'legacy'
    by_trait = robust_cfg.get('input_preprocess_by_trait', {}) or {}
    if robust_enabled and isinstance(by_trait, dict) and trait_name in by_trait:
        input_preprocess = by_trait[trait_name]
    target_by_trait = robust_cfg.get('target_transform_by_trait', {}) or {}
    if robust_enabled and isinstance(target_by_trait, dict) and trait_name in target_by_trait:
        target_transform = target_by_trait[trait_name]
    if robust_enabled and target_transform == 'auto':
        target_transform = 'raw' if trait_name == 'Turb' else 'sqrt'

    # Path Resolution
    log_root = Path((args.get('logging', {}) or {}).get('log_root') or project_root / 'log')
    up_path = log_root / 'log_up' / up_checkpoint
    down_path = log_root / 'log_down' / down_checkpoint

    if not up_path.exists():
        alt = log_root / 'log_up' / model_size / 'best.pth.tar'
        if alt.exists():
            print(f"INFO: Redirecting up_checkpoint to {alt}")
            up_path = alt

    outputs = run_inverse_single(
        device=device,
        model_size=model_size,
        patch_size=patch_size,
        trait_name=trait_name,
        fold_idx=fold_idx,
        proportion=proportion,
        n_splits=n_splits,
        use_group_kfold=use_group_kfold,
        repeats_per_group=repeats_per_group,
        seed=_GLOBAL_SEED,
        batch_size=batch_size,
        pin_mem=pin_mem,
        num_workers=num_workers,
        spec_path=spec_path,
        trait_path=trait_path,
        validation=validation_cfg,
        domain_generalization=domain_cfg,
        up_checkpoint_path=up_path,
        down_checkpoint_path=down_path,
        input_preprocess=input_preprocess,
        target_transform=target_transform,
        jepa_preprocessing=preprocessing_cfg,
        ablation=args.get('ablation'),
    )

    export_folder = project_root / 'log' / 'results'
    if not os.path.exists(export_folder):
        os.makedirs(export_folder, exist_ok=True)

    robust_prefix = 'Robust' if bool((args.get('robust', {}) or {}).get('enabled', False)) else ''
    out_csv = export_folder / f"{robust_prefix}{output_tag}_{trait_name}_{split_id}_ppt{proportion}.csv"
    save_results(outputs.observed, outputs.predicted, outputs.uid_list, out_csv)
    print(f"[OK] Exported results to: {out_csv}")

    if outputs.raw_spectra is not None:
        spec_csv_full_path = project_root / 'data' / spec_path
        raw_out = export_raw_spectra_csv(
            raw_spectra=outputs.raw_spectra,
            uid_list=outputs.uid_list,
            export_folder=export_folder,
            trait_name=trait_name,
            fold_idx=fold_idx,
            proportion=proportion,
            spec_csv_path=spec_csv_full_path,
            split_id=split_id,
        )
        print(f"[OK] Exported raw spectra to: {raw_out}")


if __name__ == '__main__':
    args = setup_args()
    main(args)
