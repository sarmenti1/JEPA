import os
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

from src.inverse.inverse_engine import run_inverse_integrated


def setup_args():
    parser = argparse.ArgumentParser(
        description='W-JEPA integrated water-quality prediction',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument('--config_file', default=str(project_root / 'src' / 'configs' / 'inverse.yaml'), type=str)

    g_meta = parser.add_argument_group('Meta Parameters')
    g_meta.add_argument('--seed', type=int, default=None)
    g_meta.add_argument('--model_size', type=str, default=None, choices=['tiny', 'small', 'base', 'large'])
    g_meta.add_argument('--patch_size', type=int, default=None)

    g_data = parser.add_argument_group('Data Parameters')
    g_data.add_argument('--batch_size', type=int, default=None)
    g_data.add_argument('--num_workers', type=int, default=None)
    g_data.add_argument('--pin_memory', action=argparse.BooleanOptionalAction, default=None)
    g_data.add_argument('--spec_path', type=str, default=None)
    g_data.add_argument('--trait_name_list', type=str, nargs='+', default=None)

    g_ckpt = parser.add_argument_group('Checkpoint Parameters')
    g_ckpt.add_argument('--up_checkpoint_path', type=str, default=None)

    cli_params = parser.parse_args()

    try:
        with open(cli_params.config_file, 'r') as y_file:
            args_from_yaml = yaml.load(y_file, Loader=yaml.FullLoader)
    except FileNotFoundError:
        args_from_yaml = {}

    final_args = copy.deepcopy(args_from_yaml)
    final_args.setdefault('meta', {})
    final_args.setdefault('data', {})
    final_args.setdefault('ckpt', {})
    for key, value in {'seed': 42, 'model_size': 'large', 'patch_size': 10}.items():
        final_args['meta'].setdefault(key, value)
    for key, value in {'batch_size': 400, 'num_workers': 0, 'pin_mem': False}.items():
        final_args['data'].setdefault(key, value)

    def _set(dst, k, v):
        if v is not None: dst[k] = v

    _set(final_args['meta'], 'seed', cli_params.seed)
    _set(final_args['meta'], 'model_size', cli_params.model_size)
    _set(final_args['meta'], 'patch_size', cli_params.patch_size)

    _set(final_args['data'], 'batch_size', cli_params.batch_size)
    _set(final_args['data'], 'num_workers', cli_params.num_workers)
    _set(final_args['data'], 'pin_mem', cli_params.pin_memory)
    _set(final_args['data'], 'spec_path', cli_params.spec_path)
    _set(final_args['data'], 'trait_name_list', cli_params.trait_name_list)

    _set(final_args['ckpt'], 'up_checkpoint', cli_params.up_checkpoint_path)

    if 'down_checkpoint_dict' not in final_args['ckpt']:
        print("WARNING: 'ckpt.down_checkpoint_dict' missing.")
        final_args['ckpt']['down_checkpoint_dict'] = {}

    print("--- Effective Configuration (inverse_integrated.py) ---")
    pprint(final_args)
    return final_args


def main(args):
    _GLOBAL_SEED = int(args['meta']['seed'])
    model_size = args['meta']['model_size']
    patch_size = int(args['meta']['patch_size'])

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(_GLOBAL_SEED)
    np.random.seed(_GLOBAL_SEED)

    batch_size = int(args['data']['batch_size'])
    num_workers = int(args['data']['num_workers'])
    pin_mem = bool(args['data']['pin_mem'])
    spec_path = args['data'].get('spec_path')  # e.g. "unlabeled_spec_all.CSV"
    trait_name_list = args['data'].get('trait_name_list', [])

    up_checkpoint = args['ckpt']['up_checkpoint']
    down_checkpoint_dict = args['ckpt']['down_checkpoint_dict']

    # Path Resolution
    up_path = project_root / 'log' / 'log_up' / up_checkpoint
    if not up_path.exists():
        alt = project_root / 'log' / 'log_up' / model_size / 'best.pth.tar'
        if alt.exists():
            print(f"INFO: Redirecting up_checkpoint to {alt}")
            up_path = alt

    down_dir = project_root / 'log' / 'log_down'
    down_path_dict = {}

    if isinstance(down_checkpoint_dict, dict):
        for trait, ckpt in down_checkpoint_dict.items():
            if trait in trait_name_list:
                down_path_dict[trait] = down_dir / ckpt

    if spec_path:
        full_spec_path = project_root / 'data' / spec_path
    else:
        full_spec_path = None  # 将导致错误，但保持原逻辑

    output_df = run_inverse_integrated(
        device=device,
        model_size=model_size,
        patch_size=patch_size,
        trait_name_list=trait_name_list,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_mem=pin_mem,
        spec_path=full_spec_path,  # 传入 Path 对象
        up_checkpoint_path=up_path,
        down_checkpoint_dict=down_path_dict,
        jepa_preprocessing=args.get('preprocessing'),
    )

    output_folder = project_root / 'log' / 'results'
    if not os.path.exists(output_folder):
        os.makedirs(output_folder, exist_ok=True)
    output_df.to_csv(output_folder / 'integrated_output.csv', index=False)
    print(f"[OK] Integrated results saved to {output_folder / 'integrated_output.csv'}")


if __name__ == '__main__':
    args = setup_args()
    main(args)
