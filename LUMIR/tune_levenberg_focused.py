'''
Two-phase Levenberg hyperparameter study with tile_size=1 fixed.

Phase 1 — Broad Optuna search (64 trials, 10 pairs each)
  Finds the best operating point in the 3-parameter space.

Phase 2 — Sensitivity grid around the Phase-1 optimum (20 pairs each)
  Varies each of the 3 parameters independently while holding the other two
  fixed at the optimum.  Measures how quickly Dice degrades away from the peak
  and which parameters matter most.

Search space (Phase 1):
  lambda_init             log-uniform [1e-4, 1.0]
  lambda_increase_factor  uniform     [1.5,  10.0]
  lambda_decrease_factor  uniform     [0.60, 0.999]

Sensitivity grid (Phase 2, N_GRID=12 points per parameter):
  lambda_init             log-spaced  [1e-4, 0.5]
  lambda_increase_factor  lin-spaced  [1.5,  10.0]
  lambda_decrease_factor  lin-spaced  [0.60, 0.999]
'''
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import argparse
import gc
import json
import numpy as np
import torch
from torch.utils.data import DataLoader

import ray
import ray.train
from ray import tune
from ray.tune import RunConfig
from ray.tune.search.optuna import OptunaSearch

from dataset import LUMIRDataset, lumir_collate_fn
from fireants.registration.greedy import GreedyRegistration

# ── constants ────────────────────────────────────────────────────────────────
N_LABELS   = 35
N_GRID     = 12   # grid points per parameter in Phase 2


# ── shared helpers ────────────────────────────────────────────────────────────
def dice_scores(moved_seg, fixed_seg, n_labels=N_LABELS, eps=1e-5):
    dices = []
    for lab in range(1, n_labels + 1):
        pred = (moved_seg == lab)
        gt   = (fixed_seg == lab)
        intersection = (pred & gt).sum().float()
        union = pred.sum().float() + gt.sum().float()
        dices.append((2.0 * intersection + eps) / (union + eps))
    return torch.stack(dices)


def register_pairs(optimizer_params, args_dict, n_pairs):
    '''Run registration on the first n_pairs of the val set, return mean Dice.'''
    data_root      = args_dict['data_root']
    split          = args_dict['split']
    scales         = args_dict['scales']
    iterations     = args_dict['iterations']
    lr             = args_dict['lr']
    cc_kernel_size = args_dict['cc_kernel_size']

    dataset    = LUMIRDataset(data_root=data_root, split=split)
    dataloader = DataLoader(dataset, batch_size=1, collate_fn=lumir_collate_fn)

    all_dice = []
    count    = 0

    for batch in dataloader:
        if count >= n_pairs:
            break
        fixed_img  = batch['fixed_img']
        moving_img = batch['moving_img']
        fixed_seg  = batch['fixed_seg']
        moving_seg = batch['moving_seg']
        try:
            deform = GreedyRegistration(
                scales=scales, iterations=iterations,
                fixed_images=fixed_img, moving_images=moving_img,
                loss_type='fusedcc',
                loss_params={'smooth_nr': 1e-5, 'smooth_dr': 1e-5},
                cc_kernel_size=cc_kernel_size,
                optimizer='levenberg', optimizer_lr=lr,
                optimizer_params=optimizer_params,
                max_tolerance_iters=10,
            )
            deform.optimize()
            moved_seg        = deform.evaluate(fixed_img, moving_seg).detach()
            fixed_seg_tensor = fixed_seg().detach()
            dice = dice_scores(moved_seg, fixed_seg_tensor)
            all_dice.append(dice.mean().item())
            del deform, moved_seg, fixed_seg_tensor
            torch.cuda.empty_cache()
            gc.collect()
        except Exception as e:
            print(f'Pair {count} failed: {e}')
        count += 1

    return float(np.mean(all_dice)) if all_dice else 0.0


# ── Phase 1: Optuna search ────────────────────────────────────────────────────
def phase1_trial(config, args_dict):
    optimizer_params = {
        'lambda_init':            config['lambda_init'],
        'lambda_increase_factor': config['lambda_increase_factor'],
        'lambda_decrease_factor': config['lambda_decrease_factor'],
        'tile_size': 1,
    }
    mean_dice = register_pairs(optimizer_params, args_dict,
                               n_pairs=args_dict['n_pairs_phase1'])
    tune.report({'mean_dice': mean_dice})


def run_phase1(args, args_dict, n_gpus, gpu_fraction):
    search_space = {
        'lambda_init':            tune.loguniform(1e-4, 1.0),
        'lambda_increase_factor': tune.uniform(1.5, 10.0),
        'lambda_decrease_factor': tune.uniform(0.60, 0.999),
    }
    searcher = OptunaSearch(metric='mean_dice', mode='max')

    tuner = tune.Tuner(
        tune.with_resources(
            tune.with_parameters(phase1_trial, args_dict=args_dict),
            resources={'gpu': gpu_fraction, 'cpu': 4},
        ),
        tune_config=tune.TuneConfig(
            metric='mean_dice', mode='max',
            search_alg=searcher,
            num_samples=args.num_trials_phase1,
        ),
        run_config=RunConfig(
            storage_path=os.path.abspath(args.output_dir),
            name='phase1_optuna',
        ),
        param_space=search_space,
    )

    results = tuner.fit()
    best    = results.get_best_result(metric='mean_dice', mode='max')
    print(f'\n[Phase 1] Best Dice: {best.metrics["mean_dice"]:.4f}')
    print(f'[Phase 1] Best config: {best.config}')

    df = results.get_dataframe().sort_values('mean_dice', ascending=False)
    df.to_csv(os.path.join(args.output_dir, 'phase1_results.csv'), index=False)

    return best.config, best.metrics['mean_dice']


# ── Phase 2: Sensitivity grid ─────────────────────────────────────────────────
def phase2_trial(config, args_dict):
    optimizer_params = {
        'lambda_init':            config['lambda_init'],
        'lambda_increase_factor': config['lambda_increase_factor'],
        'lambda_decrease_factor': config['lambda_decrease_factor'],
        'tile_size': 1,
        'varied_param':           config.get('varied_param', 'unknown'),  # metadata only
    }
    # Remove metadata key before passing to optimizer
    oparams = {k: v for k, v in optimizer_params.items() if k != 'varied_param'}
    mean_dice = register_pairs(oparams, args_dict,
                               n_pairs=args_dict['n_pairs_phase2'])
    tune.report({'mean_dice': mean_dice,
                 'varied_param': config.get('varied_param', ''),
                 'lambda_init': config['lambda_init'],
                 'lambda_increase_factor': config['lambda_increase_factor'],
                 'lambda_decrease_factor': config['lambda_decrease_factor']})


def build_sensitivity_grid(best_config):
    '''
    For each of the 3 parameters, produce N_GRID configs where that parameter
    is swept across its range and the other two are fixed at the optimum.
    '''
    li_best   = best_config['lambda_init']
    inc_best  = best_config['lambda_increase_factor']
    dec_best  = best_config['lambda_decrease_factor']

    configs = []

    # sweep lambda_init (log-spaced)
    for li in np.logspace(np.log10(1e-4), np.log10(0.5), N_GRID):
        configs.append({'lambda_init': float(li),
                        'lambda_increase_factor': inc_best,
                        'lambda_decrease_factor': dec_best,
                        'varied_param': 'lambda_init'})

    # sweep lambda_increase_factor (lin-spaced)
    for inc in np.linspace(1.5, 10.0, N_GRID):
        configs.append({'lambda_init': li_best,
                        'lambda_increase_factor': float(inc),
                        'lambda_decrease_factor': dec_best,
                        'varied_param': 'lambda_increase_factor'})

    # sweep lambda_decrease_factor (lin-spaced)
    for dec in np.linspace(0.60, 0.999, N_GRID):
        configs.append({'lambda_init': li_best,
                        'lambda_increase_factor': inc_best,
                        'lambda_decrease_factor': float(dec),
                        'varied_param': 'lambda_decrease_factor'})

    return configs


def run_phase2(args, best_config, args_dict, n_gpus, gpu_fraction):
    grid = build_sensitivity_grid(best_config)
    print(f'\n[Phase 2] Running sensitivity grid: {len(grid)} configs × '
          f'{args_dict["n_pairs_phase2"]} pairs')

    param_space = {
        'lambda_init':            tune.grid_search([c['lambda_init']            for c in grid]),
        'lambda_increase_factor': tune.grid_search([c['lambda_increase_factor'] for c in grid]),
        'lambda_decrease_factor': tune.grid_search([c['lambda_decrease_factor'] for c in grid]),
        'varied_param':           tune.grid_search([c['varied_param']           for c in grid]),
    }

    # grid_search on parallel lists is not directly supported — run via explicit list
    # Instead, pass the full config dicts as choices and unpack inside the trial
    param_space = tune.grid_search(grid)

    tuner = tune.Tuner(
        tune.with_resources(
            tune.with_parameters(phase2_trial, args_dict=args_dict),
            resources={'gpu': gpu_fraction, 'cpu': 4},
        ),
        tune_config=tune.TuneConfig(num_samples=1),
        run_config=RunConfig(
            storage_path=os.path.abspath(args.output_dir),
            name='phase2_sensitivity',
        ),
        param_space=param_space,
    )

    results = tuner.fit()
    df = results.get_dataframe().sort_values('mean_dice', ascending=False)
    df.to_csv(os.path.join(args.output_dir, 'phase2_sensitivity.csv'), index=False)

    # Print per-parameter sensitivity tables
    report_sensitivity(df, best_config)
    return df


def report_sensitivity(df, best_config):
    import pandas as pd

    for param in ['lambda_init', 'lambda_increase_factor', 'lambda_decrease_factor']:
        sub = df[df['varied_param'] == param].sort_values(f'config/{param}')
        if sub.empty:
            continue
        print(f'\n── Sensitivity: {param} (others fixed at optimum) ──')
        best_val = best_config[param]
        cols = [f'config/{param}', 'mean_dice']
        cols = [c for c in cols if c in sub.columns]
        print(sub[cols].to_string(index=False))
        # find peak and drop-off
        peak_dice  = sub['mean_dice'].max()
        at_default = sub.iloc[(sub[f'config/{param}'] - best_val).abs().argsort()].iloc[0]['mean_dice']
        drop_1pct  = sub[sub['mean_dice'] >= peak_dice - 0.01]
        if not drop_1pct.empty:
            span = drop_1pct[f'config/{param}'].max() / drop_1pct[f'config/{param}'].min()
            print(f'  Peak: {peak_dice:.4f}  |  Range within -0.01 Dice: '
                  f'[{drop_1pct[f"config/{param}"].min():.4g}, '
                  f'{drop_1pct[f"config/{param}"].max():.4g}]  (span ×{span:.1f}x)')


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description='Focused Levenberg study: broad Optuna search + sensitivity grid'
    )
    # data / registration
    parser.add_argument('--data_root',             type=str,   default='/mnt/rohit_data2/LUMIR-L2R2024')
    parser.add_argument('--split',                 type=str,   default='val')
    parser.add_argument('--deformable_scales',     type=str,   default='8,4,2,1')
    parser.add_argument('--deformable_iterations', type=str,   default='200,150,100,50')
    parser.add_argument('--deformable_lr',         type=float, default=0.75)
    parser.add_argument('--cc_kernel_size',        type=int,   default=7)
    # phase 1
    parser.add_argument('--num_trials_phase1',     type=int,   default=64)
    parser.add_argument('--n_pairs_phase1',        type=int,   default=10)
    # phase 2
    parser.add_argument('--n_pairs_phase2',        type=int,   default=20)
    # if best config already known, skip Phase 1 and go straight to sensitivity
    parser.add_argument('--best_config',           type=str,   default=None,
                        help='JSON string or path to JSON file with best config '
                             '(skips Phase 1). '
                             'E.g. \'{"lambda_init":0.00149,"lambda_increase_factor":2.25,'
                             '"lambda_decrease_factor":0.937}\'')
    # output / GPU
    parser.add_argument('--output_dir',            type=str,   required=True)
    parser.add_argument('--gpus',                  type=str,   default=None)
    parser.add_argument('--trials_per_gpu',        type=int,   default=4)
    args = parser.parse_args()

    scales     = list(map(int, args.deformable_scales.split(',')))
    iterations = list(map(int, args.deformable_iterations.split(',')))
    os.makedirs(args.output_dir, exist_ok=True)

    if args.gpus is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus
        n_gpus = len(args.gpus.split(','))
    else:
        n_gpus = torch.cuda.device_count()

    gpu_fraction = 1.0 / args.trials_per_gpu

    # Ray 2.x verbose bug workaround
    os.environ.setdefault('RAY_AIR_NEW_OUTPUT', '0')
    os.environ['RAY_TRAIN_ENABLE_V2_MIGRATION_WARNINGS'] = '0'
    ray.init(ignore_reinit_error=True, num_gpus=n_gpus)

    args_dict = {
        'data_root':      args.data_root,
        'split':          args.split,
        'scales':         scales,
        'iterations':     iterations,
        'lr':             args.deformable_lr,
        'cc_kernel_size': args.cc_kernel_size,
        'n_pairs_phase1': args.n_pairs_phase1,
        'n_pairs_phase2': args.n_pairs_phase2,
    }

    # ── Phase 1 ───────────────────────────────────────────────────────────────
    if args.best_config is not None:
        # Load pre-supplied best config
        if os.path.isfile(args.best_config):
            with open(args.best_config) as f:
                best_config = json.load(f)
        else:
            best_config = json.loads(args.best_config)
        print(f'[Phase 1 skipped] Using supplied config: {best_config}')
        best_dice_p1 = None
    else:
        best_config, best_dice_p1 = run_phase1(args, args_dict, n_gpus, gpu_fraction)

    # Save best config
    with open(os.path.join(args.output_dir, 'best_config.json'), 'w') as f:
        json.dump(best_config, f, indent=2)

    # ── Phase 2 ───────────────────────────────────────────────────────────────
    df_sens = run_phase2(args, best_config, args_dict, n_gpus, gpu_fraction)

    print('\n=== Study complete ===')
    if best_dice_p1 is not None:
        print(f'Phase 1 best Dice ({args.n_pairs_phase1} pairs): {best_dice_p1:.4f}')
    print(f'Best config: {best_config}')
    print(f'Phase 2 sensitivity CSV: {args.output_dir}/phase2_sensitivity.csv')

    ray.shutdown()


if __name__ == '__main__':
    main()
