'''
Bayesian optimisation over rejection hyperparameters on LUMIR.

Parameters:
  loss_tolerance_ratio  log-uniform  [0.05, 10.0]
  lambda_max            log-uniform  [0.02,  5.0]

Seeded with:
  - current defaults     : tol=1.0,  cap=1.0
  - grid-search rank-1   : tol=0.25, cap=0.1
  - grid-search rank-2   : tol=1.0,  cap=0.1

Base LM config (Exp 3/4 tuned):
  lambda_init=0.01, lambda_increase_factor=1.5,
  lambda_decrease_factor=0.975, tile_size=1, rejection=True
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

N_LABELS = 35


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


def trial_fn(config, args_dict):
    optimizer_params = {
        'lambda_init':            args_dict['lm_lambda_init'],
        'lambda_increase_factor': args_dict['lm_lambda_increase'],
        'lambda_decrease_factor': args_dict['lm_lambda_decrease'],
        'tile_size':              args_dict['lm_tile_size'],
        'rejection':              True,
        'loss_tolerance_ratio':   config['loss_tolerance_ratio'],
        'lambda_max':             config['lambda_max'],
    }
    mean_dice = register_pairs(optimizer_params, args_dict,
                               n_pairs=args_dict['n_pairs'])
    tune.report({'mean_dice': mean_dice})


def main(args):
    n_gpus        = args.n_gpus
    gpu_fraction  = 1.0 / args.trials_per_gpu

    args_dict = {
        'data_root':        args.data_root,
        'split':            args.split,
        'scales':           list(map(int, args.deformable_scales.split(','))),
        'iterations':       list(map(int, args.deformable_iterations.split(','))),
        'lr':               args.deformable_lr,
        'cc_kernel_size':   args.cc_kernel_size,
        'n_pairs':          args.n_pairs,
        'lm_lambda_init':   args.lm_lambda_init,
        'lm_lambda_increase': args.lm_lambda_increase,
        'lm_lambda_decrease': args.lm_lambda_decrease,
        'lm_tile_size':     args.lm_tile_size,
    }

    # Seed points: current defaults + grid-search bests
    seed_points = [
        {'loss_tolerance_ratio': 1.0,  'lambda_max': 1.0},   # current defaults
        {'loss_tolerance_ratio': 0.25, 'lambda_max': 0.1},   # grid rank-1
        {'loss_tolerance_ratio': 1.0,  'lambda_max': 0.1},   # grid rank-2
        {'loss_tolerance_ratio': 0.5,  'lambda_max': 0.1},   # grid rank-6
        {'loss_tolerance_ratio': 0.5,  'lambda_max': 0.5},   # grid rank-7
    ]

    search_space = {
        'loss_tolerance_ratio': tune.loguniform(0.05, 10.0),
        'lambda_max':           tune.loguniform(0.02,  5.0),
    }

    searcher = OptunaSearch(
        metric='mean_dice', mode='max',
        points_to_evaluate=seed_points,
    )

    os.makedirs(args.output_dir, exist_ok=True)

    ray.init(num_gpus=n_gpus, ignore_reinit_error=True)

    tuner = tune.Tuner(
        tune.with_resources(
            tune.with_parameters(trial_fn, args_dict=args_dict),
            resources={'gpu': gpu_fraction, 'cpu': 4},
        ),
        tune_config=tune.TuneConfig(
            metric='mean_dice', mode='max',
            search_alg=searcher,
            num_samples=args.num_trials,
        ),
        run_config=RunConfig(
            storage_path=os.path.abspath(args.output_dir),
            name='rejection_bayesopt',
        ),
        param_space=search_space,
    )

    results = tuner.fit()
    best    = results.get_best_result(metric='mean_dice', mode='max')
    print(f'\nBest mean Dice: {best.metrics["mean_dice"]:.4f}')
    print(f'Best config:    {best.config}')

    df = results.get_dataframe().sort_values('mean_dice', ascending=False)
    csv_path = os.path.join(args.output_dir, 'bayesopt_results.csv')
    df.to_csv(csv_path, index=False)
    print(f'Full results saved to {csv_path}')

    # Print top-10
    cols = ['mean_dice', 'loss_tolerance_ratio', 'lambda_max']
    available = [c for c in cols if c in df.columns]
    print('\n=== Top 10 ===')
    print(df[available].head(10).to_string(index=False))

    # Save best config as JSON
    best_json = os.path.join(args.output_dir, 'best_config.json')
    with open(best_json, 'w') as f:
        json.dump({'mean_dice': best.metrics['mean_dice'], **best.config}, f, indent=2)
    print(f'Best config saved to {best_json}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='LUMIR: Bayesian optimisation over rejection hyperparameters'
    )
    # data
    parser.add_argument('--data_root',  type=str, default='/mnt/rohit_data2/LUMIR-L2R2024')
    parser.add_argument('--split',      type=str, default='val')
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--n_pairs',    type=int, default=10,
                        help='Pairs per trial (proxy subset)')
    # registration
    parser.add_argument('--deformable_scales',     type=str,   default='8,4,2,1')
    parser.add_argument('--deformable_iterations', type=str,   default='200,150,100,50')
    parser.add_argument('--deformable_lr',         type=float, default=0.75)
    parser.add_argument('--cc_kernel_size',        type=int,   default=7)
    # base LM params
    parser.add_argument('--lm_lambda_init',     type=float, default=0.01)
    parser.add_argument('--lm_lambda_increase', type=float, default=1.5)
    parser.add_argument('--lm_lambda_decrease', type=float, default=0.975)
    parser.add_argument('--lm_tile_size',       type=int,   default=1)
    # tuning
    parser.add_argument('--num_trials',      type=int, default=32)
    parser.add_argument('--n_gpus',          type=int, default=1)
    parser.add_argument('--trials_per_gpu',  type=int, default=4,
                        help='Concurrent trials per GPU (each gets 1/trials_per_gpu of a GPU)')

    args = parser.parse_args()
    main(args)
