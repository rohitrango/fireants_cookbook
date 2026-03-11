'''
Plot Adam vs Levenberg benchmark results (memory and runtime vs image size).
Reads a CSV produced by benchmark_memory.py and saves a two-panel figure.
'''
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


def load(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # drop OOM rows (peak_memory_MB is NaN / None)
    df = df[df['peak_memory_MB'].notna() & df['elapsed_sec'].notna()]
    df['N'] = df['N'].astype(int)
    return df


def plot(df: pd.DataFrame, out_path: str):
    optimizers  = df['optimizer'].unique()
    colors      = {'adam': '#e07b39', 'levenberg': '#4c78a8'}
    markers     = {'adam': 'o',       'levenberg': 's'}
    labels      = {'adam': 'Adam',    'levenberg': 'Levenberg–Marquardt'}

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # ── memory ──────────────────────────────────────────────────────────────
    ax = axes[0]
    for opt in optimizers:
        sub = df[df['optimizer'] == opt].sort_values('N')
        vols = (sub['N'] ** 3) / 1e6            # M voxels
        ax.plot(vols, sub['peak_memory_MB'],
                marker=markers[opt], color=colors[opt],
                linewidth=2, markersize=6, label=labels[opt])

    ax.set_xlabel('Volume size (M voxels)', fontsize=13)
    ax.set_ylabel('Peak GPU memory (MB)', fontsize=13)
    ax.set_title('Peak GPU Memory vs Volume Size', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:.0f}'))

    # secondary x-axis showing N
    def vox2N(x):
        return np.cbrt(x * 1e6)

    def N2vox(n):
        return n ** 3 / 1e6

    all_N = np.sort([n for n in df['N'].unique() if n != 128])
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    tick_vols = N2vox(all_N)
    ax2.set_xticks(tick_vols)
    ax2.set_xticklabels([str(n) for n in all_N], fontsize=12, rotation=45)
    ax2.set_xlabel('N (cube side length)', fontsize=13)

    # ── runtime ─────────────────────────────────────────────────────────────
    ax = axes[1]
    for opt in optimizers:
        sub = df[df['optimizer'] == opt].sort_values('N')
        vols = (sub['N'] ** 3) / 1e6
        ax.plot(vols, sub['elapsed_sec'],
                marker=markers[opt], color=colors[opt],
                linewidth=2, markersize=6, label=labels[opt])

    ax.set_xlabel('Volume size (M voxels)', fontsize=13)
    ax.set_ylabel('Wall-clock time (s)', fontsize=13)
    ax.set_title('Runtime vs Volume Size', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.5)

    ax3 = ax.twiny()
    ax3.set_xlim(ax.get_xlim())
    ax3.set_xticks(N2vox(all_N))
    ax3.set_xticklabels([str(n) for n in all_N], fontsize=12, rotation=45)
    ax3.set_xlabel('N (cube side length)', fontsize=13)

    fig.suptitle('Adam vs Levenberg–Marquardt: Memory & Runtime\n'
                 f'(scales={[4,2,1]}, iters={[100,50,25]}, max_tol=200)',
                 fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'Saved figure to {out_path}')


def print_summary(df: pd.DataFrame):
    print('\n=== Summary ===')
    for opt in df['optimizer'].unique():
        sub = df[df['optimizer'] == opt]
        print(f'\n{opt}:')
        print(sub[['N', 'peak_memory_MB', 'elapsed_sec']].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Plot benchmark results')
    parser.add_argument('--csv',    type=str,
                        default=os.path.join(os.path.dirname(__file__), 'results', 'benchmark.csv'))
    parser.add_argument('--output', type=str,
                        default=os.path.join(os.path.dirname(__file__), 'results', 'benchmark.png'))
    args = parser.parse_args()

    df = load(args.csv)
    print_summary(df)
    plot(df, args.output)
