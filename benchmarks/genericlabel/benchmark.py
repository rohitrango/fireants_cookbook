'''
Benchmark: genericlabel vs onehot interpolation for segmentation warping.

For a single OASIS validation pair:
1. Register fixed/moving images with GreedyRegistration.
2. For max_label in [1..35]:
   a. Load moving_seg with is_onehot=True, max_seg_label=max_label -> time+memory for evaluate()
   b. Load moving_seg with is_onehot=False (genericlabel) -> time+memory for evaluate()
3. Write results to results.csv in the same directory.
'''
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'OASIS'))

import csv
import time
import gc
import torch
from fireants.io.image import Image, BatchedImages
from fireants.registration.greedy import GreedyRegistration

CSV_PATH   = '/mnt/rohit_data2/neurite-OASIS/test_subjects.csv'
OUTPUT_CSV = os.path.join(os.path.dirname(__file__), 'results.csv')
MAX_LABEL  = 35


def read_first_pair(csv_path):
    with open(csv_path, newline='') as f:
        reader = csv.DictReader(f)
        return next(iter(reader))


def gpu_memory_mb():
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated() / 1024**2


N_WARMUP = 2
N_REPEATS = 5


def run_evaluate(deform, fixed_bi, moving_seg_bi):
    '''Run deform.evaluate and return (elapsed_seconds, extra_memory_mb).
    Warmup runs are done first to prime CUDA kernels, then N_REPEATS timed runs
    are averaged.
    '''
    # warmup
    with torch.no_grad():
        for _ in range(N_WARMUP):
            moved = deform.evaluate(fixed_bi, moving_seg_bi)
            del moved
    torch.cuda.synchronize()
    gc.collect()

    baseline_mem = gpu_memory_mb()
    times = []
    peak_mems = []
    for _ in range(N_REPEATS):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            moved = deform.evaluate(fixed_bi, moving_seg_bi)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        peak_mems.append(torch.cuda.max_memory_allocated() / 1024**2 - baseline_mem)
        del moved
    torch.cuda.synchronize()

    return sum(times) / len(times), max(0.0, sum(peak_mems) / len(peak_mems))


def main():
    row = read_first_pair(CSV_PATH)
    print(f"Fixed : {row['fix_image']}")
    print(f"Moving: {row['mov_image']}")

    # --- load intensity images ---
    fixed_img  = Image.load_file(row['fix_image'])
    moving_img = Image.load_file(row['mov_image'])
    fixed_bi   = BatchedImages([fixed_img])
    moving_bi  = BatchedImages([moving_img])

    # --- register ---
    print("Running registration...")
    deform = GreedyRegistration(
        scales=[8, 4, 2, 1],
        iterations=[200, 150, 100, 50],
        fixed_images=fixed_bi,
        moving_images=moving_bi,
        loss_type='fusedcc',
        loss_params={'smooth_nr': 1e-5, 'smooth_dr': 1e-5},
        cc_kernel_size=7,
        optimizer_lr=0.75,
        optimizer_params={'reset_step': True},
        max_tolerance_iters=10,
    )
    deform.optimize()
    print("Registration done.")

    # capture baseline memory (after registration, before any segmentation loading)
    torch.cuda.synchronize()
    gc.collect()
    baseline_mem = gpu_memory_mb()
    print(f"Baseline GPU memory: {baseline_mem:.2f} MB")

    results = []

    for max_label in range(1, MAX_LABEL + 1):
        print(f"\n--- max_label={max_label} ---")

        # ---- onehot=True ----
        moving_seg_oh = Image.load_file(
            row['mov_label'],
            is_segmentation=True,
            is_onehot=True,
            max_seg_label=max_label,
        )
        moving_seg_oh_bi = BatchedImages([moving_seg_oh])
        oh_time, oh_mem = run_evaluate(deform, fixed_bi, moving_seg_oh_bi)
        print(f"  onehot   : time={oh_time:.4f}s  extra_mem={oh_mem:.2f}MB")
        # clean up
        del moving_seg_oh_bi, moving_seg_oh
        torch.cuda.empty_cache()
        gc.collect()

        # ---- onehot=False (genericlabel) ----
        moving_seg_gl = Image.load_file(
            row['mov_label'],
            is_segmentation=True,
            is_onehot=False,
            max_seg_label=max_label,
        )
        moving_seg_gl_bi = BatchedImages([moving_seg_gl])
        gl_time, gl_mem = run_evaluate(deform, fixed_bi, moving_seg_gl_bi)
        print(f"  generic  : time={gl_time:.4f}s  extra_mem={gl_mem:.2f}MB")
        # clean up
        del moving_seg_gl_bi, moving_seg_gl
        torch.cuda.empty_cache()
        gc.collect()

        results.append({
            'maxlabel':        max_label,
            'onehottime':      oh_time,
            'onehotmemory':    oh_mem,
            'noonehottime':    gl_time,
            'noonehotmemory':  gl_mem,
        })

    # write CSV
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    with open(OUTPUT_CSV, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['maxlabel', 'onehottime', 'onehotmemory', 'noonehottime', 'noonehotmemory'])
        writer.writeheader()
        writer.writerows(results)
    print(f"\nResults saved to {OUTPUT_CSV}")


if __name__ == '__main__':
    main()
