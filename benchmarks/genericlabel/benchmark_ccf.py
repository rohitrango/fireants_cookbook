'''
Benchmark: genericlabel vs onehot interpolation on CCF mouse atlas (large label set).

Setup (exchanged from the WHS->CCF notebook):
  fixed  = WHS rat template (resampled to CCF space)
  moving = CCF mouse template

The CCF label map has non-contiguous integer labels (up to ~600M).
We remap them to contiguous range [0, N] via a lookup table passed as
seg_preprocessor, then sweep max_label from 1 to N:
  - onehot=True : track time + peak memory; on OOM stop tracking but continue
  - onehot=False: always track time + peak memory

Results written to ccf_results.csv.
'''
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'OASIS'))

import csv
import time
import gc
import torch
import numpy as np
import SimpleITK as sitk

from fireants.io.image import Image, BatchedImages
from fireants.registration.greedy import GreedyRegistration

FIXED_PATH   = '/mnt/rohit_data2/RodentAtlases/templates/rat_WHS_affineto_CCF_template_norm_resampled.nii.gz'
MOVING_PATH  = '/mnt/rohit_data2/RodentAtlases/templates/CCFv3_average_template_50micron_resampled.nii.gz'
LABEL_PATH   = '/mnt/rohit_data2/RodentAtlases/atlases/CCFv3_50micron.nii.gz'
OUTPUT_CSV   = os.path.join(os.path.dirname(__file__), 'ccf_results.csv')

N_WARMUP  = 2
N_REPEATS = 5


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def gpu_memory_mb():
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated() / 1024**2


def build_label_remap(label_path):
    '''Return (unique_labels_np, remap_fn) where remap_fn maps a torch tensor
    of original labels to contiguous 0..N.'''
    raw = sitk.GetArrayFromImage(sitk.ReadImage(label_path)).astype(np.int64)
    unique = np.unique(raw)
    print(f"Found {len(unique)} unique labels (max raw value: {unique.max()})")
    # build lookup table: value -> contiguous index
    lut = torch.zeros(int(unique.max()) + 1, dtype=torch.long)
    for new_idx, old_val in enumerate(unique):
        lut[int(old_val)] = new_idx
    lut = lut.cuda()

    def remap_fn(arr):
        # arr is a float tensor on cuda, shape [H,W,D]
        arr_long = arr.long().clamp(0, lut.shape[0] - 1)
        return lut[arr_long].float()

    n_labels = len(unique) - 1  # exclude background (index 0 after remap)
    return unique, remap_fn, n_labels


def run_evaluate(deform, fixed_bi, moving_seg_bi, baseline_mem):
    '''Warmup + timed evaluate. Returns (avg_time_s, avg_peak_extra_mem_mb).'''
    with torch.no_grad():
        for _ in range(N_WARMUP):
            out = deform.evaluate(fixed_bi, moving_seg_bi)
            del out
    torch.cuda.synchronize()
    gc.collect()

    times, peak_mems = [], []
    for _ in range(N_REPEATS):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = deform.evaluate(fixed_bi, moving_seg_bi)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        peak_mems.append(torch.cuda.max_memory_allocated() / 1024**2 - baseline_mem)
        del out
        gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return sum(times) / len(times), max(0.0, sum(peak_mems) / len(peak_mems))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    print("Loading intensity images...")
    fixed_img  = Image.load_file(FIXED_PATH)
    moving_img = Image.load_file(MOVING_PATH)
    fixed_bi   = BatchedImages([fixed_img])
    moving_bi  = BatchedImages([moving_img])
    print(f"Fixed shape : {fixed_img.shape}")
    print(f"Moving shape: {moving_img.shape}")

    print("\nRunning registration (WHS fixed, CCF moving)...")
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

    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    gc.collect()
    baseline_mem = gpu_memory_mb()
    print(f"Baseline GPU memory: {baseline_mem:.2f} MB")

    print("\nBuilding label remapping...")
    unique_labels, remap_fn, n_labels = build_label_remap(LABEL_PATH)
    print(f"N foreground labels: {n_labels}")

    results = []
    onehot_oom = False  # once True, skip onehot measurements

    for max_label in range(1, n_labels + 1):
        row = {'maxlabel': max_label,
               'onehottime': float('nan'), 'onehotmemory': float('nan'),
               'noonehottime': float('nan'), 'noonehotmemory': float('nan')}

        # ---- onehot=True ----
        if not onehot_oom:
            try:
                seg_oh = Image.load_file(
                    LABEL_PATH,
                    is_segmentation=True,
                    is_onehot=True,
                    max_seg_label=max_label,
                    seg_preprocessor=remap_fn,
                )
                seg_oh_bi = BatchedImages([seg_oh])
                oh_time, oh_mem = run_evaluate(deform, fixed_bi, seg_oh_bi, baseline_mem)
                row['onehottime']   = oh_time
                row['onehotmemory'] = oh_mem
                print(f"  [label={max_label:4d}] onehot  : time={oh_time*1000:.1f}ms  mem={oh_mem:.1f}MB")
                del seg_oh_bi, seg_oh
                torch.cuda.empty_cache()
                gc.collect()
            except torch.cuda.OutOfMemoryError:
                print(f"  [label={max_label:4d}] onehot  : OOM — stopping onehot tracking")
                onehot_oom = True
                torch.cuda.empty_cache()
                gc.collect()
            torch.cuda.synchronize()
        else:
            print(f"  [label={max_label:4d}] onehot  : skipped (OOM)")

        # ---- onehot=False (genericlabel) ----
        try:
            seg_gl = Image.load_file(
                LABEL_PATH,
                is_segmentation=True,
                is_onehot=False,
                max_seg_label=max_label,
                seg_preprocessor=remap_fn,
            )
            seg_gl_bi = BatchedImages([seg_gl])
            gl_time, gl_mem = run_evaluate(deform, fixed_bi, seg_gl_bi, baseline_mem)
            row['noonehottime']   = gl_time
            row['noonehotmemory'] = gl_mem
            print(f"  [label={max_label:4d}] generic : time={gl_time*1000:.1f}ms  mem={gl_mem:.1f}MB")
            del seg_gl_bi, seg_gl
            torch.cuda.empty_cache()
            gc.collect()
        except torch.cuda.OutOfMemoryError:
            print(f"  [label={max_label:4d}] generic : OOM")
            torch.cuda.empty_cache()
            gc.collect()
        torch.cuda.synchronize()

        results.append(row)

    # write CSV
    with open(OUTPUT_CSV, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['maxlabel', 'onehottime', 'onehotmemory',
                                                'noonehottime', 'noonehotmemory'])
        writer.writeheader()
        writer.writerows(results)
    print(f"\nResults saved to {OUTPUT_CSV}")


if __name__ == '__main__':
    main()
