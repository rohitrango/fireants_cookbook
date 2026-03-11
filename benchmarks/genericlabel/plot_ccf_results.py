import csv
import os
import math
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

HERE = os.path.dirname(__file__)
CSV_PATH = os.path.join(HERE, 'ccf_results.csv')
OUT_PATH = os.path.join(HERE, 'ccf_results.png')

maxlabels = []
oh_time, oh_mem = [], []
gl_time, gl_mem = [], []

with open(CSV_PATH, newline='') as f:
    for row in csv.DictReader(f):
        maxlabels.append(int(row['maxlabel']))
        oh_t = row['onehottime'];   oh_m = row['onehotmemory']
        gl_t = row['noonehottime']; gl_m = row['noonehotmemory']
        oh_time.append(float(oh_t) * 1000 if oh_t != 'nan' else float('nan'))
        oh_mem.append(float(oh_m)         if oh_m != 'nan' else float('nan'))
        gl_time.append(float(gl_t) * 1000 if gl_t != 'nan' else float('nan'))
        gl_mem.append(float(gl_m)         if gl_m != 'nan' else float('nan'))

# split into valid onehot range and oom range
oom_idx = next((i for i, v in enumerate(oh_time) if math.isnan(v)), len(oh_time))

fig, (ax_mem, ax_time) = plt.subplots(1, 2, figsize=(12, 4.5))
fig.suptitle('GenericLabel vs One-Hot Interpolation (CCF mouse atlas, ~582 labels)',
             fontsize=12, fontweight='bold')

# --- Memory ---
ax_mem.plot(maxlabels[:oom_idx], oh_mem[:oom_idx],
            '-', color='tab:orange', label='one-hot', linewidth=1.5)
ax_mem.axvline(maxlabels[oom_idx - 1], color='tab:orange', linestyle=':', alpha=0.7,
               label=f'OOM at label={maxlabels[oom_idx - 1]}')
ax_mem.plot(maxlabels[:oom_idx], gl_mem[:oom_idx],
            '--', color='tab:blue', label='genericlabel', linewidth=1.5)
ax_mem.set_xlabel('max label')
ax_mem.set_ylabel('peak GPU memory (MB)')
ax_mem.set_title('Memory Usage')
ax_mem.legend(fontsize=8)
ax_mem.xaxis.set_major_locator(ticker.MultipleLocator(100))
ax_mem.grid(True, alpha=0.3)

# --- Time ---
ax_time.plot(maxlabels[:oom_idx], oh_time[:oom_idx],
             '-', color='tab:orange', label='one-hot', linewidth=1.5)
ax_time.axvline(maxlabels[oom_idx - 1], color='tab:orange', linestyle=':', alpha=0.7,
                label=f'OOM at label={maxlabels[oom_idx - 1]}')
ax_time.plot(maxlabels[:oom_idx], gl_time[:oom_idx],
             '--', color='tab:blue', label='genericlabel', linewidth=1.5)
ax_time.set_xlabel('max label')
ax_time.set_ylabel('interpolation time (ms)')
ax_time.set_title('Interpolation Time')
ax_time.legend(fontsize=8)
ax_time.xaxis.set_major_locator(ticker.MultipleLocator(100))
ax_time.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUT_PATH, dpi=150)
print(f"Saved to {OUT_PATH}")
