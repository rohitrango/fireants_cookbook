import csv
import os
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

HERE = os.path.dirname(__file__)
CSV_PATH = os.path.join(HERE, 'results.csv')
OUT_PATH = os.path.join(HERE, 'results.png')

maxlabels, oh_time, oh_mem, gl_time, gl_mem = [], [], [], [], []
with open(CSV_PATH, newline='') as f:
    for row in csv.DictReader(f):
        maxlabels.append(int(row['maxlabel']))
        oh_time.append(float(row['onehottime']) * 1000)   # ms
        oh_mem.append(float(row['onehotmemory']))          # MB
        gl_time.append(float(row['noonehottime']) * 1000)
        gl_mem.append(float(row['noonehotmemory']))

fig, (ax_mem, ax_time) = plt.subplots(1, 2, figsize=(11, 4.5))
fig.suptitle('GenericLabel vs One-Hot Interpolation (OASIS seg35)', fontsize=13, fontweight='bold')

# --- Memory ---
ax_mem.plot(maxlabels, oh_mem, 'o-', color='tab:orange', label='one-hot', linewidth=2, markersize=4)
ax_mem.plot(maxlabels, gl_mem, 's--', color='tab:blue', label='genericlabel', linewidth=2, markersize=4)
ax_mem.set_xlabel('max label')
ax_mem.set_ylabel('extra GPU memory (MB)')
ax_mem.set_title('Memory Usage')
ax_mem.legend()
ax_mem.xaxis.set_major_locator(ticker.MultipleLocator(5))
ax_mem.grid(True, alpha=0.3)

# --- Time ---
ax_time.plot(maxlabels, oh_time, 'o-', color='tab:orange', label='one-hot', linewidth=2, markersize=4)
ax_time.plot(maxlabels, gl_time, 's--', color='tab:blue', label='genericlabel', linewidth=2, markersize=4)
ax_time.set_xlabel('max label')
ax_time.set_ylabel('interpolation time (ms)')
ax_time.set_title('Interpolation Time')
ax_time.legend()
ax_time.xaxis.set_major_locator(ticker.MultipleLocator(5))
ax_time.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUT_PATH, dpi=150)
print(f"Saved to {OUT_PATH}")
