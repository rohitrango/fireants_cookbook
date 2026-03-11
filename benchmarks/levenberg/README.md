  # Run benchmark (takes a while for large N)
  python benchmark_memory.py --n-min 64 --n-max 512 --n-step 64

  # Plot results
  python plot_benchmark.py

  Or with custom paths:
  python benchmark_memory.py --output /tmp/mybench.csv
  python plot_benchmark.py --csv /tmp/mybench.csv --output /tmp/mybench.png
