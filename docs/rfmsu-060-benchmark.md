# RFMSU 0.6.0 benchmark

## Experimental protocol

Four real high-dimensional datasets (leukemia, ovarian, breast_cancer_chin,
crohn_burczynski) and two synthetic datasets (100 x 500 and 500 x 1000)
were evaluated with three stratified folds, ten trees, 13 candidate features,
maximum depth 4, seed 42, and sample and weighted bootstrap modes.
Training used one job. The automatic alias was evaluated separately but excluded
from aggregate timing comparisons to avoid duplicating its underlying class.

## Results

| Environment | Fits | Exact comparisons |
| --- | ---: | ---: |
| Cython, sample | 126 | 108/108 |
| Cython, weighted | 126 | 108/108 |
| Without Cython, both modes | 144 | 108/108 |
| Total | 396 | 324/324 |

All recorded equivalence comparisons passed, with maximum predicted probability
difference zero within each environment. This is not a direct cross-environment
comparison. The compiled numeric path check is not applicable without Cython.

### Accumulated training times with Cython (both modes)

| Variant | Seconds | Speedup vs Base | Reduction |
| --- | ---: | ---: | ---: |
| Base | 7183.114 | 1.00x | 0.00% |
| LD | 2649.606 | 2.71x | 63.11% |
| OPT | 597.107 | 12.03x | 91.69% |
| OPTCY | 515.071 | 13.95x | 92.83% |
| Fast | 348.157 | 20.63x | 95.15% |
| Fast2 | 189.594 | 37.89x | 97.36% |

### Accumulated training times without Cython (both modes)

| Variant | Seconds | Speedup vs Base | Reduction |
| --- | ---: | ---: | ---: |
| Base | 6784.741 | 1.00x | 0.00% |
| LD | 2496.349 | 2.72x | 63.21% |
| OPT | 545.663 | 12.43x | 91.96% |

Fast2 reduced aggregate training time relative to Fast by 36.76% for sample
bootstrap, 51.32% for weighted bootstrap and 45.54% overall.
Speedup is the ratio of summed fit times, not a mean of per-dataset ratios.
These single-configuration measurements are hardware- and workload-dependent.
They do not guarantee universal speedup or equivalence.

## Reproduction and provenance

The archived CSV and JSON files are under `docs/benchmarks/v0.6.0/` in the
source repository. Original experiment metadata retain the development version
string 0.5.0 and the actual source fingerprints; they were not rewritten after
versioning. The final runner was reformatted and its AST verified unchanged
apart from removal of an unused import. Its SHA256 changed from
`968256f05c2f318beb1f1061f856392e30334efbe49f29199825aca988fa8dde` to
`1cffc242a52bfc07fc309cee6b48bba5bbec9df17c6afe67453281283b823261`.
These are the pre/post-format runner hashes, not necessarily the hashes of
all original experimental runners.

Run the archive audit from the repository root:

```bash
python scripts/check_rfmsu_060_benchmark_archive.py
```

With the original ARFF datasets available, run the final benchmark in separate
compiled and uncompiled environments:

```bash
python examples/benchmark_rfmsu_060.py --data-dir /path/to/datasets \
    --trees 10 --folds 3 --k 13 --max-depth 4 --seed 42 \
    --bootstrap sample --bootstrap weighted --output-dir benchmark060
```

Use a separate output directory for each environment. Exact historical timings
are not expected to reproduce. Complete-run resume was verified; interrupted-run
recovery was not independently tested.
