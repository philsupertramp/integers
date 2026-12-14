# Paired adaptive-depth validation (#38, #41)

The [Iris and reduced MNIST smoke runs](INTEGER_RESEARCH.md) used two
convolutions and cannot establish stability at depth. This validation ports
the He-v2 architecture and FP32 control from `e93b4d8` (PR #58) to `master`
`e6a43ba`. The training code uses the current default integer backend as
the control, not a reconstruction of its historical scores.

```sh
cargo build --locked --release --example held_out
python3 experiments/validate_depth.py data/mnist reports/depth-screen
python3 experiments/validate_depth.py data/mnist reports/depth-confirm --full
```

Each invocation requires a new output directory. The script checks training
IDX hashes and records the binary checksum, parameters and job list. Each job
writes its own JSON and log. It rejects test access, nonfinite results, or
incomplete comparisons before writing `scores.csv`. Use `--workers N` to
control parallelism; simultaneous runs are **not** timing benchmarks.

## Comparisons

- **Screen:** 4/8/12/16/20 convolutions × seeds 1337/2027/4242 × original
  integer, adaptive integer and independent scalar FP32. Four epochs with
  1,024 training and 512 validation examples. This checks execution and
  early learning only.
- **Confirmation:** 16 convolutions × the same seeds and backends. Twenty
  epochs, 8,192 training and 1,042 validation examples. Report final accuracy,
  not best epoch. Use the #38 exploratory learning criterion (integer and
  FP32 means ≥80%, integer within 5 percentage points of FP32 or better).
  To claim a stability improvement, also require a better adaptive mean and
  worst seed than the paired original integer runs, and recovery to ≥80%
  on the original seed 4242 failure case. An FP32 failure makes the paired
  learning comparison inconclusive. These are exploratory criteria, not
  a generalization test or a change to ADR-004.

All runs use the same seeded training-partition split, sample order,
batch size 32, He-v2 Q7 initial parameters, squared error, upstream gradient
clip of 64 in decoded units, learning rate 1/128 and momentum 1/2. Each stage
has a valid 3×3 convolution then 1×1 convolutions, ReLU after each and 2×2
max pool at the end. Stage widths are 4 and 8; the head is 200→64→10.
No residuals, BatchNorm or cross-entropy are introduced in this comparison.

`--adaptive` switches the convolution and dense layers together to wide
reductions, adaptive i32 output and propagated-gradient scaling, and grouped
velocity. The reported shift and clip are the initialization/base Q7 values;
the adapter rescales the gradient bound. The original backend uses 31-bit
output clipping; the adaptive variant uses a symmetric 32-bit budget and
straight-through saturation. Loss subtraction aligns scales. Parameter
storage remains Q7. RNG draw order can differ between arms. The intervention
is a bundle; a difference cannot identify the effect of any single change.
