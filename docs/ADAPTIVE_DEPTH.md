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
velocity. `initialization_shift` and the legacy `quantization_shift` record
Q7 initialization; the adapter rescales the gradient bound. The runner checks
`scaling_policy` and `output_bits` separately: `fixed`/31 for the original
backend, `adaptive_per_tensor`/32 for adaptive activations and propagated
gradients, and `fp32`/32 for the floating-point reference. The original backend uses 31-bit
output clipping; the adaptive variant uses a symmetric 32-bit budget and
straight-through saturation. Loss subtraction aligns scales. Parameter
storage remains Q7. RNG draw order can differ between arms. The intervention
is a bundle; a difference cannot identify the effect of any single change.

## Architecture and loss interventions

The follow-up to PR #68 tests whether normalizing activations, adding
identity paths or changing the classification objective improves the
16-layer model. These change different parts of training. A gain in one
arm does not establish a general effect of regularization.

```sh
cargo build --locked --release --example held_out
python3 experiments/validate_depth.py data/mnist reports/interventions-screen --interventions
python3 experiments/validate_depth.py data/mnist reports/interventions-confirm --interventions --full
```

Each command runs 30 trials: five treatments × three seeds × adaptive i32
and FP32. The short and full budgets are as above, both at depth 16.
The output directory must not already exist. `scores.csv` contains the
final validation percentage for each pair. JSON `architecture_kind`
appends the treatment name for non-plain runs.

| `--treatment` | BatchNorm | Identity shortcuts | Loss |
|---|---|---|---|
| `plain` | No | No | Half squared error |
| `bn` | Yes | No | Half squared error |
| `residual` | No | Yes | Half squared error |
| `ce` | No | No | Softmax cross-entropy |
| `combined` | Yes | Yes | Softmax cross-entropy |

For a single trial, from the repository root:

```sh
target/release/examples/held_out --dataset mnist --architecture cnn16 \
  --backend integer --adaptive --treatment combined --validation-only \
  --epochs 4 --batch-size 32 --train-limit 1024 --validation-limit 512 \
  --seed 4242 --lr-shift 7 --data-dir data/mnist --report reports/combined.json
```

Use `--backend fp32` in place of `--backend integer --adaptive` for the
matched scalar reference. Non-plain variants require validation-only mode
and one of the depth architectures. The official MNIST test is excluded.

- **BatchNorm** follows each convolution, before its ReLU or residual
  addition. Both implementations normalize over N,H,W per channel, initialize
  gain/offset to 1/0, and update them with SGD. Running population statistics
  use 1/8 new weight and freeze for validation. The integer adapter preserves
  the spatial layout until after normalization. The FP32 reference processes
  whole minibatches and restores sample-specific max-pool routes for backward.
- **Residuals** skip consecutive pairs of shape-preserving 1×1 convolutions,
  with a final singleton shortcut per stage. The first 3×3 convolution and
  pooling are outside the shortcuts. ReLU follows each addition. At depth 16
  this gives eight skips, retaining the original 16 convolutions and dense head.
- **Cross-entropy** consumes raw logits and hard labels. Both backends compute
  the unaveraged gradient `softmax(logits) - one_hot`; parameter updates
  average once over the batch. The squared-error arms retain the original
  127/128 target on the correct class. The adaptive gradient now subtracts
  in wide Q30 before choosing the result scale, avoiding premature saturation
  (e.g. −1.25 − 1 at Q30). Compare against the freshly run `plain` arm,
  not previously published Q7/adaptive results.

`cargo test --locked --test cnn_integration --test integer_research` checks
integer and independent FP32 logits and input gradients, running statistics,
the 16-layer layout, and loss-gradient headroom. The four-layer differential
fixture uses absolute tolerances 0.002 for scores and 0.003 for input gradients;
it is not a bound for arbitrary inputs or the full training trajectory.

### PR review: reproducibility correction

The original tables below describe the **pre-review binary** at `9fc0903`.
Validation consumed training RNG draws, so validation size could change
later updates. Those measurements are historical, not evidence for the
corrected 20-epoch trajectory. The current runner starts each integer
evaluation with seed `0x4556414c` and restores the thread's training RNG
on return or unwind. The shared softmax primitive now rounds cumulative
probability mass, which can also change the cross-entropy training path.
Later review fixes center the normalization backward projection and make
both CNN backends select the last maximum when logits tie. These affect
training updates and reported accuracy, respectively.

Run `cargo test --locked --example held_out validation_size` to compare
post-update predictions and the next training draw with zero, one and two
validation examples. `cargo test --locked --test integer_research constant`
checks exact cancellation in the Softmax and attention derivatives.

### Intervention screen (four epochs)

Final validation percentages, 1,024 training images and 512 validation
images. Columns for each seed show adaptive integer / matched FP32.

| Treatment | 1337 | 2027 | 4242 | Mean |
|---|---:|---:|---:|---:|
| Plain | 23.44 / 26.37 | 9.57 / 9.18 | 9.18 / 9.18 | 14.06 / 14.91 |
| BatchNorm | 21.88 / 20.31 | 12.89 / 26.37 | 27.54 / 30.86 | 20.77 / 25.85 |
| Residual | 10.16 / 9.57 | 26.76 / 26.56 | 36.91 / 42.19 | 24.61 / 26.11 |
| Cross-entropy | 69.34 / 70.12 | 9.18 / 9.18 | 9.57 / 9.18 | 29.36 / 29.49 |
| Combined | 75.59 / 76.76 | 66.41 / 67.38 | 65.04 / 57.62 | 69.01 / 67.25 |

The combined arm showed the strongest early learning on all three seeds
in both backends. This comparison cannot separate pairwise interactions.
No official test data were used. The screen was run on an Intel i9-13900HX,
x86_64 Linux, rustc 1.95.0, `cargo build --locked --release --example held_out`,
binary SHA-256 `7fc4d230e066b7baa266dd1f46591d0aecda272aa1142d58359fac3b35e122da`.

### Full intervention comparison (20 epochs)

The same binary, seeds, device and training-partition split were used
with `--interventions --full`: 8,192 training and 1,042 validation images.
All 30 trials completed. Counts below are correct predictions at epoch 20
out of 1,042, **adaptive integer / FP32**, verified against the diagonal
of each validation confusion matrix. Means are percentages across seeds.

| Treatment | 1337 | 2027 | 4242 | Mean (%) |
|---|---:|---:|---:|---:|
| Plain | 897 / 905 | 102 / 100 | 100 / 874 | 35.16 / 60.11 |
| BatchNorm | 903 / 896 | 899 / 896 | 940 / 938 | 87.72 / 87.33 |
| Residual | 102 / 100 | 944 / 955 | 960 / 969 | 64.17 / 64.75 |
| Cross-entropy | 938 / 945 | 100 / 100 | 100 / 958 | 36.40 / 64.08 |
| Combined | 995 / 1002 | 998 / 999 | 989 / 987 | **95.39 / 95.59** |

BatchNorm was the only individual treatment above 80% on every integer
seed. The combined model improved the integer mean by 60.24 percentage
points over plain adaptive training. Its worst seed was the original failure
case, 4242, now at 94.91% versus 9.60% plain adaptive. The mean deficit
to matched FP32 was 0.19 percentage points (six fewer correct predictions
across the three runs). No combined trial predicted just one class, versus
two of three plain integer trials. No reported validation outputs were
nonfinite or at the monitored integer extrema.

This demonstrates learning under the modified architecture and objective,
not a repair of the plain network by changing precision alone. The three
seeds reuse one development split. They do not measure independent test
accuracy, establish which pair of changes is necessary, or support timing
claims. No official test partition was accessed.
