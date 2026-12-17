# Integer-only CIFAR-100 baseline

Use the [official CIFAR-100 binary archive](https://www.cs.toronto.edu/~kriz/cifar.html).
The example reads the fine labels (100 classes) from the original planar RGB
records. The publisher's archive MD5 is `03b5dce01913d631647c71ecec9e9cb8`.
The extracted `train.bin` SHA-256 is
`f31298fc616915fa142368359df1c4ca2ae984d6915ca468b998a5ec6aeebf29`.
The extracted `test.bin` SHA-256 is
`d8b1e6b7b3bee4020055f0699b111f60b1af1e262aeb93a0b659061746f8224a`.

```sh
cargo run --locked --release --example cifar100 -- /path/to/train.bin /path/to/test.bin
```

The default is the **adaptive** 256-unit model below, with a constant learning
rate of **`2^-4` (0.0625)**, 25 epochs, seed 7477, batch size 32, and affine
momentum 0.5. The optimizer averages each batch (including the partial last
batch) before the momentum update. For validation-only runs, leave the test
argument out or pass `-` in its place. The optional positional settings are
`SEED EPOCHS LR_SHIFT TRAIN_PER_CLASS BACKEND WIDTH AUGMENTATION ACTIVATION EVALUATION`;
`LR_SHIFT` means `2^-LR_SHIFT`. For example, this runs the 9,000-image
fixed-grid screen at `2^-4`:

```sh
cargo run --locked --release --example cifar100 -- /path/to/train.bin - 1337 10 4 90 integer
```

The example holds out 50 images per fine class from the 50,000-image training
partition with split seed `0x0123456789abcdef`. By default it trains on the
remaining 45,000 images. Validation uses its own rounding stream and evaluates
the same 5,000 images every time. The official test partition is opened after
the last update and evaluated once, over all 10,000 images.

## Models and arithmetic

The 320 input features are centered per-channel means over 4×4 patches and
locally normalized histograms of directed luminance gradients over 8×8 patches.
The fixed-grid control is `Linear(320,96) → ReLU → Linear(96,100)` on the default
`Sequential` backend. The integer models train on raw logits using the integer cross-entropy
from [#68](https://github.com/philsupertramp/integers/pull/68), with no separate
Softmax layer. Features and initial affine parameters use 12 fractional bits.
The fixed-grid control also uses 12 fractional bits for its activations, and
stochastically requantizes loss gradients to 16 fractional bits before backward
to give the batch accumulator headroom. Weight initialization and
reporting use floats; feature extraction, loss, forward, backward and optimizer
math are integer-only under [ADR-002](ARCHITECTURE_DECISIONS.md#adr-002--integer-training-arithmetic-boundary).

The default classifier is `Affine(320,256) → LayerNorm → ReLU → Affine(256,100)`.
The `adaptive` backend uses [#68](https://github.com/philsupertramp/integers/pull/68)'s
integer `Affine` layers with adaptive 32-bit scales and late rounding, and its
integer `Norm::layer` between the hidden affine layer and ReLU.
Both operators are already compiled on `master` with default features.
The `fp32` backend matches either topology according to the given settings.
The default training augmentation `crop` reflection-pads by four pixels,
then takes a random crop and flips horizontally with probability 1/2. `flip`
uses horizontal reflection alone; `plain` disables augmentation. The default
`mirror` evaluation compares the sum of original and
horizontally reflected logits, aligning the integer logits before summing.
Validation and test never consume the training augmentation stream.
Selecting `integer` defaults to the fixed-grid control. `adaptive` and `fp32`
default to the wider recipe. To run the original FP32 control, specify
`96 plain relu single` explicitly.

## Learning-rate screen

Ten epochs on 90 training images per class, with 5,000 held-out validation
images. Balanced chance accuracy is **1.00%**. The official test file was not
passed during the screen.

| Constant rate | Seed 1337 | Seed 2027 |
| --- | ---: | ---: |
| `2^-2` | 19.84% | 19.26% |
| `2^-3` | 22.88% | 23.38% |
| **`2^-4`** | **23.18%** | **23.74%** |
| `2^-5` | 20.80% | 21.00% |

## Full held-out results: fixed-grid control and matched FP32

The full run used 450 training images per class, with 15 epochs at the frozen
rate and three fresh seeds. Top-1 accuracy:

| Seed | Integer validation at init | Integer validation at epoch 15 | Integer test | FP32 test |
| --- | ---: | ---: | ---: | ---: |
| 4242 | 0.72% | 32.72% | 3,235/10,000 (32.35%) | 3,234/10,000 (32.34%) |
| 5151 | 1.12% | 32.76% | 3,149/10,000 (31.49%) | 3,139/10,000 (31.39%) |
| 6262 | 1.00% | 31.74% | 3,125/10,000 (31.25%) | 3,124/10,000 (31.24%) |

Mean official test accuracy was **31.70% integer** and **31.66% FP32**. This
small difference is not evidence that integer arithmetic is more accurate.
The low absolute accuracy of both backends limits the claim to parity for
this small classifier. FP32 uses the same quantized input features, decoded
initial weights, training order, batch size, momentum, and epoch budget. Its
forward, max-shifted cross-entropy, gradients, and updates are independently
implemented in FP32.

At seed 4242, the neighboring integer rates `2^-3` and `2^-5` reached **30.84%**
and **31.92%** on validation at epoch 15, versus **32.72%** at `2^-4`. Both
neighboring runs were validation-only.

Reproduce the final evaluation with:

```sh
cargo build --locked --release --example cifar100
for seed in 4242 5151 6262; do
  for backend in integer fp32; do
    target/release/examples/cifar100 /path/to/train.bin /path/to/test.bin \
      "$seed" 15 4 450 "$backend" 96 plain relu
  done
done
```

The full integer control runs used `cd72231` (based on `master` at `49d471e`), Rust 1.95.0
on x86_64 Linux (Intel Core i9-13900HX), Cargo's release profile, and no
additional compiler flags or Cargo features. Each official-test run took
196.8–196.9 seconds end to end and used about 127 MiB peak process RSS under
the concurrent local workload. A two-epoch validation run on 9,000 training
images reproduced the same training counts, loss and validation counts after
the fixed-size chunk change for Rust 1.100 Clippy (`7f828bd`).

## Wider adaptive candidate

Changing the affine arithmetic alone did not remove the fixed-grid control's
accuracy ceiling. Without normalization or augmentation, the adaptive backend
at seed 1337 reached 32.00% validation with 96 units and 15 epochs at `2^-4`.
With 256 units and 20 epochs it reached 33.50% at `2^-4` and 31.52% at `2^-3`.
Adding horizontal flips to the `2^-4` run, at the same seed and budget, raised
its validation accuracy to 35.30% (+1.80 percentage points). These runs used
all 45,000 training and 5,000 validation rows; no official test data was evaluated.

The development screen used only the training partition. At seed 2027 the
256-unit FP32 model with layer normalization and crop/flip reached 38.10%
validation accuracy after 25 epochs at `2^-4`, versus 37.66% at `2^-5`
(single-view evaluation). A separate matched, flip-only comparison with the
same width and normalization at `2^-5` after 20 epochs reached **38.06%
adaptive integer vs 37.22% FP32** on validation. That single-seed result
does not establish an accuracy advantage.

Before the holdout runs, the candidate was fixed at width 256, 25 epochs,
constant `2^-4`, crop/flip, layer normalization and mirror evaluation.
The confirmation pairs the adaptive integer backend and FP32 at each fresh
seed. A neighboring-rate run at `2^-5` is validation-only.

```sh
cargo build --locked --release --example cifar100
for seed in 7477 8581 9697; do
  for backend in adaptive fp32; do
    target/release/examples/cifar100 /path/to/train.bin /path/to/test.bin \
      "$seed" 25 4 450 "$backend" 256 crop layer-norm mirror
  done
done
target/release/examples/cifar100 /path/to/train.bin - \
  7477 25 5 450 adaptive 256 crop layer-norm mirror
```

The official test partition was previously used for the fixed-grid control.
The wider candidate's settings came from validation runs; the new seed set
does not make the official images a new independent dataset.

| Seed | Adaptive validation, epoch 25 | Adaptive integer test | Matched FP32 test |
| --- | ---: | ---: | ---: |
| 7477 | 38.22% | 3,717/10,000 (37.17%) | 3,717/10,000 (37.17%) |
| 8581 | 38.88% | 3,840/10,000 (38.40%) | 3,853/10,000 (38.53%) |
| 9697 | 38.82% | 3,775/10,000 (37.75%) | 3,794/10,000 (37.94%) |

Mean official test accuracy was **37.77% adaptive integer** and **37.88% FP32**.
The integer result improved by **6.08 percentage points** over the original
integer control across the two seed sets (not a paired comparison between
recipes). Each wider run predicted all 100 classes. For seed 7477, halving the
rate to `2^-5` gave **37.86% validation** vs **38.22%** at `2^-4`. At `2^-4`
the three integer endpoint losses were 2.4438–2.4471. These runs support a
constant rate for this recipe and budget; the modest absolute accuracy and
small test gap do not establish parity for larger architectures.

The wider runs used the exercise code in `9348421`, built with `--release
--no-default-features` on the same Rust 1.95.0 and host. The three adaptive
runs took 1,784–1,788 seconds and used about 280 MiB peak process RSS. The
FP32 runs took about 229 seconds and used about 274 MiB. Runs were concurrent,
with adaptive pinned to performance cores and FP32 pinned to efficiency cores.
These are observed run times on this host rather than a controlled speed ratio.

## ResNet-style spatial models

The spatial presets train directly on 32×32 planar RGB pixels, represented
exactly as `(pixel − 128) / 128`. They use a 3×3 convolutional stem, then
three stages with widths `W`, `2W`, `4W`. Max pooling and 1×1 transitions
change size between stages; the shortcuts are identities within a stage.
The branch uses adaptive spatial `Affine`, integer `Norm::batch`, ReLU,
and logits cross-entropy, with no Cargo feature gates.

| `--architecture` | Block used in each stage |
| --- | --- |
| `residual` | One residual block with two padded 3×3 convolutions |
| `residual-deep` | Two of those residual blocks |
| `bottleneck` | One residual block with 1×1 reduction, 3×3 convolution at half width, and 1×1 expansion |
| `plain-spatial` | The `residual` layers with the shortcut additions removed |
| `resnet20` | Three basic blocks per stage, projected transitions and global average pooling (details below) |

Use the leading model selector before the dataset path. The compact models' default
settings are width 12, 15 epochs, constant `2^-4`, crop/flip, BatchNorm,
and single-view evaluation. `--architecture mlp` selects the original dense
control. To repeat the short paired Rust run:

```sh
cargo build --locked --release --example cifar100
for arch in residual plain-spatial; do
  for backend in adaptive fp32; do
    target/release/examples/cifar100 --architecture "$arch" /path/to/train.bin - \
      7477 3 4 12 "$backend" 12 crop batch-norm single
  done
done
```

### CIFAR ResNet-20 experiment

`--architecture resnet20` defaults to width 16 and 25 epochs at constant
`2^-4`. Unlike the compact models, its padded 3×3 stem preserves 32×32
resolution. Each stage has three two-convolution blocks. The first block
in stages two and three downsamples to 16×16 and 8×8 respectively, using
a learned stride-two 1×1 convolution and BatchNorm on the shortcut. The
main path samples even rows and columns after the first padded convolution
and before normalization. This computes unused sites too; the runner is
a correctness baseline for future strided kernels.

The classifier averages each final 8×8 channel before the 100-way linear
layer. The integer mean sums in Q30 and divides by 64 with a single
nearest rounding (ties away from zero) at the finest fitting scale up to
Q30. Backward distributes each gradient over 64 sites with the same rule.

Use `step200` instead of a numeric learning-rate shift to test the schedule
on either backend. Epochs 1–5 use shifts 7, 6, 5, 4, 3 respectively; epochs
6–100, 101–150, 151–180 and 181–200 use shifts 3, 6, 9 and 12. Shorter runs
use a prefix of the schedule. Affine momentum stays at 0.5, with the same
batch size, augmentation and loss as the compact control.

```sh
cargo build --locked --release --example cifar100
for backend in adaptive fp32; do
  target/release/examples/cifar100 --architecture resnet20 /path/to/train.bin - \
    2027 5 step200 450 "$backend" 16 crop batch-norm single
done
```

For the full schedule replace `5 step200` with `200 step200`. For a matched
constant-rate comparison use `200 4`. Measure fine-label top-1 on the
5,000 validation images before selecting a recipe for official testing.

The shared `nn::training::Trainer` drives indexed batches for any
`TrainableModel`; `Sequential` implements that contract, and the CIFAR
reference backends adapt it without moving their independent backward/update
math into the runner. `INTEGER_PROFILE=1` reports model/dataset setup, input
preparation, training, validation, and hottest top-level layer timings
(forward + backward + update for `Sequential`, whole reference batch for the
independent FP32 oracles). `INTEGER_TIME_BUDGET_SECS` stops cleanly after
the next completed validation when the budget is reached; it never evaluates
the optional official test file on a budget stop. Example:

```sh
INTEGER_PROFILE=1 INTEGER_TIME_BUDGET_SECS=900 \
  target/release/examples/cifar100 --architecture resnet20 \
  /path/to/train.bin - 2027 200 step200 450 adaptive 16 crop batch-norm single
```

Set `INTEGER_CHECKPOINT_PATH=/path/to/run.ckpt` to atomically save model,
optimizer, normalization and sampler/RNG state after every completed epoch.
To continue from that checkpoint, keep the same training/data configuration,
increase the epoch target if desired, and set `INTEGER_RESUME=1`. Resume
rejects a changed config or CIFAR training-file fingerprint. Checkpoints are
safe-boundary snapshots: killing a run mid-epoch leaves the last completed
epoch intact, and that partial epoch is replayed after resume. The training
file fingerprint is FNV-1a over the verified binary records; the checkpoint
also binds to the supplied train/test paths and model/training settings.

```sh
INTEGER_CHECKPOINT_PATH=/path/to/run.ckpt \
INTEGER_TIME_BUDGET_SECS=900 \
  target/release/examples/cifar100 --architecture resnet20 \
  /path/to/train.bin - 2027 200 step200 450 adaptive 16 crop batch-norm single

INTEGER_CHECKPOINT_PATH=/path/to/run.ckpt INTEGER_RESUME=1 \
  target/release/examples/cifar100 --architecture resnet20 \
  /path/to/train.bin - 2027 200 step200 450 adaptive 16 crop batch-norm single
```

Budgeted runs without `INTEGER_CHECKPOINT_PATH` report `checkpoint=none` and
are bounded pilots, not resumable experiments. Do not treat them as equivalent
to a full epoch budget.
Crop preparation now reuses one scratch image per minibatch rather than
allocating one per training row. This is an allocation reduction, not yet a
measured end-to-end speedup. A smoke run (`fp32`, width 1, 100 training rows,
one epoch, one-second budget) reported model init 0 ms, dataset load 45 ms,
training 55 ms, validation 751 ms, and stopped after epoch 1 at 1.6 s total.
This only verifies profiler/budget behavior; the deliberately tiny model is
not an accuracy or representative performance result.

A separate ResNet-20 profile smoke at width 2 and 100 training examples
reported 411 ms for training (four batches), with the five hottest top-level
integer residual blocks at 35–58 ms each; initial/final validation took
7.3/8.1 s on this shared laptop. The validation-dominated, tiny-width run
is evidence that stage profiling and budgeted checkpointing work, not a
representative ResNet-20 throughput estimate. The model-level integer
convolution fast path was separately compared to its wide fallback: on the
same short seed-2027 adaptive residual validation workload, all printed
metrics matched, and optimized timings were 45.88/47.12 s versus 80.64/92.53 s
for the fallback. See the caveats and exact setup in the prior kernel
benchmark section; do not generalize this validation-heavy ratio to training.

**Compute-budget update (2026-12-16):** A paired 5-epoch run on the laptop
was stopped during its first training epoch, after both backends reported
the same initialization validation result (53/5,000, 1.06%). It produced
no trained-epoch accuracy, loss, or runtime comparison and accessed no
official test data. The shared trainer, per-layer profiling, epoch-boundary
budget and exact-resume checkpoints were added afterwards. A seven-replicate
batch Conv2D experiment at batch 32, 3×32×32 input, 16 output channels and a
3×3 kernel measured 324.5 ms for direct-buffer batching vs 319.4 ms for the
per-sample reference (eight iterations per replicate). Because the candidate
was slower, it was removed. Further optimization needs profiling at intended
ResNet-20 widths and repeated controlled evidence of benefit. Schedule another
bounded validation pilot only after estimating its cost from those profiles.
Do not extrapolate compact-model timings to ResNet-20.

The generic `Trainer::fit_epochs` contract is implemented by framework
`Sequential` and by the CIFAR example's integer, adaptive, FP32 MLP and spatial
reference `Backend`. The no-dataset example regression
`generic_trainer_profiles_budgets_and_resumes_each_cifar_architecture_family`
exercises profiling, zero-budget epoch-boundary stop/checkpoint and exact
two-epoch resumed-state parity for MLP/integer, MLP/adaptive, MLP/FP32,
residual, deep residual, bottleneck, plain-spatial, ResNet-20/adaptive and
ResNet-20/FP32. Library tests
separately round-trip checkpoint state for every built-in `Module` family and
verify a composed experimental `Sequential` containing spatial, dense,
normalization, residual and activation modules. This covers the repository's
current trainable implementations and representative compositions, not
arbitrary future third-party models: custom `TrainableModel`s must implement
their own state codecs and include sampler/RNG state in the checkpoint
callback.

Run the architecture-family acceptance test and inspect its generated layer
timings with:

```sh
cargo test --locked --example cifar100 --no-default-features \
  generic_trainer_profiles_budgets_and_resumes_each_cifar_architecture_family \
  -- --nocapture
```

In the debug test build, two-row synthetic ResNet-20/adaptive training showed
top-level residual blocks at roughly 2.0–3.3 ms. Composite `Residual` timing
also includes nested body/projection forward, backward and update entries, so
the timed affine convolutions can be distinguished from shortcut and block
overhead. Nested timings are inclusive within their parent block and must not
be summed again with parent timings. The FP32 reference reported about 16 ms
for the whole batch. These
timings confirm architecture-specific nested profiling and identify residual
convolutions as follow-up targets. Tiny synthetic input and debug flags make
them unsuitable for throughput comparisons or optimization claims.

### Compact model checks

Both Rust backends use the same decoded initial parameters, augmentation,
ordering, and minibatches. Seed 7477, 1,200 training images (12 per class),
and all 5,000 validation images, at epoch 3:

| Model | Adaptive integer | Matched scalar FP32 |
| --- | ---: | ---: |
| `residual` | 284/5,000 (5.68%) | 236/5,000 (4.72%) |
| `plain-spatial` | 288/5,000 (5.76%) | 265/5,000 (5.30%) |

These are early-learning checks, not a basis for ranking the architectures
or claiming integer superiority. The release runs used Rust 1.95.0 and
the i9-13900HX x86_64 host above. The adaptive residual run took 162 s end
to end and peaked at about 227 MiB RSS under concurrent execution.

### Full-training FP32 architecture screen

A separate PyTorch 2.10.0/CUDA 12.8 reference on an RTX 4070 Laptop GPU used
the same 45,000/5,000 split, full-sized RGB, padded in-block convolutions,
single-view evaluation, crop/flip, SGD with batch 128, momentum 0.5 and
constant `2^-4`. It used native FP32 initialization and BatchNorm, so it
is a topology screen, not the matched Rust arithmetic comparison above.

| Topology | Width | Seed | Epochs | Validation |
| --- | ---: | ---: | ---: | ---: |
| Residual | 8 | 7477 | 15 | 38.06% |
| Residual | 12 | 7477 | 15 | 42.40% |
| Plain, matched width | 12 | 7477 | 15 | 39.56% |
| Deep residual | 8 | 7477 | 15 | 36.74% |
| Residual | 12 | 2027 | 25 | 45.00% |
| Residual | 16 | 2027 | 25 | 49.60% |
| Bottleneck | 16 | 2027 | 25 | 44.52% |

The full-training FP32 screen favors the wider basic residual model at
these settings. At width 16 the bottleneck uses about 1.13 million forward
convolution/affine multiply-accumulates per image versus 3.27 million for the
basic residual model. That is an operation count, not a measured runtime
speedup. The narrow deep variant did not beat the single-block model.
Neither screen accessed the official test partition.

### Full-data native integer vs matched Rust FP32

The width-16 `residual` pair used all 45,000 training images, batch 32,
seed 2027, crop/flip and a constant `2^-4`. Both started at 62/5,000 on
single-view validation. At the scheduled endpoint (epoch 25):

| Rust backend | Validation top-1 | Training loss | Elapsed | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Adaptive integer | 2,416/5,000 (48.32%) | 1.8419 | 13,975.6 s | 254 MiB |
| Scalar FP32 | 2,456/5,000 (49.12%) | 1.8208 | 10,858.3 s | 178 MiB |

Both predicted all 100 classes. The integer model finished 0.80 percentage
points behind the matched reference on this seed. This comparison uses the
Rust FP32 implementation, not the PyTorch screen. The official test file
was omitted. Reproduce with:

```sh
cargo build --locked --release --example cifar100
for backend in adaptive fp32; do
  target/release/examples/cifar100 --architecture residual /path/to/train.bin - \
    2027 25 4 450 "$backend" 16 crop batch-norm single
done
```

The runs used `b8bca2d`, Rust 1.95.0, Cargo release defaults, no extra
flags, on the i9-13900HX Linux host above, concurrently pinned to logical
CPUs 0 and 2. The integer convolution uses exact shared-scale products and
bounded i64 partial sums, restoring the Q60 scale before quantization.
It retains the original wide traversal when the bounds cannot guarantee
exactness, scales cannot be shared losslessly, or early rounding is requested.

On logical CPU 4, a short end-to-end comparison used the same adaptive
command with `2027 1 4 4` (400 training images, validation before and after).
In run order, the original `f93f048` took 80.64 s, the optimized kernel
took 45.88 s and 47.12 s, and the original took 92.53 s. All four printed
identical epoch metrics. This validation-heavy workload ran alongside
other jobs; its timing does not measure full-epoch training speedup.

For official-test confirmation, freeze the same width, learning rate,
epoch budget and single-view evaluation across the three MLP comparison
seeds. Evaluate only the final epoch:

```sh
for seed in 7477 8581 9697; do
  for backend in adaptive fp32; do
    target/release/examples/cifar100 --architecture residual \
      /path/to/train.bin /path/to/test.bin "$seed" 25 4 450 "$backend" \
      16 crop batch-norm single
  done
done
```
