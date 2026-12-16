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

The default is a constant learning rate of **`2^-4` (0.0625)**, 15 epochs,
seed 1337, batch size 32, and momentum 0.5. As in the rest of the library, the
optimizer averages each batch (including the partial last batch) before the
momentum update. For validation-only runs, leave the test argument out or pass
`-` in its place. The optional positional settings after the test argument are
`SEED EPOCHS LR_SHIFT TRAIN_PER_CLASS BACKEND WIDTH AUGMENTATION ACTIVATION EVALUATION`;
`LR_SHIFT` means `2^-LR_SHIFT`. For example, this runs the 9,000-image
fixed-grid screen at `2^-4`:

```sh
cargo run --locked --release --example cifar100 -- /path/to/train.bin - 1337 10 4 90
```

The example holds out 50 images per fine class from the 50,000-image training
partition with split seed `0x0123456789abcdef`. By default it trains on the
remaining 45,000 images. Validation uses its own rounding stream and evaluates
the same 5,000 images every time. The official test partition is opened after
the last update and evaluated once, over all 10,000 images.

## Models and arithmetic

The 320 input features are centered per-channel means over 4×4 patches and
locally normalized histograms of directed luminance gradients over 8×8 patches.
The classifier is `Linear(320,96) → ReLU → Linear(96,100)` on the default
`Sequential` backend. It trains on raw logits using the integer cross-entropy
from [#68](https://github.com/philsupertramp/integers/pull/68), with no separate
Softmax layer. Features, parameters and activations use 12 fractional bits.
The loss gradient is stochastically requantized to 16 fractional bits before
backward to give the batch accumulator headroom. Weight initialization and
reporting use floats; feature extraction, loss, forward, backward and optimizer
math are integer-only under [ADR-002](ARCHITECTURE_DECISIONS.md#adr-002--integer-training-arithmetic-boundary).

The `adaptive` backend uses [#68](https://github.com/philsupertramp/integers/pull/68)'s
integer `Affine` layers with adaptive 32-bit scales and late rounding, and
supports its integer `Norm::layer` between the hidden affine layer and ReLU.
Both operators are already compiled on `master` with default features.
The `fp32` backend matches either topology according to the given settings.
Optional training augmentation is `flip` (horizontal reflection) or `crop`
(reflection-pad by four pixels, random crop, and horizontal reflection with
probability 1/2). `mirror` evaluation compares the sum of original and
horizontally reflected logits, aligning the integer logits before summing.
Validation and test never consume the training augmentation stream.
Selecting `adaptive` or `fp32` defaults to the width, augmentation, hidden
layer and evaluation settings of the wider recipe. To run the original
FP32 control, specify `96 plain relu single` explicitly.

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

The frozen wider FP32 reference finished at **37.17%, 38.53%, and 37.94%**
on the full official test partition, in seed order (mean **37.88%**). The
corresponding adaptive integer runs are still in progress.
