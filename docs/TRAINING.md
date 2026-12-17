# Training orchestration coverage

## Supported framework boundary

For this inventory, “framework-provided architecture” means a model assembled
from the 15 built-in `nn::Module` implementations below and the eight
checked-in `TrainableModel` implementations. The default `Sequential` accepts
only modules declaring `IntegerOnly`; `FloatingPoint` modules require explicit
`Sequential::new_experimental_float()`. `Unverified` custom modules fail closed
in the default sequential path. `Trainer` rejects a profiled batch when a
user-defined `TrainableModel` returns no timing entry. Each custom adapter still
owns the completeness of its model-state codec and caller-owned sampler state;
Trainer cannot infer omitted optimizer or external RNG state.

| Built-in module | Declared training arithmetic | P/B/exact disk-resume execution evidence |
| --- | --- | --- |
| `Linear` | Integer-only | composed experimental-float module stack |
| `ReLU` | Integer-only | integer Conv2D/Pool/ReLU stack |
| `Conv2D` | Integer-only | integer Conv2D/Pool/ReLU stack and composed stack |
| `MaxPool2D` | Integer-only | integer Conv2D/Pool/ReLU stack |
| `Flatten` | Integer-only | integer Attention stack and composed stack |
| `Dropout` | Integer-only | composed experimental-float module stack |
| `BatchNorm1D` | Floating-point; experimental mode only | composed experimental-float module stack |
| `BatchNorm2D` | Floating-point; experimental mode only | composed experimental-float module stack |
| `Softmax` | Floating-point; experimental mode only | composed experimental-float module stack |
| `Affine` | Integer-only | integer Attention stack and composed stack |
| `Norm` | Integer-only | composed experimental-float module stack |
| `Residual` | Depends on contained modules; integer-only when its body is integer-only | composed experimental-float stack and CIFAR-100 spatial matrix |
| research `Softmax` | Integer-only | integer Attention stack |
| `Gelu` | Integer-only | composed experimental-float module stack |
| `Attention` | Integer-only | integer Attention stack |

These are coverage compositions, not all possible module permutations. All
15 built-in module state codecs also have independent round-trip coverage.
`tests/support/trainer_conformance.rs::assert_trainer_conformance` is the
reusable generic test harness. It compares
two uninterrupted epochs with a zero-budget stop and disk checkpoint resume,
restores both model state and caller-owned external state, and checks profiling
at every epoch boundary. It is called by every checked-in example adapter
regression: once for each of the 13 CIFAR-100 configurations; for each of the
59 held-out configurations; and for each supported XOR, Iris, roadmap,
MNIST-CNN, MNIST-NN, and feature-gated legacy CIFAR adapter case. The in-library
`custom_trainable_model_conformance_profile_budget_and_disk_resume` and
`reusable_conformance_harness_covers_builtin_sequential_compositions` tests
exercise the contract with a custom model plus integer Conv2D, integer
Attention, and composed experimental-float `Sequential` stacks. The custom
model regression includes a momentum accumulator in the saved state; exact
two-epoch resumed parity detects an omitted optimizer field, and malformed
truncated state is rejected. It also verifies that missing timing entries fail
closed. This is a template for custom adapters, not proof for third-party
codecs that have not adopted and passed it.

## Shared interface

`nn::training::Trainer` accepts any `TrainableModel`. Current implementations
are `nn::Sequential`, the CIFAR-100 example's private `Backend` (integer,
adaptive and FP32 models), plus the XOR, Iris, legacy CIFAR-10, MNIST-CNN, and
held-out experiment adapters.
Models retain ownership of their loss/backward/update rules and state codecs;
data pipelines own sampling and RNG state through the epoch-boundary checkpoint
callback.

The CIFAR-100 regression
`generic_trainer_profiles_budgets_and_resumes_each_cifar_architecture_family`
checks MLP integer/adaptive/FP32 and all spatial variants: residual,
deep-residual, bottleneck, plain-spatial, and ResNet-20 adaptive/FP32. It
profiles each path, stops after one epoch with a zero budget, checkpoints,
resumes, and compares final model state with an uninterrupted two-epoch run.
Library tests round-trip checkpoint state for all 15 built-in `Module`
families. A separate composed `Sequential` regression covers spatial,
dense, normalization, residual and activation modules.

`examples/xor.rs` adapts its MSE training step to `TrainableModel` and uses the
shared `Trainer`. Its regression checks profiling, a zero-budget epoch stop,
disk checkpoint save/load, and exact two-epoch uninterrupted versus
checkpoint-resumed state. The executable supports `INTEGER_PROFILE`,
`INTEGER_TIME_BUDGET_SECS`, `INTEGER_CHECKPOINT_PATH`, `INTEGER_RESUME`, and
`INTEGER_EPOCHS`; budget stops occur after a completed/checkpointed epoch.

`examples/iris.rs` now uses an MSE adapter with online (batch-size-one)
updates, retaining its per-epoch shuffle, test evaluation and integer-only
network. It saves the shuffle RNG with epoch checkpoints; its synthetic
regression checks profiling, a zero-budget boundary, disk checkpoint save/load,
and exact resume. Its CLI uses the same profile/budget/checkpoint/resume
variables and binds resume
to the train-data fingerprint, split paths and optimizer settings.

`examples/integer_roadmap.rs` uses `Trainer::train_epoch` for each candidate
update, preserving its fixed rotating batch order and four precision/rounding
conditions. It supports the shared profile, budget, checkpoint and resume
variables, with one checkpoint per candidate and a fingerprint over both
splits. Its regression covers all four candidate configurations, profiling,
zero-budget boundary behavior, disk checkpoint save/load and exact resume
parity.

`examples/mnist_nn/main.rs` now adapts its one-hot MSE objective to
`TrainableModel`, preserving shuffled training subsets, mini-batches, fixed
evaluation samples and patience-based early stopping. Its checkpoints retain
the RNG, evaluation subset and patience streak. The synthetic regression tests
profiled batch training, a zero-budget stop, disk checkpoint save/load and exact
two-epoch resume; runtime controls use the shared `INTEGER_*` variables.

`examples/mnist/main.rs` now routes its convolutional network through a
`TrainableModel` adapter retaining the existing cross-entropy-gradient update,
sampled training subset, fixed eval subset, and patience stop. Checkpoints
preserve the sampler RNG, eval subset, and patience streak. A small synthetic
CNN regression checks layer profiling, a zero-budget boundary, disk checkpoint
save/load and exact two-epoch resumed state; runtime controls use the shared
`INTEGER_*` variables.

`examples/cifar/main.rs` now uses a `TrainableModel` adapter around its
legacy CIFAR-10 CNN and routes its sampled cross-entropy training through
`Trainer`. Checkpoints bind the train/test paths and split fingerprint, and
preserve the shuffle RNG, evaluation subset, and patience streak. A synthetic
adapter regression covers profiling, zero-budget stopping, disk checkpoint
save/load, and exact resume.
This legacy network deliberately uses `new_experimental_float()` with BatchNorm
and Softmax, so integration does not make its runtime arithmetic ADR-002
integer-compliant.

`examples/held_out.rs` now routes each configured backend and architecture
through a runner adapter and `Trainer`. Its checkpoint codec includes both the
integer model and the selected FP32 reference state (dense MLP or reference CNN),
plus sampler RNG state; resume is bound to the run configuration and data/split
fingerprint. The regression checks profiling, zero-budget stopping, and exact
resume for integer dense, FP32 dense, and FP32 CNN paths. Run controls are
`INTEGER_TIME_BUDGET_SECS`, `INTEGER_CHECKPOINT_PATH`, and `INTEGER_RESUME`;
existing CLI options still select profiling and run configuration. FP32
profiling is whole-batch diagnostic timing, while integer profiling includes
layer timings.

## Remaining coverage limits

The checked-in training entry points now route their tested training paths
through `Trainer`; this is not proof of every arbitrary custom `Module`,
external architecture, feature combination, or dataset run. In particular,
the legacy CIFAR-10 example deliberately enables FP BatchNorm/Softmax and is
not ADR-002 integer-compliant. Dataset-backed MNIST/CIFAR runtime smoke remains
unavailable without external datasets.

## Profile / budget / resume coverage matrix

`P/B/R` means the path has a regression for profiling, a zero-duration budget
stop at a safe epoch boundary, and exact checkpoint-resume state parity.

### `TrainableModel` implementation audit

The repository currently has eight implementations. This table maps each
implementation to a regression that exercises its checked-in training path;
the separate rows below enumerate architecture/backend matrices implemented
by the CIFAR-100 and held-out adapters. The reusable helper is called directly
for custom test adapters and built-in `Sequential` compositions; example-local
adapter tests apply the same P/B/checkpoint-file/state-parity contract because
their model factories and data fixtures are private to each example target.

| Implementation | Path covered by regression | P/B/exact-resume regression |
| --- | --- | --- |
| `nn::Sequential` | integer convolutional, integer attention, and composed experimental-float module stacks | `convolutional_sequential_checkpoint_resumes_exactly_with_sampler_rng`, `attention_sequential_profiles_budget_stops_and_resumes_exactly`, `composed_spatial_dense_norm_residual_checkpoint_resumes_exactly` |
| `examples/cifar100.rs::Backend` | MLP and five spatial families across tested backends | `generic_trainer_profiles_budgets_and_resumes_each_cifar_architecture_family` |
| `examples/cifar/main.rs::CifarModel` | legacy experimental-float CNN | `cifar_adapter_profiles_budget_stops_and_resumes_exactly` (requires `parquet-support,image-decode`) |
| `examples/mnist/main.rs::CnnModel` | integer CNN | `cnn_trainer_profiles_budget_stops_and_resumes_exactly` |
| `examples/mnist_nn/main.rs::MnistMseModel` | integer dense MSE network | `mnist_mse_trainer_profiles_budget_stops_and_resumes_exactly` |
| `examples/iris.rs::IrisModel` | integer dense MSE network with online updates | `iris_online_training_profiles_and_resumes_exactly_at_budget_boundary` |
| `examples/xor.rs::XorModel` | integer dense MSE network | `xor_training_checkpoint_resumes_exactly` |
| `examples/held_out.rs::HeldOutRunner` | dense/CNN, depth, backend, and treatment matrices | `held_out_adapters_profile_budget_and_resume_integer_and_fp32`, `held_out_depth_architecture_backend_matrix_profiles_budgets_and_resumes` |

Every listed training-path regression now exercises checkpoint-file save/load
before exact resume, including the integer convolution and attention
`Sequential` stacks. Audit result: all eight implementations have a matching
regression; the CIFAR-100 matrix covers 13 architecture/backend cases, and the
held-out matrix covers 19 base plus 40 treatment/backend/depth cases. No
additional checked-in architecture/backend combination was left without
profile, budget-stop, and exact disk-resume evidence. This does not cover every
possible composition or guarantee third-party state-codec completeness.

| Training surface | Architecture/backend combinations covered | P/B/R evidence |
| --- | --- | --- |
| CIFAR-100 example | MLP: integer, adaptive, FP32; residual, deep-residual, bottleneck, plain-spatial, ResNet-20: adaptive and FP32 | `generic_trainer_profiles_budgets_and_resumes_each_cifar_architecture_family`; all 13 cases include profile/budget checks and file save/load before exact resume; `cifar_checkpoint_file_restores_sampler_and_augmentation_rngs` checks epoch, shuffle order/RNG, augmentation RNG, and arithmetic RNG restoration |
| Held-out experiment | Dense and classic CNN: integer and FP32; 4/8/12/16/20-convolution depth models: integer, adaptive integer, FP32; each depth with BatchNorm, residual, cross-entropy, and combined treatments: adaptive integer and FP32 | `held_out_adapters_profile_budget_and_resume_integer_and_fp32` plus `held_out_depth_architecture_backend_matrix_profiles_budgets_and_resumes`; 19 base architecture/backend cases and 40 treatment/backend/depth cases; all dense/CNN/depth cases file-round-trip each budget checkpoint before exact resume |
| MNIST CNN / MNIST-NN | integer convolutional adapter / integer dense MSE adapter | each example's synthetic adapter regression includes profile, budget stop, disk checkpoint round-trip and exact resume; actual dataset runs unavailable |
| Legacy CIFAR-10 | explicit experimental-float BatchNorm/Softmax CNN adapter | synthetic adapter regression covers profile, budget stop, disk resume; actual dataset run unavailable; not ADR-002 integer-compliant |
| Iris / XOR | integer Sequential MSE adapters | each example's deterministic regression covers profile, budget stop, disk resume and exact state parity; checked-in data smoke |
| Integer roadmap | fixed and adaptive precision × round-products on/off | all four candidates cover profile, budget stop, disk resume and exact state parity |
| Built-in Sequential modules | 15 module-family checkpoint codecs; integer Conv2D/Pool/ReLU stack; integer Attention/Flatten/Affine/research-Softmax stack; composed experimental-float Conv2D/Pool/BatchNorm1D+2D/Norm/Affine/Residual/Dropout/Softmax stack | `convolutional_sequential_checkpoint_resumes_exactly_with_sampler_rng`, `attention_sequential_profiles_budget_stops_and_resumes_exactly`, and `composed_spatial_dense_norm_residual_checkpoint_resumes_exactly` check profiling, zero-budget epoch stop, callback capture, and exact resumed state; the composed-stack regression saves/loads the full checkpoint file with config binding |

This matrix covers the checked-in configurations listed here, not arbitrary
third-party `Module`s, optional runtime combinations, or convergence. The
held-out depth matrix exercises the custom adaptive wrapper and all supported
depths; its checkpoint regression exposed and fixed a missing `DepthAdaptive`
state codec. Four treatments are crossed with adaptive integer and FP32 at all
five supported depth settings. This does not establish arbitrary external
treatments, third-party modules, or dataset convergence.

The Cargo `parquet-support` and `image-decode` features gate data ingestion
examples, not alternate neural architectures. The CIFAR-10 adapter requires
both; its synthetic Trainer regression requires the feature-enabled example
test command, while feature-specific parsing and dataset-backed training remain
separate validation concerns.

Feature-smoke validation for the training entry points uses no-default,
Parquet-only, image-only, bench-only, and all-feature all-target checks from
`CONTRIBUTING.md`. These checks passed in the current validation run; the
all-feature test run also executes the CIFAR-10 adapter's synthetic
profile/budget/resume regression. They validate build/test compatibility, not
dataset access or full training convergence.

## Profiling interpretation

`Sequential` reports layer forward/backward/update time. Composite `Residual`
layers additionally report nested body/projection timings; child timings are
inclusive within the parent residual timing and must not be added to parent
totals. Independent FP32 reference adapters currently report whole-batch time
unless their own implementation exposes finer detail. Timing is diagnostic,
not a cycle counter or performance guarantee.

### Convolution batch and training-path baseline

`benches/tensor_bench.rs` compares `Conv2D::forward_batch` with explicit
per-sample `Conv2D::forward` + collection on the same batch shape
`[8, 3, 32, 32]`, layer `3→16` with `3×3` kernel. Three optimized Criterion
runs used Rust 1.100.0 / LLVM 23.1.5, x86_64 Linux on an i9-13900HX. In the
two longer runs (15 samples, 200 ms warm-up, 600 ms measurement), batch times
were 11.125 ms and 11.105 ms; explicit per-sample times were 11.139 ms and
11.104 ms. The first short run was noisier and showed the order reversing.
There is no repeatable batch-path benefit in these measurements, so no
convolution optimization is claimed or retained from this benchmark.

The same harness also measures Conv2D forward, backward, update, and combined
forward/backward/update at batches 1, 8, and 32 (`4→8`, `3×3`, `13×13`).
Three short optimized Criterion runs on the same compiler/host had materially
varying results; for example, batch-1 forward measured 120.80 µs, 140.11 µs,
and 116.92 µs. A subsequent run reported batch-1/8/32 combined-step intervals
of 351.08–352.14 µs, 2.7825–2.8026 ms, and 11.147–11.198 ms, respectively.
Criterion's comparison is against its prior saved run, not a competing
implementation; these results characterize the existing path only and establish
neither an optimization nor a reliable before/after speedup. No convolution or
batch implementation change is justified by this evidence.

A separate loop-reordering candidate kept the original per-output accumulation
order but traversed output positions together. On the same host/compiler and
Criterion settings, baseline versus candidate forward medians were 122.50/136.01
and 116.84/136.41 µs (batch 1), 937.10/1093.1 and 954.65/1047.4 µs (batch 8),
and 3.746/4.394 and 3.753/4.182 ms (batch 32). This candidate regressed all
three batch sizes and was removed. Together with the inconsistent preallocation
trial, no convolution/batch optimization is retained.
