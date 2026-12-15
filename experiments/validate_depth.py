"""Paired validation-only He-v2 trials. Run from repository root after release build."""
import argparse
import hashlib
import itertools
import json
import statistics
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SEEDS = (1337, 2027, 4242)
ARMS = ("integer", "adaptive", "fp32")
OUTPUT_FORMAT = {"integer": ("fixed", 31), "adaptive": ("adaptive_per_tensor", 32), "fp32": ("fp32", 32)}
TREATMENTS = ("plain", "bn", "residual", "ce", "combined")
IDX = {
    "train-images-idx3-ubyte": "ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db",
    "train-labels-idx1-ubyte": "65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--full", action="store_true", help="20 epochs at the original 16-layer budget")
    parser.add_argument("--interventions", action="store_true",
                        help="paired 16-layer adaptive/FP32 normalization, shortcut and loss ablations")
    args = parser.parse_args()
    for name, digest in IDX.items():
        if hashlib.sha256((args.data / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"unrecognized IDX: {name}")
    args.output.mkdir(parents=True, exist_ok=False)
    binary = Path("target/release/examples/held_out")
    depths, train, val, epochs = ((16,), 8192, 1042, 20) if args.full else ((4, 8, 12, 16, 20), 1024, 512, 4)
    if args.interventions:
        depths = (16,)
    treatments = TREATMENTS if args.interventions else ("plain",)
    arms = ("adaptive", "fp32") if args.interventions else ARMS
    jobs = list(itertools.product(depths, SEEDS, treatments, arms))
    plan = dict(binary=hashlib.sha256(binary.read_bytes()).hexdigest(), data=IDX,
                epochs=epochs, train=train, validation=val, jobs=jobs)
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2))

    def run(job):
        depth, seed, treatment, arm = job
        prefix = f"{treatment}-" if args.interventions else ""
        path = args.output / f"d{depth}-{seed}-{prefix}{arm}.json"
        cmd = [binary, "--dataset", "mnist", "--validation-only", "--data-dir", args.data,
               "--architecture", f"cnn{depth}", "--backend", "fp32" if arm == "fp32" else "integer",
               "--train-limit", str(train), "--validation-limit", str(val), "--seed", str(seed),
               "--batch-size", "32", "--lr-shift", "7", "--epochs", str(epochs), "--report", path]
        if arm == "adaptive":
            cmd.append("--adaptive")
        if args.interventions:
            cmd.extend(["--treatment", treatment])
        with path.with_suffix(".log").open("w") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
        report = json.loads(path.read_text())
        scaling_policy, output_bits = OUTPUT_FORMAT[arm]
        expected = dict(backend=arm, seed=seed, validation_only=True, test_evaluated=False,
                        quantization_shift=7, initialization_shift=7,
                        scaling_policy=scaling_policy, output_bits=output_bits,
                        test_size=0, train_size=train, validation_size=val, epochs=epochs,
                        architecture_kind=f"mnist_cnn_{depth}conv_he_v2", split_seed=81985529216486895)
        if treatment != "plain":
            expected["architecture_kind"] += "_" + treatment
        curve = report["learning_curve"]
        if any(report[k] != v for k, v in expected.items()) or len(curve) != epochs:
            raise ValueError(f"protocol mismatch: {path}")
        for row in curve:
            if (row["nonfinite_outputs"] or row["nonfinite_fp32_parameters"]
                    or sum(row["validation_predictions"]) != val or row["training_samples"] != train):
                raise ValueError(f"invalid trial: {path}")
        score = curve[-1]["validation_accuracy_pct"]
        print(*job, score, flush=True)
        return job, score

    with ThreadPoolExecutor(args.workers) as pool:
        scores = dict(pool.map(run, jobs))
    lines = ["depth,seed," + ("treatment," if args.interventions else "") + ",".join(arms)]
    for depth, treatment in itertools.product(depths, treatments):
        rows = [[scores[depth, seed, treatment, arm] for arm in arms] for seed in SEEDS]
        for seed, row in zip(SEEDS, rows):
            prefix = [depth, seed, treatment] if args.interventions else [depth, seed]
            lines.append(",".join(map(str, [*prefix, *row])))
        means = [statistics.mean(col) for col in zip(*rows)]
        print(depth, treatment, "mean", arms, *[round(v, 3) for v in means])
    (args.output / "scores.csv").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
