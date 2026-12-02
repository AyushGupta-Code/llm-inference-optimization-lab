"""Run the Transformers benchmark matrix and score the measured GPU targets."""

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from lab.compare import compare


def read_report(path):
    return json.loads(path.read_text())


def score(metrics, targets, hardware_status):
    return {
        key: {
            "value": metrics.get(key),
            "target": target,
            "status": (
                hardware_status if hardware_status else
                "unmeasured" if key not in metrics else
                "met" if metrics[key] >= target else "below_target"
            ),
        }
        for key, target in targets.items()
    }


def quality_retention(baseline, candidate):
    for key in ("model", "revision", "limit", "batch"):
        if baseline["config"][key] != candidate["config"][key]:
            raise ValueError(f"Quality workload differs on {key}")
    if baseline["config"]["limit"] is not None:
        raise ValueError("Accuracy retention requires the full evaluation split")
    for key in ("task_versions", "sample_counts"):
        if baseline[key] != candidate[key]:
            raise ValueError(f"Quality reports differ on {key}")
    baseline_accuracy = baseline["results"]["hellaswag"]["acc_norm,none"]
    candidate_accuracy = candidate["results"]["hellaswag"]["acc_norm,none"]
    if baseline_accuracy <= 0:
        raise ValueError("Baseline accuracy must be positive")
    return 100 * candidate_accuracy / baseline_accuracy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for raw reports and summary")
    parser.add_argument("--revision", help="40-character checkpoint commit SHA for Qwen2.5-7B")
    parser.add_argument("--tiny", action="store_true", help="Run a local CPU smoke matrix")
    parser.add_argument("--quality", action="store_true", help="Run full HellaSwag BF16 and INT8 evaluations")
    args = parser.parse_args()
    if args.tiny and (args.revision or args.quality):
        parser.error("--tiny uses local random weights and does not support --quality or --revision")
    if not args.tiny and not re.fullmatch(r"[0-9a-fA-F]{40}", args.revision or ""):
        parser.error("GPU runs require a 40-character --revision")

    import torch

    if not args.tiny and not torch.cuda.is_available():
        parser.error("The 7B matrix requires a CUDA GPU. Use --tiny for the CPU smoke matrix.")

    setting = (["--tiny", "--device", "cpu", "--prompt", "16", "--batch", "1", "--tokens", "6"]
               if args.tiny else
               ["--revision", args.revision, "--prompt", "4096", "--batch", "4", "--tokens", "128"])
    repeats = "5" if args.tiny else "10"
    common = [*setting, "--warmup", "3", "--repeats", repeats]
    cases = {
        "eager-dynamic": ["--attention", "eager"],
        "sdpa-dynamic": [],
        "sdpa-static": ["--cache", "static"],
        "compile": ["--cache", "static", "--engine", "compile"],
    }
    if not args.tiny:
        cases.update({"int8": ["--quantization", "int8"]})
    try:
        args.out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error("--out must be a new directory")
    packages = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (args.out / "packages.txt").write_text(packages)
    if not args.tiny:
        nvidia_smi = shutil.which("nvidia-smi")
        if nvidia_smi:
            for filename, flags in (("nvidia-smi.txt", ["-q"]), ("topology.txt", ["topo", "-m"])):
                completed = subprocess.run([nvidia_smi, *flags], stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT, text=True)
                (args.out / filename).write_text(completed.stdout)
    reports = {}
    for name, flags in cases.items():
        path = args.out / f"{name}.json"
        print(f"Running {name}", flush=True)
        subprocess.run([sys.executable, "-m", "lab.bench", *common, *flags, "--out", str(path)], check=True)
        reports[name] = read_report(path)

    comparisons = {
        "eager_to_sdpa": compare(reports["eager-dynamic"], reports["sdpa-dynamic"]),
        "dynamic_to_static": compare(reports["sdpa-dynamic"], reports["sdpa-static"]),
        "static_to_compile": compare(reports["sdpa-static"], reports["compile"]),
        "eager_to_compile": compare(reports["eager-dynamic"], reports["compile"]),
    }
    compression = {}
    if "int8" in reports:
        compression = compare(reports["sdpa-dynamic"], reports["int8"])
        comparisons["bf16_to_int8"] = compression
    if args.quality:
        quality_reports = {}
        for variant in ("bf16", "int8"):
            path = args.out / f"quality-{variant}.json"
            subprocess.run([sys.executable, "-m", "lab.quality", "--revision", args.revision,
                            "--variant", variant, "--out", str(path)], check=True)
            quality_reports[variant] = read_report(path)
        compression["accuracy_retention_pct"] = quality_retention(
            quality_reports["bf16"], quality_reports["int8"]
        )

    devices = reports["compile"]["runtime"]["devices"]
    hardware_status = None
    if args.tiny:
        hardware_status = "smoke_only"
    elif not re.search(r"\b(?:A100|H100)\b", devices[0]):
        hardware_status = "outside_target_hardware"
    summary = {
        "devices": devices,
        "workload": reports["compile"]["config"],
        "comparisons": comparisons,
        "targets": {
            "eager_to_compile": score(comparisons["eager_to_compile"], {
                "decode_latency_reduction_pct": 38,
                "end_to_end_throughput_ratio": 2.1,
            }, hardware_status),
            "bf16_to_int8": score(compression, {
                "model_footprint_reduction_pct": 45,
                "accuracy_retention_pct": 97,
            }, hardware_status),
        },
    }
    output = json.dumps(summary, indent=2) + "\n"
    (args.out / "summary.json").write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
