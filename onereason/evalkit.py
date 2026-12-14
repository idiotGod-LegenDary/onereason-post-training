"""Load the pinned OneReason benchmark and score seven tasks on a fixed set of rows."""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import os
import random
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(os.environ.get("ONEREASON_ASSETS", ROOT)).resolve()
FROZEN = ROOT / "configs" / "official-v3.1-128x7.json"
PROTOCOL = json.loads((ROOT / "configs/protocol.json").read_text(encoding="utf-8"))
UPSTREAM = ASSETS / "third_party" / "official-eval"
DATA = ASSETS / "data" / "benchmark"
TASKS = PROTOCOL["official_tasks"]
RECS = PROTOCOL["official_tasks"][:4]


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Preserve the original manifest byte format for cross-platform SHA256 checks.
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\r\n"
    )


def download(url, path, expected=None):
    path = Path(path)
    if (
        expected
        and path.exists()
        and path.stat().st_size == expected["bytes"]
        and digest_file(path) == expected["sha256"]
    ):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    with urllib.request.urlopen(url, timeout=90) as response, partial.open("wb") as stream:
        while chunk := response.read(4 * 1024 * 1024):
            stream.write(chunk)
    if expected and (
        partial.stat().st_size != expected["bytes"] or digest_file(partial) != expected["sha256"]
    ):
        raise ValueError(f"Integrity mismatch: {path}")
    partial.replace(path)
    print(f"Downloaded {path.name}: {path.stat().st_size:,} bytes", flush=True)


def fetch(args):
    code_rev = PROTOCOL["official_code_revision"]
    data_rev = PROTOCOL["official_data_revision"]
    if not (UPSTREAM / ".source.json").exists():
        url = f"https://codeload.github.com/Kuaishou-OneRec/OneReason_Eval_Benchmark/zip/{code_rev}"
        with urllib.request.urlopen(url, timeout=90) as response:
            archive = response.read()
        hashes = {}
        with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
            for member in bundle.infolist():
                parts = Path(member.filename).parts[1:]
                if not parts or member.is_dir():
                    continue
                if ".." in parts or Path(*parts).is_absolute():
                    raise ValueError("Unsafe archive path")
                payload = bundle.read(member)
                target = UPSTREAM.joinpath(*parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
                hashes["/".join(parts)] = hashlib.sha256(payload).hexdigest()
        save_json(UPSTREAM / ".source.json", {"revision": code_rev, "files": hashes})
    base = (
        f"https://huggingface.co/datasets/OpenOneRec/OneReason-Eval-Benchmark/resolve/{data_rev}/"
    )
    download(base + "MANIFEST.json", DATA / "MANIFEST.json")
    manifest = json.loads((DATA / "MANIFEST.json").read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        if ".." in Path(name).parts or Path(name).is_absolute():
            raise ValueError("Invalid benchmark data path")
        if name.endswith(".parquet") or (
            args.maps
            and name in {"sid2pid_video_ad.json", "sid2pid_product.json", "sid2pid_live.json"}
        ):
            download(base + name, DATA / name, expected)


def verify(include_maps=False):
    source = json.loads((UPSTREAM / ".source.json").read_text(encoding="utf-8"))
    if source["revision"] != PROTOCOL["official_code_revision"]:
        raise ValueError("Wrong official source revision")
    for name, expected in source["files"].items():
        if digest_file(UPSTREAM / name) != expected:
            raise ValueError(f"Modified upstream source: {name}")
    manifest = json.loads((DATA / "MANIFEST.json").read_text(encoding="utf-8"))
    checked = {}
    for name, expected in manifest["files"].items():
        if not name.endswith(".parquet") and not (
            include_maps
            and name in {"sid2pid_video_ad.json", "sid2pid_product.json", "sid2pid_live.json"}
        ):
            continue
        path = DATA / name
        if path.stat().st_size != expected["bytes"] or digest_file(path) != expected["sha256"]:
            raise ValueError(f"Invalid official data: {name}")
        checked[name] = expected
    return checked


def text_content(value):
    if isinstance(value, list):
        return "".join(part.get("text", "") for part in value if isinstance(part, dict))
    return str(value or "")


def normalize(value):
    return re.sub(r"\s+", "", str(value).replace("/no_think", "").replace("/think", ""))


def fingerprint(value):
    return hashlib.sha256(normalize(value).encode()).hexdigest()


def register_tasks():
    sys.path.insert(0, str(UPSTREAM))
    from benchmark.tasks.v3_1 import registry

    registry.TASK_REGISTRY["challenge_evolution_topic_gen"].config["evaluation_config"][
        "nli_enabled"
    ] = False
    return registry


def load_samples(registry, task, sample_size="full"):
    return registry.get_loader(task, str(DATA)).load_data(sample_size=sample_size)


def evaluate(registry, task, samples):
    config = copy.deepcopy(registry.get_task_config(task))
    random.seed(PROTOCOL["seed"])
    import numpy as np

    np.random.seed(PROTOCOL["seed"])
    evaluator = registry.get_evaluator(task)(
        samples=samples, task_name=task, task_config=config, data_dir=str(DATA), overwrite=True
    )
    metrics, per_sample = evaluator.evaluate()
    # Upstream only creates some counters for samples with generations. An
    # entirely empty run must have zero hit/recall, rather than missing keys.
    if task in RECS:
        prefixes = ["", "pid_"]
        for prefix in prefixes:
            for k in config["evaluation_config"]["k_values"]:
                for metric in ("pass", "position1_pass", "recall"):
                    metrics.setdefault(f"{prefix}{metric}@{k}", 0.0)
    return metrics, per_sample


def score(args):
    verify(include_maps=True)
    registry = register_tasks()
    from onereason.eval_subset import load_manifest, use_manifest

    manifest, manifest_sha = load_manifest(FROZEN)
    tasks = TASKS
    results = {}
    coverage = {}
    for task in tasks:
        paths = list(Path(args.predictions).rglob(f"{task}/test_generated.json"))
        if len(paths) > 1:
            raise ValueError(f"Multiple models/runs found for {task}; choose one run directory")
        if not paths:
            raise ValueError(f"Missing predictions for frozen benchmark task: {task}")

        generated = json.loads(paths[0].read_text(encoding="utf-8"))["samples"]
        with use_manifest(manifest):
            trusted = load_samples(registry, task, "full")
        expected = {str(i) for i in manifest["tasks"][task]["official_row_indices"]}
        if set(trusted) != expected or set(generated) != expected:
            raise ValueError(
                f"Predictions and references must cover exactly the frozen IDs: {task}"
            )
        missing = 0
        for sample_id, sample in trusted.items():
            predictions = generated.get(sample_id, {}).get("generations", [])
            budget = 64 if task in RECS else 1
            if (
                not isinstance(predictions, list)
                or any(not isinstance(x, str) for x in predictions)
                or len(predictions) > budget
            ):
                raise ValueError(f"Invalid generations/budget for {task}/{sample_id}")
            sample["generations"] = predictions
            missing += not bool(predictions)
        metrics, per_sample = evaluate(registry, task, trusted)
        results[task] = metrics
        coverage[task] = {
            "denominator": len(trusted),
            "missing_or_empty_predictions": missing,
            "prediction_sha256": digest_file(paths[0]),
        }
        save_json(Path(args.output).parent / "per_sample" / f"{task}.json", per_sample)
    if not results:
        raise ValueError("No prediction files found")
    from onereason.compare_archives import METRICS

    summary = {task: results[task][METRICS[task]] for task in tasks}
    save_json(
        args.output,
        {
            "protocol": PROTOCOL,
            "sample_size": "full",
            "subset_manifest_sha256": manifest_sha,
            "sid_only_diagnostic": False,
            "coverage": coverage,
            "tasks": results,
            "summary": summary,
        },
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(
        description="Fetch pinned assets or score all seven frozen tasks"
    )
    commands = parser.add_subparsers(required=True)
    download_parser = commands.add_parser("fetch")
    download_parser.set_defaults(func=fetch, maps=True)
    scorer = commands.add_parser("score")
    scorer.add_argument("--predictions", required=True)
    scorer.add_argument("--output", required=True)
    scorer.set_defaults(func=score)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
