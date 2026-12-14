"""Run the official single-GPU generator on all seven frozen tasks."""

import argparse
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

from onereason.eval_subset import load_manifest, use_manifest
from onereason.evalkit import (
    DATA,
    FROZEN,
    PROTOCOL,
    RECS,
    ROOT,
    TASKS,
    UPSTREAM,
    register_tasks,
    save_json,
    verify,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Path to a merged OneReason model")
    parser.add_argument("--output", required=True)
    parser.set_defaults(sample_size="full")
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        required=True,
        help="Fraction of GPU memory reserved for vLLM",
    )
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--ray-cpus", type=int, default=3)
    args = parser.parse_args()
    if not 0 < args.gpu_memory_utilization < 1:
        parser.error("--gpu-memory-utilization must be between 0 and 1")
    if args.cpu_threads < 1 or args.ray_cpus < 1:
        parser.error("CPU limits must be positive")
    for name in [
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ]:
        os.environ[name] = str(args.cpu_threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if sys.platform.startswith("linux"):
        ray_tmp = Path(os.environ.get("RAY_TMPDIR", ROOT / "tmp" / "ray")).resolve()
        ray_tmp.mkdir(parents=True, exist_ok=True)
        os.environ["RAY_TMPDIR"] = str(ray_tmp)
    query = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    )
    devices = [
        [int(value.strip()) for value in row.split(",")] for row in query.strip().splitlines()
    ]
    if len(devices) != 1:
        raise RuntimeError("This entry point expects exactly one visible GPU")
    free_mib, total_mib = devices[0]
    requested_mib = total_mib * args.gpu_memory_utilization
    if free_mib < requested_mib + 2048:
        raise RuntimeError(
            f"Insufficient free GPU memory: free={free_mib} MiB, requested={requested_mib:.0f} MiB plus 2048 MiB safety reserve. Other processes were not modified."
        )
    verify(include_maps=True)
    registry = register_tasks()
    manifest, manifest_sha = load_manifest(FROZEN)
    tasks = TASKS
    protocol_file = Path(args.output) / "local_protocol.json"
    if Path(args.output).exists():
        if protocol_file.exists():
            previous = json.loads(protocol_file.read_text(encoding="utf-8"))
            requested = (manifest_sha, args.model, args.max_model_len)
            previous_scope = (
                previous.get("subset_manifest_sha256"),
                previous.get("model"),
                previous.get("max_model_len"),
            )
            if requested != previous_scope:
                raise ValueError(
                    "Output directory belongs to a different evaluation; select a new directory"
                )
        elif any(Path(args.output).rglob("test_generated.json")):
            raise ValueError("Cannot resume earlier generations without their frozen protocol")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    overflow = []
    length_report = {}
    context_padding = 16
    for task in tasks:
        config = registry.get_task_config(task)["generation_config"]
        token_budget = config.get("max_new_tokens", 0)
        thinking_budget = config.get("max_new_thinking_tokens", 0) if task in RECS else 0
        prompt_lengths = []
        modes = [False, True] if task in RECS else [False]
        for mode in modes:
            loader = registry.get_loader(task, str(DATA), tokenizer=tokenizer, enable_thinking=mode)
            with use_manifest(manifest):
                records = loader.load_data(sample_size=args.sample_size)
            if list(records) != [str(i) for i in manifest["tasks"][task]["official_row_indices"]]:
                raise ValueError(f"Tokenizer or loader skipped planned evaluation rows: {task}")
            items = list(records.items())
            for offset in range(0, len(items), 64):
                batch = items[offset : offset + 64]
                lengths = tokenizer(
                    [s["prompt"] for _, s in batch], add_special_tokens=False, return_length=True
                )["length"]
                prompt_lengths.extend(
                    (sample_id, length) for (sample_id, _), length in zip(batch, lengths)
                )
        maximum = max((length for _, length in prompt_lengths), default=0)
        if task == "challenge_common_sense":
            # The public 60k ceiling exceeds OneReason's model context.
            # Keep the same prompts and allocate the remaining context to generation.
            available = args.max_model_len - maximum - context_padding
            if available > 0:
                config["max_new_tokens"] = min(token_budget, available)
        effective_budget = config.get("max_new_tokens", 0)
        reserve = effective_budget + thinking_budget + context_padding
        for sample_id, length in prompt_lengths:
            if length + reserve > args.max_model_len:
                overflow.append(
                    {
                        "task": task,
                        "sample_id": sample_id,
                        "prompt_tokens": length,
                        "reserved_tokens": reserve,
                    }
                )
        length_report[task] = {
            "maximum_prompt_tokens": maximum,
            "reserved_tokens": reserve,
            "configured_max_new_tokens": token_budget,
            "effective_max_new_tokens": effective_budget,
        }
    save_json(
        args.output + "/context_preflight.json", {"tasks": length_report, "overflow": overflow}
    )
    if overflow:
        raise RuntimeError(
            f"{len(overflow)} prompts exceed the context budget; see context_preflight.json. No truncation was applied."
        )
    save_json(
        args.output + "/local_protocol.json",
        {
            "protocol": PROTOCOL,
            "model": args.model,
            "max_model_len": args.max_model_len,
            "sample_size": args.sample_size,
            "subset_manifest_sha256": manifest_sha,
            "evaluation_tasks": tasks,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "free_gpu_mib_at_start": free_mib,
            "cpu_threads": args.cpu_threads,
            "ray_cpus": args.ray_cpus,
            "generation_context": length_report,
            "note": "Inputs exceeding context must fail; do not silently truncate.",
        },
    )
    import ray

    original_ray_init = ray.init

    def isolated_ray_init(*positional, **kwargs):
        if kwargs.get("address") not in (None, "local"):
            raise RuntimeError("Refusing to connect to another Ray cluster")
        kwargs.setdefault("num_cpus", args.ray_cpus)
        kwargs.setdefault("include_dashboard", False)
        kwargs.setdefault("object_store_memory", 512 * 1024 * 1024)
        if os.environ.get("RAY_TMPDIR"):
            kwargs.setdefault("_temp_dir", os.environ["RAY_TMPDIR"])
        return original_ray_init(*positional, **kwargs)

    ray.init = isolated_ray_init
    script_dir = UPSTREAM / "scripts" / "ray-vllm"
    # Ray workers are separate processes and do not inherit this process's sys.path.
    worker_paths = [str(script_dir), str(UPSTREAM)]
    if os.environ.get("PYTHONPATH"):
        worker_paths.append(os.environ["PYTHONPATH"])
    os.environ["PYTHONPATH"] = os.pathsep.join(worker_paths)
    sys.path.insert(0, str(script_dir))
    sys.argv = [
        str(script_dir / "evaluate.py"),
        "--model_path",
        args.model,
        "--output_dir",
        args.output,
        "--data_dir",
        str(DATA),
        "--version",
        "v3.1",
        "--task_types",
        *tasks,
        "--sample_size",
        args.sample_size,
        "--seed",
        str(PROTOCOL["seed"]),
        "--race_mode",
        "true",
        "--enable_thinking",
        "false",
        "--ray_address",
        "local",
        "--num_gpus",
        "1",
        "--tensor_parallel_size",
        "1",
        "--worker_batch_size",
        "1",
        "--gpu_memory_utilization",
        str(args.gpu_memory_utilization),
        "--max_model_len",
        str(args.max_model_len),
        "--trust_remote_code",
        "true",
    ]
    with use_manifest(manifest):
        runpy.run_path(str(script_dir / "evaluate.py"), run_name="__main__")


if __name__ == "__main__":
    main()
