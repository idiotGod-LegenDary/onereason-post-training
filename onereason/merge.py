"""Materialize each adapter for the shared vLLM evaluation backend."""

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "adapter", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    if torch.cuda.is_available():
        raise ValueError("Run the merge with CUDA visibility disabled")
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    base = AutoModelForCausalLM.from_pretrained(
        args.base,
        dtype=torch.bfloat16,
        device_map="cpu",
        local_files_only=True,
        trust_remote_code=False,
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(
        base, args.adapter, local_files_only=True, is_trainable=False
    ).merge_and_unload(safe_merge=True)
    tokenizer = AutoTokenizer.from_pretrained(
        args.base, local_files_only=True, trust_remote_code=False
    )
    assert model.config.vocab_size == len(tokenizer) == 176253
    model.save_pretrained(args.output, safe_serialization=True, max_shard_size="2GB")
    tokenizer.save_pretrained(args.output)
    assert (args.output / "model.safetensors").stat().st_size >= 1500000000


if __name__ == "__main__":
    main()
