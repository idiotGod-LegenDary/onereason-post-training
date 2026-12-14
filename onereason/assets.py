"""Fetch individually pinned SFT shards or model files from Hugging Face."""

import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

from onereason.evalkit import ASSETS, ROOT, digest_file


def fetch_training():
    spec = json.loads((ROOT / "configs/onereason_sft_sources.json").read_bytes())
    folder = ASSETS / spec["storage"]
    for relative, record in spec["files"].items():
        if (
            Path(relative).is_absolute()
            or ".." in Path(relative).parts
            or not relative.endswith(".parquet")
        ):
            raise ValueError(f"Unexpected shard path {relative}")
        path = folder / relative
        if not path.is_file():
            hf_hub_download(
                repo_id=spec["repo"],
                repo_type="dataset",
                revision=spec["revision"],
                filename=relative,
                local_dir=folder,
            )
        if path.stat().st_size != record["bytes"] or digest_file(path) != record["sha256"]:
            raise ValueError(f"Corrupt training shard {relative}")
    print(f"Verified {len(spec['files'])} shards")


def fetch_model(name):
    model = json.loads((ROOT / "configs/models.json").read_bytes())[name]
    folder = ASSETS / "models" / name
    snapshot_download(
        repo_id=model["repo_id"],
        revision=model["revision"],
        local_dir=folder,
        allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "*.model"],
    )
    if digest_file(folder / model["weight_file"]) != model["sha256"]:
        raise ValueError(f"Unexpected {name} weight hash")
    print(f"Verified {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=["sft", "base", "stage1", "stage2"])
    args = parser.parse_args()
    if args.source == "sft":
        fetch_training()
    else:
        fetch_model(args.source)
