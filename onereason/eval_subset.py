"""Load a frozen row manifest without changing official prompts, IDs or graders."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path


def load_manifest(path):
    from onereason.evalkit import DATA, PROTOCOL, digest_file

    path = Path(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    tasks = PROTOCOL["official_tasks"]
    if (
        manifest["benchmark_version"] != "v3.1"
        or manifest["official_data_revision"] != PROTOCOL["official_data_revision"]
        or set(manifest["tasks"]) != set(tasks)
    ):
        raise ValueError(
            "Expected a manifest of the pinned v3.1 public benchmark's seven official tasks"
        )
    per_task = manifest["rows_per_task"]
    if type(per_task) is not int or per_task < 1:
        raise ValueError("rows_per_task must be a positive integer")
    for task in tasks:
        entry = manifest["tasks"][task]
        expected_path = f"{task}/{task}_test.parquet"
        n = entry["source_rows"]
        ids = entry["official_row_indices"]
        if (
            entry["file"] != expected_path
            or type(n) is not int
            or n < per_task
            or len(ids) != per_task
            or any(type(i) is not int or not 0 <= i < n for i in ids)
            or ids != sorted(set(ids))
        ):
            raise ValueError(f"Invalid frozen row selection: {task}")
        if digest_file(DATA / expected_path) != entry["source_sha256"]:
            raise ValueError(f"Pinned benchmark Parquet does not match the manifest: {task}")
    return manifest, digest_file(path)


@contextmanager
def use_manifest(manifest):
    """Scope the released loader's DataFrame selection to the frozen test rows."""
    if manifest is None:
        yield
        return

    from benchmark.tasks.base_loader import BaseLoader

    from onereason.evalkit import DATA

    original = BaseLoader._load_dataframe

    def read_rows(loader, split):
        frame = original(loader, split)
        if (
            split != "test"
            or loader.task_name not in manifest["tasks"]
            or Path(loader.data_dir).resolve() != DATA.resolve()
        ):
            return frame
        entry = manifest["tasks"][loader.task_name]
        ids = entry["official_row_indices"]
        if len(frame) != entry["source_rows"]:
            raise ValueError(f"Official source length mismatch: {loader.task_name}")
        chosen = frame.iloc[ids]
        if chosen.index.tolist() != ids:
            raise ValueError(f"Official row index does not match frozen row ID: {loader.task_name}")
        return chosen

    BaseLoader._load_dataframe = read_rows
    try:
        yield
    finally:
        BaseLoader._load_dataframe = original
