"""Prepare topic-only sampling inputs or apply history checks to frozen predictions."""

import argparse
import json
from pathlib import Path

from onereason.evalkit import FROZEN
from onereason.rerank import ACTION, TOPIC, chain, jsonl, save_rows, selection


def load_task(directory, task):
    paths = list(directory.rglob(f"{task}/test_generated.json"))
    if len(paths) != 1:
        raise ValueError(f"Expected one prediction file for {task} under {directory}")
    record = json.loads(paths[0].read_bytes())
    ids = json.loads(FROZEN.read_bytes())["tasks"][task]["official_row_indices"]
    if set(record["samples"]) != {str(i) for i in ids}:
        raise ValueError(f"Missing or unexpected {task} rows")
    return record


def prompts(predictions, output):
    samples = load_task(predictions, TOPIC)["samples"]
    if output.exists():
        raise FileExistsError(output)
    save_rows(
        output,
        [{"id": key, "task": TOPIC, "prompt": row["prompt"]} for key, row in samples.items()],
    )


def apply(predictions, alternatives, output):
    rows = jsonl(alternatives)
    extra = {r["id"]: r for r in rows}
    topics = load_task(predictions, TOPIC)
    if len(rows) != len(extra) or extra.keys() != topics["samples"].keys():
        raise ValueError("Expected one set of alternatives per topic prompt")
    if any(r["task"] != TOPIC or len(r["texts"]) != 4 or "evidence" not in r for r in rows):
        raise ValueError("Each row needs four alternatives and an evidence prediction")
    if output.exists():
        raise FileExistsError(output)
    if predictions.resolve() in output.resolve().parents:
        raise ValueError("Use a separate output directory")
    tasks = json.loads(FROZEN.read_bytes())["tasks"]
    processed = {}
    for task in tasks:
        data = topics if task == TOPIC else load_task(predictions, task)
        for key, sample in data["samples"].items():
            if task not in (ACTION, TOPIC):
                continue
            raw = sample["generations"]
            if len(raw) != 1:
                raise ValueError(f"Expected a single original completion for {task}/{key}")
            if task == ACTION:
                answer = selection(sample["prompt"], raw)[0]
            else:
                other = extra[key]
                answer = chain(sample["prompt"], raw + other["texts"], other["evidence"])[0]
            sample["generations"] = [answer]
        processed[task] = data
    output.mkdir(parents=True)
    for task, data in processed.items():
        folder = output / "model" / task
        folder.mkdir(parents=True)
        (folder / "test_generated.json").write_text(
            json.dumps(data, ensure_ascii=False), encoding="utf8"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--alternatives",
        type=Path,
        help="Without this option, write only the input prompts for sampling",
    )
    args = parser.parse_args()
    if args.alternatives is None:
        prompts(args.predictions, args.output)
    else:
        apply(args.predictions, args.alternatives, args.output)


if __name__ == "__main__":
    main()
