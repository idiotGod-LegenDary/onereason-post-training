"""Exclude development prompts present in the two published I-13 datasets."""

import argparse
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

from onereason.evalkit import ASSETS, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="Local OneReason base model and tokenizer")
    args = parser.parse_args()
    stage = ROOT / "runs/pilot"
    template = (
        ASSETS / "third_party/official-eval/benchmark/tasks/templates/qwen3_soft_switch.jinja2"
    )
    audit = Path("reports/i13_bidirectional_overlap.json")
    precedent = json.loads(audit.read_bytes())
    overlap = {
        row["our_row"]
        for phase in precedent["i13_phases"].values()
        for row in phase["pairs"]["dev"]
    }
    assert len(overlap) == 91
    base = Path(args.base)
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    tok.chat_template = template.read_text(encoding="utf8")
    raw = Path("data/local_prepared/sft-pilot-v1-dev.jsonl")
    rows = [json.loads(line) for line in raw.read_bytes().splitlines()]
    inputs, labels = [], []
    for task in ("challenge_evolution_action_select", "challenge_evolution_topic_gen"):
        eligible = [r for r in rows if r["task"] == task and r["source_location"] not in overlap]
        eligible.sort(
            key=lambda row: hashlib.sha256(
                ("i13-clean-dev-42|" + row["source_location"]).encode()
            ).digest()
        )
        assert len(eligible) >= 64
        for r in eligible[:64]:
            label = {
                "id": r["source_location"],
                "task": task,
                "answer": r["messages"][-1]["content"],
            }
            prompt = tok.apply_chat_template(
                r["messages"][:-1],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            labels.append(label)
            inputs.append({"id": label["id"], "task": task, "prompt": prompt})
    for path, data in [
        ("i13-clean-dev-inputs.jsonl", inputs),
        ("i13-clean-dev-labels-local.jsonl", labels),
    ]:
        (stage / path).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in data),
            encoding="utf8",
            newline="\n",
        )
    receipt = {
        "excluded_dev_for_overlap": len(overlap),
        "rows": len(inputs),
        "counts": {"challenge_evolution_action_select": 64, "challenge_evolution_topic_gen": 64},
        "source_dev_sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
        "i13_overlap_sha256": hashlib.sha256(audit.read_bytes()).hexdigest(),
        "frozen_before_fallback_model_selection": True,
    }
    for name in ["i13-clean-dev-inputs.jsonl", "i13-clean-dev-labels-local.jsonl"]:
        receipt[name] = hashlib.sha256((stage / name).read_bytes()).hexdigest()
    (stage / "i13-clean-dev-manifest.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
