"""Prepare balanced retention examples for the first I-13 continuation."""

import argparse
import json
import random
import re
from collections import Counter

from transformers import AutoTokenizer

from onereason.evalkit import ASSETS, ROOT
from onereason.pairs import dump_rows, encode, jsonl, save_json
from onereason.split import (
    ACTION,
    DATA,
    TOPIC,
    Encoder,
    HistoryIndex,
    clean_history,
    digest_file,
    merge_roles,
    messages,
    rows_in,
    seeded_key,
)

PROJECT = ROOT
WORK = ROOT / "runs/pilot"
RANK_DATA = (
    ASSETS
    / "third_party/cornercase-i13/assets/derived/releases/e3_userres_r80_retkl_v3_s875/data_user_residual_retention_v1.jsonl"
)
EXPECTED = "bd947aad4f2e3e0ef409b53dbffa914e6a73bec7e32be41ca0834a9d923b08f0"
END_ITEM = re.compile(r"(<\|(video|ad|prod|living)_begin\|><s_a_\d+><s_b_\d+><s_c_\d+>)[。.! ]*$")
MULTI = re.compile(r"(?:正确|答案)[：:是\s]*[A-DＡ-Ｄ]")
BALANCED = {"video": 50, "prod": 50, "ad": 50, "living": 50, "knowledge": 24}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="Local OneReason base model and tokenizer")
    args = parser.parse_args()
    assert digest_file(RANK_DATA) == EXPECTED
    tokenizer = AutoTokenizer.from_pretrained(
        args.base, local_files_only=True, trust_remote_code=False
    )
    tokenizer.chat_template = (
        ASSETS / "third_party/official-eval/benchmark/tasks/templates/qwen3_soft_switch.jinja2"
    ).read_text(encoding="utf8")
    base_meta = json.loads((WORK / "data-manifest.json").read_bytes())
    clean_dev = json.loads((WORK / "i13-clean-dev-manifest.json").read_bytes())
    encoder = Encoder()
    held = {}
    dev = list(jsonl(PROJECT / "data/local_prepared/sft-pilot-v1-dev.jsonl"))
    for row in dev:
        held["dev/" + row["source_location"]] = encoder.encode(merge_roles(row["messages"], "user"))
    public = json.loads((PROJECT / "data/local_prepared/official-v3.1-128x7.json").read_bytes())
    for key, task in public["tasks"].items():
        rows = set(task["official_row_indices"])
        path = DATA / task["file"]
        for i, item in enumerate(rows_in(path, ["messages"])):
            if i in rows:
                held[f"{key}/{i}"] = encoder.encode(merge_roles(messages(item["messages"]), "user"))
    assert len(held) == 1280
    watch = HistoryIndex(held)
    result = [r for r in jsonl(WORK / "train.jsonl") if r["task"] in (ACTION, TOPIC)]
    assert len(result) == 896
    seen = {r["history"] for r in result}
    selected = {}
    quality = Counter()
    with RANK_DATA.open(encoding="utf8") as src:
        for j, line in enumerate(src, 1):
            raw = json.loads(line)
            if raw["history"]:
                continue
            answer = raw["output"].rsplit("</think>", 1)[-1].strip()
            end = END_ITEM.search(answer)
            label = (
                end[2]
                if end
                else (
                    "knowledge"
                    if MULTI.search(answer) and not answer.startswith(("{", "["))
                    else None
                )
            )
            if label is None:
                continue
            user = "\n".join(filter(None, (raw["instruction"], raw["input"]))).strip()
            if not user or (label != "knowledge" and clean_history(user)[0] != "multi_domain"):
                continue
            signature = encoder.encode(user)
            if watch.matches(signature):
                quality["heldout_exclusion"] += 1
                continue
            selected.setdefault(label, []).append(
                (
                    seeded_key("i13-retention", j),
                    j,
                    signature.history or signature.prompt,
                    user,
                    answer,
                )
            )
    for label, count in BALANCED.items():
        for _, j, key, user, answer in sorted(selected[label]):
            if key in seen:
                continue
            parsed = encode(tokenizer, user, answer)
            if not parsed or sum(map(len, parsed)) > base_meta["context_limit"]:
                continue
            prompt, target = parsed
            result.append(
                {
                    "id": f"i13-residual-retention:{j}",
                    "history": key,
                    "task": "replay_" + label,
                    "prompt": prompt,
                    "chosen": target,
                    "rejected": None,
                    "swaps": 0,
                }
            )
            seen.add(key)
            quality[label] += 1
            if quality[label] == count:
                break
        assert quality[label] == count, (label, quality[label], count)
    random.Random(42).shuffle(result)
    p = ROOT / "runs/preference"
    p.mkdir(exist_ok=True)
    dump_rows(p / "train.jsonl", result)
    for source, dest in (
        ("i13-clean-dev-inputs.jsonl", "dev-inputs.jsonl"),
        ("i13-clean-dev-labels-local.jsonl", "dev-labels-local.jsonl"),
    ):
        (p / dest).write_bytes((WORK / source).read_bytes())
    manifest = {
        **base_meta,
        "train_sha256": digest_file(p / "train.jsonl"),
        "counts": dict(Counter(r["task"] for r in result)),
        "dev_inputs_sha256": digest_file(p / "dev-inputs.jsonl"),
        "dev_labels_sha256": digest_file(p / "dev-labels-local.jsonl"),
        "retention_source_sha256": EXPECTED,
        "retention_audit": dict(quality),
        "i13_dev_overlap_pin": clean_dev["i13_overlap_sha256"],
        "exact_replay_context": False,
    }
    lengths = [len(r["prompt"]) + max(len(r["chosen"]), len(r["rejected"] or [])) for r in result]
    manifest.update(sequence_tokens=sum(lengths), maximum_tokens=max(lengths))
    save_json(p / "data-manifest.json", manifest)
    print(
        json.dumps(
            {k: manifest[k] for k in ("counts", "retention_audit", "train_sha256")},
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
