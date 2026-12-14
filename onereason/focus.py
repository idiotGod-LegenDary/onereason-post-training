"""Add verified official chains with explicit supervision on historical event actions."""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

from onereason.evalkit import ASSETS, ROOT
from onereason.pairs import dump_rows, jsonl, save_json, verify_chain
from onereason.split import (
    ACTION,
    DATA,
    SFT,
    TOPIC,
    Encoder,
    HistoryIndex,
    digest_file,
    gold_response,
    merge_roles,
    messages,
    rows_in,
    seeded_key,
)

WORK = ROOT / "runs/pilot"
OUTPUT = ROOT / "runs/chain"
ANCHOR = ROOT / "runs/preference"
ACTION_VALUE = re.compile(r'"action"\s*:\s*"((?:[^"\\]|\\.)*)"')
WEIGHT = 2.0


def encode_chain(tokenizer, user, response):
    raw = json.loads(response)
    answer = json.dumps(raw, ensure_ascii=False, separators=(",", ":"))
    matches = list(ACTION_VALUE.finditer(answer))
    events = raw["logic_chain"]["events"]
    if len(matches) != len(events):
        return None
    quoted_actions = [json.loads('"' + a[1] + '"') for a in matches]
    assert quoted_actions == [e["action"] for e in events]
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    full = tokenizer(
        prompt + answer + "<|im_end|>", add_special_tokens=False, return_offsets_mapping=True
    )
    if full["input_ids"][: len(prefix)] != prefix:
        return None
    target = full["input_ids"][len(prefix) :]
    spans = [(len(prompt) + m.start(1), len(prompt) + m.end(1)) for m in matches]
    positions = [
        i
        for i, (start, end) in enumerate(full["offset_mapping"][len(prefix) :])
        if any(start < last and end > first for first, last in spans)
    ]
    assert (
        positions
        and target[-1] == tokenizer.convert_tokens_to_ids("<|im_end|>")
        and positions[-1] < len(target) - 1
    )
    return prefix, target, positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="Local OneReason base model and tokenizer")
    args = parser.parse_args()
    source_pin = Path("configs/onereason_sft_sources.json")
    original = json.loads(source_pin.read_bytes())
    base_train = Path("data/local_prepared/sft-pilot-v1-train.jsonl")
    dev_path = Path("data/local_prepared/sft-pilot-v1-dev.jsonl")
    benchmark_path = Path("data/local_prepared/official-v3.1-128x7.json")
    encoder = Encoder()
    held = {}
    dev = list(jsonl(dev_path))
    for row in dev:
        held["dev/" + row["source_location"]] = encoder.encode(merge_roles(row["messages"], "user"))
    assert len(held) == 384
    official = json.loads(benchmark_path.read_bytes())
    for task, meta in official["tasks"].items():
        ids = set(meta["official_row_indices"])
        path = DATA / meta["file"]
        assert digest_file(path) == meta["source_sha256"]
        for i, row in enumerate(rows_in(path, ["messages"])):
            if i in ids:
                held[f"{task}/{i}"] = encoder.encode(merge_roles(messages(row["messages"]), "user"))
    assert len(held) == 1280
    holdouts = HistoryIndex(held)
    anchor_rows = list(jsonl(ANCHOR / "train.jsonl"))
    old_rows = anchor_rows + list(jsonl(WORK / "train.jsonl"))
    old_ids = {r["id"] for r in old_rows}
    old_groups = {r["history"] for r in old_rows}
    for row in jsonl(base_train):
        old_ids.add(row["source_location"])
        old_groups.add(row["history_group_sha256"])
    release = {}
    counts = Counter()
    for relative, expected in sorted(original["files"].items()):
        if "Multi_Hop" not in relative:
            continue
        path = SFT / relative
        assert digest_file(path) == expected["sha256"]
        source = relative.split("/", 1)[0]
        for i, row in enumerate(rows_in(path, ["messages"])):
            uid = f"{relative}:{i}"
            if uid in old_ids:
                counts["seen_training_record"] += 1
                continue
            msg = messages(row["messages"])
            user = merge_roles(msg, "user")
            answer = merge_roles(msg, "assistant")
            parsed = gold_response(source, user, answer)
            if not parsed or parsed[0] != TOPIC:
                continue
            sig = encoder.encode(user)
            if sig.history in old_groups or holdouts.matches(sig):
                counts["history_overlap"] += 1
                continue
            key = seeded_key("chain-event-supervision", uid)
            prior = release.get(sig.history)
            if prior is None or key < prior[0]:
                release[sig.history] = (key, uid, user, parsed[2], sig.history)
    rows = []
    tokenizer = AutoTokenizer.from_pretrained(
        args.base, local_files_only=True, trust_remote_code=False
    )
    template = (
        ASSETS / "third_party/official-eval/benchmark/tasks/templates/qwen3_soft_switch.jinja2"
    )
    tokenizer.chat_template = template.read_text(encoding="utf8")
    for key, uid, user, answer, history in sorted(release.values()):
        if not verify_chain(user, answer):
            counts["event_could_not_be_resolved"] += 1
            continue
        tokenized = encode_chain(tokenizer, user, answer)
        if tokenized is None:
            counts["token_boundary"] += 1
            continue
        prompt, chosen, focus = tokenized
        if len(prompt) + len(chosen) > 12288:
            counts["context_exceeds_cap"] += 1
            continue
        rows.append(
            {
                "id": uid,
                "history": history,
                "task": TOPIC,
                "prompt": prompt,
                "chosen": chosen,
                "rejected": None,
                "swaps": 0,
                "focus": focus,
            }
        )
        if len(rows) == 384:
            break
    assert len(rows) == 384
    for label, n in (
        (ACTION, 128),
        ("replay_video", 28),
        ("replay_prod", 28),
        ("replay_ad", 28),
        ("replay_living", 28),
        ("replay_knowledge", 16),
    ):
        eligible = sorted(
            [r for r in anchor_rows if r["task"] == label],
            key=lambda r: seeded_key("chain-guard", r["id"]),
        )
        assert len(eligible) >= n, (label, len(eligible), n)
        rows.extend(eligible[:n])
    assert len(rows) == len({r["history"] for r in rows}) == 640
    random.Random(84).shuffle(rows)
    OUTPUT.mkdir(exist_ok=True)
    dump_rows(OUTPUT / "train.jsonl", rows)
    for name in ("dev-inputs.jsonl", "dev-labels-local.jsonl"):
        (OUTPUT / name).write_bytes((ANCHOR / name).read_bytes())
    out = {
        "train_sha256": digest_file(OUTPUT / "train.jsonl"),
        "source": original["repo"],
        "source_revision": original["revision"],
        "source_pin_sha256": digest_file(source_pin),
        "baseline_dev_sha256": digest_file(dev_path),
        "official_manifest_sha256": digest_file(benchmark_path),
        "heldout_rows": len(held),
        "prior_variant_train_sha256": digest_file(ANCHOR / "train.jsonl"),
        "earlier_personal_train_sha256": digest_file(base_train),
        "official_chat_template_sha256": digest_file(template),
        "fresh_chain_pool": len(release),
        "rejections": dict(counts),
        "event_action_weight": WEIGHT,
        "counts": dict(Counter(r["task"] for r in rows)),
        "fresh_chain_rows": 384,
        "action_focus_tokens": sum(len(r.get("focus", [])) for r in rows),
        "total_answer_tokens": sum(len(r["chosen"]) for r in rows),
        "dev_inputs_sha256": digest_file(OUTPUT / "dev-inputs.jsonl"),
        "dev_labels_sha256": digest_file(OUTPUT / "dev-labels-local.jsonl"),
    }
    save_json(OUTPUT / "data-manifest.json", out)
    print(json.dumps(out, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
