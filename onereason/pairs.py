"""Build behavior-selection preference pairs and supervised replay from audited competition training data."""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from transformers import AutoTokenizer

from onereason.evalkit import ASSETS, ROOT
from onereason.split import (
    ACTION,
    DATA,
    DATE,
    EVENT,
    PRODUCT,
    SFT,
    SID,
    TOPIC,
    Encoder,
    HistoryIndex,
    clean_history,
    digest_file,
    gold_response,
    merge_roles,
    messages,
    rows_in,
    seeded_key,
)

OUTPUT = ROOT / "runs" / "pilot"
CONTEXT = 12288
CAPS = {ACTION: 448, TOPIC: 448, PRODUCT: 224}
DEV_BY_TASK = {ACTION: 64, TOPIC: 64}


def jsonl(path):
    with path.open(encoding="utf8") as stream:
        yield from (json.loads(line) for line in stream)


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def dump_rows(path, rows):
    with path.open("w", encoding="utf8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def timeline(user):
    kind, line_text = clean_history(user)
    if kind != "timeline":
        return {}
    found = {}
    for position, line in enumerate(line_text.splitlines()):
        match = EVENT.fullmatch(line)
        if not match:
            continue
        content = match[1].strip()
        action = re.search(r"\[([^\]]+)\]", line)[1]
        sid = SID.search(content)
        item = sid[0] if sid and sid[1] else content
        if item:
            found.setdefault(item, (position, action, sid[1] if sid else "search"))
    return found


def preference(user, answer, uid):
    found = timeline(user)
    positives = list(dict.fromkeys(item.strip() for item in json.loads(answer)))
    if not positives or not set(positives) <= found.keys():
        return None
    unknown = set(found) - set(positives)
    if not unknown:
        return None
    rng = random.Random(seeded_key("action-negative", uid))
    slots = sorted(positives, key=lambda item: found[item][0])
    wrong = set()
    for good in rng.sample(slots, max(1, (len(slots) + 1) // 2)):
        pos, action, domain = found[good]
        eligible = unknown - wrong
        same_type = [
            item for item in eligible if found[item][1] == action and found[item][2] == domain
        ]
        if not same_type:
            continue
        swap = min(same_type, key=lambda item: (abs(found[item][0] - pos), seeded_key(uid, item)))
        slots.remove(good)
        slots.append(swap)
        wrong.add(swap)
    if not wrong:
        return None
    slots.sort(key=lambda item: found[item][0])
    return json.dumps(slots, ensure_ascii=False), len(wrong)


def verify_chain(user, answer):
    history = clean_history(user)[1]
    sources = {}
    date = None
    for line in history.splitlines():
        if DATE.fullmatch(line):
            date = line.strip().strip("【】")
            sources[date] = []
        elif date and EVENT.fullmatch(line):
            sources[date].append(line)
    events = json.loads(answer)["logic_chain"]["events"]
    if not 2 <= len(events) <= 5:
        return False
    dates = [e["date"].strip() for e in events]
    if dates != sorted(dates) or not all(e["date"].strip() in sources for e in events):
        return False
    for event in events:
        same_date = "\n".join(sources[event["date"].strip()])
        cited = [m[0] for m in SID.finditer(event["action"])]
        if (cited and not all(item in same_date for item in cited)) or any(
            m[0] not in history for m in SID.finditer(event["logic"])
        ):
            return False
        if not cited and not any(
            EVENT.fullmatch(line)[1] in event["action"] for line in sources[event["date"].strip()]
        ):
            return False
    return True


def encode(tokenizer, user, answer):
    answer = answer.strip()
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    full = tokenizer.encode(prompt + answer + "<|im_end|>", add_special_tokens=False)
    if prefix != full[: len(prefix)]:
        return None
    return prefix, full[len(prefix) :]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="Local OneReason base model and tokenizer")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    base = Path(args.base)
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    template = (
        ASSETS / "third_party/official-eval/benchmark/tasks/templates/qwen3_soft_switch.jinja2"
    )
    tokenizer.chat_template = template.read_text(encoding="utf8")
    source_pin = Path("configs/onereason_sft_sources.json")
    pinned = json.loads(source_pin.read_bytes())
    official_pin = Path("data/local_prepared/official-v3.1-128x7.json")
    official = json.loads(official_pin.read_bytes())["tasks"]
    encoder = Encoder()
    held_out = {}
    for task, doc in official.items():
        selected = set(doc["official_row_indices"])
        file = DATA / doc["file"]
        assert digest_file(file) == doc["source_sha256"]
        for index, row in enumerate(rows_in(file, ["messages"])):
            if index in selected:
                held_out[f"official/{task}/{index}"] = encoder.encode(
                    merge_roles(messages(row["messages"]), "user")
                )
    assert len(held_out) == 896
    dev_root = Path("data/local_prepared/sft-pilot-v1-dev.jsonl")
    dev = list(jsonl(dev_root))
    for row in dev:
        held_out["dev/" + row["source_location"]] = encoder.encode(
            merge_roles(row["messages"], "user")
        )
    assert len(dev) == 384
    guard = HistoryIndex(held_out)

    original_personal = Path("data/local_prepared/sft-pilot-v1-train.jsonl")
    known = {row["source_location"] for row in jsonl(original_personal)}
    candidates = defaultdict(list)
    reasons = Counter()
    for relative, expected in sorted(pinned["files"].items()):
        if "Multi_Hop" not in relative:
            continue
        path = SFT / relative
        assert digest_file(path) == expected["sha256"]
        source = relative.split("/", 1)[0]
        for index, row in enumerate(rows_in(path, ["messages", "record_id"])):
            uid = f"{relative}:{index}"
            if uid in known:
                reasons["personal_training_duplicate"] += 1
                continue
            ms = messages(row["messages"])
            user, answer = merge_roles(ms, "user"), merge_roles(ms, "assistant")
            picked = gold_response(source, user, answer)
            if not picked:
                reasons["invalid_source_answer"] += 1
                continue
            task, user, answer, _ = picked
            sig = encoder.encode(user)
            if guard.matches(sig):
                reasons["development_or_official_overlap"] += 1
                continue
            candidates[task].append((seeded_key("candidate", uid), uid, user, answer, sig.history))
    selected, seen_groups, checked = [], set(), Counter()
    for task in (ACTION, TOPIC):
        for _, uid, user, answer, history in sorted(candidates[task]):
            if history in seen_groups:
                continue
            bad, swaps = None, 0
            if task == ACTION:
                pair = preference(user, answer, uid)
                if not pair:
                    checked["action_unusable_pair"] += 1
                    continue
                bad, swaps = pair
            elif not verify_chain(user, answer):
                checked["chain_unverified_event"] += 1
                continue
            tokenized = encode(tokenizer, user, answer)
            negative = encode(tokenizer, user, bad) if bad else None
            if tokenized is None or (bad and (negative is None or tokenized[0] != negative[0])):
                checked["token_boundary"] += 1
                continue
            prompt, chosen = tokenized
            rejected = negative[1] if negative else None
            if len(prompt) + max(len(chosen), len(rejected or [])) > CONTEXT:
                checked["context_cap"] += 1
                continue
            assert len(chosen) > 0 and chosen[-1] == tokenizer.convert_tokens_to_ids("<|im_end|>")
            selected.append(
                {
                    "id": uid,
                    "history": history,
                    "task": task,
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                    "swaps": swaps,
                }
            )
            seen_groups.add(history)
            checked[task] += 1
            if checked[task] >= CAPS[task]:
                break
        if checked[task] < CAPS[task]:
            raise RuntimeError(f"Insufficient verified rows for {task}: {checked[task]}")
    personal = [r for r in jsonl(original_personal) if r["task"] == PRODUCT]
    for row in sorted(personal, key=lambda r: seeded_key("replay", r["source_location"])):
        user = merge_roles(row["messages"], "user")
        if guard.matches(encoder.encode(user)) or row["history_group_sha256"] in seen_groups:
            continue
        tok = encode(tokenizer, user, merge_roles(row["messages"], "assistant"))
        if tok is None or sum(map(len, tok)) > CONTEXT:
            continue
        prompt, chosen = tok
        selected.append(
            {
                "id": row["source_location"],
                "history": row["history_group_sha256"],
                "task": PRODUCT,
                "prompt": prompt,
                "chosen": chosen,
                "rejected": None,
                "swaps": 0,
            }
        )
        seen_groups.add(row["history_group_sha256"])
        checked[PRODUCT] += 1
        if checked[PRODUCT] >= CAPS[PRODUCT]:
            break
    assert checked[PRODUCT] == CAPS[PRODUCT]
    random.Random(42).shuffle(selected)
    dump_rows(OUTPUT / "train.jsonl", selected)
    dev_inputs, dev_labels = [], []
    for task, limit in DEV_BY_TASK.items():
        rows = [r for r in dev if r["task"] == task]
        for row in sorted(rows, key=lambda r: seeded_key("preference-dev", r["source_location"]))[
            :limit
        ]:
            prompt = tokenizer.apply_chat_template(
                row["messages"][:-1],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            dev_inputs.append({"id": row["source_location"], "task": task, "prompt": prompt})
            dev_labels.append(
                {
                    "id": row["source_location"],
                    "task": task,
                    "answer": row["messages"][-1]["content"],
                }
            )
    dump_rows(OUTPUT / "dev-inputs.jsonl", dev_inputs)
    dump_rows(OUTPUT / "dev-labels-local.jsonl", dev_labels)
    manifest = {
        "source": pinned["repo"],
        "source_revision": pinned["revision"],
        "source_pin_sha256": digest_file(source_pin),
        "official_manifest_sha256": digest_file(official_pin),
        "dev_source_sha256": digest_file(dev_root),
        "stage900_replay_source_sha256": digest_file(original_personal),
        "seed": 42,
        "context_limit": CONTEXT,
        "counts": dict(checked),
        "pool_counts": {k: len(v) for k, v in candidates.items()},
        "source_rejections": dict(reasons),
        "official_chat_template_sha256": digest_file(template),
        "held_out_official": 896,
        "held_out_dev": 384,
        "dev_counts": DEV_BY_TASK,
        "train_sha256": digest_file(OUTPUT / "train.jsonl"),
        "dev_inputs_sha256": digest_file(OUTPUT / "dev-inputs.jsonl"),
        "dev_labels_sha256": digest_file(OUTPUT / "dev-labels-local.jsonl"),
        "sequence_tokens": sum(
            len(r["prompt"]) + max(len(r["chosen"]), len(r["rejected"] or [])) for r in selected
        ),
        "preference_swaps": dict(Counter(r["swaps"] for r in selected if r["rejected"])),
        "maximum_tokens": max(
            len(r["prompt"]) + max(len(r["chosen"]), len(r["rejected"] or [])) for r in selected
        ),
    }
    save_json(OUTPUT / "data-manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
