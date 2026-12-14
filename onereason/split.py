"""Build the local train/dev pilot and an audited v3.1 evaluation row manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

import pyarrow.parquet as pq

from onereason.evalkit import (
    ASSETS,
    DATA,
    FROZEN,
    PROTOCOL,
    ROOT,
    digest_file,
    fingerprint,
    save_json,
    text_content,
    verify,
)

TASKS = PROTOCOL["official_tasks"]
PRODUCT, ACTION, TOPIC = TASKS[1], TASKS[4], TASKS[5]
SFT = ASSETS / "data" / "training_sources" / "onereason_sft"
I13 = (
    ASSETS
    / "third_party"
    / "cornercase-i13"
    / "assets"
    / "derived"
    / "releases"
    / "e3_userres_r80_retkl_v3_s875"
)
RECIPE_SEED = 42
SID = re.compile(r"(?:<\|(video|prod|ad|living)_begin\|>)?(<s_a_\d+><s_b_\d+><s_c_\d+>)")
TIMELINE = re.compile(r"【用户交互历史】[：:]")
DATE = re.compile(r"^\s*【\d{4}-\d{2}-\d{2}】\s*$")
EVENT = re.compile(r"^\s*(?:(?:\d{2}|--):(?:\d{2}|--)(?::\d{2})?\s+)?\[[^\]\n]+\]\s*(.+)$")
REC_START = re.compile(r"(?:用户多域历史行为|用户的多域历史行为信息|已知如下用户跨场景行为)[：:]")
REC_END = re.compile(r"\n\s*(?=请|任务[：:]|问题[：:]|根据|基于)")
CLICK_GOLD = re.compile(r"点击[^。！？\n]{0,35}(?:商品|产品)|(?:商品|产品)[^。！？\n]{0,35}点击")
MIN_SET = 12
WINDOW = 8
NUMERATOR, DENOMINATOR = 17, 20


def seeded_key(*values):
    return hashlib.sha256("|".join(str(v) for v in (RECIPE_SEED, *values)).encode()).digest()


def messages(raw):
    return json.loads(raw) if isinstance(raw, str) else raw


def merge_roles(ms, role):
    return "\n".join(text_content(m["content"]) for m in ms if m["role"] == role)


def clean_history(user):
    """Remove task instructions and examples so their SIDs cannot overlap histories."""
    header = TIMELINE.search(user)
    if header:
        lines = []
        for line in user[header.end() :].splitlines():
            if not line.strip():
                continue
            if not (DATE.fullmatch(line) or EVENT.fullmatch(line)):
                break
            lines.append(line.strip())
        if lines:
            return "timeline", "\n".join(lines)
    header = REC_START.search(user)
    if header:
        return "multi_domain", REC_END.split(user[header.end() :], maxsplit=1)[0].strip()
    return "", user


@dataclass(slots=True)
class Signature:
    prompt: str
    history: str
    order: tuple
    items: frozenset


class Encoder:
    def __init__(self):
        self.sid_ids = {}

    def encode(self, user):
        kind, history = clean_history(user)
        # Drop domain for leakage screening because an older transform can strip
        # the domain tag. This errs toward exclusion when code triples collide.
        order = tuple(
            self.sid_ids.setdefault(m[2], len(self.sid_ids)) for m in SID.finditer(history)
        )
        return Signature(
            fingerprint(user), fingerprint(history) if kind else "", order, frozenset(order)
        )


def window_anchors(order):
    for i in range(len(order) - WINDOW + 1):
        key = order[i : i + WINDOW]
        if len(set(key)) == WINDOW:
            yield key


class HistoryIndex:
    def __init__(self, records):
        self.records = records
        self.counts = Counter(
            sid for sig in records.values() if len(sig.items) >= MIN_SET for sid in sig.items
        )
        self.prompts = defaultdict(list)
        self.histories = defaultdict(list)
        self.prefix = defaultdict(list)
        self.windows = defaultdict(list)
        for key, sig in records.items():
            self.prompts[sig.prompt].append(key)
            if sig.history:
                self.histories[sig.history].append(key)
            if len(sig.items) >= MIN_SET:
                for sid in self.prefix_filter(sig.items):
                    self.prefix[sid].append(key)
            for anchor in set(window_anchors(sig.order)):
                self.windows[anchor].append(key)

    def prefix_filter(self, items):
        # A pair at this Jaccard threshold must share a token in these prefixes.
        size = len(items)
        required = (NUMERATOR * size + DENOMINATOR - 1) // DENOMINATOR
        return sorted(items, key=lambda i: (self.counts.get(i, 0), i))[: size - required + 1]

    def matches(self, sig):
        found = {}
        for key in self.prompts.get(sig.prompt, ()):
            found[key] = "exact_prompt"
        if sig.history:
            for key in self.histories.get(sig.history, ()):
                found.setdefault(key, "normalized_history")
        if len(sig.items) >= MIN_SET:
            candidates = {
                key for sid in self.prefix_filter(sig.items) for key in self.prefix.get(sid, ())
            }
            for key in candidates - found.keys():
                other = self.records[key].items
                if (
                    min(len(sig.items), len(other)) * DENOMINATOR
                    < max(len(sig.items), len(other)) * NUMERATOR
                ):
                    continue
                intersection = len(sig.items & other)
                union = len(sig.items) + len(other) - intersection
                if DENOMINATOR * intersection >= NUMERATOR * union:
                    found[key] = "exact_sid_set" if intersection == union else "sid_jaccard_085"
        # Walking only starts which occur in the indexed windows keeps common
        # addresses cheap. The full 8-SID key is verified before flagging.
        for i in range(len(sig.order) - WINDOW + 1):
            anchor = sig.order[i : i + WINDOW]
            for key in self.windows.get(anchor, ()):
                found.setdefault(key, "shared_ordered_8_sid_window")
        return found


def rows_in(path, columns):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=columns):
        yield from batch.to_pylist()


def official_eval(encoder):
    records = {}
    sources = {}
    for task in TASKS:
        relative = f"{task}/{task}_test.parquet"
        path = DATA / relative
        count = pq.ParquetFile(path).metadata.num_rows
        sources[task] = {"file": relative, "source_sha256": digest_file(path), "source_rows": count}
        for index, row in enumerate(rows_in(path, ["messages"])):
            user = merge_roles(messages(row["messages"]), "user")
            if not user:
                raise ValueError(f"Missing user input: {task}/{index}")
            records[(task, index)] = encoder.encode(user)
    return records, sources


def gold_response(source, user, assistant):
    final = assistant.rsplit("</think>", 1)[-1].strip()
    kind, history = clean_history(user)
    if "Multi_Hop" in source and kind == "timeline":
        try:
            value = json.loads(final)
        except json.JSONDecodeError:
            return None
        if isinstance(value, list) and value and all(isinstance(v, str) and v for v in value):
            return ACTION, user, final, None
        if isinstance(value, dict):
            chain = value.get("logic_chain")
            events = chain.get("events") if isinstance(chain, dict) else None
            if (
                isinstance(events, list)
                and events
                and all(
                    isinstance(e, dict)
                    and all(
                        isinstance(e.get(k), str) and e[k].strip()
                        for k in ("date", "action", "logic")
                    )
                    for e in events
                )
            ):
                return TOPIC, user, final, None
        return None
    if kind != "multi_domain" or not history or "UserProfile" not in source:
        return None
    targets = list(SID.finditer(final))
    if (
        len(targets) == 1
        and targets[0][1] == "prod"
        and not final[targets[0].end() :].strip("。.!！ ")
        and CLICK_GOLD.search(final[: targets[0].start()])
    ):
        target = targets[0][0]
        return (
            PRODUCT,
            f"用户多域历史行为：\n{history}\n\n请推断用户接下来会点击的商品。",
            target,
            target,
        )
    return None


def iter_training(sft_manifest):
    for path in sorted(I13.glob("*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for index, raw in enumerate(stream, 1):
                row = json.loads(raw)
                historic = [
                    turn[0] for turn in row.get("history", ()) if isinstance(turn, list) and turn
                ]
                user = "\n".join([*historic, row["instruction"], row["input"]]).strip()
                yield "i13/" + path.name, f"{path.name}:{index}", user, None, None
    for relative, expected in sorted(sft_manifest["files"].items()):
        path = SFT / relative
        if digest_file(path) != expected["sha256"]:
            raise ValueError(f"Training source hash mismatch: {relative}")
        source = relative.split("/", 1)[0]
        for index, row in enumerate(rows_in(path, ["messages", "record_id"])):
            ms = messages(row["messages"])
            user = merge_roles(ms, "user")
            assistant = merge_roles(ms, "assistant")
            yield source, f"{relative}:{index}", user, assistant, row["record_id"]


def audit(encoder, idx, sft_manifest):
    scanned = Counter()
    selected = Counter()
    incident = defaultdict(dict)
    candidates = {}
    for source, location, user, answer, record_id in iter_training(sft_manifest):
        scanned[source] += 1
        if not user.strip():
            raise ValueError(f"Empty training prompt: {location}")
        sig = encoder.encode(user)
        for key, reason in idx.matches(sig).items():
            incident[key].setdefault((source, reason), location)
        if answer is not None:
            gold = gold_response(source, user, answer)
            if gold:
                task, _, completion, _ = gold
                selected[(source, task)] += 1
                norm_prompt = sig.prompt if task != PRODUCT else sig.history
                unique = (task, norm_prompt, fingerprint(completion))
                candidates.setdefault(unique, (source, location, sig, record_id))
        if sum(scanned.values()) % 10000 == 0:
            print(f"Scanned {sum(scanned.values()):,} training rows", flush=True)
    return scanned, selected, incident, candidates


def freeze_test(idx, sources, incident, limit):
    chosen = {}
    for task, original in sources.items():
        eligible = [i for i in range(original["source_rows"]) if (task, i) not in incident]
        ranked = sorted(eligible, key=lambda i: seeded_key(task, i))
        # Avoid duplicate timelines within an individual task where possible via
        # deduplication before taking the hash-ranked sample.
        seen = set()
        sample = []
        for i in ranked:
            sig = idx.records[(task, i)]
            group = sig.history or sig.prompt
            if group not in seen:
                sample.append(i)
                seen.add(group)
            if len(sample) == limit:
                break
        if len(sample) != limit:
            raise RuntimeError(f"Only {len(sample)} eligible distinct {task} rows after exclusions")
        chosen[task] = {
            **original,
            "overlap_excluded": original["source_rows"] - len(eligible),
            "official_row_indices": sorted(sample),
        }
    return {
        "benchmark_version": "v3.1",
        "official_data_revision": PROTOCOL["official_data_revision"],
        "seed": RECIPE_SEED,
        "rows_per_task": limit,
        "tasks": chosen,
        "selection": "SHA256(seed|task|official row index) ascending, audit hits excluded, one normalized history per task",
    }


def pilot_split(candidates, dev_per_task, train_per_task):
    by_task = defaultdict(list)
    for key, record in candidates.items():
        by_task[key[0]].append(record)
    group_records = defaultdict(list)
    dev_groups = set()
    for task, records in by_task.items():
        for record in records:
            group_records[record[2].history].append((task, record))
        chosen = set()
        # Shared history groups are assigned once across all tasks.
        for _, _, sig, _ in sorted(records, key=lambda r: seeded_key("dev", task, r[2].history)):
            chosen.add(sig.history)
            if len(chosen) == dev_per_task:
                break
        dev_groups.update(chosen)
    dev_index = HistoryIndex({group: group_records[group][0][1][2] for group in sorted(dev_groups)})
    selected = {"train": {}, "dev": {}}
    overlap_drops = Counter()
    for task, records in sorted(by_task.items()):
        kept = Counter()
        train_groups = set()
        dev_kept = set()
        for source, location, sig, record_id in sorted(
            records, key=lambda r: seeded_key("pilot", task, r[1])
        ):
            group = sig.history
            if group in dev_groups:
                if group in dev_kept:
                    continue
                dev_kept.add(group)
                split = "dev"
            else:
                if kept["train"] >= train_per_task or group in train_groups:
                    continue
                if dev_index.matches(sig):
                    overlap_drops[task] += 1
                    continue
                train_groups.add(group)
                split = "train"
            selected[split][location] = {
                "task": task,
                "source": source,
                "record_id": record_id,
                "history_group_sha256": group,
            }
            kept[split] += 1
    if {row["history_group_sha256"] for row in selected["train"].values()} & dev_groups:
        raise RuntimeError("Train/dev history groups overlap")
    return selected, overlap_drops


def write_pilot(selected, directory):
    needed = {k: (split, v) for split, records in selected.items() for k, v in records.items()}
    shards = defaultdict(dict)
    for location, ref in needed.items():
        path, index = location.rsplit(":", 1)
        shards[path][int(index)] = ref
    pending = {}
    for relative, wanted in sorted(shards.items()):
        for index, row in enumerate(rows_in(SFT / relative, ["messages"])):
            if index not in wanted:
                continue
            ms = messages(row["messages"])
            split, ref = wanted[index]
            task, prompt, completion, target = gold_response(
                ref["source"], merge_roles(ms, "user"), merge_roles(ms, "assistant")
            )
            if ref["task"] != task:
                raise ValueError(f"Pilot task mismatch: {relative}:{index}")
            pending[f"{relative}:{index}"] = (
                split,
                {
                    **ref,
                    "source_location": f"{relative}:{index}",
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": completion},
                    ],
                    **({"gold_sid": target} if target else {}),
                },
            )
    if pending.keys() != needed.keys():
        raise RuntimeError("Some selected pilot records could not be reconstructed")
    result = {}
    for split in selected:
        path = directory / f"sft-pilot-v1-{split}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for location in sorted(selected[split], key=lambda x: seeded_key(split, x)):
                stream.write(json.dumps(pending[location][1], ensure_ascii=False) + "\n")
        result[split] = {
            "file": path.name,
            "sha256": digest_file(path),
            "rows": len(selected[split]),
            "by_task": dict(Counter(r["task"] for r in selected[split].values())),
            "by_source": dict(Counter(r["source"] for r in selected[split].values())),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(test_per_task=128)
    parser.add_argument("--train-per-task", type=int, default=1200)
    parser.add_argument("--dev-per-task", type=int, default=128)
    args = parser.parse_args()
    verify()
    manifest_path = ROOT / "configs" / "onereason_sft_sources.json"
    sft_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if sft_manifest["verified_shards"] != sft_manifest["expected_shards"]:
        raise RuntimeError("Training sources are incomplete")
    i13_names = {"data_seed_teacher_v1.jsonl", "data_user_residual_retention_v1.jsonl"}
    if {p.name for p in I13.glob("*.jsonl")} != i13_names:
        raise RuntimeError("Both restored I-13 data files are required")
    encoder = Encoder()
    records, sources = official_eval(encoder)
    print(f"Loaded {len(records):,} official test rows; creating history index", flush=True)
    idx = HistoryIndex(records)
    scanned, selected, incident, candidates = audit(encoder, idx, sft_manifest)
    print(f"Evaluated {sum(scanned.values()):,} training rows; building manifests", flush=True)
    directory = ROOT / "data" / "local_prepared"
    directory.mkdir(parents=True, exist_ok=True)
    audit_path = ROOT / "reports" / "local_training_data_audit.json"
    save_json(
        audit_path,
        {
            "sft_source_manifest_sha256": digest_file(manifest_path),
            "i13_restored_sha256": {name: digest_file(I13 / name) for name in sorted(i13_names)},
            "training_rows_scanned": dict(scanned),
            "personal_eligible_rows_before_deduplication": [
                {"source": source, "task": task, "rows": n}
                for (source, task), n in sorted(selected.items())
            ],
            "personal_distinct_source_rows": dict(Counter(k[0] for k in candidates)),
            "eval_rows_scanned": len(records),
            "raw_eval_rows_flagged": dict(Counter(task for task, _ in incident)),
            "match_policy": {
                "jaccard": 0.85,
                "min_distinct_history_sids": MIN_SET,
                "ordered_distinct_sid_window": WINDOW,
                "notes": "Across all seven tasks. Match input only, truncate recognized timeline and history before task wording; "
                "ignore SID domain tag for matching. No stable upstream user ID or semantic duplicate guarantee. "
                "A window flags a row conservatively; it is not proof of the same user.",
            },
            "flagged_eval_rows": [
                {
                    "task": task,
                    "official_row": i,
                    "evidence": [
                        {
                            "source": source,
                            "method": method,
                            "first_train_location": matches[(source, method)],
                        }
                        for source, method in sorted(matches)
                    ],
                }
                for (task, i), matches in sorted(incident.items())
            ],
        },
    )
    manifest = freeze_test(idx, sources, incident, args.test_per_task)
    manifest["overlap_audit_sha256"] = digest_file(audit_path)
    manifest["sft_source_manifest_sha256"] = digest_file(manifest_path)
    if manifest["tasks"] != json.loads(FROZEN.read_bytes())["tasks"]:
        raise ValueError("The selected benchmark IDs differ from the published split")
    (directory / FROZEN.name).write_bytes(FROZEN.read_bytes())

    refs, discarded = pilot_split(candidates, args.dev_per_task, args.train_per_task)
    pilot = write_pilot(refs, directory)
    save_json(
        directory / "sft-pilot-v1-split.json",
        {
            "seed": RECIPE_SEED,
            "files": pilot,
            "dev_near_match_drops_from_train_candidates": dict(discarded),
            "split_strategy": "Seeded timeline/history-group holdout; shared groups stay together across tasks. "
            "Check Jaccard and ordered SID windows against the held-out groups before choosing train rows.",
            "sft_source_manifest_sha256": digest_file(manifest_path),
            "test_manifest_sha256": digest_file(directory / "official-v3.1-128x7.json"),
            "local_audit_sha256": digest_file(audit_path),
            "target_construction": "Validated original JSON on interest tasks; removed explicit think blocks. "
            "Product uses a click-worded single terminal product SID; rephrased "
            "request as next clicked product. The public test is never input to optimization.",
            "partition_rows": refs,
        },
    )
    print(
        json.dumps(
            {
                "scanned": dict(scanned),
                "flagged_eval": dict(Counter(t for t, _ in incident)),
                "pilot": pilot,
                "benchmark_rows": len(TASKS) * args.test_per_task,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
