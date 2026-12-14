"""Rank multiple chain predictions using real timeline evidence and inter-sample agreement."""

import argparse
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ACTION = "challenge_evolution_action_select"
TOPIC = "challenge_evolution_topic_gen"
SID = re.compile(r"<\|(?:video|prod|ad|living)_begin\|><s_a_\d+><s_b_\d+><s_c_\d+>")
DATE = re.compile(r"^\s*【(\d{4}-\d{2}-\d{2})】\s*$")
ENTRY = re.compile(
    r"^\s*(?:\d{2}|--):(?:\d{2}|--)(?::(?:\d{2}|--))?\s+\[([^\]\r\n]+)\]\s*(.+?)\s*$"
)
QUOTED = re.compile(r'"(?:[^"\\]|\\.)*"')


def jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def save_rows(path, rows):
    with path.open("w", encoding="utf8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def history(prompt):
    marker = prompt.find("【用户交互历史】")
    body = prompt[marker:] if marker >= 0 else prompt
    by_day = defaultdict(set)
    current = None
    for line in body.splitlines():
        if line.strip().startswith("角色任务"):
            break
        date = DATE.fullmatch(line)
        entry = ENTRY.fullmatch(line)
        if date:
            current = date[1]
        if entry and current:
            category, raw = entry.groups()
            items = set(SID.findall(raw))
            if not items and category.startswith("搜索"):
                items.add(raw.strip().strip('"“”'))
            by_day[current].update(items)
    return by_day


def clean(text):
    return text.rsplit("</think>", 1)[-1].strip()


def list_answer(text):
    final = clean(text)
    start = final.find("[")
    if start < 0:
        return []
    try:
        obj, _ = json.JSONDecoder().raw_decode(final[start:])
    except json.JSONDecodeError:
        obj = []
        for t in QUOTED.finditer(final[start:]):
            try:
                obj.append(json.loads(t[0]))
            except json.JSONDecodeError:
                continue
    return obj if isinstance(obj, list) else []


def chain_answer(text):
    final = clean(text)
    pos = final.find("{")
    if pos < 0:
        return []
    try:
        obj, _ = json.JSONDecoder().raw_decode(final[pos:])
    except json.JSONDecodeError:
        return []
    chain = obj.get("logic_chain", {}) if isinstance(obj, dict) else {}
    events = chain.get("events", []) if isinstance(chain, dict) else []
    return events if isinstance(events, list) else []


def items_from_events(events, day):
    supported = 0
    seen = set()
    dates = []
    for event in events:
        if not isinstance(event, dict):
            continue
        date, action = event.get("date"), event.get("action")
        if not isinstance(date, str) or not isinstance(action, str):
            continue
        dates.append(date)
        references = set(SID.findall(action))
        if not references and "[搜索" in action and "]" in action:
            references = {action.split("]", 1)[1].strip().strip('"“”')}
        if references and references <= day.get(date, set()):
            supported += 1
            seen.update(references)
    if dates != sorted(dates):
        return 0.0, set()
    return (supported / len(events) if events else 0.0), seen


def overlap(a, b):
    return 2 * len(a & b) / (len(a) + len(b)) if a or b else 0.0


def selection(prompt, candidates):
    day = history(prompt)
    known = set().union(*day.values())
    if not known:
        return candidates[0], candidates[0], {"history_grounded": False}
    parsed = [
        [x.strip().strip("“”") for x in list_answer(raw) if isinstance(x, str)]
        for raw in candidates
    ]
    known_sets = [set(xs) & known for xs in parsed]
    plain = [x for x in dict.fromkeys(parsed[0]) if x in known]
    filtered = json.dumps(plain, ensure_ascii=False) if plain else candidates[0]
    if not any(known_sets):
        return filtered, filtered, {"history_grounded": True, "eligible": 0}
    valid = [i for i, s in enumerate(known_sets) if s]
    best = max(
        valid,
        key=lambda i: (
            statistics.mean(overlap(known_sets[i], known_sets[j]) for j in valid),
            len(known_sets[i]) / max(1, len(set(parsed[i]))),
            -i,
        ),
    )
    chosen = [x for x in dict.fromkeys(parsed[best]) if x in known_sets[best]]
    return (
        filtered,
        json.dumps(chosen, ensure_ascii=False),
        {"history_grounded": True, "chosen": best, "eligible": len(valid)},
    )


def chain(prompt, candidates, evidence_text=None):
    day = history(prompt)
    if not day:
        return candidates[0], {"history_grounded": False}
    estimates = [items_from_events(chain_answer(raw), day) for raw in candidates]
    known = set().union(*day.values())
    selected = {
        x.strip().strip('"“”') for x in list_answer(evidence_text or "") if isinstance(x, str)
    } & known
    eligible = [i for i, (coverage, event_ids) in enumerate(estimates) if event_ids]
    if not eligible:
        return candidates[0], {"history_grounded": True, "eligible": 0}

    def priority(i):
        coverage, items = estimates[i]
        agree = statistics.mean(overlap(items, estimates[j][1]) for j in eligible)
        score = (
            0.50 * coverage + 0.25 * agree + 0.25 * overlap(items, selected)
            if selected
            else 0.65 * coverage + 0.35 * agree
        )
        return score, -i

    best = max(eligible, key=priority)
    return candidates[best], {
        "history_grounded": True,
        "coverage": estimates[best][0],
        "chosen": best,
        "eligible": len(eligible),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for role in ("prompts", "normal", "alternatives", "output"):
        cli.add_argument(role, type=Path)
    args = cli.parse_args()
    index = {r["id"]: r for r in jsonl(args.prompts)}
    current = {r["id"]: r for r in jsonl(args.normal)}
    additional = (
        {r["id"]: r for r in jsonl(args.alternatives)} if args.alternatives.exists() else {}
    )
    assert index.keys() == current.keys()
    if additional:
        assert additional.keys() <= current.keys()
    bucket = Counter()
    records = []
    for uid, row in index.items():
        original = current[uid]
        extra = additional.get(uid, {}).get("texts", [])
        candidates = [original["text"], *extra]
        if row["task"] == ACTION:
            filtered, result, receipt = selection(row["prompt"], candidates)
        elif row["task"] == TOPIC:
            result, receipt = chain(
                row["prompt"], candidates, additional.get(uid, {}).get("evidence")
            )
            filtered = original["text"]
        else:
            raise ValueError(row["task"])
        bucket[row["task"]] += len(candidates)
        records.append(
            {
                "id": uid,
                "task": row["task"],
                "text": result,
                "filtered": filtered,
                "finish_reason": "selected",
                "verification": receipt,
            }
        )
    save_rows(args.output, records)
    print(
        json.dumps({"rows": len(records), "candidates": dict(bucket)}, ensure_ascii=True),
        flush=True,
    )


if __name__ == "__main__":
    main()
