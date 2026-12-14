"""Report two-way row overlap between the released I-13 packs and our frozen splits."""

from __future__ import annotations

import json
from collections import Counter, defaultdict

from onereason.eval_subset import load_manifest
from onereason.evalkit import ROOT, digest_file, save_json
from onereason.split import I13, Encoder, HistoryIndex, clean_history, official_eval

PREPARED = ROOT / "data" / "local_prepared"


def load_pilot(encoder, manifest, split, provenance):
    tab = {}
    desc = manifest["files"][split]
    path = PREPARED / desc["file"]
    if digest_file(path) != desc["sha256"]:
        raise ValueError(f"Pilot data do not match frozen {split} SHA256")
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            ref = row["source_location"]
            key = (split, ref)
            user = next(msg["content"] for msg in row["messages"] if msg["role"] == "user")
            signature = encoder.encode(user)
            if not signature.history or signature.history != row["history_group_sha256"]:
                raise ValueError(f"History group differs from frozen pilot: {split}/{ref}")
            if key in tab:
                raise ValueError(f"Duplicate pilot row: {split}/{ref}")
            tab[key] = signature
            provenance[key] = row["task"]
    if len(tab) != desc["rows"]:
        raise ValueError(f"Wrong number of {split} records")
    return tab


def audit_phases(encoder, index):
    release = json.loads((I13 / "manifest.json").read_text(encoding="utf-8"))
    stats = {}
    seen_parent_prompts = set()
    seen_parent_histories = set()
    for phase in ("parent_training", "residual_training"):
        desc = release["datasets"][phase]
        path = I13 / (desc["id"] + ".jsonl")
        if digest_file(path) != desc["sha256"]:
            raise ValueError(f"Restored I-13 data do not match release: {phase}")
        pairs = defaultdict(list)
        coverage = Counter()
        parent_overlap = Counter()
        total = 0
        with path.open(encoding="utf-8") as stream:
            for total, line in enumerate(stream, 1):
                row = json.loads(line)
                prior = [
                    turn[0] for turn in row.get("history", ()) if isinstance(turn, list) and turn
                ]
                user = "\n".join([*prior, row["instruction"], row["input"]]).strip()
                sig = encoder.encode(user)
                kind, _ = clean_history(user)
                coverage[kind or "unrecognized_history_or_nonhistory_task"] += 1
                if phase == "parent_training":
                    seen_parent_prompts.add(sig.prompt)
                    if sig.history:
                        seen_parent_histories.add(sig.history)
                else:
                    parent_overlap["exact_prompt"] += sig.prompt in seen_parent_prompts
                    parent_overlap["normalized_history"] += bool(
                        sig.history and sig.history in seen_parent_histories
                    )
                for (split, ref), method in index.matches(sig).items():
                    pairs[split].append(
                        {"our_row": ref, "i13_line_1based": total, "method": method}
                    )
        if total != desc["rows"]:
            raise ValueError(f"Wrong number of I-13 rows in {phase}")
        stats[phase] = {
            "source_file": path.name,
            "source_sha256": desc["sha256"],
            "source_rows": total,
            "history_shape_counts": dict(coverage),
            "pairs": pairs,
        }
        if phase == "residual_training":
            stats[phase]["residual_rows_reusing_parent_prompt_or_history"] = dict(parent_overlap)
        print(f"Scanned {total:,} I-13 rows for {phase}", flush=True)
    return stats


def main():
    pilot_path = PREPARED / "sft-pilot-v1-split.json"
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    locked, test_sha = load_manifest(PREPARED / "official-v3.1-128x7.json")
    if test_sha != pilot["test_manifest_sha256"]:
        raise ValueError("Pilot split and fixed benchmark manifests differ")
    encoder = Encoder()
    provenance = {}
    signatures = {}
    for split in ("train", "dev"):
        signatures.update(load_pilot(encoder, pilot, split, provenance))
    all_eval, _ = official_eval(encoder)
    for task, entry in locked["tasks"].items():
        for i in entry["official_row_indices"]:
            key = ("test", f"{task}:{i}")
            signatures[key] = all_eval[(task, i)]
            provenance[key] = task
    del all_eval
    index = HistoryIndex(signatures)
    source_totals = Counter(split for split, _ in signatures)
    stats = audit_phases(encoder, index)
    internal_hits = []
    for (split, ref), sig in signatures.items():
        if split != "dev":
            continue
        for (other_split, other_ref), method in index.matches(sig).items():
            if other_split != "dev":
                internal_hits.append(
                    {
                        "dev_row": ref,
                        "other_split": other_split,
                        "other_row": other_ref,
                        "method": method,
                    }
                )
    combined = {}
    unmatched_dev = []
    for split in ("train", "dev", "test"):
        rows_any_phase = set()
        for phase in stats.values():
            pairs = phase["pairs"].get(split, [])
            our_rows = {pair["our_row"] for pair in pairs}
            rows_any_phase.update(our_rows)
            phase.setdefault("summary", {})[split] = {
                "our_rows_with_any_hit": len(our_rows),
                "our_rows_total": source_totals[split],
                "i13_rows_with_any_hit": len({pair["i13_line_1based"] for pair in pairs}),
                "i13_rows_total": phase["source_rows"],
                "pairs": len(pairs),
                "pairs_by_method": dict(Counter(pair["method"] for pair in pairs)),
                "our_rows_by_task": dict(
                    Counter(provenance[(split, ref)] for ref in sorted(our_rows))
                ),
            }
        combined[split] = {
            "our_rows_with_any_hit": len(rows_any_phase),
            "our_rows_total": source_totals[split],
            "our_rows_by_task": dict(
                Counter(provenance[(split, ref)] for ref in sorted(rows_any_phase))
            ),
        }
        if split == "dev":
            unmatched_dev = [
                {"source_location": ref, "task": provenance[(split, ref)]}
                for part, ref in sorted(signatures)
                if part == split and ref not in rows_any_phase
            ]
    result = {
        "pilot_manifest_sha256": digest_file(pilot_path),
        "test_manifest_sha256": test_sha,
        "policy": "Exact prompt with whitespace/think normalization; exact recognized history; "
        "SID Jaccard >= 0.85 on >=12 unique codes; shared ordered window of 8 distinct SID codes. "
        "Domain tags ignored for SID matching. Pair counts use strongest rule once. No stable user ID.",
        "our_rows_against_either_i13_phase": combined,
        "i13_phases": stats,
        "pilot_internal_dev_against_train_and_test": internal_hits,
        "dev_rows_without_detected_i13_overlap": unmatched_dev,
        "dev_projection_scope": "Optional I-13 diagnostic only; the frozen public benchmark "
        "is the comparison across models.",
        "author_dev_scope": "I-13 release contains two exact training inputs and summarized audits. The "
        "authors' retained O1 samples were separated from residual training only. "
        "No independent complete I-13 dev split is used here.",
    }
    save_json(ROOT / "reports" / "i13_bidirectional_overlap.json", result)
    print(
        json.dumps(
            {
                "our_rows_against_either_i13_phase": combined,
                "by_phase": {name: s["summary"] for name, s in stats.items()},
                "internal_pilot_dev_hits": len(internal_hits),
                "residual_parent_reuse": stats["residual_training"][
                    "residual_rows_reusing_parent_prompt_or_history"
                ],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
