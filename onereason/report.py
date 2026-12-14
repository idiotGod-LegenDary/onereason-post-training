"""Recompute the published aggregate scores and paired intervals from numeric records."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASKS = (
    "challenge_evolution_action_select",
    "challenge_evolution_topic_gen",
    "challenge_recommendation_product",
    "challenge_recommendation_video_full",
    "challenge_recommendation_ad",
    "challenge_recommendation_live",
    "challenge_common_sense",
)


def read(relative):
    return json.loads((ROOT / relative).read_bytes())


def bootstrap(difference):
    draws = np.random.default_rng(42).choice(
        difference, size=(10000, len(difference)), replace=True
    )
    return np.quantile(draws.mean(axis=1), [0.025, 0.975])


def main():
    raw = read("results/checkpoints.json")
    system = read("results/selection.json")
    path = ROOT / "configs/official-v3.1-128x7.json"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = json.loads(path.read_bytes())
    if raw["subset_manifest_sha256"] != digest or system["subset_manifest_sha256"] != digest:
        raise ValueError("Benchmark manifest hash mismatch")
    if set(manifest["tasks"]) != set(TASKS) or raw["rows"] != 896:
        raise ValueError("Inconsistent benchmark coverage")
    scores = {label: record["scores"] for label, record in raw["models"].items()}
    candidate = scores["I13 continuation"]
    for task in TASKS:
        ids = manifest["tasks"][task]["official_row_indices"]
        if len(set(ids)) != 128 or any(
            not 0 <= row < manifest["tasks"][task]["source_rows"] for row in ids
        ):
            raise ValueError(f"Unexpected row IDs for {task}")
    scores["I13 + verification"] = scores["I13"].copy()
    scores["Continuation + verification"] = candidate.copy()
    for task in TASKS[:2]:
        data = system["results"][task]
        ids = {str(i) for i in manifest["tasks"][task]["official_row_indices"]}
        per = data["per_sample"]
        for label, cases in per.items():
            if cases.keys() != ids or not all(0 <= v <= 1 for v in cases.values()):
                raise ValueError(f"Invalid scores or missing IDs for {label}/{task}")
            np.testing.assert_allclose(
                np.mean(list(cases.values())), data["scores"][label], atol=1e-10
            )
        np.testing.assert_allclose(
            [data["scores"]["candidate"], data["scores"]["i13"]],
            [candidate[task], scores["I13"][task]],
            atol=1e-10,
        )
        scores["I13 + verification"][task] = data["scores"]["i13_verified"]
        scores["Continuation + verification"][task] = data["scores"]["candidate_verified"]
        for anchor in ("i13", "candidate", "i13_verified"):
            delta = np.array(
                [value - per[anchor][k] for k, value in per["candidate_verified"].items()]
            )
            saved = data["paired"]["candidate_verified"][anchor]
            interval = bootstrap(delta)
            np.testing.assert_allclose(interval, saved["ci95"], atol=1e-10)
            np.testing.assert_allclose(delta.mean(), saved["delta"], atol=1e-10)
            changes = [int((delta > 0).sum()), int((delta < 0).sum()), int((delta == 0).sum())]
            if changes != [saved[key] for key in ("wins", "losses", "ties")]:
                raise ValueError(f"Paired counts differ for {task}/{anchor}")
            print(
                f"{task} vs {anchor}: {delta.mean() * 100:+.2f} pp "
                f"[{interval[0] * 100:+.2f}, {interval[1] * 100:+.2f}]"
            )
    print("model | action | topic | product | video | ad | live | knowledge")
    for name, values in scores.items():
        print(name, *(f"{values[task] * 100:.2f}" for task in TASKS), sep=" | ")


if __name__ == "__main__":
    main()
