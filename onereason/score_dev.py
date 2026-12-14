"""Score paired train-source development predictions using the project's pinned official scorers."""

import argparse
import json
from pathlib import Path

import numpy as np

from onereason.evalkit import evaluate, register_tasks

METRIC = {
    "challenge_evolution_action_select": "f1",
    "challenge_evolution_topic_gen": "combined_f1_score",
}


def rows(path):
    data = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert len(data) == len({r["id"] for r in data}) == 128
    return {r["id"]: r for r in data}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("predictions", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    labels = rows(args.labels)
    registry = register_tasks()
    from benchmark.tasks.v2_0.evolution_topic_gen.utils import (
        extract_json_from_response,
    )

    result = {}
    values = {}
    for path in args.predictions:
        prediction = rows(path)
        assert prediction.keys() == labels.keys()
        details = {}
        per_model = {}
        values[path.stem] = {}
        for task, metric in METRIC.items():
            ids = [i for i in labels if labels[i]["task"] == task]
            assert len(ids) == 64 and all(prediction[i]["task"] == task for i in ids)
            samples = {
                i: {"ground_truth": labels[i]["answer"], "generations": [prediction[i]["text"]]}
                for i in ids
            }
            metrics, per = evaluate(registry, task, samples)
            summarize = {
                **metrics,
                "length_limits": sum(prediction[i]["finish_reason"] == "length" for i in ids),
                "rows": len(ids),
            }
            if metric == "f1":
                nonempty = [i for i in ids if per[i].get("prediction_items")]
                summarize["parsed_nonempty"] = len(nonempty)
                summarize["f1_on_nonempty"] = (
                    sum(float(per[i][metric]) for i in nonempty) / len(nonempty)
                    if nonempty
                    else None
                )
            else:
                aligned = [i for i in ids if per[i].get("action_f1_score", 0) > 0]
                json_event_lists = 0
                for i in ids:
                    obj = extract_json_from_response(
                        prediction[i]["text"].rsplit("</think>", 1)[-1]
                    )
                    if isinstance(obj, str):
                        obj = json.loads(obj)
                    chain = obj.get("logic_chain", {}) if isinstance(obj, dict) else {}
                    if isinstance(chain, dict) and isinstance(chain.get("events"), list):
                        json_event_lists += 1
                summarize["valid_json_event_list"] = json_event_lists
                summarize["nonzero_event_alignment"] = len(aligned)
                summarize["f1_on_positive_alignment"] = (
                    sum(float(per[i][metric]) for i in aligned) / len(aligned) if aligned else None
                )
                summarize["official_parse_failure_includes_zero_event_alignment"] = True
            per_model[task] = summarize
            details[task] = per
            values[path.stem][task] = np.array([float(per[i].get(metric, 0.0)) for i in ids])
            if abs(float(values[path.stem][task].mean()) - float(metrics[metric])) > 1e-8:
                raise AssertionError((path, task, list(per[ids[0]]), metrics))
        result[path.stem] = {"metrics": per_model, "per_row": details}
    comparisons = {}
    baseline = args.predictions[0].stem
    for model in list(result)[1:]:
        paired = {}
        for task in METRIC:
            difference = values[model][task] - values[baseline][task]
            rng = np.random.default_rng(42)
            sample = rng.choice(difference, size=(5000, len(difference)), replace=True).mean(axis=1)
            paired[task] = {
                "delta": float(difference.mean()),
                "ci95": np.quantile(sample, [0.025, 0.975]).tolist(),
                "wins": int((difference > 0).sum()),
                "losses": int((difference < 0).sum()),
            }
        comparisons[model] = paired
    args.output.write_text(
        json.dumps(
            {"compared_against": baseline, "models": result, "comparisons": comparisons},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )
    for model, details in result.items():
        print(
            model,
            {
                task: round(details["metrics"][task][metric] * 100, 3)
                for task, metric in METRIC.items()
            },
        )
    print(json.dumps(comparisons, ensure_ascii=True))


if __name__ == "__main__":
    main()
