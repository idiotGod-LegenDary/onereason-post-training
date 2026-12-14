"""Build an audit table for models scored on the same frozen 896 official OneReason rows."""

import argparse
import json
import tarfile
from pathlib import Path

import numpy as np

METRICS = {
    "challenge_evolution_action_select": "f1",
    "challenge_evolution_topic_gen": "combined_f1_score",
    "challenge_recommendation_product": "pid_pass@64",
    "challenge_recommendation_video_full": "pid_pass@64",
    "challenge_recommendation_ad": "pid_pass@64",
    "challenge_recommendation_live": "pid_pass@64",
    "challenge_common_sense": "pass@1",
}
MANIFEST = "c6e5dcc95c219e10cf3afeb437e397fbb761da66784474d88c902a52cd7866d6"


def extract(archive, name):
    entries = [n for n in archive.getnames() if n == name or n.endswith("/" + name)]
    if len(entries) != 1:
        raise ValueError((name, len(entries)))
    return json.load(archive.extractfile(entries[0]))


def read_archive(path):
    with tarfile.open(path) as item:
        score = extract(item, "scoring/score.json")
        assert score["subset_manifest_sha256"] == MANIFEST
        assert not score["sid_only_diagnostic"] and set(score["tasks"]) == METRICS.keys()
        protocol = extract(item, "predictions/local_protocol.json")
        assert protocol["subset_manifest_sha256"] == MANIFEST
        assert protocol["max_model_len"] == 32768
        assert set(protocol["evaluation_tasks"]) == METRICS.keys()
        generation_config = {
            k: v
            for k, v in protocol.items()
            if k
            in (
                "protocol",
                "max_model_len",
                "sample_size",
                "evaluation_tasks",
                "gpu_memory_utilization",
                "cpu_threads",
                "ray_cpus",
                "generation_context",
            )
        }
        values = {}
        for task, metric in METRICS.items():
            coverage = score["coverage"][task]
            details = extract(item, f"scoring/per_sample/{task}.json")
            assert len(details) == coverage["denominator"] == 128
            vals = {k: float(r.get(metric, 0.0)) for k, r in details.items()}
            assert abs(np.mean(list(vals.values())) - score["tasks"][task][metric]) < 1e-8, (
                path,
                task,
            )
            values[task] = vals
    return score, values, generation_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", action="append", nargs=2, metavar=("LABEL", "ARCHIVE"), required=True)
    p.add_argument("--anchors", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    checkpoints = {name: read_archive(Path(file)) for name, file in args.model}
    assert len(checkpoints) == len(args.model)
    reports = {}
    for name, (score, details, config) in checkpoints.items():
        comparisons = {}
        for anchor in args.anchors:
            if name == anchor:
                continue
            ref_score, ref, ref_config = checkpoints[anchor]
            assert config == ref_config, (name, anchor, "generation protocol")
            assert score["protocol"] == ref_score["protocol"], (name, anchor, "scoring protocol")
            delta = {}
            for task in METRICS:
                assert details[task].keys() == ref[task].keys()
                diffs = np.array([details[task][i] - ref[task][i] for i in sorted(ref[task])])
                rng = np.random.default_rng(42)
                means = rng.choice(diffs, size=(10000, len(diffs)), replace=True).mean(axis=1)
                delta[task] = {
                    "delta": float(diffs.mean()),
                    "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
                    "wins": int((diffs > 0).sum()),
                    "losses": int((diffs < 0).sum()),
                    "ties": int((diffs == 0).sum()),
                }
            comparisons[anchor] = delta
        reports[name] = {
            "scores": {t: score["tasks"][t][m] for t, m in METRICS.items()},
            "paired": comparisons,
        }
        print(name, [round(100 * reports[name]["scores"][task], 2) for task in METRICS], flush=True)
    args.out.write_text(
        json.dumps({"subset_manifest_sha256": MANIFEST, "rows": 896, "models": reports}, indent=2)
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
