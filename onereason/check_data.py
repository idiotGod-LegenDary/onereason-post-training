"""Compare the reconstructed train and dev files with the original experiment."""

import json

from onereason.evalkit import ROOT, digest_file


def main():
    dev_hashes = {
        "dev-inputs.jsonl": "9270c4f24f6d63ee1cbe83c2a3f846e53cbd38b581ab66c150cc202334cb399a",
        "dev-labels-local.jsonl": "81fe993803f3c9b4be5e69ff744815f584900d577d6c93db2445b475ed56e470",
    }
    for stage in ["preference", "chain"]:
        folder = ROOT / "runs" / stage
        reference = json.loads((ROOT / "results" / f"{stage}.json").read_bytes())
        for name, expected in {"train.jsonl": reference["train_sha256"], **dev_hashes}.items():
            if digest_file(folder / name) != expected:
                raise ValueError(f"Rebuilt file differs from the archived run: {stage}/{name}")
        rows = [json.loads(line) for line in (folder / "train.jsonl").read_bytes().splitlines()]
        if len(rows) != len({r["history"] for r in rows}) or len(rows) != sum(
            reference["tasks"].values()
        ):
            raise ValueError(f"Wrong size or duplicate training histories: {stage}")
        if sum(len(r.get("focus", [])) for r in rows) != reference["tokens"].get(
            "weighted_event_actions", 0
        ):
            raise ValueError(f"Unexpected weighted token count: {stage}")
        print(
            f"{stage}: {len(rows)} training rows, both development files and action masks verified"
        )


if __name__ == "__main__":
    main()
