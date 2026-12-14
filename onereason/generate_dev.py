"""Generate identical frozen development predictions for one merged checkpoint."""

import argparse
import json
import time
from pathlib import Path

from vllm import LLM, SamplingParams

ACTION = "challenge_evolution_action_select"
TOPIC = "challenge_evolution_topic_gen"
BUDGET = {ACTION: 2048, TOPIC: 4096}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for role in ("model", "inputs", "output"):
        cli.add_argument(role, type=Path)
    args = cli.parse_args()
    rows = [json.loads(line) for line in args.inputs.read_bytes().splitlines()]
    assert len(rows) == len({r["id"] for r in rows}) == 128
    started = time.monotonic()
    model = LLM(
        model=str(args.model),
        seed=42,
        dtype="bfloat16",
        max_model_len=32768,
        gpu_memory_utilization=0.5,
        max_num_seqs=24,
        trust_remote_code=False,
    )
    with args.output.open("x", encoding="utf8", buffering=1) as stream:
        for task, budget in BUDGET.items():
            planned = [row for row in rows if row["task"] == task]
            params = SamplingParams(
                seed=42,
                temperature=0.6,
                top_p=0.95,
                top_k=20,
                max_tokens=budget,
                presence_penalty=1.0,
                skip_special_tokens=False,
            )
            answers = model.generate([row["prompt"] for row in planned], params)
            assert len(answers) == len(planned) == 64
            for row, answer in zip(planned, answers):
                output = answer.outputs[0]
                record = {
                    "id": row["id"],
                    "task": row["task"],
                    "text": output.text,
                    "finish_reason": output.finish_reason,
                    "completion_tokens": len(output.token_ids),
                }
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(
                f"DEV {task} rows={len(answers)} elapsed={time.monotonic() - started:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
