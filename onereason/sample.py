"""Draw alternative interest chains and one independent selection of supporting events."""

import argparse
import json
import re
import time
from pathlib import Path

from vllm import LLM, SamplingParams

TOPIC = "challenge_evolution_topic_gen"
THEME = re.compile(r"(?m)^\s*主题[：:]\s*(\S[^\r\n]*)")


def evidence_prompt(prompt):
    role = prompt.find("角色任务：")
    themes = list(THEME.finditer(prompt))
    if role < 0 or not themes:
        raise ValueError("Prompt lacks a timeline or named interest theme")
    return (
        prompt[:role] + "角色任务：你是一位极端严苛的用户行为数据挖掘专家兼数据格式化专家，"
        "请依托以上用户交互历史，针对指定主题，严格提取出所有相关的历史交互条目。\n\n"
        f"主题：{themes[0][1]}\n\n"
        "输出格式要求：请务必仅返回一个包含 SID 的 JSON 数组，不要附带任何额外的文字解释或冗余内容。"
        "/no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for role in ("model", "inputs", "output"):
        cli.add_argument(role, type=Path)
    args = cli.parse_args()
    rows = [json.loads(line) for line in args.inputs.read_bytes().splitlines()]
    assert all(r["task"] == TOPIC for r in rows)
    assert len(rows) == len({r["id"] for r in rows})
    choices = LLM(
        model=str(args.model),
        seed=84,
        dtype="bfloat16",
        max_model_len=32768,
        gpu_memory_utilization=0.5,
        max_num_seqs=24,
        trust_remote_code=False,
    )
    started = time.monotonic()
    variants = SamplingParams(
        n=4,
        seed=84,
        temperature=0.75,
        top_p=0.95,
        top_k=20,
        max_tokens=1024,
        presence_penalty=1.0,
        skip_special_tokens=False,
    )
    evidence = SamplingParams(
        n=1,
        seed=42,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        max_tokens=1024,
        presence_penalty=1.0,
        skip_special_tokens=False,
    )
    selected = choices.generate([evidence_prompt(r["prompt"]) for r in rows], evidence)
    print(f"EVIDENCE rows={len(selected)} elapsed={time.monotonic() - started:.1f}s", flush=True)
    all_chains = choices.generate([r["prompt"] for r in rows], variants)
    assert len(all_chains) == len(selected) == len(rows)
    with args.output.open("x", encoding="utf8", buffering=1) as output:
        for r, chains, items in zip(rows, all_chains, selected):
            assert len(chains.outputs) == 4
            data = {
                "id": r["id"],
                "task": TOPIC,
                "texts": [x.text for x in chains.outputs],
                "tokens": [len(x.token_ids) for x in chains.outputs],
                "finish": [x.finish_reason for x in chains.outputs],
                "evidence": items.outputs[0].text,
                "evidence_tokens": len(items.outputs[0].token_ids),
            }
            output.write(json.dumps(data, ensure_ascii=False) + "\n")
    print(f"CHAINS rows={len(rows)} elapsed={time.monotonic() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
