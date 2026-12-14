"""LoRA SFT with an optional SimPO loss on historical behavior preferences."""

import argparse
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import torch
from peft import PeftModel
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, get_cosine_schedule_with_warmup


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def log_probability(model, prompt, target, focus=None):
    # Align each answer token with the logit at the previous position.
    full = torch.tensor([prompt + target[:-1]], device="cuda", dtype=torch.long)
    select = torch.arange(len(prompt) - 1, len(prompt) - 1 + len(target), device="cuda")
    logits = model(input_ids=full, logits_to_keep=select, use_cache=False).logits[0]
    target_tensor = torch.tensor(target, device="cuda", dtype=torch.long)
    losses = F.cross_entropy(logits.float(), target_tensor, reduction="none")
    if focus:
        weights = torch.ones_like(losses)
        weights[focus] = 2.0
        return -(losses * weights).sum() / weights.sum()
    return -losses.mean()


def train(args):
    data_dir = args.data
    data_pin = json.loads((data_dir / "data-manifest.json").read_bytes())
    raw_data = data_dir / "train.jsonl"
    if digest(raw_data) != data_pin["train_sha256"]:
        raise ValueError("Training data hash mismatch")
    rows = [json.loads(line) for line in raw_data.read_bytes().splitlines()]
    assert len({r["history"] for r in rows}) == len(rows)
    if not rows or args.accumulation < 1 or len(rows) % args.accumulation:
        raise ValueError("Training data must contain complete accumulation groups")
    if digest(args.base / "model.safetensors") != args.base_sha:
        raise ValueError("Base model SHA256 mismatch")
    if digest(args.adapter / "adapter_model.safetensors") != args.adapter_sha:
        raise ValueError("Adapter SHA256 mismatch")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
    base = AutoModelForCausalLM.from_pretrained(
        args.base,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        local_files_only=True,
        trust_remote_code=False,
    )
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=True, local_files_only=True)
    model.train()
    params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    assert params and all("lora_" in n for n, _ in params)
    params = [p for _, p in params]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    steps = len(rows) // args.accumulation
    if args.steps is not None:
        if not 1 <= args.steps <= steps:
            raise ValueError("Invalid step count")
        steps = args.steps
    schedule = get_cosine_schedule_with_warmup(optimizer, max(4, steps // 20), steps)
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    tasks = Counter()
    seen_tokens = Counter()
    config = {
        "adapter_sha256": args.adapter_sha,
        "base_sha256": args.base_sha,
        "train_sha256": data_pin["train_sha256"],
        "steps": steps,
        "schedule": "cosine",
        "warmup": max(4, steps // 20),
        "lr": args.lr,
        "preference_weight": args.preference_weight,
        "beta": args.beta,
        "margin": args.margin,
        "event_action_weight": 2.0 if any(r.get("focus") for r in rows) else 1.0,
        "accumulation": args.accumulation,
        "seed": 42,
        "rank": model.peft_config["default"].r,
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf8")
    with (args.output / "losses.jsonl").open("x", encoding="utf8", buffering=1) as log:
        for step in range(1, steps + 1):
            optimizer.zero_grad(set_to_none=True)
            batch = rows[(step - 1) * args.accumulation : step * args.accumulation]
            reports = []
            for row in batch:
                target = log_probability(model, row["prompt"], row["chosen"], row.get("focus"))
                loss = -target
                gap_value, pair_loss = None, None
                if row["rejected"] is not None and args.preference_weight:
                    rejected = log_probability(model, row["prompt"], row["rejected"])
                    gap = target - rejected
                    preference = F.softplus(args.margin - args.beta * gap)
                    loss = loss + args.preference_weight * preference
                    gap_value, pair_loss = float(gap.detach()), float(preference.detach())
                if not torch.isfinite(loss):
                    raise FloatingPointError(row["id"])
                (loss / args.accumulation).backward()
                tasks[row["task"]] += 1
                seen_tokens["chosen"] += len(row["chosen"])
                seen_tokens["weighted_event_actions"] += len(row.get("focus", []))
                if row["rejected"] and args.preference_weight:
                    seen_tokens["rejected"] += len(row["rejected"])
                seen_tokens["prompt"] += len(row["prompt"])
                reports.append(
                    {
                        "row": row["id"],
                        "task": row["task"],
                        "loss": float(loss.detach()),
                        "ce": -float(target.detach()),
                        "preference": pair_loss,
                        "gap": gap_value,
                    }
                )
            grad = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
            optimizer.step()
            schedule.step()
            log.write(
                json.dumps(
                    {
                        "step": step,
                        "gradient_norm": grad,
                        "microbatches": reports,
                        "lr": schedule.get_last_lr()[0],
                        "elapsed_seconds": time.monotonic() - started,
                    }
                )
                + "\n"
            )
            if step == 1 or step % 10 == 0 or step == steps:
                print(
                    f"TRAIN {step}/{steps} elapsed={time.monotonic() - started:.1f}s peak={torch.cuda.max_memory_allocated() // 1024**2}MiB",
                    flush=True,
                )
    output = args.output / "adapter"
    model.save_pretrained(output, safe_serialization=True)
    if digest(args.adapter / "adapter_model.safetensors") != args.adapter_sha:
        raise ValueError("Adapter SHA256 mismatch")
    new_digest = digest(output / "adapter_model.safetensors")
    assert new_digest != args.adapter_sha and math.isfinite(grad)
    result = {
        "adapter_sha256": new_digest,
        "parent_adapter_sha256": args.adapter_sha,
        "tasks": dict(tasks),
        "tokens": dict(seen_tokens),
        "train_sha256": data_pin["train_sha256"],
        "optimizer_steps": steps,
        "wall_seconds": time.monotonic() - started,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
    }
    (args.output / "training.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "adapter", "output", "data"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("base-sha", "adapter-sha"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--lr", type=float, required=True)
    cli.add_argument("--accumulation", type=int, default=4)
    cli.add_argument("--beta", type=float, default=4.0)
    cli.add_argument("--margin", type=float, default=0.5)
    cli.add_argument("--preference-weight", type=float, default=0.35)
    cli.add_argument("--steps", type=int)
    train(cli.parse_args())


if __name__ == "__main__":
    main()
