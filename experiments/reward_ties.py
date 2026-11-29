"""Small controlled comparison of skipping reward ties versus SFT fallback.

Retains the upstream beam/sequence-level GRPO-style objective for comparability.
This is not a token-level implementation of standard GRPO.
"""

import argparse
import copy
import json
import os
import platform
import random
import re
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from statistics import mean, pstdev

import torch

from data_prep.text_preprocessing import transform_training_text
from evaluation.metrics import compute_format_reward, format_compliance, wer_score
from experiments.asr_common import (
    ASRDataset, JsonlLogger, OWSMModel, RewardConfig, evaluate, load_yaml,
    parse_common_config, set_seed, write_resolved_config,
)
from experiments.grpo import group_advantages
from experiments.tie_policy import loss_weights


def run(values, persist=lambda: None):
    common = parse_common_config(values)
    cfg = values["training"]
    mode = cfg["mode"]
    weight = cfg.get("sft_weight", 0.1)
    threshold = cfg.get("tie_threshold", 1e-6)
    loss_weights(mode, [], threshold=threshold, sft_weight=weight)
    if common.dataset.train_text_transform != "none":
        raise ValueError("Keep raw references for reward; SFT targets are transformed separately")
    if min(cfg["batch_size"], cfg["epochs"], cfg["max_seconds"], cfg["checkpoint_every"], cfg["num_hypotheses"]) <= 0:
        raise ValueError("batch_size, epochs, and max_seconds must be positive")
    out = Path(common.runtime.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "resolved_config.yaml").exists():
        raise FileExistsError(f"Refusing to overwrite run: {out}")
    write_resolved_config(out, values)
    started = time.monotonic()
    set_seed(common.runtime.seed)
    reward_cfg = RewardConfig(**values.get("reward", {}))
    train_set = ASRDataset(common.dataset, train=True, seed=common.runtime.seed)
    if not len(train_set):
        raise ValueError("Empty training split")
    runner = OWSMModel(common.model, common.runtime, nbest=cfg["num_hypotheses"])
    reference = None if mode == "sft" else copy.deepcopy(runner.model).eval()
    if reference is not None:
        reference.requires_grad_(False)
    optimizer = torch.optim.Adam(runner.model.parameters(), lr=cfg["learning_rate"])
    run_wandb = None
    if values.get("tracking", {}).get("wandb", False):
        import wandb
        run_wandb = wandb.init(
            project="asr-reward-ties", name=out.name, config=values,
            mode=os.environ.get("WANDB_MODE", "offline"), dir=str(out),
        )
    provenance = {
        "python": platform.python_version(), "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "source_tree": values.get("source_tree"),
    }
    (out / "environment.json").write_text(json.dumps(provenance, indent=2))
    with (out / "packages.txt").open("w") as handle:
        subprocess.run([os.sys.executable, "-m", "pip", "freeze"], stdout=handle, check=True)

    def sync():
        if runner.device.type == "cuda":
            torch.cuda.synchronize()

    def save(processed, updates):
        temporary = out / "checkpoint.tmp"
        torch.save({
            "state_dict": runner.model.state_dict(), "optimizer": optimizer.state_dict(),
            "config": values, "processed": processed, "updates": updates,
            "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }, temporary)
        temporary.replace(out / "checkpoint.pt")
        persist()

    processed = usable_count = updates = fallback_count = 0
    pending = []
    training_started = time.monotonic()
    with JsonlLogger(out, "samples.jsonl") as samples, JsonlLogger(out, "updates.jsonl") as logs:
        def update():
            nonlocal updates
            if not pending:
                return
            sync()
            tick = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            policy_losses, sft_losses, kls = [], [], []
            # Sequential backwards bound memory; skipped samples contribute zero
            # to the batch average rather than changing the batch denominator.
            for sample, hypotheses, rewards, rl_weight, supervised_weight in pending:
                loss = None
                if rl_weight:
                    runner.model.eval()
                    policy = runner.sequence_log_probs(sample, hypotheses, length_normalize=True)
                    with torch.no_grad():
                        policy_model = runner.model
                        try:
                            runner.model = reference
                            ref = runner.sequence_log_probs(sample, hypotheses, length_normalize=True)
                        finally:
                            runner.model = policy_model
                    advantage = torch.tensor(group_advantages(rewards), device=runner.device)
                    # One optimization pass: ratio is initially one, as upstream.
                    ratio = (policy - policy.detach()).exp()
                    policy_loss = -(ratio * advantage).mean()
                    log_ratio = ref - policy
                    kl = (log_ratio.exp() - log_ratio - 1).mean()
                    loss = policy_loss + cfg["kl_beta"] * kl
                    policy_losses.append(float(policy_loss.detach()))
                    kls.append(float(kl.detach()))
                if supervised_weight:
                    supervised_sample = dict(sample, reference=transform_training_text(
                        sample["raw_reference"], "format_sft_v1"
                    ))
                    supervised_loss = runner.sft_loss(supervised_sample)
                    term = supervised_weight * supervised_loss
                    loss = term if loss is None else loss + term
                    sft_losses.append(float(supervised_loss.detach()))
                if loss is not None:
                    (loss / len(pending)).backward()
            if policy_losses or sft_losses:
                grad = torch.nn.utils.clip_grad_norm_(runner.model.parameters(), cfg["max_grad_norm"])
                optimizer.step()
                updates += 1
                sync()
                record = {
                    "update": updates, "processed": processed,
                    "usable_ratio": usable_count / processed if mode != "sft" else None,
                    "fallback_ratio": fallback_count / processed,
                    "policy_loss": mean(policy_losses) if policy_losses else None,
                    "sft_loss": mean(sft_losses) if sft_losses else None,
                    "kl_proxy": mean(kls) if kls else None,
                    "grad_norm": float(grad), "update_seconds": time.monotonic() - tick,
                    "elapsed_seconds": time.monotonic() - started,
                }
                logs.write(record)
                print(json.dumps(record), flush=True)
                if run_wandb:
                    run_wandb.log({k: v for k, v in record.items() if v is not None}, step=updates)
            pending.clear()

        for epoch in range(cfg["epochs"]):
            indices = list(range(len(train_set)))
            random.Random(common.runtime.seed + epoch).shuffle(indices)
            for index in indices:
                # This is a soft training limit; Modal adds a hard invocation timeout.
                if time.monotonic() - started >= cfg["max_seconds"]:
                    break
                sample = train_set[index]
                sync()
                tick = time.monotonic()
                hypotheses = [] if mode == "sft" else runner.generate(sample["speech"])
                sync()
                generation_seconds = time.monotonic() - tick
                rewards = [compute_format_reward(sample["raw_reference"], h, **asdict(reward_cfg)) for h in hypotheses]
                rl_weight, supervised_weight = loss_weights(
                    mode, rewards, threshold=threshold, sft_weight=weight,
                )
                usable = len(rewards) >= 2 and pstdev(rewards) > threshold
                processed += 1
                usable_count += usable
                fallback_count += mode == "fallback" and not usable
                samples.write({
                    "processed": processed, "epoch": epoch + 1, "sample_id": sample["id"],
                    "reference": sample["raw_reference"], "hypotheses": hypotheses,
                    "rewards": rewards, "reward_std": pstdev(rewards) if rewards else 0,
                    "unique_rewards": len(set(round(r, 8) for r in rewards)),
                    "unique_texts": len(set(hypotheses)),
                    "unique_normalized_texts": len(set(" ".join(re.sub(r"[^a-z0-9]+", " ", h.lower()).split()) for h in hypotheses)),
                    "wer": [wer_score(sample["raw_reference"], h) for h in hypotheses],
                    "format": [format_compliance(h) for h in hypotheses],
                    "usable": usable, "rl_weight": rl_weight, "sft_weight": supervised_weight,
                    "route_reason": "supervised_baseline" if mode == "sft" else (
                        "informative" if usable else ("missing_candidates" if len(hypotheses) < 2 else "reward_tie")
                    ),
                    "generation_seconds": generation_seconds,
                })
                pending.append((sample, hypotheses, rewards, rl_weight, supervised_weight))
                if len(pending) == cfg["batch_size"]:
                    update()
                    if processed % cfg["checkpoint_every"] == 0:
                        save(processed, updates)
            update()
            save(processed, updates)
            if time.monotonic() - started >= cfg["max_seconds"]:
                break
    summary = {
        "mode": mode, "processed": processed, "updates": updates,
        "usable_ratio": usable_count / processed if processed and mode != "sft" else None,
        "fallback_count": fallback_count, "training_seconds": time.monotonic() - training_started,
        "elapsed_seconds": time.monotonic() - started,
        "stopped_by_time": time.monotonic() - started >= cfg["max_seconds"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    persist()
    del runner, reference, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if values.get("evaluate", False):
        eval_set = ASRDataset(common.dataset, train=False, seed=common.runtime.seed)
        summary["evaluation"] = evaluate(common, eval_set, out / "checkpoint.pt", mode)
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        persist()
    if run_wandb:
        run_wandb.summary.update(summary)
        run_wandb.finish()
        persist()
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run(load_yaml(args.config))
