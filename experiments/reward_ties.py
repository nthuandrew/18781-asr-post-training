"""Small controlled comparison of skipping reward ties versus SFT fallback.

Retains the upstream beam/sequence-level GRPO-style objective for comparability.
This is not a token-level implementation of standard GRPO.
"""

import argparse
import copy
import json
import math
import os
import platform
import random
import re
import subprocess
import time
from pathlib import Path
from statistics import mean, pstdev

import torch

from data_prep.text_preprocessing import inverse_normalize_number_words, transform_training_text
from evaluation.metrics import format_compliance, wer_score
from experiments.reward_ablation import reward_components
from experiments.asr_common import (
    ASRDataset, JsonlLogger, OWSMModel, RewardConfig, evaluate, load_yaml,
    parse_common_config, set_seed, write_resolved_config,
)
from experiments.grpo import group_advantages
from experiments.tie_policy import loss_weights
from experiments.wandb_tracking import verify_run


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
    reward_variant = cfg.get("reward_variant", "A")
    data_seed = cfg.get("data_seed", common.runtime.seed)
    order_seed = cfg.get("order_seed", common.runtime.seed)
    run_wandb = None
    if values.get("tracking", {}).get("wandb", False):
        import wandb
        tracking_mode = values["tracking"].get("mode", "online")
        if tracking_mode != "online":
            raise ValueError("This experiment requires confirmed online W&B tracking")
        from wandb.errors import AuthenticationError

        for attempt in range(3):
            try:
                wandb.login(verify=True, timeout=30)
                break
            except AuthenticationError as error:
                transient = "did not respond in time" in str(error).lower()
                if not transient or attempt == 2:
                    raise
                delay = 5 * (2 ** attempt)
                print(f"W&B verification timed out; retrying in {delay}s", flush=True)
                time.sleep(delay)
        run_wandb = wandb.init(
            project="asr-reward-ties", name=out.name, config=values, mode="online",
            dir=str(out), settings=wandb.Settings(init_timeout=45),
        )
        if run_wandb.offline:
            raise RuntimeError("W&B fell back to offline mode")
        (out / "wandb_run.json").write_text(json.dumps({
            "url": run_wandb.url, "path": run_wandb.path, "mode": "online",
        }, indent=2))
        run_wandb.log({"training_started": 1})
        persist()

    eval_set = ASRDataset(common.dataset, train=False, seed=common.runtime.seed) if values.get("evaluate") else None
    validation_history = []

    def validate(checkpoint, label, step):
        metrics = evaluate(common, eval_set, checkpoint, label)
        rows = [json.loads(line) for line in (out / f"{label}_predictions.jsonl").read_text().splitlines()]
        if not rows or all(not row["prediction"].strip() for row in rows):
            raise RuntimeError("Validation produced no nonempty predictions")
        metrics["number_normalized_wer"] = mean(wer_score(
            inverse_normalize_number_words(row["reference"]),
            inverse_normalize_number_words(row["prediction"]),
        ) for row in rows)
        if not all(math.isfinite(value) for value in metrics.values()):
            raise FloatingPointError("Nonfinite validation metrics")
        record = {"label": label, "update": step, **metrics}
        validation_history.append(record)
        (out / "validation.json").write_text(json.dumps(validation_history, indent=2))
        if run_wandb:
            run_wandb.log({"update": step, **{f"validation/{key}": value for key, value in metrics.items()}})
        persist()
        if len(validation_history) > 1:
            regression = metrics["number_normalized_wer"] - validation_history[0]["number_normalized_wer"]
            if regression > cfg.get("max_wer_regression", 0.2):
                raise RuntimeError(f"Validation WER regressed by {regression:.3f}; stopped for inspection")
        return metrics

    if eval_set is not None:
        validate(None, "base", 0)
    set_seed(common.runtime.seed)
    train_set = ASRDataset(common.dataset, train=True, seed=data_seed)
    if not len(train_set):
        raise ValueError("Empty training split")
    runner = OWSMModel(common.model, common.runtime, nbest=cfg["num_hypotheses"])
    reference = None if mode == "sft" else copy.deepcopy(runner.model).eval()
    if reference is not None:
        reference.requires_grad_(False)
    optimizer = torch.optim.Adam(runner.model.parameters(), lr=cfg["learning_rate"])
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

    last_saved = None

    def save(processed, updates):
        nonlocal last_saved
        if last_saved == (processed, updates):
            return
        tick = time.monotonic()
        temporary = out / "checkpoint.tmp"
        torch.save({
            "state_dict": runner.model.state_dict(), "optimizer": optimizer.state_dict(),
            "config": values, "processed": processed, "updates": updates,
            "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }, temporary)
        temporary.replace(out / "checkpoint.pt")
        persist()
        last_saved = (processed, updates)
        record = {"processed": processed, "update": updates,
                  "checkpoint_seconds": time.monotonic() - tick,
                  "checkpoint_bytes": (out / "checkpoint.pt").stat().st_size}
        with (out / "checkpoints.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        if run_wandb:
            run_wandb.log(record)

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
                    # Checkpoint recomputation must occur before SFT switches to train mode.
                    if not torch.isfinite(loss).item():
                        raise FloatingPointError("Nonfinite preference loss")
                    (loss / len(pending)).backward()
                    loss = None
                if supervised_weight:
                    supervised_sample = dict(sample, reference=transform_training_text(
                        sample["raw_reference"], "format_sft_v1"
                    ))
                    supervised_loss = runner.sft_loss(supervised_sample)
                    term = supervised_weight * supervised_loss
                    loss = term if loss is None else loss + term
                    sft_losses.append(float(supervised_loss.detach()))
                if loss is not None:
                    if not torch.isfinite(loss).item():
                        raise FloatingPointError("Nonfinite training loss")
                    (loss / len(pending)).backward()
            if policy_losses or sft_losses:
                grad = torch.nn.utils.clip_grad_norm_(
                    runner.model.parameters(), cfg["max_grad_norm"], error_if_nonfinite=True,
                )
                if float(grad) == 0:
                    raise RuntimeError("Zero gradient on an active training batch")
                # Small samples across parameters confirm that optimizer steps change weights.
                probes = [(p, p.detach().reshape(-1)[::max(1, p.numel() // 16)][:16].clone())
                          for p in runner.model.parameters() if p.requires_grad and p.numel()]
                optimizer.step()
                updates += 1
                parameter_delta = sum(float((p.detach().reshape(-1)[::max(1, p.numel() // 16)][:16] - before).abs().sum())
                                      for p, before in probes)
                sync()
                record = {
                    "update": updates, "processed": processed,
                    "usable_ratio": usable_count / processed if mode != "sft" else None,
                    "fallback_ratio": fallback_count / processed,
                    "policy_loss": mean(policy_losses) if policy_losses else None,
                    "sft_loss": mean(sft_losses) if sft_losses else None,
                    "kl_proxy": mean(kls) if kls else None,
                    "parameter_probe_delta_l1": parameter_delta,
                    "grad_norm": float(grad), "update_seconds": time.monotonic() - tick,
                    "elapsed_seconds": time.monotonic() - started,
                }
                logs.write(record)
                print(json.dumps(record), flush=True)
                if run_wandb:
                    run_wandb.log({k: v for k, v in record.items() if v is not None})
            pending.clear()

        for epoch in range(cfg["epochs"]):
            indices = list(range(len(train_set)))
            random.Random(order_seed + epoch).shuffle(indices)
            for index in indices:
                # This is a soft training limit; Modal adds a hard invocation timeout.
                if time.monotonic() - training_started >= cfg["max_seconds"]:
                    break
                sample = train_set[index]
                sync()
                tick = time.monotonic()
                hypotheses = [] if mode == "sft" else runner.generate(sample["speech"])
                sync()
                generation_seconds = time.monotonic() - tick
                components = [
                    reward_components(sample["raw_reference"], hypothesis, reward_variant,
                                      sample.get("display_reference"))
                    for hypothesis in hypotheses
                ]
                rewards = [
                    reward_cfg.format_weight * style
                    - reward_cfg.wer_weight * max(0.0, error - reward_cfg.wer_tolerance)
                    for error, style in components
                ]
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
                    "reward_components": components,
                    "usable": usable, "rl_weight": rl_weight, "sft_weight": supervised_weight,
                    "route_reason": "supervised_baseline" if mode == "sft" else (
                        "informative" if usable else ("missing_candidates" if len(hypotheses) < 2 else "reward_tie")
                    ),
                    "generation_seconds": generation_seconds,
                })
                pending.append((sample, hypotheses, rewards, rl_weight, supervised_weight))
                if len(pending) == cfg["batch_size"]:
                    update()
                    interval = cfg.get("eval_interval_updates", 0)
                    eval_due = (eval_set is not None and interval and updates and updates % interval == 0
                                and validation_history[-1]["update"] != updates)
                    if processed % cfg["checkpoint_every"] == 0 or eval_due:
                        save(processed, updates)
                    if eval_due:
                        with torch.random.fork_rng(devices=[runner.device] if runner.device.type == "cuda" else []):
                            validate(out / "checkpoint.pt", f"step_{updates}", updates)
            update()
            save(processed, updates)
            if time.monotonic() - training_started >= cfg["max_seconds"]:
                break
    summary = {
        "mode": mode, "processed": processed, "updates": updates,
        "reward_variant": reward_variant, "data_seed": data_seed, "order_seed": order_seed,
        "usable_ratio": usable_count / processed if processed and mode != "sft" else None,
        "fallback_count": fallback_count, "training_seconds": time.monotonic() - training_started,
        "elapsed_seconds": time.monotonic() - started,
        "stopped_by_time": time.monotonic() - training_started >= cfg["max_seconds"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    persist()
    del runner, reference, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if eval_set is not None:
        summary["evaluation"] = validate(out / "checkpoint.pt", "final", updates)
        summary["baseline_evaluation"] = validation_history[0]
        if "reward_variant" in cfg:
            from experiments.reward_tie_analysis import read_rows, score_predictions

            scores = score_predictions(read_rows(out / "final_predictions.jsonl"))
            summary["evaluation_counts"] = {
                key: {"mean": mean(data) if data else None, "examples": len(data)}
                for key, data in scores.items()
            }
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        persist()
    if run_wandb:
        run_wandb.summary.update(summary)
        path, base_url = run_wandb.path, run_wandb.settings.base_url
        run_wandb.finish()
        verification = verify_run(
            wandb, path, base_url=base_url, summary={"updates": updates},
            history={"update": updates} if updates else None,
        )
        (out / "wandb_verified.json").write_text(json.dumps({**verification, "updates": updates}))
        persist()
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run(load_yaml(args.config))
