"""Run one bounded pilot; artifacts and the reservation ledger live on a Volume.

modal run scripts/modal_reward_ties.py --mode fallback
"""

import json
import netrc
import os
import subprocess
import time
import uuid
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("mira-asr-reward-ties")
volume = modal.Volume.from_name("mira-asr-reward-ties", create_if_missing=True)
if modal.is_local():
    key = os.environ.get("WANDB_API_KEY")
    if not key:
        auth = netrc.netrc().authenticators("api.wandb.ai")
        key = auth[2] if auth else None
    if not key:
        raise RuntimeError("W&B credentials are required before launching")
    wandb_secret = modal.Secret.from_dict({"WANDB_API_KEY": key})
    del key
else:
    wandb_secret = modal.Secret.from_dict({})

tracking_image = (
    modal.Image.debian_slim(python_version="3.11").pip_install("wandb")
    .env({"PYTHONPATH": "/repo"})
    .add_local_file(ROOT / "experiments/__init__.py", "/repo/experiments/__init__.py")
    .add_local_file(ROOT / "experiments/wandb_tracking.py", "/repo/experiments/wandb_tracking.py")
)


@app.function(image=tracking_image, secrets=[wandb_secret], timeout=240, retries=0)
def check_wandb():
    import wandb
    wandb.login(verify=True, timeout=30)
    run = wandb.init(project="asr-reward-ties", job_type="connectivity-check", mode="online",
                     settings=wandb.Settings(init_timeout=45))
    path, url, base_url = run.path, run.url, run.settings.base_url
    run.log({"connection_probe": 1})
    run.summary["connection_verified"] = True
    run.finish()
    from experiments.wandb_tracking import verify_run
    result = verify_run(
        wandb, path, base_url=base_url,
        summary={"connection_verified": True}, history={"connection_probe": 1},
    )
    return {**result, "url": url}



image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libsndfile1", "ffmpeg", "build-essential", "cmake")
    .pip_install("torch==2.6.0", "torchaudio==2.6.0", "numpy<2")
    .pip_install("espnet", "espnet_model_zoo", "datasets<4", "soundfile", "jiwer", "pyyaml", "wandb", "sentencepiece")
    .env({"HF_HOME": "/artifacts/cache/huggingface", "WANDB_MODE": "online", "PYTHONPATH": "/repo"})
)
for folder in ("experiments", "evaluation", "data_prep"):
    image = image.add_local_dir(ROOT / folder, f"/repo/{folder}", ignore=["__pycache__", "*.pyc"])


@app.function(image=image, cpu=2, memory=8192, timeout=180, retries=0)
def check_dependencies():
    from importlib.metadata import version
    import torch
    from torch.nn.utils.rnn import pad_sequence
    from experiments.reward_ties import run
    # Exercise the replacement on integer targets and differentiable features.
    targets = pad_sequence([torch.tensor([1, 2]), torch.tensor([3])],
                           batch_first=True, padding_value=-1)
    assert targets.tolist() == [[1, 2], [3, -1]]
    features = [torch.ones(2, 3, requires_grad=True), torch.ones(1, 3, requires_grad=True)]
    padded = pad_sequence(features, batch_first=True, padding_value=0.0)
    assert tuple(padded.shape) == (2, 2, 3)
    padded.sum().backward()
    assert all(torch.equal(t.grad, torch.ones_like(t)) for t in features)
    return {"imports": "ok", "padding_forward_backward": "ok",
            "versions": {name: version(name) for name in ("torch", "espnet", "datasets", "wandb")}}


@app.function(
    image=image, gpu="A100-40GB", cpu=2, memory=32768,
    volumes={"/artifacts": volume}, secrets=[wandb_secret], timeout=1200, retries=0,
    max_containers=1, scaledown_window=2,
)
def pilot(values, source_revision):
    # Sequential single-container admission; reserve the full hard timeout even
    # when a run finishes early. This is a conservative ledger, not a billing API.
    root = Path("/artifacts")
    ledger_path = root / "reservations.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else []
    reservation = 2.0
    if sum(row["reserved_usd"] for row in ledger) + reservation > 85:
        raise RuntimeError("Experiment reservations exhausted; preserve $15 overhead margin")
    run_id = f"{values['training']['mode']}-{values['runtime']['seed']}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    ledger.append({"run_id": run_id, "reserved_usd": reservation, "status": "reserved"})
    ledger_path.write_text(json.dumps(ledger, indent=2))
    volume.commit()
    values["runtime"]["output_dir"] = f"/artifacts/runs/{run_id}"
    values["source_revision"] = source_revision
    try:
        from experiments.reward_ties import run
        result = run(values, persist=volume.commit)
        ledger[-1]["status"] = "complete"
        return {"run_id": run_id, **result}
    except BaseException as error:
        import sys
        import traceback

        ledger[-1]["status"] = "failed"
        out = Path(values["runtime"]["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "failure.json").write_text(json.dumps({
            "run_id": run_id,
            "source_revision": source_revision,
            "error_type": type(error).__name__,
            "traceback": traceback.format_exc(),
        }, indent=2))
        ledger_path.write_text(json.dumps(ledger, indent=2))
        volume.commit()
        wandb = sys.modules.get("wandb")
        if wandb is not None and wandb.run is not None:
            try:
                wandb.finish(exit_code=1)
            except Exception:
                traceback.print_exc()
        raise
    finally:
        ledger_path.write_text(json.dumps(ledger, indent=2))
        volume.commit()


@app.local_entrypoint()
def main(mode: str = "fallback", seed: int = 13):
    if mode not in {"sft", "grpo", "mixed", "fallback"}:
        raise ValueError("mode must be sft, grpo, mixed, or fallback")
    values = json.loads((ROOT / "configs/reward_ties_pilot.json").read_text())
    values["training"]["mode"] = mode
    values["runtime"]["seed"] = seed
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()
    if dirty:
        raise RuntimeError("Commit source changes before launching a reproducible run")
    # No GPU call is made unless online tracking can write and read evidence.
    print(json.dumps({"dependencies": check_dependencies.remote()}), flush=True)
    connection = check_wandb.remote()
    print(json.dumps({"wandb_connection": connection}), flush=True)
    print(json.dumps(pilot.remote(values, revision), indent=2))


@app.function(image=tracking_image, timeout=3000, retries=0)
def remaining_controls(values, revision):
    import copy
    print(json.dumps({'dependencies': check_dependencies.remote()}), flush=True)
    print(json.dumps({'wandb': check_wandb.remote()}), flush=True)
    results = []
    for mode in ('mixed', 'fallback'):
        config = copy.deepcopy(values)
        config['training']['mode'] = mode
        result = pilot.remote(config, revision)
        results.append(result)
        print(json.dumps(result), flush=True)
    return results


@app.local_entrypoint()
def remaining():
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip():
        raise RuntimeError('Commit source before launching')
    values = json.loads((ROOT / 'configs/reward_ties_pilot.json').read_text())
    call = remaining_controls.spawn(values, revision)
    print(json.dumps({'cloud_coordinator_call_id': call.object_id}), flush=True)


COMPLETED_RUNS = {
    "sft": "sft-13-20261130-061435-124c08",
    "grpo": "grpo-13-20261130-063425-521ebe",
    "mixed": "mixed-13-20261130-182202-dc6385",
    "fallback": "fallback-13-20261130-183123-5a7734",
}


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768,
              volumes={"/artifacts": volume}, timeout=1800, retries=0)
def evaluate_completed(values, output_name):
    from experiments.asr_common import ASRDataset, evaluate, parse_common_config, set_seed
    from experiments.reward_tie_analysis import compare, read_rows

    root = Path("/artifacts")
    output = root / "analyses" / output_name
    runs = root / "runs"
    values["runtime"]["output_dir"] = str(output)
    common = parse_common_config(values)
    checkpoints = {"base": None}
    for mode, run_id in COMPLETED_RUNS.items():
        checkpoint = runs / run_id / "checkpoint.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        checkpoints[mode] = checkpoint
    dataset = ASRDataset(common.dataset, train=False, seed=common.runtime.seed)
    predictions = {}
    for mode, checkpoint in checkpoints.items():
        set_seed(common.runtime.seed)
        evaluate(common, dataset, checkpoint, mode)
        predictions[mode] = read_rows(output / f"{mode}_predictions.jsonl")
        volume.commit()
    result = {"run_ids": COMPLETED_RUNS, "dataset": values["dataset"],
              "examples": len(dataset), **compare(predictions)}
    (output / "expanded_evaluation.json").write_text(json.dumps(result, indent=2))
    volume.commit()
    print(json.dumps(result), flush=True)


@app.function(image=image, cpu=2, memory=4096, volumes={"/artifacts": volume},
              timeout=2100, retries=0)
def followup_analysis(values, output_name):
    import traceback

    from experiments.reward_tie_analysis import audit

    root = Path("/artifacts")
    output = root / "analyses" / output_name
    output.mkdir(parents=True, exist_ok=False)
    try:
        result = audit(root / "runs", COMPLETED_RUNS)
        (output / "audit.json").write_text(json.dumps(result, indent=2))
        volume.commit()
        print(json.dumps({key: result[key] for key in (
            "samples", "fallback_count", "routing", "sft_mixed_pairs",
        )} | {"sft_mixed_changed": len(result["sft_mixed_changes"])}), flush=True)
        evaluate_completed.remote(values, output_name)
    except Exception:
        (output / "failure.json").write_text(json.dumps({"traceback": traceback.format_exc()}, indent=2))
        volume.commit()
        raise


@app.local_entrypoint()
def analyze(eval_examples: int = 0):
    """Audit completed runs and evaluate checkpoints on English FLEURS validation."""
    if eval_examples < 0:
        raise ValueError("eval_examples must be nonnegative")
    values = json.loads((ROOT / "configs/reward_ties_pilot.json").read_text())
    values["dataset"]["eval_examples"] = eval_examples or None
    output_name = f"reward-ties-{uuid.uuid4().hex[:10]}"
    call = followup_analysis.spawn(values, output_name)
    print(json.dumps({"call_id": call.object_id, "volume_path": f"/analyses/{output_name}"}), flush=True)


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768,
              volumes={"/artifacts": volume}, timeout=1200, retries=0)
def decode_candidate_coverage(values, output_name):
    from statistics import mean

    import torch

    from evaluation.metrics import wer_score
    from experiments.asr_common import ASRDataset, OWSMModel, parse_common_config, set_seed
    from experiments.reward_tie_analysis import read_rows

    common = parse_common_config(values)
    root = Path("/artifacts")
    run = root / "runs" / COMPLETED_RUNS["fallback"]
    out = root / "analyses" / output_name
    out.mkdir(parents=True)
    recorded = read_rows(run / "samples.jsonl")
    dataset = ASRDataset(common.dataset, train=True, seed=common.runtime.seed)
    import random
    order = list(range(len(dataset)))
    random.Random(common.runtime.seed).shuffle(order)
    samples = [dataset[index] for index in order]
    if [(s["id"], s["reference"]) for s in samples] != [
        (r["sample_id"], r["reference"]) for r in recorded
    ]:
        raise ValueError("Training log and replay audio selection did not match")

    # One manually selected reference spelling per audited group.
    entities = {
        3: "galapagos", 8: "pittman", 9: "jon stewart", 14: "io",
        16: "callejon del beso", 19: "amir khan", 23: "vanda miss joaquim",
        24: "chambers", 26: "santo domingo", 27: "tracy ullman",
        28: "evangelos kalousis", 32: "jack layton", 37: "war memorial stadium",
        44: "lodin", 45: "herostratus", 51: "tonle sap", 54: "enceladus",
        55: "louis jourdain", 56: "charles batchelor", 61: "bishkek",
        63: "oahu", 64: "sahelanthropus",
    }
    import re
    checkpoint = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=False)
    results = {}
    for width in (4, 8, 16):
        set_seed(common.runtime.seed)
        runner = OWSMModel(common.model, common.runtime, nbest=width)
        runner.model.load_state_dict(checkpoint["state_dict"])
        rows = []
        for index, sample in enumerate(samples, 1):
            start = time.perf_counter()
            hypotheses = runner.generate(sample["speech"])
            elapsed = time.perf_counter() - start
            reference = sample["reference"]
            errors = [wer_score(reference, h) for h in (hypotheses or [""])]
            entity = entities.get(index)
            ranks = [
                rank for rank, hypothesis in enumerate(hypotheses, 1)
                if entity and re.search(r"(?<!\w)" + re.escape(entity) + r"(?!\w)", hypothesis, re.I)
            ]
            rows.append({"row": index, "id": sample["id"], "reference": reference,
                         "hypotheses": hypotheses, "entity": entity, "entity_ranks": ranks,
                         "top1_wer": errors[0], "oracle_wer_at_4": min(errors[:4]),
                         "oracle_wer": min(errors), "seconds": elapsed})
        results[width] = {
            "entity_total": len(entities),
            "entity_top1": sum(1 in r["entity_ranks"] for r in rows),
            "entity_oracle_at_4": sum(any(rank <= 4 for rank in r["entity_ranks"]) for r in rows),
            "entity_oracle": sum(bool(r["entity_ranks"]) for r in rows),
            "entity_hits": [r["row"] for r in rows if r["entity_ranks"]],
            "top1_wer": mean(r["top1_wer"] for r in rows),
            "oracle_wer_at_4": mean(r["oracle_wer_at_4"] for r in rows),
            "oracle_wer": mean(r["oracle_wer"] for r in rows),
            "mean_unique_candidates": mean(len(r["hypotheses"]) for r in rows),
            "mean_seconds": mean(r["seconds"] for r in rows),
        }
        (out / f"beam_{width}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (out / "summary.json").write_text(json.dumps(results, indent=2))
        volume.commit()
        print(json.dumps({"beam": width, **results[width]}), flush=True)
        del runner
        torch.cuda.empty_cache()


@app.local_entrypoint()
def candidate_coverage():
    values = json.loads((ROOT / "configs/reward_ties_pilot.json").read_text())
    output_name = f"candidate-coverage-{uuid.uuid4().hex[:10]}"
    call = decode_candidate_coverage.spawn(values, output_name)
    print(json.dumps({"call_id": call.object_id, "volume_path": f"/analyses/{output_name}"}), flush=True)


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768,
              volumes={"/artifacts": volume}, timeout=1200, retries=0)
def evaluate_model_scale(values, output_name):
    from statistics import mean
    import traceback

    from experiments.asr_common import ASRDataset, evaluate, parse_common_config, set_seed
    from experiments.reward_tie_analysis import paired_interval, paired_rows, read_rows, score_predictions

    root = Path("/artifacts")
    output = root / "analyses" / output_name
    output.mkdir(parents=True, exist_ok=False)
    try:
        values["runtime"]["output_dir"] = str(output)
        common = parse_common_config(values)
        dataset = ASRDataset(common.dataset, train=False, seed=common.runtime.seed)
        base_path = root / "analyses" / "reward-ties-014ef35102" / "base_predictions.jsonl"
        base = read_rows(base_path)
        if len(base) != len(dataset):
            raise ValueError("Saved base did not cover the full validation split")
        print(f"Evaluating {values['model']['tag']} on {len(dataset)} utterances", flush=True)
        set_seed(common.runtime.seed)
        evaluate(common, dataset, None, "small")
        small = read_rows(output / "small_predictions.jsonl")
        volume.commit()
        for _ in paired_rows(base, small):
            pass
        scores = {"base_102m": score_predictions(base), "small_370m": score_predictions(small)}
        result = {
            "examples": len(small),
            "model": values["model"]["tag"],
            "base_predictions": str(base_path.relative_to(root)),
            "dataset": values["dataset"],
            "metrics": {
                model: {key: {"mean": mean(scores) if scores else None, "examples": len(scores)}
                        for key, scores in metrics.items()}
                for model, metrics in scores.items()
            },
            "paired_small_minus_base": {
                metric: paired_interval(scores["small_370m"][metric], base_scores)
                for metric, base_scores in scores["base_102m"].items()
            },
        }
        (output / "summary.json").write_text(json.dumps(result, indent=2))
        volume.commit()
        print(json.dumps(result), flush=True)
    except Exception:
        (output / "failure.json").write_text(json.dumps({"traceback": traceback.format_exc()}, indent=2))
        volume.commit()
        raise


@app.local_entrypoint()
def model_scale():
    values = json.loads((ROOT / "configs/reward_ties_pilot.json").read_text())
    values["model"]["tag"] = "espnet/owsm_v4_small_370M"
    values["dataset"]["eval_examples"] = None
    output_name = f"model-scale-{uuid.uuid4().hex[:10]}"
    call = evaluate_model_scale.spawn(values, output_name)
    print(json.dumps({"call_id": call.object_id, "volume_path": f"/analyses/{output_name}"}), flush=True)


@app.function(image=tracking_image, timeout=9200, retries=0)
def reward_matrix_runs(values, conditions, revision):
    import copy

    print(json.dumps({"dependencies": check_dependencies.remote()}), flush=True)
    print(json.dumps({"wandb": check_wandb.remote()}), flush=True)
    failures = []
    for variant, mode, order_seed in conditions:
        config = copy.deepcopy(values)
        config["training"].update(reward_variant=variant, mode=mode, order_seed=order_seed)
        condition = {"reward": variant, "mode": mode, "order_seed": order_seed}
        print(json.dumps({"starting": condition}), flush=True)
        try:
            result = pilot.remote(config, revision)
            if result["processed"] != config["dataset"]["train_examples"] or not result.get("evaluation"):
                raise RuntimeError(f"Incomplete result: {result}")
            print(json.dumps({"condition": condition, "result": result}), flush=True)
        except Exception as error:
            failures.append({"condition": condition, "error": str(error)})
            print(json.dumps(failures[-1]), flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} matrix conditions failed; see condition logs")


@app.local_entrypoint()
def reward_matrix():
    values = json.loads((ROOT / "configs/reward_ties_pilot.json").read_text())
    values["dataset"].update(train_examples=256, eval_examples=None)
    values["training"].update(data_seed=13, checkpoint_every=256,
                              eval_interval_updates=0, max_seconds=780)
    conditions = [
        ("A", "grpo", 13),
        ("D", "grpo", 13),
        ("D", "fallback", 13),
        ("B", "grpo", 13),
        ("C", "grpo", 13),
        ("D", "grpo", 29),
        ("D", "fallback", 29),
    ]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    # Modal snapshots the worktree, including the experiment under development.
    # Record a fingerprint of the exact uploaded code alongside the base commit.
    import hashlib
    digest = hashlib.sha256()
    source_files = [Path(__file__), ROOT / "configs/reward_ties_pilot.json"]
    for folder in ("experiments", "evaluation", "data_prep"):
        source_files.extend(sorted((ROOT / folder).rglob("*.py")))
    for path in source_files:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    values["source_sha256"] = digest.hexdigest()
    call = reward_matrix_runs.spawn(values, conditions, revision)
    print(json.dumps({"call_id": call.object_id, "source_sha256": values["source_sha256"]}), flush=True)


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768,
              volumes={"/artifacts": volume}, timeout=1800, retries=0)
def train_sft_scale(values, output_name):
    import math
    import traceback
    from statistics import mean

    from experiments.asr_common import ASRDataset, evaluate, parse_common_config, set_seed, write_resolved_config
    from experiments.reward_tie_analysis import paired_interval, paired_rows, read_rows, score_predictions
    from experiments.sft import SFTConfig, SFTTrainingConfig, train

    root = Path("/artifacts")
    output = root / "analyses" / output_name
    output.mkdir(parents=True, exist_ok=False)
    try:
        values["runtime"]["output_dir"] = str(output)
        common = parse_common_config(values)
        config = SFTConfig(common, SFTTrainingConfig(**values["training"]))
        base_path = root / "analyses" / "model-scale-5e22e8c684" / "small_predictions.jsonl"
        baseline = read_rows(base_path)
        train_set = ASRDataset(common.dataset, train=True, seed=common.runtime.seed)
        eval_set = ASRDataset(common.dataset, train=False, seed=common.runtime.seed)
        if len(train_set) != 1024 or len(eval_set) != 394 or len(baseline) != len(eval_set):
            raise ValueError("Expected 1,024 training and 394 paired validation utterances")
        write_resolved_config(output, config.to_dict())
        volume.commit()
        raw_target = common.dataset.train_text_transform == "none"
        display_target = common.dataset.train_text_transform == "display"
        preprocessed_path = root / "analyses" / "sft-scale-178c32254e"
        raw_path = root / "analyses" / "sft-scale-raw-bdb875f50b"
        if display_target:
            paired_training = read_rows(raw_path / "training_log.jsonl")
        if raw_target:
            paired_training = read_rows(preprocessed_path / "training_log.jsonl")
            preprocessed_predictions = read_rows(preprocessed_path / "sft_predictions.jsonl")
        set_seed(common.runtime.seed)
        print(f"SFT starting on {len(train_set)} utterances", flush=True)
        start = time.monotonic()
        checkpoint = train(config, train_set)
        training_seconds = time.monotonic() - start
        steps = read_rows(output / "training_log.jsonl")
        processed = sum(step["batch_size"] for step in steps)
        if processed != len(train_set) or not all(
            math.isfinite(step["loss"]) and math.isfinite(step["grad_norm"]) for step in steps
        ):
            raise RuntimeError("SFT training exposure or finite-loss verification failed")
        if (raw_target or display_target) and [step["sample_ids"] for step in steps] != [
            step["sample_ids"] for step in paired_training
        ]:
            raise RuntimeError("SFT training batches differ from the saved control")
        volume.commit()
        print(json.dumps({"processed": processed, "updates": len(steps),
                          "training_seconds": training_seconds}), flush=True)
        evaluate(common, eval_set, checkpoint, "sft")
        predictions = read_rows(output / "sft_predictions.jsonl")
        for _ in paired_rows(baseline, predictions):
            pass
        base_scores = score_predictions(baseline)
        sft_scores = score_predictions(predictions)
        result = {
            "model": values["model"]["tag"],
            "baseline": str(base_path.relative_to(root)),
            "train_text_transform": common.dataset.train_text_transform,
            "processed": processed,
            "updates": len(steps),
            "training_seconds": training_seconds,
            "metrics": {
                arm: {name: {"mean": mean(samples) if samples else None, "examples": len(samples)}
                      for name, samples in scores.items()}
                for arm, scores in (("frozen", base_scores), ("sft", sft_scores))
            },
            "paired_sft_minus_frozen": {
                name: paired_interval(samples, base_scores[name])
                for name, samples in sft_scores.items()
            },
        }
        if raw_target:
            for _ in paired_rows(preprocessed_predictions, predictions):
                pass
            preprocessed_scores = score_predictions(preprocessed_predictions)
            result["metrics"]["preprocessed_sft"] = {
                name: {"mean": mean(samples) if samples else None, "examples": len(samples)}
                for name, samples in preprocessed_scores.items()
            }
            result["paired_raw_minus_preprocessed"] = {
                name: paired_interval(samples, preprocessed_scores[name])
                for name, samples in sft_scores.items()
            }
        if display_target:
            from experiments.aligned_asr_evaluation import aligned_scores

            references = [
                (str(row.get(common.dataset.id_column, index)),
                 row[common.dataset.text_column].strip(), row["raw_transcription"].strip())
                for index, row in enumerate(eval_set.dataset)
            ]
            arms = {"frozen": baseline, "raw_sft": read_rows(raw_path / "sft_predictions.jsonl"),
                    "display_sft": predictions}
            aligned, observations = {}, {}
            for arm, rows in arms.items():
                aligned[arm], observations[arm] = aligned_scores(rows, references)
            result["aligned_metrics"] = aligned
            result["paired_display_deltas"] = {
                control: {key: paired_interval(values, observations[control][key])
                          for key, values in observations["display_sft"].items()}
                for control in ("frozen", "raw_sft")
            }
        (output / "summary.json").write_text(json.dumps(result, indent=2))
        volume.commit()
        print(json.dumps(result), flush=True)
    except Exception:
        (output / "failure.json").write_text(json.dumps({"traceback": traceback.format_exc()}, indent=2))
        volume.commit()
        raise


@app.local_entrypoint()
def sft_scale(target: str = "preprocessed"):
    transforms = {"raw": "none", "preprocessed": "format_sft_v1", "display": "display"}
    if target not in transforms:
        raise ValueError("target must be raw, preprocessed, or display")
    values = json.loads((ROOT / "configs/reward_ties_pilot.json").read_text())
    values["model"]["tag"] = "espnet/owsm_v4_small_370M"
    values["dataset"].update(train_examples=1024, eval_examples=None,
                             train_text_transform=transforms[target])
    values["training"] = {
        "steps": None, "epochs": 1, "learning_rate": 1.0e-5,
        "batch_size": 4, "max_grad_norm": 1.0,
    }
    output_name = f"sft-scale-{target}-{uuid.uuid4().hex[:10]}"
    call = train_sft_scale.spawn(values, output_name)
    print(json.dumps({"call_id": call.object_id, "volume_path": f"/analyses/{output_name}"}), flush=True)


@app.function(image=image, cpu=2, memory=8192, timeout=900, retries=0,
              volumes={"/artifacts": volume})
def aligned_evaluation(values, output_name):
    import traceback

    from experiments.aligned_asr_evaluation import aligned_scores, compare_mbr
    from experiments.asr_common import ASRDataset, parse_common_config
    from experiments.reward_tie_analysis import paired_interval, read_rows

    root = Path("/artifacts/analyses")
    out = root / output_name
    out.mkdir(parents=True, exist_ok=False)
    try:
        candidate_rows = read_rows(root / "candidate-coverage-48640a7810" / "beam_16.jsonl")
        mbr = compare_mbr(candidate_rows)
        (out / "mbr_training_diagnostic.json").write_text(json.dumps(mbr, indent=2))
        volume.commit()
        print(json.dumps({"mbr_training_diagnostic": {
            key: value for key, value in mbr.items() if key != "changes"
        }, "changed": len(mbr["changes"])}), flush=True)

        common = parse_common_config(values)
        dataset = ASRDataset(common.dataset, train=False, seed=common.runtime.seed)
        references = [
            (str(row.get(common.dataset.id_column, index)),
             row[common.dataset.text_column].strip(), row["raw_transcription"].strip())
            for index, row in enumerate(dataset.dataset)
        ]
        paths = {
            "frozen": root / "model-scale-5e22e8c684" / "small_predictions.jsonl",
            "raw_sft": root / "sft-scale-raw-bdb875f50b" / "sft_predictions.jsonl",
            "preprocessed_sft": root / "sft-scale-178c32254e" / "sft_predictions.jsonl",
        }
        metrics, rows = {}, {}
        for arm, path in paths.items():
            metrics[arm], rows[arm] = aligned_scores(read_rows(path), references)
        pairs = {}
        for candidate, control in (("raw_sft", "frozen"), ("preprocessed_sft", "frozen"),
                                   ("preprocessed_sft", "raw_sft")):
            pairs[f"{candidate}_minus_{control}"] = {
                key: paired_interval(series, rows[control][key])
                for key, series in rows[candidate].items()
            }
        result = {"examples": len(references), "metrics": metrics, "paired_deltas": pairs}
        (out / "aligned_metrics.json").write_text(json.dumps(result, indent=2))
        volume.commit()
        print(json.dumps({"aligned_evaluation": result}), flush=True)
    except Exception:
        (out / "failure.json").write_text(json.dumps({"traceback": traceback.format_exc()}, indent=2))
        volume.commit()
        raise


@app.local_entrypoint()
def aligned_analysis():
    values = json.loads((ROOT / "configs/reward_ties_pilot.json").read_text())
    values["dataset"]["eval_examples"] = None
    output_name = f"aligned-analysis-{uuid.uuid4().hex[:10]}"
    call = aligned_evaluation.spawn(values, output_name)
    print(json.dumps({"call_id": call.object_id, "volume_path": f"/analyses/{output_name}"}), flush=True)


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768, timeout=3600, retries=0,
              volumes={"/artifacts": volume})
def evaluate_heldout_mbr(values, output_name):
    import traceback
    from statistics import mean

    from experiments.aligned_asr_evaluation import aligned_scores, compare_mbr, select_mbr
    from experiments.asr_common import ASRDataset, OWSMModel, parse_common_config, set_seed
    from experiments.reward_tie_analysis import paired_interval

    out = Path("/artifacts/analyses") / output_name
    out.mkdir(parents=True, exist_ok=False)
    try:
        config = parse_common_config(values)
        dataset = ASRDataset(config.dataset, train=False, seed=config.runtime.seed)
        if len(dataset) != 394:
            raise ValueError("Expected all 394 FLEURS validation utterances")
        results, observations = {}, {}
        for width in (4, 16):
            set_seed(config.runtime.seed)
            runner = OWSMModel(config.model, config.runtime, nbest=width)
            rows, refs = [], []
            for index in range(len(dataset)):
                sample = dataset[index]
                start = time.perf_counter()
                hypotheses = runner.generate(sample["speech"])
                decode_seconds = time.perf_counter() - start
                rows.append({"id": sample["id"], "reference": sample["reference"],
                             "hypotheses": hypotheses, "decode_seconds": decode_seconds})
                refs.append((sample["id"], sample["reference"], sample["display_reference"]))
            summary = compare_mbr(rows)
            summary.pop("changes")
            summary["mean_decode_seconds"] = mean(row["decode_seconds"] for row in rows)
            for method in ("top1", "mbr"):
                for row in rows:
                    candidates = row["hypotheses"] or [""]
                    start = time.perf_counter()
                    row["prediction"] = candidates[0] if method == "top1" else select_mbr(candidates)
                    row[f"{method}_prediction"] = row["prediction"]
                    row[f"{method}_selection_seconds"] = time.perf_counter() - start
                key = f"beam{width}_{method}"
                summary[method], observations[key] = aligned_scores(rows, refs)
                summary[method]["mean_selection_seconds"] = mean(
                    row[f"{method}_selection_seconds"] for row in rows
                )
            with (out / f"beam_{width}.jsonl").open("w") as handle:
                for row in rows:
                    handle.write(json.dumps(row) + "\n")
            results[width] = summary
            volume.commit()
            print(json.dumps({"beam": width, **summary}), flush=True)
            del runner
        result = {
            "model": config.model.tag,
            "split": config.dataset.eval_split,
            "beams": results,
            "paired_minus_beam4_top1": {
                arm: {metric: paired_interval(series, observations["beam4_top1"][metric])
                      for metric, series in scores.items()}
                for arm, scores in observations.items() if arm != "beam4_top1"
            },
        }
        (out / "summary.json").write_text(json.dumps(result, indent=2))
        volume.commit()
    except Exception:
        (out / "failure.json").write_text(json.dumps({"traceback": traceback.format_exc()}, indent=2))
        volume.commit()
        raise


@app.local_entrypoint()
def heldout_mbr():
    values = json.loads((ROOT / "configs/reward_ties_pilot.json").read_text())
    values["model"]["tag"] = "espnet/owsm_v4_small_370M"
    values["dataset"]["eval_examples"] = None
    output_name = f"heldout-mbr-{uuid.uuid4().hex[:10]}"
    call = evaluate_heldout_mbr.spawn(values, output_name)
    print(json.dumps({"call_id": call.object_id, "volume_path": f"/analyses/{output_name}"}), flush=True)
