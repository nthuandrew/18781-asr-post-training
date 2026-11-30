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
