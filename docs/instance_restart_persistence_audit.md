# Instance restart persistence audit

Audit date: 2026-12-01 UTC. No files in `11752_project` were modified.

The current host is EC2 instance `i-01820e69ac2549eeb`, type `g5.xlarge`, in
`us-east-2c`. Its 100 GB root device is EBS volume
`vol-006d1426986f25803`; its separate 232.8 GB device identifies itself as
`Amazon EC2 NVMe Instance Storage` and backs `/opt/dlami/nvme`. The instance
role is not authorized to call `ec2:DescribeInstances`, so the root volume's
`DeleteOnTermination` setting must be checked in the EC2 console before any
terminate/replace operation.

## Stop condition

Do **not** stop, terminate, or change the instance type until the unique data
under `/opt/dlami/nvme/11752_project_data` has been copied to durable storage
and the copy has been verified. `/opt/dlami/nvme` is an LVM volume backed by
instance-store NVMe, so it must be treated as disposable across an instance
replacement or stop/start used to change instance type.

The root filesystem and `/home/ubuntu` are on `/dev/nvme0n1p1`. They normally
survive an EC2 stop/start when that EBS root volume is retained, but a new
instance does not automatically inherit them. Commit and push code, and take
an EBS snapshot or explicitly reattach the root volume when replacing the
instance.

## Current storage inventory

| Location | Size | Persistence | Importance |
|---|---:|---|---|
| `/home/ubuntu/11752_project` | 14 GB | root/EBS | project, 6.1 GB venv, 6.6 GB outputs |
| `/home/ubuntu/18781-asr-post-training` | 13 GB | root/EBS | this project, ignored data and experiment outputs |
| `/home/ubuntu/18813-audio-deepfake-detection-ast` | 21 GB | root/EBS | separate project |
| `/opt/dlami/nvme/11752_project_data` | 134 GB | **ephemeral** | unique and expensive 11752 data |
| `/opt/dlami/nvme/11752_project_tools` | 7.8 GB | **ephemeral** | recreatable MFA/micromamba environment |
| `/opt/dlami/nvme/hf-cache` | 32 GB | **ephemeral** | recreatable Hugging Face models/datasets |

At audit time the 96 GB root volume had about 26.5 GB free. It is therefore
not large enough to absorb the complete 11752 NVMe tree safely.

## 11752 dependency on ephemeral NVMe

These live symlinks will become broken if the NVMe content disappears:

- `/home/ubuntu/11752_project/data` ->
  `/opt/dlami/nvme/11752_project_data`
- `/home/ubuntu/11752_project/FastSpeech2/raw_data` ->
  `/opt/dlami/nvme/11752_project_data/raw_data`
- `/home/ubuntu/11752_project/FastSpeech2/preprocessed_data/LibriTTS_esp_full`
  -> `/opt/dlami/nvme/11752_project_data/preprocessed_data/LibriTTS_esp_full`

Important NVMe content includes:

- `archives/LibriTTS_esp_full.tar.zst`: 16,411,382,693 bytes, with a sidecar
  SHA-256 file. The complete archive was verified during this audit:
  `a293a88e1da126bac52f176c81783b08bfd023d22c68a497b97df2e38f29bfd2`
  (`sha256sum -c`: OK).
- `preprocessed_data/LibriTTS_esp_full`: 21 GB, including about 18 GB of mel
  features and 116,237 files in each of the mel, duration, energy, and pitch
  feature sets.
- `raw_data`: 29 GB; original `LibriTTS`: 33 GB; downloads: 26 GB.
- `mfa_temp`: 9.9 GB and the 7.8 GB tools environment are likely recreatable,
  but should only be discarded after the owner confirms that assumption.
- Training and preprocessing logs on NVMe are small but unique and should be
  included in the backup.

The 11752 Git worktree is on branch `espnet2-align-multispeaker` and contains
one untracked root-volume file:
`FastSpeech2/config/LibriTTS_esp_full/train_b32_160k.yaml`. It should be
committed/pushed or included in the root-volume snapshot before migration.

## This project's restart-sensitive content

The source code is protected only after the current branch is committed and
pushed. The following are intentionally ignored by Git and must be copied if
their exact current versions are needed:

- `.venv/`
- `data/spoken_squad/` and future `data/spoken_squad_full/`
- `outputs/`, including all SFT, DPO, and GRPO adapters and logs
- `/opt/dlami/nvme/hf-cache`, which contains the Qwen2-Audio and
  Qwen2.5-Omni weights (re-downloadable)

The prepared Spoken-SQuAD subset is reproducible from the committed script;
experiment adapters and logs are not reproducible byte-for-byte and should be
archived if they matter.

## Safe migration procedure

1. Commit and push both project worktrees, or explicitly archive any
   intentionally untracked source/config files.
2. Attach a durable volume with at least 200 GB free, or choose an S3 bucket.
3. Copy the complete `11752_project_data` tree, preserving symlinks, times,
   and permissions. Copy this project's `outputs/` as well if the existing
   pilot artifacts are needed.
4. Verify the supplied archive SHA-256 and compare a generated file manifest
   (relative path, size, and checksum for critical files) against the durable
   copy.
5. Snapshot the root EBS volume. Record the new volume/device mapping and the
   three 11752 symlink targets above.
6. Only then stop/change/replace the instance. Never terminate the old
   instance before the new machine can read the durable copy.
7. On the new machine, restore/mount durable data, recreate the symlinks,
   reinstall the environment, and run tests before starting the full cycle.

For the committed Qwen2.5-Omni-3B QLoRA experiment, `g6e.4xlarge` is the
moderate upgrade (one L40S-class 44 GiB GPU and 128 GiB system RAM).
`p5.4xlarge` is the preferred fast profile if quota and capacity permit (one
H100 80 GB GPU and 256 GiB system RAM). In either case, attach at least a
500 GB durable EBS data volume; do not use the new instance-store disk as the
only home of project data. Moving to Qwen3-Omni-30B is a separate model-scale
experiment and likely requires multiple 80 GB GPUs; it should not be mixed
into the first full run because that would change both training scale and
model family at once.
