from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from transformers import Qwen2AudioConfig, Qwen2AudioForConditionalGeneration

from data_prep.instruction_dataset import AudioInstructionExample
from data_prep.audio_preference_data import build_controlled_preference
from data_prep.instruction_dataset import (
    build_instruction_example,
    instruction_for_task,
    target_for_task,
)
from evaluation.instruction_metrics import (
    entity_set_metrics,
    instruction_metrics,
    parse_structured_response,
    word_error_components,
)
from experiments.audio_llm.evaluate import _mean_metrics
from experiments.audio_llm.dpo import (
    dpo_logp_gradients,
    dpo_loss,
    load_config as load_dpo_config,
)
from experiments.audio_llm.grpo import (
    RewardConfig as AudioGRPORewardConfig,
    _candidate_slices,
    grpo_loss,
    group_advantages,
    load_config as load_grpo_config,
    reward_candidate,
)
from experiments.audio_llm.sft import _attach_lora, load_config
from models.audio_llm.qwen2_audio import (
    mask_response_labels,
    response_token_log_probs,
)


def test_mask_response_labels_keeps_only_assistant_response() -> None:
    full_ids = torch.tensor([[10, 11, 12, 20, 21, 0]])
    full_mask = torch.tensor([[1, 1, 1, 1, 1, 0]])
    prompt_ids = torch.tensor([[10, 11, 12]])
    prompt_mask = torch.tensor([[1, 1, 1]])

    labels = mask_response_labels(full_ids, full_mask, prompt_ids, prompt_mask)

    assert labels.tolist() == [[-100, -100, -100, 20, 21, -100]]


def test_mask_response_labels_rejects_changed_prompt_prefix() -> None:
    with pytest.raises(ValueError, match="prompt prefix"):
        mask_response_labels(
            torch.tensor([[10, 99, 20]]),
            torch.ones(1, 3, dtype=torch.long),
            torch.tensor([[10, 11]]),
            torch.ones(1, 2, dtype=torch.long),
        )


def test_mask_response_labels_supports_left_padded_targets() -> None:
    labels = mask_response_labels(
        torch.tensor([[0, 10, 11, 12, 20, 21], [10, 11, 12, 30, 31, 32]]),
        torch.tensor([[0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]]),
        torch.tensor([[10, 11, 12], [10, 11, 12]]),
        torch.ones(2, 3, dtype=torch.long),
    )

    assert labels.tolist() == [
        [-100, -100, -100, -100, 20, 21],
        [-100, -100, -100, 30, 31, 32],
    ]


def test_response_log_prob_ignores_prompt_and_supports_length_normalization() -> None:
    logits = torch.zeros(1, 5, 4, requires_grad=True)
    labels = torch.tensor([[-100, -100, 1, 2, 3]])
    preferred = torch.tensor(
        [[[0.0, 0.0, 0.0, 0.0],
          [0.0, 3.0, 0.0, 0.0],
          [0.0, 0.0, 2.0, 0.0],
          [0.0, 0.0, 0.0, 1.0],
          [0.0, 0.0, 0.0, 0.0]]]
    )
    logits = logits + preferred

    total = response_token_log_probs(logits, labels, length_normalize=False)
    mean = response_token_log_probs(logits, labels, length_normalize=True)

    assert total.requires_grad is True
    assert torch.allclose(mean, total / 3)
    total.sum().backward()


def test_streamed_dpo_logp_gradients_match_autograd() -> None:
    policy_logps = torch.tensor([-12.0, -15.0], requires_grad=True)
    reference_logps = torch.tensor([-11.0, -14.5])
    beta = 0.2
    loss, preference_logit = dpo_loss(policy_logps, reference_logps, beta)

    expected = torch.autograd.grad(loss, policy_logps)[0]
    actual = dpo_logp_gradients(preference_logit.detach(), beta)

    assert torch.allclose(actual, expected)


def test_instruction_example_validates_task_and_serializes_entities() -> None:
    example = AudioInstructionExample(
        sample_id="sample-1",
        audio=[0.0, 0.1],
        instruction="Preserve the entity exactly.",
        response="Andrew Chen.",
        reference="andrew chen",
        task_type="entity_preservation",
        entities=("Andrew Chen",),
    )

    assert example.as_record()["entities"] == ["Andrew Chen"]
    with pytest.raises(ValueError, match="Unsupported task_type"):
        AudioInstructionExample(
            sample_id="sample-2",
            audio=[],
            instruction="Transcribe.",
            response="hello",
            reference="hello",
            task_type="unknown",
        )


def test_instruction_templates_hold_out_eval_wording_and_are_deterministic() -> None:
    train_a = instruction_for_task(
        "7", "display_format", instruction_split="train", seed=13
    )
    train_b = instruction_for_task(
        "7", "display_format", instruction_split="train", seed=13
    )
    evaluation = instruction_for_task(
        "7", "display_format", instruction_split="eval", seed=13
    )

    assert train_a == train_b
    assert train_a[0] != evaluation[0]


def test_task_targets_and_expansion_preserve_acoustic_reference() -> None:
    structured = target_for_task("call twenty one", "structured_output", ("21",))
    valid, transcript, entities = parse_structured_response(structured)
    example = build_instruction_example(
        sample_id="7",
        audio=[0.0],
        reference="call twenty one",
        task_type="display_format",
        instruction_split="train",
        seed=13,
    )

    assert valid is True
    assert transcript == "call 21."
    assert entities == ("21",)
    assert example.reference == "call twenty one"
    assert example.response == "call 21."


def test_word_error_components_separate_insertions_from_substitutions() -> None:
    metrics = word_error_components("a b c", "a x c d")

    assert metrics["substitutions"] == 1
    assert metrics["insertions"] == 1
    assert metrics["deletions"] == 0
    assert metrics["wer_from_components"] == pytest.approx(2 / 3)


def test_instruction_metrics_report_target_and_acoustic_wer_separately() -> None:
    metrics = instruction_metrics(
        task_type="clean_transcript",
        reference="um hello world",
        target="hello world",
        prediction="hello world",
    )

    assert metrics["wer"] == pytest.approx(1 / 3)
    assert metrics["target_wer"] == 0.0
    assert metrics["instruction_compliance"] == 1.0


def test_entity_metrics_penalize_unsupported_entities() -> None:
    metrics = entity_set_metrics(["Andrew", "21"], ["Andrew", "22"])

    assert metrics["entity_precision"] == 0.5
    assert metrics["entity_recall"] == 0.5
    assert metrics["unsupported_entity_rate"] == 0.5


def test_audio_llm_sft_smoke_config_is_parseable() -> None:
    config = load_config("configs/audio_llm/qwen2_audio_sft_smoke.yaml")

    assert config.model.load_in_4bit is True
    assert config.dataset.task_types == (
        "verbatim",
        "display_format",
        "structured_output",
    )
    assert config.training.steps == 2


def test_audio_llm_full_sft_config_has_held_out_validation() -> None:
    config = load_config("configs/audio_llm/qwen2_audio_sft_full.yaml")

    assert config.dataset.examples == 1000
    assert config.validation_dataset is not None
    assert config.validation_dataset.split == "validation"
    assert config.validation_dataset.instruction_split == "eval"
    assert config.training.epochs == 2
    assert config.training.micro_batch_size == 1
    assert config.training.gradient_accumulation_steps == 8
    assert config.training.validation_interval == 50
    assert config.training.checkpoint_interval == 100


def test_audio_llm_grpo_pilot_micro_batches_eight_candidates() -> None:
    config = load_grpo_config("configs/audio_llm/qwen2_audio_grpo_pilot.yaml")

    assert config.training.num_generations == 8
    assert config.training.logprob_micro_batch_size == 2
    assert _candidate_slices(8, 2) == [
        slice(0, 2),
        slice(2, 4),
        slice(4, 6),
        slice(6, 8),
    ]


def test_spoken_ifeval_full_grpo_batches_sampling_and_bounds_updates() -> None:
    config = load_grpo_config(
        "configs/audio_llm/qwen25_omni_spoken_ifeval_grpo_full.yaml"
    )

    assert config.training.steps == 256
    assert config.training.epochs is None
    assert config.training.num_generations == 8
    assert config.training.generation_batch_size == 4


def test_spoken_ifeval_deadline_grpo_uses_aggressive_safe_batches() -> None:
    config = load_grpo_config(
        "configs/audio_llm/qwen25_omni_spoken_ifeval_grpo_deadline.yaml"
    )

    assert config.training.steps == 64
    assert config.training.num_generations == 8
    assert config.training.generation_batch_size == 8
    assert config.training.logprob_micro_batch_size == 2
    assert config.training.optimization_epochs == 1


def test_evaluation_summary_averages_nested_numeric_metrics() -> None:
    summary = _mean_metrics(
        [
            {"metrics": {"wer": 0.2, "instruction_compliance": 1.0}},
            {"metrics": {"wer": 0.4, "instruction_compliance": 0.0}},
        ]
    )

    assert summary == {"instruction_compliance": 0.5, "wer": pytest.approx(0.3)}


def test_audio_llm_eval_50_config_is_balanced_and_reproducible() -> None:
    config = yaml.safe_load(
        Path("configs/audio_llm/qwen2_audio_eval_50.yaml").read_text(
            encoding="utf-8"
        )
    )

    assert config["dataset"]["examples"] == 50
    assert config["dataset"]["selection"] == "shuffle"
    assert len(config["dataset"]["task_types"]) == 3
    assert len(config["evaluation"]["conditions"]) == 4
    assert config["runtime"]["seed"] == 13


def test_lora_targets_only_qwen_language_model() -> None:
    model = Qwen2AudioForConditionalGeneration(
        Qwen2AudioConfig(
            audio_config={
                "num_mel_bins": 8,
                "encoder_layers": 1,
                "encoder_attention_heads": 4,
                "encoder_ffn_dim": 64,
                "d_model": 32,
                "max_source_positions": 100,
            },
            text_config={
                "vocab_size": 128,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "max_position_embeddings": 128,
            },
            audio_token_index=127,
        )
    )
    config = load_config("configs/audio_llm/qwen2_audio_sft_smoke.yaml")
    config.model.load_in_4bit = False
    config.training.gradient_checkpointing = False
    wrapper = SimpleNamespace(model=model)

    _attach_lora(wrapper, config)
    trainable_names = [
        name for name, parameter in wrapper.model.named_parameters() if parameter.requires_grad
    ]

    assert trainable_names
    assert all("language_model" in name for name in trainable_names)
    assert all("audio_tower" not in name for name in trainable_names)


def test_controlled_preferences_share_prompt_and_isolate_schema_failure() -> None:
    example = AudioInstructionExample(
        sample_id="7:structured_output",
        audio=[0.0],
        instruction="Return strict JSON.",
        response='{"transcript":"call 21.","entities":["21"]}',
        reference="call twenty one",
        task_type="structured_output",
        entities=("21",),
    )

    pair = build_controlled_preference(example)

    assert pair.example is example
    assert pair.chosen == example.response
    assert pair.rejected.startswith("{'transcript':")
    assert pair.error_type == "schema_violation"


def test_audio_dpo_loss_is_differentiable_and_config_is_parseable() -> None:
    policy = torch.tensor([-1.0, -3.0], requires_grad=True)
    reference = torch.tensor([-2.0, -3.0])

    loss, logit = dpo_loss(policy, reference, beta=0.1)
    loss.backward()
    config = load_dpo_config("configs/audio_llm/qwen2_audio_dpo_smoke.yaml")

    assert loss.item() < 0.6932
    assert logit.item() == pytest.approx(0.1)
    assert policy.grad is not None
    assert config.training.sft_adapter_path.endswith("audio_llm_sft_smoke/adapter")
    assert config.training.steps == 1


def test_lenient_structured_reward_preserves_fidelity_but_not_compliance() -> None:
    reward, components = reward_candidate(
        task_type="structured_output",
        reference="call twenty one",
        target='{"transcript":"call 21.","entities":["21"]}',
        prediction="{'transcript': 'call 21.', 'entities': ['21']}",
        entities=("21",),
        config=AudioGRPORewardConfig(),
    )

    assert reward > 0.0
    assert components["fidelity_wer"] == 0.0
    assert components["schema_valid"] == 0.0
    assert components["instruction_compliance"] == 0.0
    assert components["partial_schema"] == 0.25


def test_audio_rl_pilot_configs_share_step200_sft_reference() -> None:
    dpo = load_dpo_config("configs/audio_llm/qwen2_audio_dpo_pilot.yaml")
    grpo = load_grpo_config("configs/audio_llm/qwen2_audio_grpo_pilot.yaml")

    assert dpo.training.sft_adapter_path == grpo.training.sft_adapter_path
    assert dpo.training.sft_adapter_path.endswith("step-000200")
    assert dpo.training.reference_model == "sft_adapter"
    assert grpo.training.reference_model == "sft_adapter"
    assert dpo.dataset.examples == grpo.dataset.examples == 256


def test_audio_grpo_reward_advantages_loss_and_config() -> None:
    reward, components = reward_candidate(
        task_type="display_format",
        reference="call twenty one",
        target="call 21.",
        prediction="call 21.",
        entities=("21",),
        config=AudioGRPORewardConfig(),
    )
    advantages = group_advantages([reward, reward - 1.0])
    policy = torch.tensor([-1.0, -2.0], requires_grad=True)
    old = policy.detach().clone()
    reference = torch.tensor([-1.5, -1.5])
    loss, details = grpo_loss(
        policy,
        old,
        reference,
        advantages,
        clip_epsilon=0.2,
        kl_beta=0.02,
    )
    loss.backward()
    config = load_grpo_config("configs/audio_llm/qwen2_audio_grpo_smoke.yaml")

    assert components["instruction"] == 1.0
    assert components["acoustic_gate_penalty"] == 0.0
    assert advantages.tolist() == pytest.approx([1.0, -1.0], abs=1.0e-5)
    assert details["ratio"].tolist() == pytest.approx([1.0, 1.0])
    assert policy.grad is not None
    assert config.training.num_generations == 4
    assert config.training.max_sampling_attempts_per_step == 8
    assert config.training.steps == 1
