import pytest

from scripts.analyze_audio_llm_rl_pilots import paired_bootstrap, source_id


def _row(sample_id: str, value: float) -> dict:
    return {
        "sample_id": sample_id,
        "condition": "correct_audio",
        "metrics": {"target_wer": value},
    }


def test_source_id_removes_only_task_suffix() -> None:
    assert source_id("speaker:utterance:structured_output") == "speaker:utterance"


def test_paired_bootstrap_clusters_tasks_by_source_audio() -> None:
    baseline = [
        _row("a:verbatim", 0.4),
        _row("a:structured_output", 0.2),
        _row("b:verbatim", 0.6),
        _row("b:structured_output", 0.4),
    ]
    improved = [
        _row("a:verbatim", 0.2),
        _row("a:structured_output", 0.0),
        _row("b:verbatim", 0.4),
        _row("b:structured_output", 0.2),
    ]

    result = paired_bootstrap(
        improved, baseline, "target_wer", samples=100, seed=13
    )

    assert result["source_count"] == 2
    assert result["mean_difference"] == pytest.approx(-0.2)
    assert result["ci_95"] == pytest.approx([-0.2, -0.2])
