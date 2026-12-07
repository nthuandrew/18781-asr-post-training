import pytest

from evaluation.metrics import compute_reference_aware_reward_details, unseen_symbol_rate


def test_added_quote_marks_are_counted_per_reference_word():
    # two quote marks over four reference words
    assert unseen_symbol_rate("there are many things.", '"There are many things."') == pytest.approx(0.5)


def test_apostrophes_and_hyphens_inside_a_word_are_spelling():
    assert unseen_symbol_rate("it's a well-known fact.", "it's a well-known fact.") == 0.0
    assert unseen_symbol_rate("it is a well known fact.", "it's a well-known fact.") == 0.0


def test_symbols_present_in_the_reference_are_not_counted():
    assert unseen_symbol_rate('he said "go" now.', 'he said "go" now.') == 0.0


def test_reward_punctuation_is_not_an_unseen_symbol():
    assert unseen_symbol_rate("yes it is", "Yes, it is; really: yes! Is it?") == 0.0


def test_other_scripts_count_and_the_rate_is_capped():
    assert unseen_symbol_rate("yes.", "yes. \ud55c\uad6d\uc5b4 \ud14d\uc2a4\ud2b8") == 1.0


def test_default_weight_leaves_the_reward_unchanged():
    reference, hypothesis = "there are many things.", '"There are many things."'
    plain = compute_reference_aware_reward_details(reference, hypothesis)
    explicit = compute_reference_aware_reward_details(reference, hypothesis, unseen_symbol_weight=0.0)
    assert plain["reward"] == explicit["reward"]
    assert plain["unseen_symbol_rate"] == pytest.approx(0.5)


def test_positive_weight_subtracts_the_rate():
    reference, hypothesis = "there are many things.", '"There are many things."'
    plain = compute_reference_aware_reward_details(reference, hypothesis)
    penalised = compute_reference_aware_reward_details(reference, hypothesis, unseen_symbol_weight=1.0)
    assert penalised["reward"] == pytest.approx(plain["reward"] - 0.5)
    clean = compute_reference_aware_reward_details(reference, "There are many things.", unseen_symbol_weight=1.0)
    assert clean["reward"] > penalised["reward"]
