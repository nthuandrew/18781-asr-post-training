"""The routing decision is testable without installing ESPnet or CUDA."""
import math
import unittest

from experiments.tie_policy import loss_weights


class TiePolicyTest(unittest.TestCase):
    def test_tied_candidates_have_no_preference_gradient(self):
        self.assertEqual(loss_weights("grpo", [0.8] * 16), (0, 0))
        self.assertEqual(loss_weights("fallback", [0.8] * 16), (0, 0.1))

    def test_informative_candidates_use_only_preference_in_fallback(self):
        self.assertEqual(loss_weights("fallback", [0.2, 0.9]), (1, 0))
        self.assertEqual(loss_weights("mixed", [0.2, 0.9]), (1, 0.1))

    def test_empty_and_single_candidate_groups_use_supervision(self):
        for rewards in ([], [1.0]):
            self.assertEqual(loss_weights("fallback", rewards), (0, 0.1))
            self.assertEqual(loss_weights("mixed", rewards), (0, 0.1))

    def test_resolution_threshold_does_not_amplify_near_ties(self):
        self.assertEqual(loss_weights("fallback", [1, 1 + 1e-8]), (0, 0.1))
        self.assertEqual(loss_weights("fallback", [1, 1.01]), (1, 0))

    def test_sft_does_not_depend_on_candidates(self):
        self.assertEqual(loss_weights("sft", []), (0, 1))
        self.assertEqual(loss_weights("sft", [0.1, 0.9]), (0, 1))

    def test_nonfinite_rewards_fail_instead_of_silently_routing(self):
        for value in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                loss_weights("fallback", [0.5, value])

    def test_invalid_settings_fail(self):
        for kwargs in ({"threshold": -1}, {"sft_weight": 0}):
            with self.assertRaises(ValueError):
                loss_weights("fallback", [], **kwargs)
        with self.assertRaises(ValueError):
            loss_weights("unknown", [])


if __name__ == "__main__":
    unittest.main()
