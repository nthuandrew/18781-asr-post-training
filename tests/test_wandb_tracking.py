import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from experiments.wandb_tracking import verify_run


class TrackingTest(unittest.TestCase):
    def remote(self, summary, scan=(), history=()):
        return SimpleNamespace(summary=summary, file=Mock(side_effect=FileNotFoundError), scan_history=Mock(return_value=iter(scan)),
                               history=Mock(return_value=history))

    @patch('experiments.wandb_tracking.time.sleep')
    def test_retries_stale_summary_with_fresh_api(self, sleep):
        api = Mock()
        api.Api.return_value.run.side_effect = [
            self.remote({}), self.remote({'ok': True}, [{'probe': 1}]),
        ]
        result = verify_run(api, 'e/p/r', base_url='https://example.invalid',
                            summary={'ok': True}, history={'probe': 1})
        self.assertEqual(result['attempts'], 2)
        self.assertEqual(api.Api.call_count, 2)
        self.assertEqual(api.Api.call_args.kwargs['overrides']['base_url'], 'https://example.invalid')

    def test_sampled_history_can_verify_when_scan_is_empty(self):
        api = Mock()
        api.Api.return_value.run.return_value = self.remote({'ok': True}, history=[{'probe': 1}])
        self.assertTrue(verify_run(api, 'e/p/r', base_url='x', summary={'ok': True}, history={'probe': 1})['verified'])

    @patch('experiments.wandb_tracking.time.sleep')
    def test_missing_history_remains_a_failure(self, sleep):
        api = Mock()
        api.Api.return_value.run.side_effect = [self.remote({'ok': True}) for _ in range(2)]
        with self.assertRaisesRegex(RuntimeError, 'history_verified=False'):
            verify_run(api, 'e/p/r', base_url='x', summary={'ok': True}, history={'probe': 1}, attempts=2)

    def test_uploaded_summary_verifies_without_claiming_history_api_success(self):
        api = Mock()
        remote = self.remote({})
        def download(root, replace):
            path = Path(root) / 'wandb-summary.json'
            path.write_text(json.dumps({'ok': True, 'probe': 1}))
            return path.open()
        remote.file = Mock(return_value=SimpleNamespace(download=download))
        api.Api.return_value.run.return_value = remote
        result = verify_run(api, 'e/p/r', base_url='x', summary={'ok': True}, history={'probe': 1})
        self.assertEqual(result['verification_source'], 'uploaded_summary')
        self.assertFalse(result['history_verified'])

    @patch('experiments.wandb_tracking.time.sleep')
    def test_summary_file_must_include_the_logged_probe_value(self, sleep):
        api = Mock()
        remote = self.remote({})
        def download(root, replace):
            path = Path(root) / 'wandb-summary.json'
            path.write_text(json.dumps({'ok': True}))
            return path.open()
        remote.file = Mock(return_value=SimpleNamespace(download=download))
        api.Api.return_value.run.return_value = remote
        with self.assertRaises(RuntimeError):
            verify_run(api, 'e/p/r', base_url='x', summary={'ok': True}, history={'probe': 1}, attempts=1)

    def test_api_error_is_reported_without_exception_content(self):
        api = Mock()
        api.Api.return_value.run.side_effect = OSError('sensitive response text')
        with self.assertRaisesRegex(RuntimeError, 'api_error=OSError') as caught:
            verify_run(api, 'e/p/r', base_url='x', summary={'ok': True}, attempts=1)
        self.assertNotIn('sensitive response text', str(caught.exception))
