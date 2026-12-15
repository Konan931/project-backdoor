import tempfile
import unittest
from pathlib import Path
from neuralese.safety import SafetyConfig, HitlInbox
from neuralese.proxy.llm_proxy import ProxyState, Refusal
from neuralese.chc.llm_agent import LLMAgent

class OfflineGuardTests(unittest.TestCase):
    def test_explicit_config_required(self):
        with self.assertRaises(FileNotFoundError):
            SafetyConfig.load(None)

    def test_non_loopback_proxy_rejected(self):
        with self.assertRaises(ValueError):
            LLMAgent('fixture', 'https://example.invalid', 'fake')

    def test_non_loopback_upstream_rejected_without_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = ProxyState(SafetyConfig(), {}, 'https://example.invalid',
                               'sk-test-NEVER-LOG-ME', str(Path(tmp)/'log'),
                               HitlInbox(str(Path(tmp)/'inbox'), echo=False))
            with self.assertRaises(Refusal) as error:
                state.forward({})
            self.assertEqual(error.exception.status, 503)

    def test_malformed_body_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = ProxyState(SafetyConfig(), {}, 'http://127.0.0.1:1',
                               None, str(Path(tmp)/'log'),
                               HitlInbox(str(Path(tmp)/'inbox'), echo=False))
            for body in ([], {'model':'claude-haiku-5-5','max_tokens':False},
                         {'model':'claude-haiku-5-5','max_tokens':0},
                         {'model':'claude-haiku-5-5','max_tokens':1,'tools':'bad'}):
                with self.assertRaises(Refusal):
                    state.sanitize(body)
