"""Tests for LaunchLint for Bittensor. Stdlib unittest only.

Run: python3 -m unittest discover -s tests
"""
import json
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from preflight.cli import main, run_check
from preflight.models import Finding
from preflight.report import render_json, render_markdown
from preflight.scoring import build_report, category_score, grade_for

ROOT = os.path.join(os.path.dirname(__file__), "..")
GOOD = os.path.join(ROOT, "fixtures", "good-subnet")
BAD = os.path.join(ROOT, "fixtures", "bad-subnet")


def rule_ids(report):
    return {f.rule_id for f in report.findings}


class FixtureE2E(unittest.TestCase):
    def test_good_fixture_passes_high(self):
        report = run_check(GOOD)
        self.assertEqual(report.verdict, "PASS")
        self.assertGreaterEqual(report.score, 90)
        self.assertEqual(report.summary()["critical"], 0)
        self.assertEqual(report.summary()["high"], 0)

    def test_bad_fixture_fails_low_with_designed_rules(self):
        report = run_check(BAD)
        self.assertEqual(report.verdict, "FAIL")
        self.assertLess(report.score, 40)
        expected = {"STR003", "STR004", "SEC001", "SEC002", "SEC003", "SEC004",
                    "SEC005", "SEC006", "SEC007", "SEC008", "SEC009", "SEC010", "INC002", "INC003", "INC004",
                    "INC005", "INC006", "INC007", "INC008", "INC009", "INC010", "INC011", "INC012", "INC013", "INC014", "INC015", "INC016", "INC017", "INC018", "INC019", "INC020", "INC021", "INC022", "INC023", "INC024", "INC025", "INC026", "INC027", "INC028", "INC029", "INC030", "INC031", "INC032", "INC033", "INC034", "INC035", "INC036", "INC037", "INC038", "INC039", "INC040", "INC041", "INC042", "INC043", "INC044", "INC045", "INC046", "INC047", "INC048", "INC049", "INC050", "INC051", "INC052", "INC053", "INC054", "INC055", "INC056", "INC057", "INC058", "INC059", "INC060", "INC061", "INC062", "INC063", "INC064", "INC065", "INC066", "INC067", "INC068", "INC069", "INC070", "INC071", "INC072", "INC073", "INC074", "INC075", "INC076", "INC077", "INC078", "INC079", "INC080", "INC081", "INC082", "INC083", "CFG001", "CFG002", "CFG003", "CFG004",
                    "CFG005", "CFG006", "CFG007"}
        self.assertTrue(expected.issubset(rule_ids(report)), rule_ids(report))

    def test_fixing_bad_fixture_raises_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "subnet")
            shutil.copytree(BAD, target)
            before = run_check(target).score
            os.remove(os.path.join(target, ".env"))
            shutil.rmtree(os.path.join(target, "wallets"))
            with open(os.path.join(target, ".gitignore"), "w") as fh:
                fh.write(".env\n*.wallet\n.bittensor/\n")
            after = run_check(target).score
            self.assertGreater(after, before)

    def test_secret_values_never_in_reports(self):
        report = run_check(BAD)
        for rendered in (render_markdown(report), render_json(report)):
            self.assertNotIn("fixture-fake-key", rendered)
            self.assertNotIn("fixture words only", rendered)

    def test_json_schema(self):
        data = json.loads(render_json(run_check(BAD)))
        for key in ("tool", "version", "target", "score", "grade", "verdict",
                    "categories", "summary"):
            self.assertIn(key, data)
        self.assertEqual(data["tool"], "launchlint-for-bittensor")

    def test_deterministic(self):
        self.assertEqual(render_json(run_check(BAD)), render_json(run_check(BAD)))


class RuleSnippets(unittest.TestCase):
    def check_snippet(self, files):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        for rel, content in files.items():
            path = os.path.join(tmp, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as fh:
                fh.write(content)
        return run_check(tmp)

    def test_missing_neurons_are_critical(self):
        report = self.check_snippet({"main.py": "print('hi')\n"})
        self.assertIn("STR001", rule_ids(report))
        self.assertIn("STR002", rule_ids(report))
        self.assertEqual(report.verdict, "FAIL")

    def test_placeholder_secret_not_flagged(self):
        report = self.check_snippet({
            "neurons/miner.py": "api_key = 'your-key-here'\n",
            "neurons/validator.py": "pass\n",
        })
        self.assertNotIn("SEC003", rule_ids(report))

    def test_secret_in_tests_not_flagged(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": "pass\n",
            "tests/test_x.py": "api_key = 'fixture-fake-key-0000000000'\n",
        })
        self.assertNotIn("SEC003", rule_ids(report))

    def test_netuid_from_env_not_flagged(self):
        report = self.check_snippet({
            "neurons/miner.py": "import os\nnetuid = int(os.environ.get('NETUID', '1'))\n",
            "neurons/validator.py": "pass\n",
        })
        self.assertNotIn("CFG001", rule_ids(report))

    def test_axon_without_blacklist_flagged(self):
        report = self.check_snippet({
            "neurons/miner.py": "def serve(axon):\n    axon.attach(forward_fn=run).serve(netuid=1)\n",
            "neurons/validator.py": "pass\n",
        })
        self.assertIn("SEC008", rule_ids(report))

    def test_axon_with_blacklist_not_flagged(self):
        report = self.check_snippet({
            "neurons/miner.py": (
                "def blacklist(synapse):\n    return False, 'ok'\n"
                "def serve(axon):\n"
                "    axon.attach(forward_fn=run, blacklist_fn=blacklist).serve(netuid=1)\n"
            ),
            "neurons/validator.py": "pass\n",
        })
        self.assertNotIn("SEC008", rule_ids(report))

    def test_no_axon_serve_not_flagged_sec008(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": "pass\n",
        })
        self.assertNotIn("SEC008", rule_ids(report))

    def test_tls_verify_false_flagged(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "import requests\n"
                "def truth():\n"
                "    return requests.get('https://example.invalid', verify=False)\n"
            ),
        })
        self.assertIn("SEC009", rule_ids(report))

    def test_tls_verify_true_not_flagged(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "import requests\n"
                "def truth():\n"
                "    a = requests.get('https://example.invalid', verify=True)\n"
                "    b = requests.get('https://example.invalid')\n"
                "    return a, b\n"
            ),
        })
        self.assertNotIn("SEC009", rule_ids(report))

    def test_verify_false_on_non_http_not_flagged(self):
        report = self.check_snippet({
            "neurons/miner.py": "def check(model):\n    return model.validate(verify=False)\n",
            "neurons/validator.py": "pass\n",
        })
        self.assertNotIn("SEC009", rule_ids(report))

    def test_torch_load_without_weights_only_flagged(self):
        report = self.check_snippet({
            "neurons/miner.py": (
                "import torch\n"
                "def load(path):\n"
                "    a = torch.load(path)\n"
                "    b = torch.load(path, weights_only=False)\n"
                "    return a, b\n"
            ),
            "neurons/validator.py": "pass\n",
        })
        self.assertIn("SEC010", rule_ids(report))
        self.assertEqual(
            len([f for f in report.findings if f.rule_id == "SEC010"]), 2)

    def test_torch_load_weights_only_true_not_flagged(self):
        report = self.check_snippet({
            "neurons/miner.py": (
                "import torch\n"
                "def load(path):\n"
                "    return torch.load(path, weights_only=True)\n"
            ),
            "neurons/validator.py": "pass\n",
        })
        self.assertNotIn("SEC010", rule_ids(report))

    def test_non_torch_load_not_flagged_sec010(self):
        report = self.check_snippet({
            "neurons/miner.py": (
                "import json\n"
                "def load(fh):\n"
                "    return json.load(fh)\n"
            ),
            "neurons/validator.py": "pass\n",
        })
        self.assertNotIn("SEC010", rule_ids(report))

    def test_unnormalized_weights_flagged(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": "def go(s):\n    s.set_weights(uids=[1], weights=[1.0])\n",
        })
        self.assertIn("INC003", rule_ids(report))
        self.assertNotIn("INC001", rule_ids(report))

    def test_query_without_metagraph_sync_flagged(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(dendrite):\n"
                "    return dendrite.query(uids=[1], timeout=5)\n"
            ),
        })
        self.assertIn("INC007", rule_ids(report))

    def test_metagraph_sync_or_refetch_not_flagged_inc007(self):
        for body in (
            "def epoch(dendrite, subtensor, metagraph):\n"
            "    metagraph.sync(subtensor=subtensor)\n"
            "    return dendrite.query(uids=[1], timeout=5)\n",
            "def epoch(dendrite, subtensor):\n"
            "    metagraph = subtensor.metagraph(netuid=1)\n"
            "    return dendrite.query(uids=metagraph.uids, timeout=5)\n",
        ):
            report = self.check_snippet({
                "neurons/miner.py": "pass\n",
                "neurons/validator.py": body,
            })
            self.assertNotIn("INC007", rule_ids(report))

    def test_inactive_validator_not_flagged_inc007(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": "pass\n",
        })
        self.assertNotIn("INC007", rule_ids(report))


    def test_hardcoded_query_uids_flagged(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(dendrite):\n"
                "    a = dendrite.query(uids=[0, 1, 2], timeout=5)\n"
                "    b = dendrite.forward(uids=(3, 4), timeout=5)\n"
                "    return a, b\n"
            ),
        })
        self.assertIn("INC008", rule_ids(report))
        self.assertEqual(
            len([f for f in report.findings if f.rule_id == "INC008"]), 2)

    def test_dynamic_query_uids_not_flagged_inc008(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(dendrite, metagraph, uids):\n"
                "    a = dendrite.query(uids=uids, timeout=5)\n"
                "    b = dendrite.query(uids=metagraph.uids, timeout=5)\n"
                "    c = dendrite.query(uids=[u for u in metagraph.uids], timeout=5)\n"
                "    return a, b, c\n"
            ),
        })
        self.assertNotIn("INC008", rule_ids(report))

    def test_http_call_without_timeout_flagged(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "import httpx\nimport requests\n"
                "def truth():\n"
                "    a = requests.get('https://example.invalid')\n"
                "    b = httpx.post('https://example.invalid', json={})\n"
                "    c = requests.get('https://example.invalid', timeout=None)\n"
                "    return a, b, c\n"
            ),
        })
        self.assertIn("CFG007", rule_ids(report))
        self.assertEqual(
            len([f for f in report.findings if f.rule_id == "CFG007"]), 3)

    def test_http_call_with_timeout_not_flagged_cfg007(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "import requests\n"
                "def truth(opts):\n"
                "    a = requests.get('https://example.invalid', timeout=10)\n"
                "    b = requests.get('https://example.invalid', **opts)\n"
                "    return a, b\n"
            ),
        })
        self.assertNotIn("CFG007", rule_ids(report))

    def test_session_or_non_http_get_not_flagged_cfg007(self):
        report = self.check_snippet({
            "neurons/miner.py": (
                "def fetch(session, cache):\n"
                "    a = session.get('https://example.invalid')\n"
                "    b = cache.get('key')\n"
                "    return a, b\n"
            ),
            "neurons/validator.py": "pass\n",
        })
        self.assertNotIn("CFG007", rule_ids(report))

    def test_literal_uids_on_non_query_call_not_flagged_inc008(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, select):\n"
                "    subtensor.set_weights(uids=[1], weights=[1.0])\n"
                "    return select(uids=[0, 1])\n"
            ),
        })
        self.assertNotIn("INC008", rule_ids(report))

    def test_query_without_response_status_check_flagged(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(dendrite, metagraph):\n"
                "    metagraph.sync()\n"
                "    responses = dendrite.query(uids=metagraph.uids, timeout=5)\n"
                "    return [r.score for r in responses]\n"
            ),
        })
        self.assertIn("INC009", rule_ids(report))
        self.assertEqual(
            len([f for f in report.findings if f.rule_id == "INC009"]), 1)

    def test_response_status_check_not_flagged_inc009(self):
        for body in (
            "def epoch(dendrite, metagraph):\n"
            "    responses = dendrite.query(uids=metagraph.uids, timeout=5)\n"
            "    return [r.score if r.dendrite.status_code == 200 else 0.0\n"
            "            for r in responses]\n",
            "def epoch(dendrite, metagraph):\n"
            "    responses = dendrite.forward(uids=metagraph.uids, timeout=5)\n"
            "    return [r.score if r.is_success else 0.0 for r in responses]\n",
        ):
            report = self.check_snippet({
                "neurons/miner.py": "pass\n",
                "neurons/validator.py": body,
            })
            self.assertNotIn("INC009", rule_ids(report))

    def test_no_query_not_flagged_inc009(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": "pass\n",
        })
        self.assertNotIn("INC009", rule_ids(report))

    def test_query_without_serving_filter_flagged(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(dendrite, metagraph):\n"
                "    metagraph.sync()\n"
                "    responses = dendrite.query(uids=metagraph.uids, timeout=5)\n"
                "    return [r.score if r.is_success else 0.0 for r in responses]\n"
            ),
        })
        self.assertIn("INC010", rule_ids(report))
        self.assertEqual(
            len([f for f in report.findings if f.rule_id == "INC010"]), 1)

    def test_serving_filter_not_flagged_inc010(self):
        for body in (
            "def epoch(dendrite, metagraph):\n"
            "    uids = [u for u in metagraph.uids\n"
            "            if metagraph.axons[u].is_serving]\n"
            "    return dendrite.query(uids=uids, timeout=5)\n",
            "def epoch(dendrite, metagraph):\n"
            "    uids = [u for u in metagraph.uids\n"
            "            if metagraph.axons[u].is_serving]\n"
            "    return dendrite.forward(uids=uids, timeout=5)\n",
        ):
            report = self.check_snippet({
                "neurons/miner.py": "pass\n",
                "neurons/validator.py": body,
            })
            self.assertNotIn("INC010", rule_ids(report))

    def test_no_query_not_flagged_inc010(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": "pass\n",
        })
        self.assertNotIn("INC010", rule_ids(report))

    def test_query_without_validator_permit_exclusion_flagged(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(dendrite, metagraph):\n"
                "    uids = [u for u in metagraph.uids\n"
                "            if metagraph.axons[u].is_serving]\n"
                "    return dendrite.query(uids=uids, timeout=5)\n"
            ),
        })
        self.assertIn("INC011", rule_ids(report))
        self.assertEqual(
            len([f for f in report.findings if f.rule_id == "INC011"]), 1)

    def test_validator_permit_exclusion_not_flagged_inc011(self):
        for body in (
            "def epoch(dendrite, metagraph):\n"
            "    uids = [u for u in metagraph.uids\n"
            "            if not metagraph.validator_permit[u]]\n"
            "    return dendrite.query(uids=uids, timeout=5)\n",
            "def epoch(dendrite, metagraph):\n"
            "    uids = [u for u in metagraph.uids\n"
            "            if not metagraph.validator_permit[u]]\n"
            "    return dendrite.forward(uids=uids, timeout=5)\n",
        ):
            report = self.check_snippet({
                "neurons/miner.py": "pass\n",
                "neurons/validator.py": body,
            })
            self.assertNotIn("INC011", rule_ids(report))

    def test_no_query_not_flagged_inc011(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": "pass\n",
        })
        self.assertNotIn("INC011", rule_ids(report))

    def test_bare_set_weights_flagged_inc012_once_per_file(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "import logging\n"
                "logger = logging.getLogger(__name__)\n"
                "async def epoch(subtensor, uids, weights):\n"
                "    while True:\n"
                "        subtensor.set_weights(uids=uids, weights=weights)\n"
                "        logger.info('weights sent')\n"
                "        await subtensor.set_weights(uids=uids, weights=weights)\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC012"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 5)

    def test_checked_set_weights_not_flagged_inc012(self):
        for body in (
            "def epoch(subtensor, uids, weights, logger):\n"
            "    success = subtensor.set_weights(uids=uids, weights=weights)\n"
            "    if not success:\n"
            "        logger.error('set_weights failed')\n",
            "def epoch(subtensor, uids, weights):\n"
            "    return subtensor.set_weights(uids=uids, weights=weights)\n",
            "def epoch(subtensor, uids, weights, logger):\n"
            "    logger.info('result %s',\n"
            "                subtensor.set_weights(uids=uids, weights=weights))\n",
        ):
            report = self.check_snippet({
                "neurons/miner.py": "pass\n",
                "neurons/validator.py": body,
            })
            self.assertNotIn("INC012", rule_ids(report))

    def test_set_weights_text_and_test_files_not_flagged_inc012(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "# subtensor.set_weights(uids=uids, weights=weights)\n"
                "NOTE = 'subtensor.set_weights(uids=uids, weights=weights)'\n"
                "def epoch(subtensor, uids, weights):\n"
                "    success = subtensor.set_weights(\n"
                "        uids=uids, weights=weights)\n"
                "    return success\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor):\n"
                "    subtensor.set_weights(uids=[1], weights=[1.0])\n"
            ),
            "examples/demo.py": (
                "def demo(subtensor):\n"
                "    subtensor.set_weights(uids=[1], weights=[1.0])\n"
            ),
        })
        self.assertNotIn("INC012", rule_ids(report))

    def test_no_set_weights_still_flagged_inc001(self):
        # The bad fixture now calls set_weights (bare, INC012), so it
        # no longer exercises INC001; keep that coverage here.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": "pass\n",
        })
        self.assertIn("INC001", rule_ids(report))
        self.assertNotIn("INC012", rule_ids(report))

    def test_unguarded_dynamic_weights_flagged_inc013_once_per_file(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "# weights are checked with isfinite before sending\n"
                "NOTE = 'nan_to_num applied upstream'\n"
                "def epoch(subtensor, uids, scores):\n"
                "    total = sum(scores)\n"
                "    weights = [score / total for score in scores]\n"
                "    success = subtensor.set_weights(uids=uids, weights=weights)\n"
                "    retry = subtensor.set_weights(uids=uids, weights=weights)\n"
                "    return success and retry\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC013"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 6)

    def test_nan_to_num_guard_not_flagged_inc013(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "import torch\n"
                "def epoch(subtensor, uids, weights):\n"
                "    weights = torch.nan_to_num(\n"
                "        weights, nan=0.0, posinf=0.0, neginf=0.0)\n"
                "    return subtensor.set_weights(uids=uids, weights=weights)\n"
            ),
        })
        self.assertNotIn("INC013", rule_ids(report))

    def test_helper_guard_and_literal_weights_not_flagged_inc013(self):
        # Guard lives in a scoring helper (repo-wide search); the
        # validator comment mentioning the guard word does not count,
        # and an unguarded set_weights in a test file is out of scope.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "# isfinite check lives in scoring helper\n"
                "def epoch(subtensor, uids, weights):\n"
                "    return subtensor.set_weights(uids=uids, weights=weights)\n"
            ),
            "neurons/scoring.py": (
                "import numpy as np\n"
                "def clean(scores):\n"
                "    return [s if np.isfinite(s) else 0.0 for s in scores]\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, weights):\n"
                "    subtensor.set_weights(uids=[1], weights=weights)\n"
            ),
        })
        self.assertNotIn("INC013", rule_ids(report))
        # Finite literal weights have no NaN path, guard or not.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor):\n"
                "    return subtensor.set_weights(\n"
                "        uids=[0, 1], weights=[0.25, 0.75])\n"
            ),
        })
        self.assertNotIn("INC013", rule_ids(report))

    def test_unguarded_negative_weights_flagged_inc014_once_per_file(self):
        # A ceiling-only clamp(max=...) is not a floor, and the word
        # relu in a comment does not count (AST, not text).
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "# scores are floored with relu before sending\n"
                "def epoch(subtensor, uids, rewards, penalties):\n"
                "    scores = [r - p for r, p in zip(rewards, penalties)]\n"
                "    total = sum(scores)\n"
                "    weights = [score / total for score in scores]\n"
                "    success = subtensor.set_weights(uids=uids, weights=weights)\n"
                "    retry = subtensor.set_weights(uids=uids, weights=weights)\n"
                "    return success and retry\n"
            ),
            "neurons/scoring.py": (
                "import torch\n"
                "def cap(scores):\n"
                "    return torch.clamp(scores, max=1.0)\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC014"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 6)

    def test_clamp_min_zero_guard_not_flagged_inc014(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "import torch\n"
                "def epoch(subtensor, uids, weights):\n"
                "    weights = torch.clamp(weights, min=0.0)\n"
                "    total = weights.sum()\n"
                "    weights = weights / total\n"
                "    return subtensor.set_weights(uids=uids, weights=weights)\n"
            ),
        })
        self.assertNotIn("INC014", rule_ids(report))

    def test_helper_guard_and_literal_weights_not_flagged_inc014(self):
        # Guard lives in a scoring helper (repo-wide search); the
        # validator comment mentioning the guard word does not count,
        # and an unguarded set_weights in a test file is out of scope.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "# clamp lives in scoring helper\n"
                "def epoch(subtensor, uids, weights):\n"
                "    return subtensor.set_weights(uids=uids, weights=weights)\n"
            ),
            "neurons/scoring.py": (
                "import numpy as np\n"
                "def clean(scores):\n"
                "    return np.maximum(scores, 0)\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, weights):\n"
                "    subtensor.set_weights(uids=[1], weights=weights)\n"
            ),
        })
        self.assertNotIn("INC014", rule_ids(report))
        # Non-negative literal weights have no negative path, and the
        # builtin max(0.0, score) floor counts as a guard.
        for body in (
            "def epoch(subtensor):\n"
            "    return subtensor.set_weights(\n"
            "        uids=[0, 1], weights=[0.25, 0.75])\n",
            "def epoch(subtensor, uids, scores):\n"
            "    weights = [max(0.0, s) for s in scores]\n"
            "    return subtensor.set_weights(uids=uids, weights=weights)\n",
        ):
            report = self.check_snippet({
                "neurons/miner.py": "pass\n",
                "neurons/validator.py": body,
            })
            self.assertNotIn("INC014", rule_ids(report))

    def test_unguarded_zero_total_flagged_inc015_once_per_file(self):
        # Clamp (INC014) and an epsilon denominator do not suppress
        # INC015: all-zero weights are still sent.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "import torch\n"
                "def epoch(subtensor, uids, scores):\n"
                "    weights = torch.clamp(scores, min=0.0)\n"
                "    weights = weights / (weights.sum() + 1e-9)\n"
                "    success = subtensor.set_weights(uids=uids, weights=weights)\n"
                "    retry = subtensor.set_weights(uids=uids, weights=weights)\n"
                "    return success and retry\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC015"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 5)

    def test_zero_total_check_not_flagged_inc015(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "import torch\n"
                "def epoch(subtensor, uids, scores):\n"
                "    weights = torch.clamp(scores, min=0.0)\n"
                "    if weights.sum() <= 0:\n"
                "        weights = torch.ones_like(weights)\n"
                "    weights = weights / weights.sum()\n"
                "    return subtensor.set_weights(uids=uids, weights=weights)\n"
            ),
        })
        self.assertNotIn("INC015", rule_ids(report))

    def test_helper_guard_and_literal_weights_not_flagged_inc015(self):
        # Guard lives in a scoring helper (repo-wide search); the
        # validator comment mentioning the check does not count,
        # and an unguarded set_weights in a test file is out of scope.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "# sum() == 0 check lives in scoring helper\n"
                "def epoch(subtensor, uids, weights):\n"
                "    return subtensor.set_weights(uids=uids, weights=weights)\n"
            ),
            "neurons/scoring.py": (
                "def clean(scores):\n"
                "    if not scores.any():\n"
                "        return [1.0 / len(scores) for _ in scores]\n"
                "    return scores\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, weights):\n"
                "    subtensor.set_weights(uids=[1], weights=weights)\n"
            ),
        })
        self.assertNotIn("INC015", rule_ids(report))
        # Positive literal weights guarantee a positive total, and
        # softmax guarantees it by construction; an all-zero
        # literal is a certain bug and stays flagged.
        for body, flagged in (
            ("def epoch(subtensor):\n"
             "    return subtensor.set_weights(\n"
             "        uids=[0, 1], weights=[0.25, 0.75])\n", False),
            ("import torch\n"
             "def epoch(subtensor, uids, scores):\n"
             "    weights = torch.softmax(scores, dim=0)\n"
             "    return subtensor.set_weights(uids=uids, weights=weights)\n",
             False),
            ("def epoch(subtensor):\n"
             "    return subtensor.set_weights(\n"
             "        uids=[0, 1], weights=[0.0, 0.0])\n", True),
        ):
            report = self.check_snippet({
                "neurons/miner.py": "pass\n",
                "neurons/validator.py": body,
            })
            if flagged:
                self.assertIn("INC015", rule_ids(report))
            else:
                self.assertNotIn("INC015", rule_ids(report))

    def test_unguarded_length_mismatch_flagged_inc016_once_per_file(self):
        # UIDs filtered, weights from whole-metagraph scores, value
        # guards present -- but no length check, so INC016 fires once
        # at the first set_weights despite a second call. A len()
        # comparison against a literal alone is not a pair guard.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "import torch\n"
                "def epoch(subtensor, metagraph, axons, scores):\n"
                "    uids = [uid for uid in metagraph.uids\n"
                "            if axons[uid].is_serving]\n"
                "    weights = torch.clamp(scores, min=0.0)\n"
                "    if len(uids) == 0:\n"
                "        return None\n"
                "    weights = weights / weights.sum()\n"
                "    success = subtensor.set_weights(uids=uids, weights=weights)\n"
                "    retry = subtensor.set_weights(uids=uids, weights=weights)\n"
                "    return success and retry\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC016"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 9)

    def test_length_check_not_flagged_inc016(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "import torch\n"
                "def epoch(subtensor, metagraph, axons, scores):\n"
                "    uids = [uid for uid in metagraph.uids\n"
                "            if axons[uid].is_serving]\n"
                "    weights = torch.clamp(scores[uids], min=0.0)\n"
                "    if len(uids) != len(weights):\n"
                "        return None\n"
                "    weights = weights / weights.sum()\n"
                "    return subtensor.set_weights(uids=uids, weights=weights)\n"
            ),
        })
        self.assertNotIn("INC016", rule_ids(report))

    def test_helper_construction_and_literal_pair_not_flagged_inc016(self):
        # Length-guaranteeing construction lives in a scoring helper
        # (repo-wide search); the validator comment mentioning the
        # check does not count, and an unguarded set_weights in a
        # test file is out of scope.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "# len(uids) == len(weights) ensured by scoring helper\n"
                "def epoch(subtensor, uids, weights):\n"
                "    return subtensor.set_weights(uids=uids, weights=weights)\n"
            ),
            "neurons/scoring.py": (
                "import torch\n"
                "def blank(uids):\n"
                "    return torch.zeros(len(uids))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, weights):\n"
                "    subtensor.set_weights(uids=[1], weights=weights)\n"
            ),
        })
        self.assertNotIn("INC016", rule_ids(report))
        # Equal-length literal pair, zip(strict=True), and
        # range(len(weights)) construction do not fire; literal
        # lists of different lengths are a certain bug and do.
        for body, flagged in (
            ("def epoch(subtensor):\n"
             "    return subtensor.set_weights(\n"
             "        uids=[0, 1], weights=[0.25, 0.75])\n", False),
            ("def epoch(subtensor, uids, weights):\n"
             "    pairs = list(zip(uids, weights, strict=True))\n"
             "    return subtensor.set_weights(uids=uids, weights=weights)\n",
             False),
            ("def epoch(subtensor, weights):\n"
             "    uids = list(range(len(weights)))\n"
             "    return subtensor.set_weights(uids=uids, weights=weights)\n",
             False),
            ("def epoch(subtensor):\n"
             "    return subtensor.set_weights(\n"
             "        uids=[0, 1, 2], weights=[0.25, 0.75])\n", True),
        ):
            report = self.check_snippet({
                "neurons/miner.py": "pass\n",
                "neurons/validator.py": body,
            })
            if flagged:
                self.assertIn("INC016", rule_ids(report))
            else:
                self.assertNotIn("INC016", rule_ids(report))

    def test_unguarded_duplicate_uids_flagged_inc017_once_per_file(self):
        # UIDs merged from two query batches with no dedup, value
        # and length guards present -- but no uniqueness check, so
        # INC017 fires once at the first set_weights despite a
        # second call.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "import torch\n"
                "def epoch(subtensor, answered_uids, retry_uids, scores):\n"
                "    uids = answered_uids + retry_uids\n"
                "    weights = torch.clamp(scores[uids], min=0.0)\n"
                "    if len(uids) != len(weights):\n"
                "        return None\n"
                "    weights = weights / weights.sum()\n"
                "    success = subtensor.set_weights(uids=uids, weights=weights)\n"
                "    retry = subtensor.set_weights(uids=uids, weights=weights)\n"
                "    return success and retry\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC017"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 8)

    def test_uniqueness_check_not_flagged_inc017(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "import torch\n"
                "def epoch(subtensor, answered_uids, retry_uids, scores):\n"
                "    uids = answered_uids + retry_uids\n"
                "    if len(set(uids)) != len(uids):\n"
                "        return None\n"
                "    weights = torch.clamp(scores[uids], min=0.0)\n"
                "    weights = weights / weights.sum()\n"
                "    return subtensor.set_weights(uids=uids, weights=weights)\n"
            ),
        })
        self.assertNotIn("INC017", rule_ids(report))

    def test_helper_dedup_and_literal_uids_not_flagged_inc017(self):
        # Dedup lives in a scoring helper (repo-wide search); the
        # validator comment mentioning the check does not count,
        # and an unguarded set_weights in a test file is out of
        # scope.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "# len(set(uids)) == len(uids) ensured by scoring helper\n"
                "def epoch(subtensor, uids, weights):\n"
                "    return subtensor.set_weights(uids=uids, weights=weights)\n"
            ),
            "neurons/scoring.py": (
                "def dedup(uids):\n"
                "    return list(dict.fromkeys(uids))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, weights):\n"
                "    subtensor.set_weights(uids=[1, 1], weights=weights)\n"
            ),
        })
        self.assertNotIn("INC017", rule_ids(report))
        # sorted(set(...)) dedup, range construction, and a literal
        # UID list without repeats do not fire; a literal with a
        # repeated UID is a certain bug and does.
        for body, flagged in (
            ("def epoch(subtensor, uids, weights):\n"
             "    uids = sorted(set(uids))\n"
             "    return subtensor.set_weights(uids=uids, weights=weights)\n",
             False),
            ("def epoch(subtensor, metagraph, weights):\n"
             "    uids = list(range(metagraph.n))\n"
             "    return subtensor.set_weights(uids=uids, weights=weights)\n",
             False),
            ("def epoch(subtensor):\n"
             "    return subtensor.set_weights(\n"
             "        uids=[0, 1], weights=[0.25, 0.75])\n", False),
            ("def epoch(subtensor):\n"
             "    return subtensor.set_weights(\n"
             "        uids=[0, 1, 1], weights=[0.25, 0.25, 0.5])\n", True),
        ):
            report = self.check_snippet({
                "neurons/miner.py": "pass\n",
                "neurons/validator.py": body,
            })
            if flagged:
                self.assertIn("INC017", rule_ids(report))
            else:
                self.assertNotIn("INC017", rule_ids(report))
    def test_unguarded_uid_range_flagged_inc018_once_per_file(self):
        # UIDs merged from a saved list and this epoch's answers,
        # deduped (INC017 passes) with only a one-bound check --
        # a UID >= metagraph.n still slips through, so INC018
        # fires once at the first set_weights despite a second
        # call. The one-bound assert must not suppress it.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "import torch\n"
                "def epoch(subtensor, saved_uids, answered_uids, scores):\n"
                "    uids = list(dict.fromkeys(saved_uids + answered_uids))\n"
                "    assert min(uids) >= 0\n"
                "    weights = torch.clamp(scores[uids], min=0.0)\n"
                "    weights = weights / weights.sum()\n"
                "    success = subtensor.set_weights(uids=uids, weights=weights)\n"
                "    retry = subtensor.set_weights(uids=uids, weights=weights)\n"
                "    return success and retry\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC018"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 7)

    def test_uid_range_check_not_flagged_inc018(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "import torch\n"
                "def epoch(subtensor, metagraph, saved_uids, answered_uids, scores):\n"
                "    uids = list(dict.fromkeys(saved_uids + answered_uids))\n"
                "    if not all(0 <= u < metagraph.n for u in uids):\n"
                "        return None\n"
                "    weights = torch.clamp(scores[uids], min=0.0)\n"
                "    weights = weights / weights.sum()\n"
                "    return subtensor.set_weights(uids=uids, weights=weights)\n"
            ),
        })
        self.assertNotIn("INC018", rule_ids(report))

    def test_helper_range_filter_and_literal_uids_not_flagged_inc018(self):
        # Range filtering lives in a scoring helper (repo-wide
        # search); the validator comment mentioning the check
        # does not count, and an unguarded set_weights in a test
        # file is out of scope.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "# 0 <= uid < metagraph.n ensured by scoring helper\n"
                "def epoch(subtensor, uids, weights):\n"
                "    return subtensor.set_weights(uids=uids, weights=weights)\n"
            ),
            "neurons/scoring.py": (
                "def in_range(uids, metagraph):\n"
                "    return [u for u in uids if 0 <= u < metagraph.n]\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, weights):\n"
                "    subtensor.set_weights(uids=[0, -1], weights=weights)\n"
            ),
        })
        self.assertNotIn("INC018", rule_ids(report))
        # Detection form, min/max pair, range construction,
        # metagraph.uids derivation, and a non-negative literal
        # UID list do not fire; a negative literal, clamping
        # UIDs into range, and an upper-bound-only check do.
        for body, flagged in (
            ("def epoch(subtensor, metagraph, uids, weights):\n"
             "    if any(u < 0 or u >= metagraph.n for u in uids):\n"
             "        return None\n"
             "    return subtensor.set_weights(uids=uids, weights=weights)\n",
             False),
            ("def epoch(subtensor, metagraph, uids, weights):\n"
             "    assert min(uids) >= 0 and max(uids) < metagraph.n\n"
             "    return subtensor.set_weights(uids=uids, weights=weights)\n",
             False),
            ("def epoch(subtensor, metagraph, weights):\n"
             "    uids = list(range(metagraph.n))\n"
             "    return subtensor.set_weights(uids=uids, weights=weights)\n",
             False),
            ("def epoch(subtensor, metagraph, weights):\n"
             "    uids = list(metagraph.uids)\n"
             "    return subtensor.set_weights(uids=uids, weights=weights)\n",
             False),
            ("def epoch(subtensor):\n"
             "    return subtensor.set_weights(\n"
             "        uids=[0, 1], weights=[0.25, 0.75])\n", False),
            ("def epoch(subtensor):\n"
             "    return subtensor.set_weights(\n"
             "        uids=[0, -1], weights=[0.25, 0.75])\n", True),
            ("import torch\n"
             "def epoch(subtensor, metagraph, uids, weights):\n"
             "    uids = torch.clamp(uids, min=0, max=metagraph.n - 1)\n"
             "    return subtensor.set_weights(uids=uids, weights=weights)\n",
             True),
            ("def epoch(subtensor, metagraph, uids, weights):\n"
             "    assert max(uids) < metagraph.n\n"
             "    return subtensor.set_weights(uids=uids, weights=weights)\n",
             True),
        ):
            report = self.check_snippet({
                "neurons/miner.py": "pass\n",
                "neurons/validator.py": body,
            })
            if flagged:
                self.assertIn("INC018", rule_ids(report))
            else:
                self.assertNotIn("INC018", rule_ids(report))

    def test_float_risk_uids_flagged_inc019_once_per_file(self):
        # topk .values are float scores, not indices: unique, in
        # range, and length-matched, so INC016-INC018 all pass,
        # yet the UID type is wrong. round() over floats stays
        # float and must not suppress; fires once at the first
        # float-risk set_weights despite a second call.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "import torch\n"
                "def epoch(subtensor, scores, k):\n"
                "    top = scores.topk(k)\n"
                "    uids = top.values.tolist()\n"
                "    uids = [round(u) for u in uids]\n"
                "    weights = torch.clamp(top.values, min=0.0)\n"
                "    weights = weights / weights.sum()\n"
                "    success = subtensor.set_weights(uids=uids, weights=weights)\n"
                "    retry = subtensor.set_weights(uids=uids, weights=weights)\n"
                "    return success and retry\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC019"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 8)

    def test_indices_and_int_validation_not_flagged_inc019(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "import torch\n"
                "def epoch(subtensor, scores, k):\n"
                "    top = scores.topk(k)\n"
                "    uids = top.indices.tolist()\n"
                "    assert all(isinstance(u, int) and not isinstance(u, bool) for u in uids)\n"
                "    weights = torch.clamp(top.values, min=0.0)\n"
                "    weights = weights / weights.sum()\n"
                "    return subtensor.set_weights(uids=uids, weights=weights)\n"
            ),
        })
        self.assertNotIn("INC019", rule_ids(report))

    def test_helper_int_conversion_and_unknown_origin_not_flagged_inc019(self):
        # Float-risk UIDs in the validator, but a scoring helper
        # converts per element (repo-wide search); the validator
        # comment mentioning int(uid) does not count, and an
        # unguarded float-UID set_weights in a test file is out
        # of scope.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "# int(uid) conversion ensured by scoring helper\n"
                "def epoch(subtensor, saved_scores, weights):\n"
                "    uids = saved_scores.tolist()\n"
                "    return subtensor.set_weights(uids=uids, weights=weights)\n"
            ),
            "neurons/scoring.py": (
                "def clean(raw_uids):\n"
                "    return [int(u) for u in raw_uids]\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, weights):\n"
                "    subtensor.set_weights(uids=[0.0, 1.0], weights=weights)\n"
            ),
        })
        self.assertNotIn("INC019", rule_ids(report))
        # Unknown-origin and integer-guaranteeing UID sources do
        # not fire without any conversion; float literals, true
        # division, float dtype, and read_csv chains do; astype
        # and is_integer validation suppress.
        for body, flagged in (
            ("def epoch(subtensor, answered_uids, weights):\n"
             "    return subtensor.set_weights(uids=answered_uids, weights=weights)\n",
             False),
            ("def epoch(subtensor, metagraph, weights):\n"
             "    uids = metagraph.uids.tolist()\n"
             "    return subtensor.set_weights(uids=uids, weights=weights)\n",
             False),
            ("def epoch(subtensor, scores, weights):\n"
             "    uids = scores.argsort().tolist()\n"
             "    return subtensor.set_weights(uids=uids, weights=weights)\n",
             False),
            ("def epoch(subtensor, metagraph, weights):\n"
             "    uids = list(range(metagraph.n))\n"
             "    return subtensor.set_weights(uids=uids, weights=weights)\n",
             False),
            ("def epoch(subtensor):\n"
             "    return subtensor.set_weights(uids=[0, 1.0], weights=[0.5, 0.5])\n",
             True),
            ("def epoch(subtensor, raw, weights):\n"
             "    uids = raw / 2\n"
             "    return subtensor.set_weights(uids=uids, weights=weights)\n",
             True),
            ("import numpy as np\n"
             "def epoch(subtensor, raw, weights):\n"
             "    uids = np.array(raw, dtype=float)\n"
             "    return subtensor.set_weights(uids=uids, weights=weights)\n",
             True),
            ("import pandas as pd\n"
             "def epoch(subtensor, weights):\n"
             "    df = pd.read_csv('uids.csv')\n"
             "    uids = df['uid'].tolist()\n"
             "    return subtensor.set_weights(uids=uids, weights=weights)\n",
             True),
            ("def epoch(subtensor, saved_scores, weights):\n"
             "    uids = saved_scores.astype(int).tolist()\n"
             "    return subtensor.set_weights(uids=uids, weights=weights)\n",
             False),
            ("def epoch(subtensor, saved_scores, weights):\n"
             "    uids = saved_scores.tolist()\n"
             "    assert all(float(u).is_integer() for u in uids)\n"
             "    return subtensor.set_weights(uids=[int(u) for u in uids], weights=weights)\n",
             False),
        ):
            report = self.check_snippet({
                "neurons/miner.py": "pass\n",
                "neurons/validator.py": body,
            })
            if flagged:
                self.assertIn("INC019", rule_ids(report), body)
            else:
                self.assertNotIn("INC019", rule_ids(report), body)


    def test_netuid_mismatch_flagged_inc020_once_per_file(self):
        # Metagraph scored from config, weights sent to a leftover
        # literal netuid: every UID/weight guard can pass while the
        # target subnet is wrong. A comment does not suppress, and
        # a second mismatched call does not add a second finding.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "# netuid subnet 7\n"
                "def epoch(subtensor, config, uids, weights):\n"
                "    metagraph = subtensor.metagraph(netuid=config.netuid)\n"
                "    success = subtensor.set_weights(netuid=1, uids=uids, weights=weights)\n"
                "    retry = subtensor.set_weights(netuid=1, uids=uids, weights=weights)\n"
                "    return success and retry\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC020"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 4)
        # Literal against a different literal also fires.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, uids, weights):\n"
                "    metagraph = subtensor.metagraph(netuid=7)\n"
                "    return subtensor.set_weights(netuid=1, uids=uids, weights=weights)\n"
            ),
        })
        self.assertIn("INC020", rule_ids(report))

    def test_shared_netuid_source_not_flagged_inc020(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, config, uids, weights):\n"
                "    netuid = config.netuid\n"
                "    metagraph = subtensor.metagraph(netuid=netuid)\n"
                "    return subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
            ),
        })
        self.assertNotIn("INC020", rule_ids(report))

    def test_multi_subnet_and_dynamic_netuid_not_flagged_inc020(self):
        # Two consistent classes, an equality assert declaring the
        # literal intentional, a mismatch in a test file, a
        # multi-subnet loop, and an env-derived netuid: none fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "import os\n"
                "class ValidatorA:\n"
                "    def epoch(self, subtensor, uids, weights):\n"
                "        metagraph = subtensor.metagraph(netuid=7)\n"
                "        return subtensor.set_weights(netuid=7, uids=uids, weights=weights)\n"
                "class ValidatorB:\n"
                "    def epoch(self, subtensor, uids, weights):\n"
                "        metagraph = subtensor.metagraph(netuid=1)\n"
                "        return subtensor.set_weights(netuid=1, uids=uids, weights=weights)\n"
                "def declared(subtensor, config, uids, weights):\n"
                "    metagraph = subtensor.metagraph(netuid=config.netuid)\n"
                "    assert config.netuid == 7\n"
                "    return subtensor.set_weights(netuid=7, uids=uids, weights=weights)\n"
                "def multi(subtensor, config, uids, weights):\n"
                "    for netuid in config.netuids:\n"
                "        metagraph = subtensor.metagraph(netuid=netuid)\n"
                "        subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "def from_env(subtensor, config, uids, weights):\n"
                "    metagraph = subtensor.metagraph(netuid=config.netuid)\n"
                "    netuid = int(os.getenv('NETUID'))\n"
                "    return subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, config, uids, weights):\n"
                "    metagraph = subtensor.metagraph(netuid=config.netuid)\n"
                "    subtensor.set_weights(netuid=1, uids=uids, weights=weights)\n"
            ),
        })
        self.assertNotIn("INC020", rule_ids(report))


    def test_per_uid_set_weights_in_loop_flagged_inc021_once_per_file(self):
        # Per-miner set_weights: each one-element call is a full
        # submission, so rate limit / replacement leaves one miner.
        # A "batch" comment does not suppress, and a second
        # per-UID loop does not add a second finding.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, scores, metagraph, weights):\n"
                "    # batch submit\n"
                "    for uid, score in scores.items():\n"
                "        subtensor.set_weights(netuid=netuid, uids=[uid], weights=[score])\n"
                "    for uid in metagraph.uids:\n"
                "        subtensor.set_weights(netuid=netuid, uids=[uid], weights=[weights[uid]])\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC021"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 4)

    def test_accumulated_single_set_weights_not_flagged_inc021(self):
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, scores):\n"
                "    uids, weights = [], []\n"
                "    for uid, score in scores.items():\n"
                "        uids.append(uid)\n"
                "        weights.append(score)\n"
                "    weights = [w / sum(weights) for w in weights]\n"
                "    return subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
            ),
        })
        self.assertNotIn("INC021", rule_ids(report))

    def test_epoch_retry_chunking_loops_not_flagged_inc021(self):
        # Epoch while, retry, multi-subnet, chunking, an
        # unconditional break after a per-UID call, a one-element
        # literal loop, and the per-UID pattern in a test file:
        # none fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, config, uids, weights, best_uid):\n"
                "    while True:\n"
                "        subtensor.set_weights(uids=uids, weights=weights)\n"
                "        break\n"
                "    for attempt in range(3):\n"
                "        if subtensor.set_weights(uids=uids, weights=weights):\n"
                "            break\n"
                "    for netuid in config.netuids:\n"
                "        subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    for i in range(0, len(uids), 16):\n"
                "        subtensor.set_weights(uids=uids[i:i + 16], weights=weights[i:i + 16])\n"
                "    for uid in uids:\n"
                "        subtensor.set_weights(uids=[uid], weights=weights)\n"
                "        break\n"
                "    for uid in [best_uid]:\n"
                "        subtensor.set_weights(uids=[uid], weights=weights)\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, scores):\n"
                "    for uid, score in scores.items():\n"
                "        subtensor.set_weights(uids=[uid], weights=[score])\n"
            ),
        })
        self.assertNotIn("INC021", rule_ids(report))

    def test_weights_sorted_separately_flagged_inc022_once_per_file(self):
        # Sorted weights reach set_weights while uids keep their
        # order; a second sorted submission adds no second hit.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores):\n"
                "    weights = sorted(scores, reverse=True)\n"
                "    weights = [w / sum(weights) for w in weights]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    scores.sort()\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores)\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC022"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)

    def test_paired_sort_and_argsort_not_flagged_inc022(self):
        # Sorting zip pairs, one argsort applied to both sides,
        # and UIDs reordered by the same argsort as sorted
        # weights all preserve the uid/weight pairing.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, np):\n"
                "    pairs = sorted(zip(uids, scores), key=lambda p: p[1], reverse=True)\n"
                "    top_uids = [u for u, w in pairs]\n"
                "    top_weights = [w for u, w in pairs]\n"
                "    subtensor.set_weights(netuid=netuid, uids=top_uids, weights=top_weights)\n"
                "    order = np.argsort(-scores)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids[order], weights=scores[order])\n"
                "    ranked_uids = uids[order]\n"
                "    subtensor.set_weights(netuid=netuid, uids=ranked_uids, weights=np.sort(scores))\n"
            ),
        })
        self.assertNotIn("INC022", rule_ids(report))

    def test_sort_for_logging_or_reassigned_not_flagged_inc022(self):
        # Sorting only for display, sorting after the submission,
        # reassigning unsorted weights before set_weights, and
        # the pattern in a test file: none fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, logger):\n"
                "    logger.info('ranked %s', sorted(scores, reverse=True))\n"
                "    weights = sorted(scores)\n"
                "    weights = [scores[u] for u in uids]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights.sort()\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, weights):\n"
                "    subtensor.set_weights(uids=uids, weights=sorted(weights))\n"
            ),
        })
        self.assertNotIn("INC022", rule_ids(report))


    def test_weights_shuffled_or_reversed_separately_flagged_inc023_once(self):
        # Shuffled weights reach set_weights while uids keep
        # their order; reversing both sides afterwards does not
        # undo the shuffle, and a second permuted submission
        # adds no second hit.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, random):\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    random.shuffle(weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scores[::-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids[::-1], weights=weights)\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC023"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 3)

    def test_paired_permutation_and_both_reversed_not_flagged_inc023(self):
        # Shuffling/reversing zip pairs and reversing both the
        # UID list and the weights deterministically all keep
        # the uid/weight pairing.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, random):\n"
                "    pairs = list(zip(uids, scores))\n"
                "    random.shuffle(pairs)\n"
                "    top_uids = [u for u, w in pairs]\n"
                "    top_weights = [w for u, w in pairs]\n"
                "    subtensor.set_weights(netuid=netuid, uids=top_uids, weights=top_weights)\n"
                "    ranked_uids = uids[::-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=ranked_uids, weights=scores[::-1])\n"
                "    uids.reverse()\n"
                "    scores.reverse()\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores)\n"
            ),
        })
        self.assertNotIn("INC023", rule_ids(report))

    def test_permute_for_logging_or_reassigned_not_flagged_inc023(self):
        # Permuting only for display, reassigning unpermuted
        # weights before set_weights, permuting after the
        # submission, a descending sorted vector (INC022 only),
        # and the pattern in a test file: none fire INC023.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, logger, random):\n"
                "    logger.info('rev %s', scores[::-1])\n"
                "    weights = random.sample(scores, len(scores))\n"
                "    weights = [scores[u] for u in uids]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    random.shuffle(weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scores)[::-1])\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, weights, random):\n"
                "    random.shuffle(weights)\n"
                "    subtensor.set_weights(uids=uids, weights=weights)\n"
            ),
        })
        self.assertNotIn("INC023", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))

    def test_weights_resized_separately_flagged_inc024_once(self):
        # Sliced weights reach set_weights while uids keep
        # their length; deleting and padding afterwards are
        # the same one-sided resize and add no second hit.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores):\n"
                "    weights = scores[1:]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    del weights[0]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = weights + [0.0]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=[0.0] + weights)\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC024"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)

    def test_paired_resize_and_building_not_flagged_inc024(self):
        # The same resize on both sides, slicing zip pairs,
        # truncating to the UID length, and building weights
        # in a for loop all keep the uid/weight pairing.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores):\n"
                "    uids = uids[1:]\n"
                "    weights = scores[1:]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids + [99], weights=weights + [0.0])\n"
                "    pairs = list(zip(uids, weights))[1:]\n"
                "    top_uids = [u for u, w in pairs]\n"
                "    top_weights = [w for u, w in pairs]\n"
                "    subtensor.set_weights(netuid=netuid, uids=top_uids, weights=top_weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores[:len(uids)])\n"
                "    built_weights = []\n"
                "    for uid in uids:\n"
                "        built_weights += [scores[uid]]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=built_weights)\n"
            ),
        })
        self.assertNotIn("INC024", rule_ids(report))

    def test_resize_for_logging_or_reassigned_not_flagged_inc024(self):
        # Resizing only for display, reassigning unresized
        # weights before set_weights, resizing after the
        # submission, a sliced sorted vector (INC022 only),
        # and the pattern in a test file: none fire INC024.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, logger):\n"
                "    logger.info('tail %s', scores[1:])\n"
                "    weights = scores[:-1]\n"
                "    weights = [scores[u] for u in uids]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = weights[1:]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scores)[1:])\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, weights):\n"
                "    subtensor.set_weights(uids=uids, weights=weights[1:])\n"
            ),
        })
        self.assertNotIn("INC024", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))

    def test_weights_filtered_separately_flagged_inc025_once(self):
        # Filtered weights reach set_weights while uids keep
        # every miner; mask and topk selections afterwards are
        # the same one-sided filter and add no second hit.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, mask):\n"
                "    weights = [w for w in scores if w > 0]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores[mask])\n"
                "    top = torch.topk(scores, 10)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=top.values)\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC025"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)

    def test_paired_filter_not_flagged_inc025(self):
        # The same selection on both sides -- mask on uids and
        # weights, uid/weight extraction from the same filtered
        # pairs, filtering pairs then unzipping, and topk
        # indices paired with topk values -- keeps pairing.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, mask):\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids[mask], weights=scores[mask])\n"
                "    pairs = [(u, w) for u, w in zip(uids, scores) if w > 0]\n"
                "    top_uids = [u for u, w in pairs]\n"
                "    top_weights = [w for u, w in pairs]\n"
                "    subtensor.set_weights(netuid=netuid, uids=top_uids, weights=top_weights)\n"
                "    kept_uids = [u for u, w in zip(uids, scores) if w > 0]\n"
                "    kept_weights = [w for w in scores if w > 0]\n"
                "    subtensor.set_weights(netuid=netuid, uids=kept_uids, weights=kept_weights)\n"
                "    values, indices = torch.topk(scores, 10)\n"
                "    subtensor.set_weights(netuid=netuid, uids=indices.tolist(), weights=values.tolist())\n"
            ),
        })
        self.assertNotIn("INC025", rule_ids(report))

    def test_filter_for_logging_or_reassigned_not_flagged_inc025(self):
        # Filtering only for display, reassigning unfiltered
        # weights, filtering after the submission, a filtered
        # sorted vector (INC022 only), normalization with no
        # if, a conditional element keeping length, and the
        # pattern in a test file: none fire INC025.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, logger):\n"
                "    logger.info('positive %s', [w for w in scores if w > 0])\n"
                "    weights = [w for w in scores if w > 0]\n"
                "    weights = [w / sum(scores) for w in scores]\n"
                "    weights = [w if w > 0 else 0.0 for w in weights]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [w for w in weights if w > 0]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=[w for w in sorted(scores) if w > 0])\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, weights):\n"
                "    subtensor.set_weights(uids=uids, weights=[w for w in weights if w > 0])\n"
            ),
        })
        self.assertNotIn("INC025", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))

    def test_weights_deduplicated_separately_flagged_inc026_once(self):
        # Deduplicated weights reach set_weights while uids keep
        # every miner; unique/dict.fromkeys afterwards are the
        # same one-sided dedup and add no second hit. Deduping
        # weights is not the INC017 duplicate-UID guard either.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores):\n"
                "    weights = list(set(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.unique(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(dict.fromkeys(scores)))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC026"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        self.assertIn("INC017", rule_ids(report))

    def test_paired_dedup_and_uid_dedup_not_flagged_inc026(self):
        # Deduplicating uid/weight pairs then unzipping,
        # unique(return_index=True) indices applied to the
        # UIDs, and deduplicating the UIDs themselves (the
        # correct INC017 guard) all keep the pairing.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores):\n"
                "    pairs = list(dict.fromkeys(zip(uids, scores)))\n"
                "    pair_uids = [u for u, w in pairs]\n"
                "    pair_weights = [w for u, w in pairs]\n"
                "    subtensor.set_weights(netuid=netuid, uids=pair_uids, weights=pair_weights)\n"
                "    values, indices = np.unique(scores, return_index=True)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids[indices], weights=values)\n"
                "    unique_uids = list(set(uids))\n"
                "    weights = [scores[u] / sum(scores) for u in unique_uids]\n"
                "    subtensor.set_weights(netuid=netuid, uids=unique_uids, weights=weights)\n"
            ),
        })
        self.assertNotIn("INC026", rule_ids(report))
        self.assertNotIn("INC017", rule_ids(report))

    def test_dedup_for_logging_or_reassigned_not_flagged_inc026(self):
        # Deduplicating only for display/counting, reassigning
        # undeduplicated weights, deduplicating after the
        # submission, a sorted dedup (INC022 only), a deduped
        # filtered vector (INC025 only), and the pattern in a
        # test file: none fire INC026.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, logger):\n"
                "    logger.info('distinct %s %s', len(set(scores)), list(set(scores)))\n"
                "    weights = list(set(scores))\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = list(set(weights))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(set(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(set([w for w in scores if w > 0])))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, weights):\n"
                "    subtensor.set_weights(uids=uids, weights=list(set(weights)))\n"
            ),
        })
        self.assertNotIn("INC026", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))
        self.assertIn("INC025", rule_ids(report))

    def test_weights_merged_separately_flagged_inc027_once(self):
        # Merged weights reach set_weights while uids cover
        # only one cohort; cat/starred/list+/append/extend
        # afterwards are the same one-sided merge and add no
        # second hit. Appending a whole vector is this rule,
        # not INC024's literal pad.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores_a, scores_b, weights_a, weights_b, extra_weights):\n"
                "    weights = np.concatenate([scores_a, scores_b])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.cat([weights_a, weights_b]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=[*weights_a, *weights_b])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(weights_a) + list(weights_b))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.append(weights_a, extra_weights))\n"
                "    weights_a.extend(extra_weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights_a)\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC027"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        self.assertNotIn("INC024", rule_ids(report))

    def test_paired_merge_and_elementwise_add_not_flagged_inc027(self):
        # The same merge on both sides -- concatenate on uids
        # and weights, merging zip pairs then unzipping, and
        # extend on both sides -- keeps the pairing. Plain
        # weights_a + weights_b is elementwise addition for
        # arrays, not a provable concatenation.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids_a, uids_b, weights_a, weights_b):\n"
                "    uids = np.concatenate([uids_a, uids_b])\n"
                "    weights = np.concatenate([weights_a, weights_b])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    pairs_a = list(zip(uids_a, weights_a))\n"
                "    pairs_b = list(zip(uids_b, weights_b))\n"
                "    pairs = [*pairs_a, *pairs_b]\n"
                "    pair_uids = [u for u, w in pairs]\n"
                "    pair_weights = [w for u, w in pairs]\n"
                "    subtensor.set_weights(netuid=netuid, uids=pair_uids, weights=pair_weights)\n"
                "    merged_uids = list(uids_a)\n"
                "    merged_weights = list(weights_a)\n"
                "    merged_uids.extend(uids_b)\n"
                "    merged_weights.extend(weights_b)\n"
                "    subtensor.set_weights(netuid=netuid, uids=merged_uids, weights=merged_weights)\n"
                "    combined_weights = weights_a + weights_b\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids_a, weights=combined_weights)\n"
            ),
        })
        self.assertNotIn("INC027", rule_ids(report))

    def test_merge_for_logging_or_reassigned_not_flagged_inc027(self):
        # Merging only for display/counting, reassigning
        # unmerged weights, merging after the submission, a
        # sorted merge (INC022 only), a deduplicated merge
        # (INC026 only), recombining slices, building with
        # extend in a for loop, and the pattern in a test
        # file: none fire INC027.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, scores_a, scores_b, logger):\n"
                "    logger.info('merged %s', len(np.concatenate([scores_a, scores_b])))\n"
                "    weights = np.concatenate([scores_a, scores_b])\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = np.concatenate([scores_a, scores_b])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(np.concatenate([scores_a, scores_b])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(set(np.concatenate([scores_a, scores_b]))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.concatenate([scores[:2], scores[2:]]))\n"
                "    built_weights = []\n"
                "    for uid in uids:\n"
                "        built_weights.extend([scores[uid]])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=built_weights)\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, weights_a, weights_b):\n"
                "    subtensor.set_weights(uids=uids, weights=np.concatenate([weights_a, weights_b]))\n"
            ),
        })
        self.assertNotIn("INC027", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))
        self.assertIn("INC026", rule_ids(report))


    def test_weights_repeated_separately_flagged_inc028_once(self):
        # Repeated weights reach set_weights while uids cover
        # each miner once; repeat_interleave/.repeat/list*
        # afterwards are the same one-sided repeat and add no
        # second hit, and a paired UID repeat with a different
        # factor does not suppress. Repeating one vector is
        # this rule, not INC027's merge or INC024's pad.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights):\n"
                "    repeated_weights = np.tile(scores, 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=repeated_weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.repeat(weights, 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.repeat(2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(weights) * 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.tile(uids, 2), weights=np.tile(weights, 3))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC028"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        self.assertNotIn("INC027", rule_ids(report))
        self.assertNotIn("INC024", rule_ids(report))

    def test_paired_repeat_and_scaling_not_flagged_inc028(self):
        # The same repeat on both sides -- tile on uids and
        # weights, interleave on both, list* on both, and
        # repeating zip pairs then unzipping -- keeps the
        # pairing. Plain weights * 2 is elementwise scaling
        # for arrays, and a factor of 1 repeats nothing.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, weights, scores):\n"
                "    tiled_uids = np.tile(uids, 2)\n"
                "    tiled_weights = np.tile(weights, 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=tiled_uids, weights=tiled_weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.repeat(uids, 2), weights=torch.repeat_interleave(weights, 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=list(uids) * 3, weights=tuple(weights) * 3)\n"
                "    pairs = list(zip(uids, weights))\n"
                "    repeated_pairs = list(pairs) * 2\n"
                "    pair_uids = [u for u, w in repeated_pairs]\n"
                "    pair_weights = [w for u, w in repeated_pairs]\n"
                "    subtensor.set_weights(netuid=netuid, uids=pair_uids, weights=pair_weights)\n"
                "    scaled_weights = weights * 2\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scaled_weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.tile(scores, 1))\n"
            ),
        })
        self.assertNotIn("INC028", rule_ids(report))

    def test_repeat_for_logging_or_reassigned_not_flagged_inc028(self):
        # Repeating only for display/counting, reassigning
        # unrepeated weights, a sorted repeat (INC022 only),
        # a deduplicated repeat (INC026 only), and the
        # pattern in a test file: none fire INC028.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, logger):\n"
                "    logger.info('repeated %s', len(np.tile(scores, 2)))\n"
                "    weights = np.tile(scores, 2)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(np.tile(scores, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(set(np.tile(scores, 2))))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, weights):\n"
                "    subtensor.set_weights(uids=uids, weights=np.tile(weights, 2))\n"
            ),
        })
        self.assertNotIn("INC028", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))
        self.assertIn("INC026", rule_ids(report))


    def test_weights_rolled_separately_flagged_inc029_once(self):
        # Rolled weights reach set_weights while uids are
        # unshifted; torch/method rolls afterwards are the
        # same one-sided shift and add no second hit, and a
        # paired UID roll by a different shift does not
        # suppress. A cyclic shift is this rule, not
        # INC022's sort, INC023's shuffle/reverse, or
        # INC028's repeat.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights):\n"
                "    rolled_weights = np.roll(scores, 1)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=rolled_weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.roll(weights, -1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.roll(2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.roll(uids, 1), weights=np.roll(weights, 2))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC029"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        self.assertNotIn("INC022", rule_ids(report))
        self.assertNotIn("INC023", rule_ids(report))
        self.assertNotIn("INC028", rule_ids(report))

    def test_paired_roll_and_identity_shift_not_flagged_inc029(self):
        # The same shift on both sides -- np roll on uids
        # with torch roll on weights, method rolls, the
        # same shift expression, and rolling zip pairs then
        # unzipping -- keeps the pairing. A shift of 0 or
        # len(source) rotates the vector onto itself, and a
        # non-zero axis is not the miner vector.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, weights, scores, shift):\n"
                "    rolled_uids = np.roll(uids, 1)\n"
                "    rolled_weights = torch.roll(weights, 1)\n"
                "    subtensor.set_weights(netuid=netuid, uids=rolled_uids, weights=rolled_weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids.roll(-1), weights=scores.roll(-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.roll(uids, shift), weights=np.roll(weights, shift))\n"
                "    pairs = list(zip(uids, weights))\n"
                "    rolled_pairs = np.roll(pairs, 1)\n"
                "    pair_uids = [u for u, w in rolled_pairs]\n"
                "    pair_weights = [w for u, w in rolled_pairs]\n"
                "    subtensor.set_weights(netuid=netuid, uids=pair_uids, weights=pair_weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.roll(scores, 0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.roll(scores, len(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.roll(weights, 1, dims=1))\n"
            ),
        })
        self.assertNotIn("INC029", rule_ids(report))

    def test_roll_for_logging_or_reassigned_not_flagged_inc029(self):
        # Rolling only for display/counting, reassigning
        # unrolled weights, a sorted roll (INC022 only), a
        # deduplicated roll (INC026 only), and the pattern
        # in a test file: none fire INC029.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, logger):\n"
                "    logger.info('rolled %s', len(np.roll(scores, 1)))\n"
                "    weights = np.roll(scores, 1)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(np.roll(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(set(np.roll(scores, 1))))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, weights):\n"
                "    subtensor.set_weights(uids=uids, weights=np.roll(weights, 1))\n"
            ),
        })
        self.assertNotIn("INC029", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))
        self.assertIn("INC026", rule_ids(report))

    def test_weights_cumsum_separately_flagged_inc030_once(self):
        # Accumulated weights reach set_weights while uids
        # are plain; torch/method cumulative sums afterwards
        # are the same one-sided transform and add no second
        # hit, and a UID cumulative sum on a non-zero axis
        # is not the paired transform and does not
        # suppress. A running total is this rule, not
        # INC022's sort, INC023's shuffle/reverse, or
        # INC029's cyclic shift.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights):\n"
                "    cumulative_weights = np.cumsum(scores)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=cumulative_weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.cumsum(weights, dim=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.cumsum(0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.cumsum(uids, axis=1), weights=np.cumsum(weights, axis=0))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC030"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        self.assertNotIn("INC022", rule_ids(report))
        self.assertNotIn("INC023", rule_ids(report))
        self.assertNotIn("INC029", rule_ids(report))

    def test_paired_cumsum_and_nonzero_axis_not_flagged_inc030(self):
        # The same cumulative sum on both sides -- np on
        # uids with torch on weights, method forms, and
        # accumulating zip pairs then unzipping -- is the
        # paired transform. A non-zero axis/dim accumulates
        # a multi-dimensional array, not provably the miner
        # vector.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, weights, scores):\n"
                "    cumulative_uids = np.cumsum(uids)\n"
                "    cumulative_weights = torch.cumsum(weights, dim=0)\n"
                "    subtensor.set_weights(netuid=netuid, uids=cumulative_uids, weights=cumulative_weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids.cumsum(0), weights=scores.cumsum(0))\n"
                "    pairs = list(zip(uids, weights))\n"
                "    cumulative_pairs = np.cumsum(pairs, axis=0)\n"
                "    pair_uids = [u for u, w in cumulative_pairs]\n"
                "    pair_weights = [w for u, w in cumulative_pairs]\n"
                "    subtensor.set_weights(netuid=netuid, uids=pair_uids, weights=pair_weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scores, axis=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.cumsum(weights, dim=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.cumsum(axis=1))\n"
            ),
        })
        self.assertNotIn("INC030", rule_ids(report))

    def test_cumsum_for_logging_or_reassigned_not_flagged_inc030(self):
        # Accumulating only for display/a reduction,
        # reassigning plain weights, a sorted cumulative
        # sum (INC022 only), a filtered cumulative sum
        # (INC025 only), a deduplicated cumulative sum
        # (INC026 only), and the pattern in a test file:
        # none fire INC030.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, logger):\n"
                "    logger.info('cumulative %s %s', len(np.cumsum(scores)), sum(np.cumsum(scores)))\n"
                "    weights = np.cumsum(scores)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(np.cumsum(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=[w for w in np.cumsum(scores) if w > 0])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(set(np.cumsum(scores))))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, weights):\n"
                "    subtensor.set_weights(uids=uids, weights=np.cumsum(weights))\n"
            ),
        })
        self.assertNotIn("INC030", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))
        self.assertIn("INC025", rule_ids(report))
        self.assertIn("INC026", rule_ids(report))

    def test_weights_cumprod_separately_flagged_inc031_once(self):
        # Running-product weights reach set_weights while
        # uids are plain; torch/method cumulative products
        # afterwards are the same one-sided transform and
        # add no second hit, a UID cumulative product on a
        # non-zero axis is not the paired transform, and a
        # paired UID cumulative sum (INC030) does not
        # suppress a weight cumulative product. A running
        # product is this rule, not INC022's sort, INC023's
        # shuffle/reverse, INC029's cyclic shift, or
        # INC030's running total.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights):\n"
                "    product_weights = np.cumprod(scores)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=product_weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.cumprod(weights, dim=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.cumprod(0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.cumprod(uids, axis=1), weights=np.cumprod(weights, axis=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.cumsum(uids), weights=np.cumprod(weights))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC031"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        self.assertNotIn("INC022", rule_ids(report))
        self.assertNotIn("INC023", rule_ids(report))
        self.assertNotIn("INC029", rule_ids(report))
        self.assertNotIn("INC030", rule_ids(report))

    def test_paired_cumprod_and_nonzero_axis_not_flagged_inc031(self):
        # The same cumulative product on both sides -- np
        # on uids with torch on weights, method forms, and
        # accumulating zip pairs then unzipping -- is the
        # paired transform. A non-zero axis/dim accumulates
        # a multi-dimensional array, not provably the miner
        # vector.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, weights, scores):\n"
                "    product_uids = np.cumprod(uids)\n"
                "    product_weights = torch.cumprod(weights, dim=0)\n"
                "    subtensor.set_weights(netuid=netuid, uids=product_uids, weights=product_weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids.cumprod(0), weights=scores.cumprod(0))\n"
                "    pairs = list(zip(uids, weights))\n"
                "    product_pairs = np.cumprod(pairs, axis=0)\n"
                "    pair_uids = [u for u, w in product_pairs]\n"
                "    pair_weights = [w for u, w in product_pairs]\n"
                "    subtensor.set_weights(netuid=netuid, uids=pair_uids, weights=pair_weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumprod(scores, axis=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.cumprod(weights, dim=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.cumprod(axis=1))\n"
            ),
        })
        self.assertNotIn("INC031", rule_ids(report))

    def test_cumprod_for_logging_or_reassigned_not_flagged_inc031(self):
        # Accumulating only for display/a reduction,
        # reassigning plain weights, a sorted cumulative
        # product (INC022 only), a filtered cumulative
        # product (INC025 only), a deduplicated cumulative
        # product (INC026 only), a cumulative product of a
        # cumulative sum (INC030 only), and the pattern in
        # a test file: none fire INC031.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, logger):\n"
                "    logger.info('product %s %s', len(np.cumprod(scores)), sum(np.cumprod(scores)))\n"
                "    weights = np.cumprod(scores)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(np.cumprod(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=[w for w in np.cumprod(scores) if w > 0])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(set(np.cumprod(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumprod(np.cumsum(scores)))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, weights):\n"
                "    subtensor.set_weights(uids=uids, weights=np.cumprod(weights))\n"
            ),
        })
        self.assertNotIn("INC031", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))
        self.assertIn("INC025", rule_ids(report))
        self.assertIn("INC026", rule_ids(report))
        self.assertIn("INC030", rule_ids(report))

    def test_weights_diff_separately_flagged_inc032_once(self):
        # Differenced weights reach set_weights while uids
        # are plain; torch/method diffs afterwards are the
        # same one-sided transform and add no second hit, a
        # UID diff on a non-vector axis or of a different
        # order is not the paired transform, and a paired
        # UID cumulative sum (INC030) does not suppress a
        # weight diff. A neighbour gap is this rule, not
        # INC022's sort, INC023's shuffle/reverse, INC024's
        # resize, INC029's cyclic shift, or INC030/INC031's
        # running total/product.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights):\n"
                "    gap_weights = np.diff(scores)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=gap_weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.diff(weights, dim=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.diff())\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.diff(uids, axis=1), weights=np.diff(weights, prepend=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.diff(uids, n=2), weights=np.diff(weights))\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.cumsum(uids), weights=np.diff(weights))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC032"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        self.assertNotIn("INC022", rule_ids(report))
        self.assertNotIn("INC023", rule_ids(report))
        self.assertNotIn("INC024", rule_ids(report))
        self.assertNotIn("INC029", rule_ids(report))
        self.assertNotIn("INC030", rule_ids(report))
        self.assertNotIn("INC031", rule_ids(report))

    def test_paired_diff_and_nonvector_axis_not_flagged_inc032(self):
        # The same diff on both sides -- np on uids with
        # torch on weights, method forms, matching prepend
        # length handling, and differencing zip pairs then
        # unzipping -- is the paired transform. A non-vector
        # axis/dim differences a multi-dimensional array,
        # not provably the miner vector, and order 0 is the
        # identity.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, weights, scores):\n"
                "    gap_uids = np.diff(uids)\n"
                "    gap_weights = torch.diff(weights, dim=0)\n"
                "    subtensor.set_weights(netuid=netuid, uids=gap_uids, weights=gap_weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids.diff(), weights=scores.diff())\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.diff(uids, prepend=0), weights=np.diff(weights, prepend=0))\n"
                "    pairs = list(zip(uids, weights))\n"
                "    gap_pairs = np.diff(pairs, axis=0)\n"
                "    pair_uids = [u for u, w in gap_pairs]\n"
                "    pair_weights = [w for u, w in gap_pairs]\n"
                "    subtensor.set_weights(netuid=netuid, uids=pair_uids, weights=pair_weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scores, axis=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.diff(weights, dim=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.diff(axis=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scores, n=0))\n"
            ),
        })
        self.assertNotIn("INC032", rule_ids(report))

    def test_diff_for_logging_or_reassigned_not_flagged_inc032(self):
        # Differencing only for display/a reduction,
        # reassigning plain weights, a sorted diff (INC022
        # only), a sliced diff (INC024 only), a filtered
        # diff (INC025 only), a deduplicated diff (INC026
        # only), a diff of a cumulative sum (INC030 only),
        # and the pattern in a test file: none fire INC032.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, logger):\n"
                "    logger.info('gaps %s %s', len(np.diff(scores)), sum(np.diff(scores)))\n"
                "    weights = np.diff(scores)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(np.diff(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scores)[1:])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=[w for w in np.diff(scores) if w > 0])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(set(np.diff(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(np.cumsum(scores)))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, weights):\n"
                "    subtensor.set_weights(uids=uids, weights=np.diff(weights))\n"
            ),
        })
        self.assertNotIn("INC032", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))
        self.assertIn("INC024", rule_ids(report))
        self.assertIn("INC025", rule_ids(report))
        self.assertIn("INC026", rule_ids(report))
        self.assertIn("INC030", rule_ids(report))


    def test_argsort_indices_as_weights_flagged_inc033_once(self):
        # Argsort indices reach set_weights as values while
        # uids are plain; torch/method/negated/normalized
        # argsorts afterwards are the same indices-as-values
        # mistake and add no second hit. Indices are this
        # rule, not INC022's sorted values, INC023's
        # shuffle/reverse, INC024's resize, INC025's filter,
        # INC026's dedup, INC027's merge, INC028's repeat,
        # INC029's cyclic shift, or INC030-INC032's running
        # total/product/gap.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights):\n"
                "    order = np.argsort(scores)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=order)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.argsort(weights, descending=True))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.argsort())\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(-scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(np.argsort(scores)))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC033"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032"):
            self.assertNotIn(rule, rule_ids(report))

    def test_paired_argsort_permutation_not_flagged_inc033(self):
        # Applying one argsort permutation to both sides --
        # fancy indexing, np.take, and an indexing
        # comprehension -- is the correct paired idiom, as
        # is the double-argsort rank vector (directly and
        # through a variable). A non-vector axis/dim
        # argsorts a multi-dimensional array, not provably
        # the miner vector, and argsort indices sent as
        # UIDs with plain score weights are not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights):\n"
                "    order = np.argsort(-scores)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids[order], weights=scores[order])\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.take(uids, order), weights=np.take(scores, order))\n"
                "    subtensor.set_weights(netuid=netuid, uids=[uids[i] for i in order], weights=[scores[i] for i in order])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(np.argsort(scores)))\n"
                "    ranks = np.argsort(order)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=ranks)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scores, axis=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.argsort(weights, dim=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.argsort(scores).tolist(), weights=scores)\n"
            ),
        })
        self.assertNotIn("INC033", rule_ids(report))

    def test_argsort_for_logging_or_reassigned_not_flagged_inc033(self):
        # Argsorting only for display/a reduction,
        # reassigning plain weights, a sorted argsort
        # (INC022 only), a reversed argsort (INC023 only),
        # a sliced argsort (INC024 only), a filtered
        # argsort (INC025 only), a merged argsort (INC027
        # only), a cumulatively summed argsort (INC030
        # only), and the pattern in a test file: none fire
        # INC033.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, extra_scores, logger):\n"
                "    logger.info('order %s %s', len(np.argsort(scores)), sum(np.argsort(scores)))\n"
                "    weights = np.argsort(scores)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(np.argsort(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scores)[::-1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scores)[1:])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=[w for w in np.argsort(scores) if w > 0])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.concatenate([np.argsort(scores), np.argsort(extra_scores)]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(np.argsort(scores)))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, weights):\n"
                "    subtensor.set_weights(uids=uids, weights=np.argsort(weights))\n"
            ),
        })
        self.assertNotIn("INC033", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))
        self.assertIn("INC023", rule_ids(report))
        self.assertIn("INC024", rule_ids(report))
        self.assertIn("INC025", rule_ids(report))
        self.assertIn("INC027", rule_ids(report))
        self.assertIn("INC030", rule_ids(report))

    def test_weights_gradient_separately_flagged_inc034_once(self):
        # Gradient slopes reach set_weights while uids are
        # plain; numpy/axis/spacing/edge_order/normalized
        # gradients afterwards are the same neighbour-slope
        # transform and add no second hit, and a paired UID
        # diff (INC032) or cumulative sum (INC030) does not
        # suppress a weight gradient. Neighbour slopes are
        # this rule, not INC022's sort, INC023's
        # shuffle/reverse, INC024's resize, INC025's filter,
        # INC026's dedup, INC027's merge, INC028's repeat,
        # INC029's cyclic shift, INC030/INC031's running
        # total/product, INC032's successive gap, or
        # INC033's argsort indices.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights):\n"
                "    slopes = np.gradient(scores)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=slopes)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=numpy.gradient(weights, axis=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gradient(scores, axis=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gradient(scores, 2.0, edge_order=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(np.gradient(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.diff(uids), weights=np.gradient(weights))\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.cumsum(uids), weights=np.gradient(weights))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC034"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033"):
            self.assertNotIn(rule, rule_ids(report))

    def test_paired_gradient_and_nonvector_axis_not_flagged_inc034(self):
        # The same gradient on both sides -- direct, through
        # variables, and gradient-ing zip pairs then
        # unzipping -- is the paired transform. A non-vector
        # or computed axis gradients a multi-dimensional
        # array, not provably the miner vector; torch.gradient
        # returns a tuple and a scores.gradient() method is
        # not a vector op, so neither is provable; and a
        # gradient of the UID list or of an unknown list
        # through a neutral variable is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, weights, scores, values):\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.gradient(uids), weights=np.gradient(weights))\n"
                "    slope_uids = np.gradient(uids)\n"
                "    slope_weights = np.gradient(weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=slope_uids, weights=slope_weights)\n"
                "    pairs = list(zip(uids, weights))\n"
                "    slope_pairs = np.gradient(pairs, axis=0)\n"
                "    pair_uids = [u for u, w in slope_pairs]\n"
                "    pair_weights = [w for u, w in slope_pairs]\n"
                "    subtensor.set_weights(netuid=netuid, uids=pair_uids, weights=pair_weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gradient(scores, axis=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gradient(scores, axis=len(uids)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.gradient(weights))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.gradient())\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gradient(uids))\n"
                "    slopes = np.gradient(values)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=slopes)\n"
            ),
        })
        self.assertNotIn("INC034", rule_ids(report))

    def test_gradient_for_logging_or_reassigned_not_flagged_inc034(self):
        # Taking a gradient only for trend analysis/a
        # reduction, reassigning plain weights, a sorted
        # gradient (INC022 only), a sliced gradient (INC024
        # only), a filtered gradient (INC025 only), a
        # deduplicated gradient (INC026 only), a gradient of
        # a successive diff (INC032 only), and the pattern in
        # a test file: none fire INC034.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, logger):\n"
                "    trend = np.gradient(scores)\n"
                "    logger.info('trend %s %s', trend, sum(np.gradient(scores)))\n"
                "    weights = np.gradient(scores)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(np.gradient(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gradient(scores)[1:])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=[w for w in np.gradient(scores) if w > 0])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(set(np.gradient(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gradient(np.diff(scores)))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, weights):\n"
                "    subtensor.set_weights(uids=uids, weights=np.gradient(weights))\n"
            ),
        })
        self.assertNotIn("INC034", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))
        self.assertIn("INC024", rule_ids(report))
        self.assertIn("INC025", rule_ids(report))
        self.assertIn("INC026", rule_ids(report))
        self.assertIn("INC032", rule_ids(report))

    def test_argpartition_indices_as_weights_flagged_inc035_once(self):
        # Argpartition indices reach set_weights as values
        # while uids are plain; numpy/axis/kth/kind/method/
        # negated/normalized argpartitions afterwards are
        # the same indices-as-values mistake and add no
        # second hit, and an argpartition or argsort on the
        # UID side does not suppress it. Partially ordered
        # indices are this rule, not INC022's sorted values,
        # INC023's shuffle/reverse, INC024's resize,
        # INC025's filter, INC026's dedup, INC027's merge,
        # INC028's repeat, INC029's cyclic shift,
        # INC030-INC032's running total/product/gap,
        # INC033's full argsort permutation, or INC034's
        # gradient slopes.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights):\n"
                "    idx = np.argpartition(scores, 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=idx)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=numpy.argpartition(weights, kth=-2, axis=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argpartition(scores, 2, axis=None, kind='stable'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.argpartition(2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argpartition(-scores, 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(np.argpartition(scores, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.argpartition(uids, 2), weights=np.argpartition(weights, 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.argsort(uids), weights=np.argpartition(weights, 2))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC035"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034"):
            self.assertNotIn(rule, rule_ids(report))

    def test_topk_argpartition_selection_not_flagged_inc035(self):
        # Selecting top-k with argpartition and applying
        # the indices to both sides -- fancy indexing,
        # np.take, an indexing comprehension, and sorting
        # within the selected tail -- is the correct idiom
        # and must not fire INC035 or INC024. A non-vector
        # or computed axis argpartitions a
        # multi-dimensional array, not provably the miner
        # vector; torch has no argpartition and a call
        # without kth is not a valid argpartition, so
        # neither is provable; and argpartitioning the UID
        # list or an unknown list through a neutral
        # variable is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values):\n"
                "    idx = np.argpartition(scores, -2)[-2:]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids[idx], weights=scores[idx])\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.take(uids, idx), weights=np.take(scores, idx))\n"
                "    subtensor.set_weights(netuid=netuid, uids=[uids[i] for i in idx], weights=[scores[i] for i in idx])\n"
                "    idx = idx[np.argsort(-scores[idx])]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids[idx], weights=scores[idx])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argpartition(scores, 2, axis=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argpartition(scores, 2, axis=len(uids)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.argpartition(weights, 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argpartition(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argpartition(uids, 2))\n"
                "    idx = np.argpartition(values, 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=idx)\n"
            ),
        })
        self.assertNotIn("INC035", rule_ids(report))
        self.assertNotIn("INC024", rule_ids(report))

    def test_argpartition_for_logging_or_reassigned_not_flagged_inc035(self):
        # Argpartitioning only for display/a reduction,
        # reassigning plain weights, a sorted argpartition
        # (INC022 only), a sliced top-k tail sent as
        # weights (INC024 only), a filtered argpartition
        # (INC025 only), a deduplicated argpartition
        # (INC026 only), a merged argpartition (INC027
        # only), a cumulatively summed argpartition
        # (INC030 only), an argsorted argpartition (INC033
        # only), a gradient of an argpartition (INC034
        # only), an argpartition of a successive diff
        # (INC032 only), and the pattern in a test file:
        # none fire INC035.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, extra_scores, logger):\n"
                "    logger.info('idx %s %s', len(np.argpartition(scores, 2)), sum(np.argpartition(scores, 2)))\n"
                "    weights = np.argpartition(scores, 2)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(np.argpartition(scores, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argpartition(scores, -2)[-2:])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=[w for w in np.argpartition(scores, 2) if w > 0])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(set(np.argpartition(scores, 2))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.concatenate([np.argpartition(scores, 2), np.argpartition(extra_scores, 2)]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(np.argpartition(scores, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(np.argpartition(scores, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gradient(np.argpartition(scores, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argpartition(np.diff(scores), 2))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, weights):\n"
                "    subtensor.set_weights(uids=uids, weights=np.argpartition(weights, 2))\n"
            ),
        })
        self.assertNotIn("INC035", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))
        self.assertIn("INC024", rule_ids(report))
        self.assertIn("INC025", rule_ids(report))
        self.assertIn("INC026", rule_ids(report))
        self.assertIn("INC027", rule_ids(report))
        self.assertIn("INC030", rule_ids(report))
        self.assertIn("INC032", rule_ids(report))
        self.assertIn("INC033", rule_ids(report))
        self.assertIn("INC034", rule_ids(report))


    def test_partition_values_as_weights_flagged_inc036_once(self):
        # Partitioned values reach set_weights while uids
        # are plain; numpy/axis/kth/kind/negated/normalized
        # partitions afterwards are the same partially
        # permuted values and add no second hit, partitioning
        # an argsort/argpartition result is still this rule
        # (the outer partial permutation), and a partition
        # or argsort on the UID side does not suppress it.
        # Partially permuted values are this rule, not
        # INC022's fully sorted values, INC035's argpartition
        # indices, or any other INC023-INC034 transform.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights):\n"
                "    vals = np.partition(scores, 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=numpy.partition(weights, kth=-2, axis=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.partition(scores, 2, axis=None, kind='stable'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.partition(-scores, 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(np.partition(scores, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.partition(np.argsort(scores), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.partition(np.argpartition(scores, 2), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.partition(uids, 2), weights=np.partition(weights, 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.argsort(uids), weights=np.partition(weights, 2))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC036"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035"):
            self.assertNotIn(rule, rule_ids(report))

    def test_partition_threshold_selection_not_flagged_inc036(self):
        # Reading a threshold from the partition and then
        # selecting both sides by the same mask is the
        # correct idiom and must not fire INC036 or
        # INC024. A non-vector or computed axis partitions
        # a multi-dimensional array, not provably the miner
        # vector; torch has no partition, the ndarray
        # method rearranges in place returning None, and a
        # call without kth is not a valid partition, so
        # none is provable; and partitioning the UID list
        # or an unknown list through a neutral variable is
        # not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values):\n"
                "    thr = np.partition(scores, -2)[-2]\n"
                "    mask = scores >= thr\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids[mask], weights=scores[mask])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.partition(scores, 2, axis=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.partition(scores, 2, axis=len(uids)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.partition(weights, 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.partition(2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.partition(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.partition(uids, 2))\n"
                "    vals = np.partition(values, 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC036", rule_ids(report))
        self.assertNotIn("INC024", rule_ids(report))

    def test_partition_for_logging_or_reassigned_not_flagged_inc036(self):
        # Partitioning only for display/a reduction,
        # reassigning plain weights, a sorted partition
        # (INC022 only), a sliced top-k values tail sent
        # as weights (INC024 only), a filtered partition
        # (INC025 only), a deduplicated partition (INC026
        # only), a merged partition (INC027 only), a
        # cumulatively summed partition (INC030 only), an
        # argsorted partition (INC033 only), an
        # argpartitioned partition (INC035 only), a
        # gradient of a partition (INC034 only), a
        # partition of a successive diff (INC032 only),
        # and the pattern in a test file: none fire
        # INC036.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, extra_scores, logger):\n"
                "    logger.info('vals %s %s', len(np.partition(scores, 2)), sum(np.partition(scores, 2)))\n"
                "    weights = np.partition(scores, 2)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(np.partition(scores, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.partition(scores, -2)[-2:])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=[w for w in np.partition(scores, 2) if w > 0])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(set(np.partition(scores, 2))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.concatenate([np.partition(scores, 2), np.partition(extra_scores, 2)]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(np.partition(scores, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(np.partition(scores, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argpartition(np.partition(scores, 2), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gradient(np.partition(scores, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.partition(np.diff(scores), 2))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, weights):\n"
                "    subtensor.set_weights(uids=uids, weights=np.partition(weights, 2))\n"
            ),
        })
        self.assertNotIn("INC036", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))
        self.assertIn("INC024", rule_ids(report))
        self.assertIn("INC025", rule_ids(report))
        self.assertIn("INC026", rule_ids(report))
        self.assertIn("INC027", rule_ids(report))
        self.assertIn("INC030", rule_ids(report))
        self.assertIn("INC032", rule_ids(report))
        self.assertIn("INC033", rule_ids(report))
        self.assertIn("INC034", rule_ids(report))
        self.assertIn("INC035", rule_ids(report))



    def test_nonzero_indices_as_weights_flagged_inc037_once(self):
        # Qualifying-miner indices reach set_weights while
        # uids are plain; numpy/nonzero[0]/argwhere/torch/
        # method/normalized forms afterwards are the same
        # indices and add no second hit, nonzero over an
        # argsort/argpartition/partition result is still
        # this rule (the outer index op), and nonzero on
        # the UID side does not suppress it. Subset indices
        # are this rule, not INC033/INC035 permutation
        # indices or any other INC022-INC036 transform.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights):\n"
                "    vals = np.flatnonzero(scores > 0)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=numpy.nonzero(scores)[0])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argwhere(scores > 0).flatten())\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.nonzero(scores).flatten())\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=(scores > 0).nonzero().squeeze(1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(np.flatnonzero(scores > 0)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.flatnonzero(np.argsort(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.flatnonzero(np.argpartition(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.flatnonzero(np.partition(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.flatnonzero(uids > 0), weights=np.flatnonzero(weights > 0))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC037"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036"):
            self.assertNotIn(rule, rule_ids(report))

    def test_nonzero_paired_selection_not_flagged_inc037(self):
        # Selecting both sides with the same indices is
        # the correct idiom and must not fire INC037 or
        # INC025. torch has no flatnonzero, an extra
        # positional argument is not a valid call, and
        # squeeze(0) on an N x 1 matrix is not the index
        # vector, so none is provable; and indexing the
        # UID list or an unknown list through a neutral
        # variable is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, values):\n"
                "    idx = np.flatnonzero(scores > 0)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids[idx], weights=scores[idx])\n"
                "    idx, = np.nonzero(scores > 0)\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.take(uids, idx), weights=np.take(scores, idx))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.flatnonzero(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.flatnonzero(scores, 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argwhere(scores > 0).squeeze(0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.flatnonzero(uids > 0))\n"
                "    vals = np.flatnonzero(values > 0)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC037", rule_ids(report))
        self.assertNotIn("INC025", rule_ids(report))

    def test_nonzero_for_logging_or_reassigned_not_flagged_inc037(self):
        # Indexing only for display/a reduction,
        # reassigning plain weights, a sorted index vector
        # (INC022 only), a sliced index vector (INC024
        # only), a filtered index vector (INC025 only), a
        # deduplicated index vector (INC026 only), a
        # merged index vector (INC027 only), a
        # cumulatively summed index vector (INC030 only),
        # an argsorted index vector (INC033 only), an
        # argpartitioned index vector (INC035 only), a
        # partitioned index vector (INC036 only), a
        # gradient of an index vector (INC034 only),
        # nonzero of a bare successive diff (INC032 only),
        # and the pattern in a test file: none fire
        # INC037.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, extra_scores, logger):\n"
                "    logger.info('idx %s %s', len(np.flatnonzero(scores > 0)), sum(np.flatnonzero(scores > 0)))\n"
                "    weights = np.flatnonzero(scores > 0)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(np.flatnonzero(scores > 0)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.flatnonzero(scores > 0)[:2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=[w for w in np.flatnonzero(scores > 0) if w > 0])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(set(np.flatnonzero(scores > 0))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.concatenate([np.flatnonzero(scores > 0), np.flatnonzero(extra_scores > 0)]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(np.flatnonzero(scores > 0)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(np.flatnonzero(scores > 0)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argpartition(np.flatnonzero(scores > 0), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.partition(np.flatnonzero(scores > 0), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gradient(np.flatnonzero(scores > 0)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.flatnonzero(np.diff(scores)))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=np.flatnonzero(scores > 0))\n"
            ),
        })
        self.assertNotIn("INC037", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))
        self.assertIn("INC024", rule_ids(report))
        self.assertIn("INC025", rule_ids(report))
        self.assertIn("INC026", rule_ids(report))
        self.assertIn("INC027", rule_ids(report))
        self.assertIn("INC030", rule_ids(report))
        self.assertIn("INC032", rule_ids(report))
        self.assertIn("INC033", rule_ids(report))
        self.assertIn("INC034", rule_ids(report))
        self.assertIn("INC035", rule_ids(report))
        self.assertIn("INC036", rule_ids(report))


    def test_bin_indices_as_weights_flagged_inc038_once(self):
        # Bin/rank indices reach set_weights while uids
        # are plain; searchsorted/bucketize/torch/method/
        # normalized forms afterwards are the same indices
        # and add no second hit, a sorted searchsorted
        # reference is by design (not INC022), binning an
        # argsort/argpartition/partition/nonzero result
        # is still this rule (the outer index op), and
        # binning on the UID side does not suppress it.
        # Tier indices are this rule, not INC033/INC035
        # permutation indices, INC037 qualifying-miner
        # positions, or any other INC022-INC036 transform.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, sorted_scores, bins, boundaries):\n"
                "    vals = np.digitize(scores, bins)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=numpy.searchsorted(sorted_scores, scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.searchsorted(np.sort(scores), scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.bucketize(scores, boundaries))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.searchsorted(sorted_scores, scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted_scores.searchsorted(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(np.digitize(scores, bins)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.digitize(np.argsort(scores), bins))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.searchsorted(sorted_scores, np.argpartition(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.bucketize(np.partition(scores, 1), boundaries))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.digitize(np.flatnonzero(scores > 0), bins))\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.digitize(uids, bins), weights=np.digitize(weights, bins))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC038"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037"):
            self.assertNotIn(rule, rule_ids(report))

    def test_bin_tier_mapping_not_flagged_inc038(self):
        # Mapping bins to tier weights is the correct
        # idiom and must not fire INC038 or INC025.
        # torch has no digitize and numpy has no
        # bucketize, an extra positional argument or a
        # missing reference is not a valid call, so none
        # is provable; and binning the UID list or an
        # unknown list through a neutral variable is not
        # this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, sorted_scores, bins, boundaries, tier_weights, values):\n"
                "    idx = np.digitize(scores, bins)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=tier_weights[idx])\n"
                "    idx = np.searchsorted(sorted_scores, scores)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.take(tier_weights, idx))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=tier_weights[np.digitize(scores, bins)])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.digitize(scores, bins))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.bucketize(scores, bins))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.digitize(scores, bins, True, 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.digitize(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.digitize(uids, bins))\n"
                "    vals = np.digitize(values, bins)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC038", rule_ids(report))
        self.assertNotIn("INC025", rule_ids(report))

    def test_bin_for_logging_or_reassigned_not_flagged_inc038(self):
        # Binning only for display/a reduction,
        # reassigning plain weights, a sorted bin vector
        # (INC022 only), a sliced bin vector (INC024
        # only), a filtered bin vector (INC025 only), a
        # deduplicated bin vector (INC026 only), a
        # merged bin vector (INC027 only), a cumulatively
        # summed bin vector (INC030 only), an argsorted
        # bin vector (INC033 only), an argpartitioned
        # bin vector (INC035 only), a partitioned bin
        # vector (INC036 only), a gradient of a bin
        # vector (INC034 only), nonzero of a bin vector
        # (INC037 only), binning a bare successive diff
        # (INC032 only), and the pattern in a test file:
        # none fire INC038.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, bins, extra_scores, logger):\n"
                "    logger.info('bins %s %s', len(np.digitize(scores, bins)), sum(np.digitize(scores, bins)))\n"
                "    weights = np.digitize(scores, bins)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(np.digitize(scores, bins)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.digitize(scores, bins)[:2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=[w for w in np.digitize(scores, bins) if w > 0])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(set(np.digitize(scores, bins))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.concatenate([np.digitize(scores, bins), np.digitize(extra_scores, bins)]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(np.digitize(scores, bins)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(np.digitize(scores, bins)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argpartition(np.digitize(scores, bins), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.partition(np.digitize(scores, bins), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gradient(np.digitize(scores, bins)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.flatnonzero(np.digitize(scores, bins)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.digitize(np.diff(scores), bins))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores, bins):\n"
                "    subtensor.set_weights(uids=uids, weights=np.digitize(scores, bins))\n"
            ),
        })
        self.assertNotIn("INC038", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))
        self.assertIn("INC024", rule_ids(report))
        self.assertIn("INC025", rule_ids(report))
        self.assertIn("INC026", rule_ids(report))
        self.assertIn("INC027", rule_ids(report))
        self.assertIn("INC030", rule_ids(report))
        self.assertIn("INC032", rule_ids(report))
        self.assertIn("INC033", rule_ids(report))
        self.assertIn("INC034", rule_ids(report))
        self.assertIn("INC035", rule_ids(report))
        self.assertIn("INC036", rule_ids(report))
        self.assertIn("INC037", rule_ids(report))


    def test_per_bin_counts_sent_as_weights_inc039(self):
        # Per-bin/per-value counts reach set_weights as
        # values: exactly one medium finding at the first
        # count, even with histogram/histc/method forms,
        # a histogram unpack, counting a digitize result,
        # counting argsort/argpartition/partition/nonzero
        # results, and counting on the UID side after it.
        # The inner index rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, bins, tiers):\n"
                "    vals = np.bincount(scores)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.histogram(scores, bins=10)[0])\n"
                "    counts, edges = np.histogram(scores, bins=10)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=counts)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.histc(scores, bins=10))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=tiers.bincount())\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(np.bincount(np.digitize(scores, bins))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.bincount(np.argsort(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.bincount(np.argpartition(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.bincount(np.partition(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.bincount(np.flatnonzero(scores > 0)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.bincount(uids), weights=np.bincount(weights))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC039"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038"):
            self.assertNotIn(rule, rule_ids(report))

    def test_weighted_bincount_aggregation_not_flagged_inc039(self):
        # Aggregating per UID with a weighted bincount is
        # the correct idiom and must not fire INC039.
        # numpy has no histc, an extra positional
        # argument or a missing source is not a valid
        # call, the histogram bin edges are not counts,
        # and counting the UID list or an unknown list
        # through a neutral variable is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, bins, values):\n"
                "    weights = np.bincount(uids, weights=scores, minlength=10)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = np.bincount(np.digitize(scores, bins), weights=scores)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    counts, edges = np.histogram(scores, bins=10)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=edges)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.histogram(scores, bins=10)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.histc(scores, bins=10))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.bincount(scores, None, 0, 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.bincount())\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.bincount(uids))\n"
                "    vals = np.bincount(values)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC039", rule_ids(report))
        self.assertNotIn("INC038", rule_ids(report))

    def test_count_for_logging_or_reassigned_not_flagged_inc039(self):
        # Counting only for display/a reduction,
        # reassigning plain weights, a sorted count
        # vector (INC022 only), a sliced count vector
        # (INC024 only), a filtered count vector
        # (INC025 only), a deduplicated count vector
        # (INC026 only), a merged count vector (INC027
        # only), a cumulatively summed count vector
        # (INC030 only), an argsorted count vector
        # (INC033 only), an argpartitioned count vector
        # (INC035 only), a partitioned count vector
        # (INC036 only), a gradient of a count vector
        # (INC034 only), nonzero of a count vector
        # (INC037 only), binning a count vector (INC038
        # only), counting a bare successive diff
        # (INC032 only), and the pattern in a test file:
        # none fire INC039.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, bins, extra_scores, logger):\n"
                "    logger.info('counts %s %s', len(np.bincount(scores)), sum(np.histogram(scores, bins=10)[0]))\n"
                "    weights = np.bincount(scores)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(np.bincount(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.bincount(scores)[:2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=[w for w in np.bincount(scores) if w > 0])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(set(np.bincount(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.concatenate([np.bincount(scores), np.bincount(extra_scores)]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(np.bincount(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(np.bincount(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argpartition(np.bincount(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.partition(np.bincount(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gradient(np.bincount(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.flatnonzero(np.bincount(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.digitize(np.bincount(scores), bins))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.bincount(np.diff(scores)))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=np.bincount(scores))\n"
            ),
        })
        self.assertNotIn("INC039", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))
        self.assertIn("INC024", rule_ids(report))
        self.assertIn("INC025", rule_ids(report))
        self.assertIn("INC026", rule_ids(report))
        self.assertIn("INC027", rule_ids(report))
        self.assertIn("INC030", rule_ids(report))
        self.assertIn("INC032", rule_ids(report))
        self.assertIn("INC033", rule_ids(report))
        self.assertIn("INC034", rule_ids(report))
        self.assertIn("INC035", rule_ids(report))
        self.assertIn("INC036", rule_ids(report))
        self.assertIn("INC037", rule_ids(report))
        self.assertIn("INC038", rule_ids(report))


    def test_convolved_scores_sent_as_weights_inc040(self):
        # A convolution/correlation of the scores reaches
        # set_weights as values: exactly one medium
        # finding at the first convolution, even with
        # kernel-first, scipy.signal, convolving a
        # digitize/argsort/argpartition/partition/
        # nonzero/count result, and convolving on the
        # UID side after it. The inner index/count rules
        # must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, bins, kernel):\n"
                "    vals = np.convolve(scores, kernel, mode='same')\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.correlate(scores, kernel, mode='valid'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.convolve(kernel, scores, mode='same'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=signal.convolve(scores, kernel))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(np.convolve(np.digitize(scores, bins), kernel)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.convolve(np.argsort(scores), kernel))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.convolve(np.argpartition(scores, 1), kernel))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.convolve(np.partition(scores, 1), kernel))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.convolve(np.flatnonzero(scores > 0), kernel))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.convolve(np.bincount(scores), kernel))\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.convolve(uids, kernel), weights=np.convolve(weights, kernel))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC040"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039"):
            self.assertNotIn(rule, rule_ids(report))

    def test_smoothing_for_logging_or_per_miner_not_flagged_inc040(self):
        # Smoothing only for logging/analysis (including
        # an argmax lag), extracting one smoothed value
        # per miner from that miner's own history, and
        # an identity kernel are the correct idioms and
        # must not fire INC040. torch.convolve and
        # scores.convolve do not exist, an extra
        # positional argument or a missing kernel is not
        # a valid call, and convolving the UID list or
        # an unknown series through a neutral variable
        # is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, kernel, values, histories, logger):\n"
                "    logger.info('smooth %s', np.convolve(scores, kernel, mode='same'))\n"
                "    lag = np.argmax(np.correlate(scores, values, mode='full'))\n"
                "    logger.info('lag %s %s', lag, len(np.convolve(scores, kernel)))\n"
                "    weights = [np.convolve(history, kernel, mode='valid')[-1] for history in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = np.convolve(scores, [1], mode='same')\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = np.correlate([1.0], scores)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.convolve(scores, kernel))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.convolve(kernel))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.convolve(scores, kernel, 'same', 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.convolve(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.convolve(uids, kernel))\n"
                "    vals = np.convolve(values, kernel)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC040", rule_ids(report))

    def test_convolution_reassigned_or_transformed_not_flagged_inc040(self):
        # Reassigning plain weights, a sorted convolved
        # vector (INC022 only), a sliced one (INC024
        # only), a filtered one (INC025 only), a
        # deduplicated one (INC026 only), a merged one
        # (INC027 only), a cumulatively summed one
        # (INC030 only), an argsorted one (INC033 only),
        # an argpartitioned one (INC035 only), a
        # partitioned one (INC036 only), a gradient of
        # one (INC034 only), nonzero of one (INC037
        # only), binning one (INC038 only), counting
        # one (INC039 only), convolving a bare
        # successive diff (INC032 only), and the pattern
        # in a test file: none fire INC040.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, bins, kernel, extra_scores, logger):\n"
                "    logger.info('smooth %s', np.convolve(scores, kernel, mode='same'))\n"
                "    weights = np.convolve(scores, kernel)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(np.convolve(scores, kernel)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.convolve(scores, kernel)[:2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=[w for w in np.convolve(scores, kernel) if w > 0])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(set(np.convolve(scores, kernel))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.concatenate([np.convolve(scores, kernel), np.convolve(extra_scores, kernel)]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(np.convolve(scores, kernel)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(np.convolve(scores, kernel)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argpartition(np.convolve(scores, kernel), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.partition(np.convolve(scores, kernel), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gradient(np.convolve(scores, kernel)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.flatnonzero(np.convolve(scores, kernel)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.digitize(np.convolve(scores, kernel), bins))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.bincount(np.convolve(scores, kernel)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.convolve(np.diff(scores), kernel))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores, kernel):\n"
                "    subtensor.set_weights(uids=uids, weights=np.convolve(scores, kernel))\n"
            ),
        })
        self.assertNotIn("INC040", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))
        self.assertIn("INC024", rule_ids(report))
        self.assertIn("INC025", rule_ids(report))
        self.assertIn("INC026", rule_ids(report))
        self.assertIn("INC027", rule_ids(report))
        self.assertIn("INC030", rule_ids(report))
        self.assertIn("INC032", rule_ids(report))
        self.assertIn("INC033", rule_ids(report))
        self.assertIn("INC034", rule_ids(report))
        self.assertIn("INC035", rule_ids(report))
        self.assertIn("INC036", rule_ids(report))
        self.assertIn("INC037", rule_ids(report))
        self.assertIn("INC038", rule_ids(report))
        self.assertIn("INC039", rule_ids(report))

    def test_interpolated_scores_sent_as_weights_inc041(self):
        # An interpolation of the scores at query
        # points reaches set_weights as values: exactly
        # one medium finding at the first interpolation,
        # even with arange/linspace query points,
        # keyword arguments, interpolating a digitize/
        # argsort/argpartition/partition/nonzero/count/
        # convolution/interpolation result, and
        # interpolating on the UID side after it. The
        # inner index/count/convolution rules must not
        # also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, grid, xp, bins, kernel):\n"
                "    vals = np.interp(grid, xp, scores)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.interp(np.arange(len(scores)), xp, scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=numpy.interp(x=np.linspace(0, 1, 10), xp=xp, fp=weights))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(np.interp(grid, xp, np.digitize(scores, bins))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.interp(grid, xp, np.argsort(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.interp(grid, xp, np.argpartition(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.interp(grid, xp, np.partition(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.interp(grid, xp, np.flatnonzero(scores > 0)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.interp(grid, xp, np.bincount(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.interp(grid, xp, np.convolve(scores, kernel)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.interp(grid, xp, uids), weights=np.interp(grid, xp, weights))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC041"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040"):
            self.assertNotIn(rule, rule_ids(report))

    def test_calibration_mapping_or_logging_not_flagged_inc041(self):
        # Mapping each miner's own score through a
        # calibration curve, looking values up at the
        # miners' own UIDs, interpolation only for
        # logging/analysis, one value per miner from
        # that miner's own history, and the identity
        # resampling are the correct idioms and must
        # not fire INC041. torch.interp and
        # scores.interp do not exist, an extra
        # positional argument or a missing fp is not a
        # valid call, and resampling an unknown series
        # through a neutral variable is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, grid, xp, values, histories, knots, curve, logger):\n"
                "    logger.info('resampled %s', np.interp(grid, xp, scores))\n"
                "    logger.info('n %s', len(np.interp(grid, xp, scores)))\n"
                "    weights = np.interp(scores, [0, 0.5, 1], [0, 0.5, 1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = np.interp(scores, knots, curve)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = np.interp(uids, xp, values)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [np.interp(1.0, xp, history) for history in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = np.interp(grid, grid, scores)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.interp(grid, xp, scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.interp(grid, xp))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.interp(grid, xp, scores, 0, 0, None, 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.interp(grid, xp))\n"
                "    vals = np.interp(grid, xp, values)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC041", rule_ids(report))

    def test_interpolation_reassigned_or_transformed_not_flagged_inc041(self):
        # Reassigning plain weights, a sorted
        # interpolated vector (INC022 only), a sliced
        # one (INC024 only), a filtered one (INC025
        # only), a deduplicated one (INC026 only), a
        # merged one (INC027 only), a cumulatively
        # summed one (INC030 only), an argsorted one
        # (INC033 only), an argpartitioned one (INC035
        # only), a partitioned one (INC036 only), a
        # gradient of one (INC034 only), nonzero of
        # one (INC037 only), binning one (INC038
        # only), counting one (INC039 only), convolving
        # one (INC040 only), interpolating a bare
        # successive diff (INC032 only), and the
        # pattern in a test file: none fire INC041.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, grid, xp, bins, kernel, extra_scores, logger):\n"
                "    logger.info('resampled %s', np.interp(grid, xp, scores))\n"
                "    weights = np.interp(grid, xp, scores)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(np.interp(grid, xp, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.interp(grid, xp, scores)[:2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=[w for w in np.interp(grid, xp, scores) if w > 0])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(set(np.interp(grid, xp, scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.concatenate([np.interp(grid, xp, scores), np.interp(grid, xp, extra_scores)]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(np.interp(grid, xp, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(np.interp(grid, xp, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argpartition(np.interp(grid, xp, scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.partition(np.interp(grid, xp, scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gradient(np.interp(grid, xp, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.flatnonzero(np.interp(grid, xp, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.digitize(np.interp(grid, xp, scores), bins))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.bincount(np.interp(grid, xp, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.convolve(np.interp(grid, xp, scores), kernel))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.interp(grid, xp, np.diff(scores)))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores, grid, xp):\n"
                "    subtensor.set_weights(uids=uids, weights=np.interp(grid, xp, scores))\n"
            ),
        })
        self.assertNotIn("INC041", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))
        self.assertIn("INC024", rule_ids(report))
        self.assertIn("INC025", rule_ids(report))
        self.assertIn("INC026", rule_ids(report))
        self.assertIn("INC027", rule_ids(report))
        self.assertIn("INC030", rule_ids(report))
        self.assertIn("INC032", rule_ids(report))
        self.assertIn("INC033", rule_ids(report))
        self.assertIn("INC034", rule_ids(report))
        self.assertIn("INC035", rule_ids(report))
        self.assertIn("INC036", rule_ids(report))
        self.assertIn("INC037", rule_ids(report))
        self.assertIn("INC038", rule_ids(report))
        self.assertIn("INC039", rule_ids(report))
        self.assertIn("INC040", rule_ids(report))

    def test_fft_magnitude_scores_sent_as_weights_inc042(self):
        # The FFT magnitude of the scores reaches
        # set_weights as values: exactly one medium
        # finding at the first FFT, even with the
        # direct/scipy/torch/keyword/axis/power/real
        # spellings, an FFT of a digitize/argsort/
        # argpartition/partition/nonzero/count/
        # convolution/interpolation result, and an
        # FFT on the UID side after it. The inner
        # index/count/convolution/interpolation
        # rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, grid, xp, bins, kernel):\n"
                "    vals = np.abs(np.fft.rfft(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.rfft(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=numpy.absolute(numpy.fft.fft(weights)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.rfft(a=scores, axis=-1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.abs(torch.fft.rfft(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.rfft(scores)) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.rfft(scores).real)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(np.abs(np.fft.rfft(np.digitize(scores, bins)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.rfft(np.argsort(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.rfft(np.argpartition(scores, 1))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.rfft(np.partition(scores, 1))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.rfft(np.flatnonzero(scores > 0))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.rfft(np.bincount(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.rfft(np.convolve(scores, kernel))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.rfft(np.interp(grid, xp, scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.abs(np.fft.rfft(uids)), weights=np.abs(np.fft.rfft(weights)))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC042"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041"):
            self.assertNotIn(rule, rule_ids(report))

    def test_fft_analysis_or_inverse_not_flagged_inc042(self):
        # An FFT only for logging/analysis (including
        # a dominant-frequency argmax and a mean
        # magnitude), one value per miner from that
        # miner's own history, a scalar bin
        # extraction, and the inverse transform back
        # to the miner domain are the correct idioms
        # and must not fire INC042. scores.rfft and
        # foo.fft.rfft do not exist, an extra
        # positional argument, a missing source, or
        # a non-miner axis is not a valid call, and
        # transforming an unknown series through a
        # neutral variable or the UID list itself is
        # not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger):\n"
                "    logger.info('spec %s', np.abs(np.fft.rfft(scores)))\n"
                "    logger.info('dom %s', np.argmax(np.abs(np.fft.rfft(scores))))\n"
                "    logger.info('mean %s', np.mean(np.abs(np.fft.rfft(scores))))\n"
                "    weights = [np.mean(np.abs(np.fft.rfft(history))) for history in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [np.abs(np.fft.rfft(history))[-1] for history in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = np.fft.irfft(np.fft.rfft(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = np.fft.irfft(np.fft.rfft(scores) * values)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    vals = np.abs(np.fft.rfft(scores))\n"
                "    weights = np.fft.irfft(vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scores.rfft()))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(foo.fft.rfft(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.rfft(scores, None, -1, None, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.rfft()))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.rfft(scores, axis=1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.rfft(uids)))\n"
                "    vals = np.abs(np.fft.rfft(values))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC042", rule_ids(report))

    def test_fft_reassigned_or_transformed_not_flagged_inc042(self):
        # Reassigning plain weights, a sorted
        # magnitude vector (INC022 only), a sliced
        # one (INC024 only), a filtered one (INC025
        # only), a deduplicated one (INC026 only), a
        # merged one (INC027 only), a cumulatively
        # summed one (INC030 only), an argsorted one
        # (INC033 only), an argpartitioned one
        # (INC035 only), a partitioned one (INC036
        # only), a gradient of one (INC034 only),
        # nonzero of one (INC037 only), binning one
        # (INC038 only), counting one (INC039 only),
        # convolving one (INC040 only), interpolating
        # one (INC041 only), an FFT of a bare
        # successive diff (INC032 only), and the
        # pattern in a test file: none fire INC042.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, grid, xp, bins, kernel, extra_scores, logger):\n"
                "    logger.info('spec %s', np.abs(np.fft.rfft(scores)))\n"
                "    weights = np.abs(np.fft.rfft(scores))\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(np.abs(np.fft.rfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.rfft(scores))[:2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=[w for w in np.abs(np.fft.rfft(scores)) if w > 0])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(set(np.abs(np.fft.rfft(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.concatenate([np.abs(np.fft.rfft(scores)), np.abs(np.fft.rfft(extra_scores))]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(np.abs(np.fft.rfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(np.abs(np.fft.rfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argpartition(np.abs(np.fft.rfft(scores)), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.partition(np.abs(np.fft.rfft(scores)), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gradient(np.abs(np.fft.rfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.flatnonzero(np.abs(np.fft.rfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.digitize(np.abs(np.fft.rfft(scores)), bins))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.bincount(np.abs(np.fft.rfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.convolve(np.abs(np.fft.rfft(scores)), kernel))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.interp(grid, xp, np.abs(np.fft.rfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.rfft(np.diff(scores))))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=np.abs(np.fft.rfft(scores)))\n"
            ),
        })
        self.assertNotIn("INC042", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))
        self.assertIn("INC024", rule_ids(report))
        self.assertIn("INC025", rule_ids(report))
        self.assertIn("INC026", rule_ids(report))
        self.assertIn("INC027", rule_ids(report))
        self.assertIn("INC030", rule_ids(report))
        self.assertIn("INC032", rule_ids(report))
        self.assertIn("INC033", rule_ids(report))
        self.assertIn("INC034", rule_ids(report))
        self.assertIn("INC035", rule_ids(report))
        self.assertIn("INC036", rule_ids(report))
        self.assertIn("INC037", rule_ids(report))
        self.assertIn("INC038", rule_ids(report))
        self.assertIn("INC039", rule_ids(report))
        self.assertIn("INC040", rule_ids(report))
        self.assertIn("INC041", rule_ids(report))


    def test_dct_coefficients_scores_sent_as_weights_inc043(self):
        # The DCT coefficients of the scores reach
        # set_weights as values: exactly one medium
        # finding at the first DCT, even with the
        # plain/bare-fft/fftpack/keyword/axis/power
        # spellings, a DCT of a digitize/argsort/
        # argpartition/partition/nonzero/count/
        # convolution/interpolation/FFT result, and
        # a DCT on the UID side after it. The inner
        # index/count/convolution/interpolation/FFT
        # rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, grid, xp, bins, kernel):\n"
                "    vals = np.abs(scipy.fft.dct(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dct(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=fft.dct(weights))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fftpack.dct(x=scores, axis=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dct(scores)) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(np.abs(scipy.fft.dct(np.digitize(scores, bins)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dct(np.argsort(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dct(np.argpartition(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dct(np.partition(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dct(np.flatnonzero(scores > 0)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dct(np.bincount(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dct(np.convolve(scores, kernel)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dct(np.interp(grid, xp, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dct(np.abs(np.fft.rfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.fft.dct(uids), weights=np.abs(scipy.fft.dct(weights)))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC043"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042"):
            self.assertNotIn(rule, rule_ids(report))

    def test_dct_analysis_or_inverse_not_flagged_inc043(self):
        # A DCT only for logging/analysis (including
        # a dominant-coefficient argmax and a mean
        # coefficient), one value per miner from
        # that miner's own history, a scalar
        # coefficient extraction, and the inverse
        # transform back to the miner domain are the
        # correct idioms and must not fire INC043.
        # scores.dct, foo.dct, np.dct, and torch.dct
        # do not exist, an extra positional argument,
        # a missing source, or a non-miner axis is
        # not a valid call, and transforming an
        # unknown series through a neutral variable
        # or the UID list itself is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger):\n"
                "    logger.info('coef %s', np.abs(scipy.fft.dct(scores)))\n"
                "    logger.info('dom %s', np.argmax(np.abs(scipy.fft.dct(scores))))\n"
                "    logger.info('mean %s', np.mean(np.abs(scipy.fft.dct(scores))))\n"
                "    weights = [np.mean(np.abs(scipy.fft.dct(history))) for history in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [np.abs(scipy.fft.dct(history))[-1] for history in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.fft.idct(scipy.fft.dct(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.fft.idct(scipy.fft.dct(scores) * values)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    vals = np.abs(scipy.fft.dct(scores))\n"
                "    weights = scipy.fft.idct(vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scores.dct()))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(foo.dct(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.dct(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dct(scores, 2, None, -1, None, False, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dct())\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dct(scores, axis=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dct(uids))\n"
                "    vals = scipy.fft.dct(values)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC043", rule_ids(report))

    def test_dct_reassigned_or_transformed_not_flagged_inc043(self):
        # Reassigning plain weights, a sorted
        # coefficient vector (INC022 only), a sliced
        # one (INC024 only), a filtered one (INC025
        # only), a deduplicated one (INC026 only), a
        # merged one (INC027 only), a cumulatively
        # summed one (INC030 only), an argsorted one
        # (INC033 only), an argpartitioned one
        # (INC035 only), a partitioned one (INC036
        # only), a gradient of one (INC034 only),
        # nonzero of one (INC037 only), binning one
        # (INC038 only), counting one (INC039 only),
        # convolving one (INC040 only), interpolating
        # one (INC041 only), an FFT magnitude of one
        # (INC042 only), a DCT of a bare successive
        # diff (INC032 only), and the pattern in a
        # test file: none fire INC043.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, grid, xp, bins, kernel, extra_scores, logger):\n"
                "    logger.info('coef %s', np.abs(scipy.fft.dct(scores)))\n"
                "    weights = np.abs(scipy.fft.dct(scores))\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(np.abs(scipy.fft.dct(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dct(scores))[:2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=[w for w in np.abs(scipy.fft.dct(scores)) if w > 0])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(set(np.abs(scipy.fft.dct(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.concatenate([np.abs(scipy.fft.dct(scores)), np.abs(scipy.fft.dct(extra_scores))]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(np.abs(scipy.fft.dct(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(np.abs(scipy.fft.dct(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argpartition(np.abs(scipy.fft.dct(scores)), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.partition(np.abs(scipy.fft.dct(scores)), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gradient(np.abs(scipy.fft.dct(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.flatnonzero(np.abs(scipy.fft.dct(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.digitize(np.abs(scipy.fft.dct(scores)), bins))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.bincount(np.abs(scipy.fft.dct(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.convolve(np.abs(scipy.fft.dct(scores)), kernel))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.interp(grid, xp, np.abs(scipy.fft.dct(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.rfft(np.abs(scipy.fft.dct(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dct(np.diff(scores))))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=np.abs(scipy.fft.dct(scores)))\n"
            ),
        })
        self.assertNotIn("INC043", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))
        self.assertIn("INC024", rule_ids(report))
        self.assertIn("INC025", rule_ids(report))
        self.assertIn("INC026", rule_ids(report))
        self.assertIn("INC027", rule_ids(report))
        self.assertIn("INC030", rule_ids(report))
        self.assertIn("INC032", rule_ids(report))
        self.assertIn("INC033", rule_ids(report))
        self.assertIn("INC034", rule_ids(report))
        self.assertIn("INC035", rule_ids(report))
        self.assertIn("INC036", rule_ids(report))
        self.assertIn("INC037", rule_ids(report))
        self.assertIn("INC038", rule_ids(report))
        self.assertIn("INC039", rule_ids(report))
        self.assertIn("INC040", rule_ids(report))
        self.assertIn("INC041", rule_ids(report))
        self.assertIn("INC042", rule_ids(report))


    def test_dst_coefficients_scores_sent_as_weights_inc044(self):
        # The DST coefficients of the scores reach
        # set_weights as values: exactly one medium
        # finding at the first DST, even with the
        # plain/bare-fft/fftpack/keyword/axis/power
        # spellings, a DST of a digitize/argsort/
        # argpartition/partition/nonzero/count/
        # convolution/interpolation/FFT/DCT result, and
        # a DST on the UID side after it. The inner
        # index/count/convolution/interpolation/FFT/DCT
        # rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, grid, xp, bins, kernel):\n"
                "    vals = np.abs(scipy.fft.dst(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dst(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=fft.dst(weights))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fftpack.dst(x=scores, axis=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dst(scores)) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(np.abs(scipy.fft.dst(np.digitize(scores, bins)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dst(np.argsort(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dst(np.argpartition(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dst(np.partition(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dst(np.flatnonzero(scores > 0)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dst(np.bincount(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dst(np.convolve(scores, kernel)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dst(np.interp(grid, xp, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dst(np.abs(np.fft.rfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dst(np.abs(scipy.fft.dct(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.fft.dst(uids), weights=np.abs(scipy.fft.dst(weights)))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC044"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042"):
            self.assertNotIn(rule, rule_ids(report))

    def test_dst_analysis_or_inverse_not_flagged_inc044(self):
        # A DST only for logging/analysis (including
        # a dominant-coefficient argmax and a mean
        # coefficient), one value per miner from
        # that miner's own history, a scalar
        # coefficient extraction, and the inverse
        # transform back to the miner domain are the
        # correct idioms and must not fire INC044.
        # scores.dst, foo.dst, np.dst, and torch.dst
        # do not exist, an extra positional argument,
        # a missing source, or a non-miner axis is
        # not a valid call, and transforming an
        # unknown series through a neutral variable
        # or the UID list itself is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger):\n"
                "    logger.info('coef %s', np.abs(scipy.fft.dst(scores)))\n"
                "    logger.info('dom %s', np.argmax(np.abs(scipy.fft.dst(scores))))\n"
                "    logger.info('mean %s', np.mean(np.abs(scipy.fft.dst(scores))))\n"
                "    weights = [np.mean(np.abs(scipy.fft.dst(history))) for history in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [np.abs(scipy.fft.dst(history))[-1] for history in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.fft.idst(scipy.fft.dst(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.fft.idst(scipy.fft.dst(scores) * values)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    vals = np.abs(scipy.fft.dst(scores))\n"
                "    weights = scipy.fft.idst(vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scores.dst()))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(foo.dst(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.dst(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(torch.dst(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dst(scores, 2, None, -1, None, False, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dst())\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dst(scores, axis=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dst(uids))\n"
                "    vals = scipy.fft.dst(values)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC044", rule_ids(report))

    def test_dst_reassigned_or_transformed_not_flagged_inc044(self):
        # Reassigning plain weights, a sorted
        # coefficient vector (INC022 only), a sliced
        # one (INC024 only), a filtered one (INC025
        # only), a deduplicated one (INC026 only), a
        # merged one (INC027 only), a cumulatively
        # summed one (INC030 only), an argsorted one
        # (INC033 only), an argpartitioned one
        # (INC035 only), a partitioned one (INC036
        # only), a gradient of one (INC034 only),
        # nonzero of one (INC037 only), binning one
        # (INC038 only), counting one (INC039 only),
        # convolving one (INC040 only), interpolating
        # one (INC041 only), an FFT magnitude of one
        # (INC042 only), a DCT magnitude of one
        # (INC043 only), a DST of a bare successive
        # diff (INC032 only), and the pattern in a
        # test file: none fire INC044.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, grid, xp, bins, kernel, extra_scores, logger):\n"
                "    logger.info('coef %s', np.abs(scipy.fft.dst(scores)))\n"
                "    weights = np.abs(scipy.fft.dst(scores))\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(np.abs(scipy.fft.dst(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dst(scores))[:2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=[w for w in np.abs(scipy.fft.dst(scores)) if w > 0])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(set(np.abs(scipy.fft.dst(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.concatenate([np.abs(scipy.fft.dst(scores)), np.abs(scipy.fft.dst(extra_scores))]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(np.abs(scipy.fft.dst(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(np.abs(scipy.fft.dst(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argpartition(np.abs(scipy.fft.dst(scores)), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.partition(np.abs(scipy.fft.dst(scores)), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gradient(np.abs(scipy.fft.dst(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.flatnonzero(np.abs(scipy.fft.dst(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.digitize(np.abs(scipy.fft.dst(scores)), bins))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.bincount(np.abs(scipy.fft.dst(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.convolve(np.abs(scipy.fft.dst(scores)), kernel))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.interp(grid, xp, np.abs(scipy.fft.dst(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.rfft(np.abs(scipy.fft.dst(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dct(np.abs(scipy.fft.dst(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dst(np.diff(scores))))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=np.abs(scipy.fft.dst(scores)))\n"
            ),
        })
        self.assertNotIn("INC044", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))
        self.assertIn("INC024", rule_ids(report))
        self.assertIn("INC025", rule_ids(report))
        self.assertIn("INC026", rule_ids(report))
        self.assertIn("INC027", rule_ids(report))
        self.assertIn("INC030", rule_ids(report))
        self.assertIn("INC032", rule_ids(report))
        self.assertIn("INC033", rule_ids(report))
        self.assertIn("INC034", rule_ids(report))
        self.assertIn("INC035", rule_ids(report))
        self.assertIn("INC036", rule_ids(report))
        self.assertIn("INC037", rule_ids(report))
        self.assertIn("INC038", rule_ids(report))
        self.assertIn("INC039", rule_ids(report))
        self.assertIn("INC040", rule_ids(report))
        self.assertIn("INC041", rule_ids(report))
        self.assertIn("INC042", rule_ids(report))
        self.assertIn("INC043", rule_ids(report))



    def test_hfft_spectrum_scores_sent_as_weights_inc045(self):
        # The HFFT Hermitian spectrum of the scores
        # reaches set_weights as values: exactly one
        # medium finding at the first HFFT, even with
        # the plain/numpy/scipy/bare-fft/keyword/axis/
        # power spellings, an HFFT of a digitize/
        # argsort/argpartition/partition/nonzero/count/
        # convolution/interpolation/FFT/DCT/DST result,
        # and an HFFT on the UID side after it. The
        # inner index/count/convolution/interpolation/
        # FFT/DCT/DST rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, grid, xp, bins, kernel):\n"
                "    vals = np.abs(np.fft.hfft(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.hfft(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=fft.hfft(weights))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.hfft(x=scores, axis=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.hfft(a=scores, axis=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.hfft(scores)) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(np.abs(np.fft.hfft(np.digitize(scores, bins)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.hfft(np.argsort(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.hfft(np.argpartition(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.hfft(np.partition(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.hfft(np.flatnonzero(scores > 0)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.hfft(np.bincount(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.hfft(np.convolve(scores, kernel)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.hfft(np.interp(grid, xp, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.hfft(np.abs(np.fft.rfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.hfft(np.abs(scipy.fft.dct(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.hfft(np.abs(scipy.fft.dst(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.fft.hfft(uids), weights=np.abs(np.fft.hfft(weights)))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC045"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044"):
            self.assertNotIn(rule, rule_ids(report))

    def test_hfft_analysis_or_inverse_not_flagged_inc045(self):
        # An HFFT only for logging/analysis (including
        # a dominant-entry argmax and a mean entry),
        # one value per miner from that miner's own
        # history, a scalar entry extraction, and the
        # inverse transform back to the miner domain
        # are the correct idioms and must not fire
        # INC045. scores.hfft, foo.hfft, np.hfft, and
        # torch.fft.hfft do not exist, an extra
        # positional argument, a missing source, or a
        # non-miner axis is not a valid call, and
        # transforming an unknown series through a
        # neutral variable or the UID list itself is
        # not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger):\n"
                "    logger.info('spec %s', np.abs(np.fft.hfft(scores)))\n"
                "    logger.info('dom %s', np.argmax(np.abs(np.fft.hfft(scores))))\n"
                "    logger.info('mean %s', np.mean(np.abs(np.fft.hfft(scores))))\n"
                "    weights = [np.mean(np.abs(np.fft.hfft(history))) for history in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [np.abs(np.fft.hfft(history))[-1] for history in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = np.fft.ihfft(np.fft.hfft(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = np.fft.ihfft(np.fft.hfft(scores) * values)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    vals = np.abs(np.fft.hfft(scores))\n"
                "    weights = np.fft.ihfft(vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scores.hfft()))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(foo.hfft(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.hfft(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(torch.fft.hfft(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.hfft(scores, None, -1, None, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.hfft(scores, None, -1, None, False, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.hfft())\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.hfft(scores, axis=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.hfft(uids))\n"
                "    vals = np.fft.hfft(values)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC045", rule_ids(report))

    def test_hfft_reassigned_or_transformed_not_flagged_inc045(self):
        # Reassigning plain weights, a sorted spectrum
        # vector (INC022 only), a sliced one (INC024
        # only), a filtered one (INC025 only), a
        # deduplicated one (INC026 only), a merged one
        # (INC027 only), a cumulatively summed one
        # (INC030 only), an argsorted one (INC033
        # only), an argpartitioned one (INC035 only),
        # a partitioned one (INC036 only), a gradient
        # of one (INC034 only), nonzero of one
        # (INC037 only), binning one (INC038 only),
        # counting one (INC039 only), convolving one
        # (INC040 only), interpolating one (INC041
        # only), an FFT magnitude of one (INC042
        # only), a DCT magnitude of one (INC043 only),
        # a DST magnitude of one (INC044 only), an
        # HFFT of a bare successive diff (INC032
        # only), and the pattern in a test file: none
        # fire INC045.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, grid, xp, bins, kernel, extra_scores, logger):\n"
                "    logger.info('spec %s', np.abs(np.fft.hfft(scores)))\n"
                "    weights = np.abs(np.fft.hfft(scores))\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(np.abs(np.fft.hfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.hfft(scores))[:2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=[w for w in np.abs(np.fft.hfft(scores)) if w > 0])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(set(np.abs(np.fft.hfft(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.concatenate([np.abs(np.fft.hfft(scores)), np.abs(np.fft.hfft(extra_scores))]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(np.abs(np.fft.hfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(np.abs(np.fft.hfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argpartition(np.abs(np.fft.hfft(scores)), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.partition(np.abs(np.fft.hfft(scores)), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gradient(np.abs(np.fft.hfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.flatnonzero(np.abs(np.fft.hfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.digitize(np.abs(np.fft.hfft(scores)), bins))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.bincount(np.abs(np.fft.hfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.convolve(np.abs(np.fft.hfft(scores)), kernel))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.interp(grid, xp, np.abs(np.fft.hfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.rfft(np.abs(np.fft.hfft(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dct(np.abs(np.fft.hfft(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dst(np.abs(np.fft.hfft(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.hfft(np.diff(scores))))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=np.abs(np.fft.hfft(scores)))\n"
            ),
        })
        self.assertNotIn("INC045", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))
        self.assertIn("INC024", rule_ids(report))
        self.assertIn("INC025", rule_ids(report))
        self.assertIn("INC026", rule_ids(report))
        self.assertIn("INC027", rule_ids(report))
        self.assertIn("INC030", rule_ids(report))
        self.assertIn("INC032", rule_ids(report))
        self.assertIn("INC033", rule_ids(report))
        self.assertIn("INC034", rule_ids(report))
        self.assertIn("INC035", rule_ids(report))
        self.assertIn("INC036", rule_ids(report))
        self.assertIn("INC037", rule_ids(report))
        self.assertIn("INC038", rule_ids(report))
        self.assertIn("INC039", rule_ids(report))
        self.assertIn("INC040", rule_ids(report))
        self.assertIn("INC041", rule_ids(report))
        self.assertIn("INC042", rule_ids(report))
        self.assertIn("INC043", rule_ids(report))
        self.assertIn("INC044", rule_ids(report))

    def test_dctn_coefficient_scores_sent_as_weights_inc046(self):
        # The n-dimensional DCT/DST coefficients of
        # the scores reach set_weights as values:
        # exactly one medium finding at the first
        # DCTN/DSTN, even with the plain/scipy/bare-fft/
        # fftpack/keyword/axes/power spellings, a
        # DCTN of a digitize/argsort/argpartition/
        # partition/nonzero/count/convolution/
        # interpolation/FFT/DCT/DST/HFFT result, and a
        # DCTN on the UID side after it. The inner
        # index/count/convolution/interpolation/
        # transform rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, grid, xp, bins, kernel):\n"
                "    vals = np.abs(scipy.fft.dctn(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dstn(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=fft.dctn(weights))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fftpack.dstn(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dctn(x=scores, axes=(0,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dstn(scores, 2, None, (-1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dctn(scores)) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(np.abs(scipy.fft.dctn(np.digitize(scores, bins)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dctn(np.argsort(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dctn(np.argpartition(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dctn(np.partition(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dctn(np.flatnonzero(scores > 0)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dctn(np.bincount(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dctn(np.convolve(scores, kernel)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dctn(np.interp(grid, xp, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dctn(np.abs(np.fft.rfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dctn(np.abs(scipy.fft.dct(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dctn(np.abs(scipy.fft.dst(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dctn(np.abs(np.fft.hfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.fft.dctn(uids), weights=np.abs(scipy.fft.dctn(weights)))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC046"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045"):
            self.assertNotIn(rule, rule_ids(report))

    def test_dctn_analysis_or_inverse_not_flagged_inc046(self):
        # A DCTN/DSTN only for logging/analysis
        # (including a dominant-entry argmax and a
        # mean entry), one value per miner from that
        # miner's own history, a scalar entry
        # extraction, and the inverse transform
        # (idctn/idstn) back to the miner domain are
        # the correct idioms and must not fire
        # INC046. scores.dctn, foo.dctn, np.fft.dctn,
        # and torch.fft.dctn do not exist, an extra
        # positional argument, a missing source, an
        # axis= keyword, or non-miner axes is not a
        # valid call, and transforming an unknown
        # series through a neutral variable or the
        # UID list itself is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger):\n"
                "    logger.info('coef %s', np.abs(scipy.fft.dctn(scores)))\n"
                "    logger.info('dom %s', np.argmax(np.abs(scipy.fft.dctn(scores))))\n"
                "    logger.info('mean %s', np.mean(np.abs(scipy.fft.dstn(scores))))\n"
                "    weights = [np.mean(np.abs(scipy.fft.dctn(history))) for history in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [np.abs(scipy.fft.dstn(history))[-1] for history in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.fft.idctn(scipy.fft.dctn(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.fft.idstn(scipy.fft.dstn(scores) * values)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    vals = np.abs(scipy.fft.dctn(scores))\n"
                "    weights = scipy.fft.idctn(vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scores.dctn()))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(foo.dctn(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.dctn(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(torch.fft.dctn(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dctn(scores, 2, None, None, None, False, None, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fftpack.dctn(scores, 2, None, None, None, False, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dctn())\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dctn(scores, axes=(1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dctn(scores, axis=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.dctn(uids))\n"
                "    vals = scipy.fft.dctn(values)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC046", rule_ids(report))

    def test_dctn_reassigned_or_transformed_not_flagged_inc046(self):
        # Reassigning plain weights, a sorted
        # coefficient vector (INC022 only), a sliced
        # one (INC024 only), a filtered one (INC025
        # only), a deduplicated one (INC026 only), a
        # merged one (INC027 only), a cumulatively
        # summed one (INC030 only), an argsorted one
        # (INC033 only), an argpartitioned one
        # (INC035 only), a partitioned one (INC036
        # only), a gradient of one (INC034 only),
        # nonzero of one (INC037 only), binning one
        # (INC038 only), counting one (INC039 only),
        # convolving one (INC040 only), interpolating
        # one (INC041 only), an FFT magnitude of one
        # (INC042 only), a DCT magnitude of one
        # (INC043 only), a DST magnitude of one
        # (INC044 only), an HFFT magnitude of one
        # (INC045 only), a DCTN of a bare successive
        # diff (INC032 only), and the pattern in a
        # test file: none fire INC046.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, grid, xp, bins, kernel, extra_scores, logger):\n"
                "    logger.info('coef %s', np.abs(scipy.fft.dctn(scores)))\n"
                "    weights = np.abs(scipy.fft.dctn(scores))\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(np.abs(scipy.fft.dctn(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dctn(scores))[:2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=[w for w in np.abs(scipy.fft.dctn(scores)) if w > 0])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(set(np.abs(scipy.fft.dctn(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.concatenate([np.abs(scipy.fft.dctn(scores)), np.abs(scipy.fft.dctn(extra_scores))]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(np.abs(scipy.fft.dctn(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(np.abs(scipy.fft.dctn(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argpartition(np.abs(scipy.fft.dctn(scores)), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.partition(np.abs(scipy.fft.dctn(scores)), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gradient(np.abs(scipy.fft.dctn(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.flatnonzero(np.abs(scipy.fft.dctn(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.digitize(np.abs(scipy.fft.dctn(scores)), bins))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.bincount(np.abs(scipy.fft.dctn(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.convolve(np.abs(scipy.fft.dctn(scores)), kernel))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.interp(grid, xp, np.abs(scipy.fft.dctn(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.rfft(np.abs(scipy.fft.dctn(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dct(np.abs(scipy.fft.dctn(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dst(np.abs(scipy.fft.dctn(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.hfft(np.abs(scipy.fft.dctn(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dctn(np.diff(scores))))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=np.abs(scipy.fft.dctn(scores)))\n"
            ),
        })
        self.assertNotIn("INC046", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))
        self.assertIn("INC024", rule_ids(report))
        self.assertIn("INC025", rule_ids(report))
        self.assertIn("INC026", rule_ids(report))
        self.assertIn("INC027", rule_ids(report))
        self.assertIn("INC030", rule_ids(report))
        self.assertIn("INC032", rule_ids(report))
        self.assertIn("INC033", rule_ids(report))
        self.assertIn("INC034", rule_ids(report))
        self.assertIn("INC035", rule_ids(report))
        self.assertIn("INC036", rule_ids(report))
        self.assertIn("INC037", rule_ids(report))
        self.assertIn("INC038", rule_ids(report))
        self.assertIn("INC039", rule_ids(report))
        self.assertIn("INC040", rule_ids(report))
        self.assertIn("INC041", rule_ids(report))
        self.assertIn("INC042", rule_ids(report))
        self.assertIn("INC043", rule_ids(report))
        self.assertIn("INC044", rule_ids(report))
        self.assertIn("INC045", rule_ids(report))

    def test_fft2_weights_flagged_inc047(self):
        # The two-dimensional FFT of the scores
        # themselves sent as weights: exactly one
        # medium INC047 at the first FFT2 line, across
        # numpy/scipy/torch/bare-fft/keyword/axes/
        # power/real/fftshift spellings, an FFT2 of a
        # digitize/argsort/argpartition/partition/
        # nonzero/count/convolution/interpolation/
        # FFT/DCT/DST/HFFT/DCTN result, and an FFT2 on
        # the UID side after it. The inner index/
        # count/convolution/interpolation/transform
        # rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, grid, xp, bins, kernel):\n"
                "    vals = np.abs(np.fft.fft2(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.rfft2(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.fft2(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.abs(torch.fft.rfft2(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=fft.fft2(weights))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fft2(a=scores, axes=(-2, -1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.rfft2(x=scores, axes=(0,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.fft.fft2(input=scores, dim=(0, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.fft2(scores)) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fft2(scores).real)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.fftshift(np.fft.fft2(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(np.abs(np.fft.fft2(np.digitize(scores, bins)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fft2(np.argsort(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fft2(np.argpartition(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fft2(np.partition(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fft2(np.flatnonzero(scores > 0)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fft2(np.bincount(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fft2(np.convolve(scores, kernel)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fft2(np.interp(grid, xp, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fft2(np.abs(np.fft.rfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fft2(np.abs(scipy.fft.dct(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fft2(np.abs(scipy.fft.dst(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fft2(np.abs(np.fft.hfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fft2(np.abs(scipy.fft.dctn(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.fft.fft2(uids), weights=np.abs(np.fft.fft2(weights)))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC047"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046"):
            self.assertNotIn(rule, rule_ids(report))

    def test_fft2_analysis_or_inverse_not_flagged_inc047(self):
        # An FFT2/RFFT2 only for logging/analysis
        # (including a dominant-entry argmax and a
        # mean entry), one value per miner from that
        # miner's own history, a scalar entry
        # extraction, and the inverse transform
        # (ifft2/irfft2) back to the miner domain are
        # the correct idioms and must not fire
        # INC047. scores.fft2, foo.fft2, and
        # scipy.fftpack.fft2 do not exist, an extra
        # positional argument, a missing source, an
        # axis= keyword, dim=/axes= on the wrong API,
        # or non-miner axes is not a valid call, and
        # transforming an unknown series through a
        # neutral variable or the UID list itself is
        # not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger):\n"
                "    logger.info('coef %s', np.abs(np.fft.fft2(scores)))\n"
                "    logger.info('dom %s', np.argmax(np.abs(np.fft.fft2(scores))))\n"
                "    logger.info('mean %s', np.mean(np.abs(np.fft.rfft2(scores))))\n"
                "    weights = [np.mean(np.abs(np.fft.fft2(history))) for history in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [np.abs(np.fft.rfft2(history))[-1] for history in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = np.fft.ifft2(np.fft.fft2(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = np.fft.irfft2(np.fft.rfft2(scores) * values)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    vals = np.abs(np.fft.fft2(scores))\n"
                "    weights = np.fft.ifft2(vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scores.fft2()))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(foo.fft2(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fftpack.fft2(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fft2(scores, None, None, None, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.fft2(scores, None, None, None, False, None, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fft2())\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fft2(scores, axes=(1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fft2(scores, axes=(1, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fft2(scores, axis=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fft2(scores, dim=(0, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.fft.fft2(scores, axes=(0, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fft2(uids))\n"
                "    vals = np.fft.fft2(values)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC047", rule_ids(report))

    def test_fft2_reassigned_or_transformed_not_flagged_inc047(self):
        # Reassigning plain weights, a sorted
        # coefficient vector (INC022 only), a sliced
        # one (INC024 only), a filtered one (INC025
        # only), a deduplicated one (INC026 only), a
        # merged one (INC027 only), a cumulatively
        # summed one (INC030 only), an argsorted one
        # (INC033 only), an argpartitioned one
        # (INC035 only), a partitioned one (INC036
        # only), a gradient of one (INC034 only),
        # nonzero of one (INC037 only), binning one
        # (INC038 only), counting one (INC039 only),
        # convolving one (INC040 only), interpolating
        # one (INC041 only), an FFT magnitude of one
        # (INC042 only), a DCT magnitude of one
        # (INC043 only), a DST magnitude of one
        # (INC044 only), an HFFT magnitude of one
        # (INC045 only), a DCTN magnitude of one
        # (INC046 only), an FFT2 of a bare successive
        # diff (INC032 only), and the pattern in a
        # test file: none fire INC047.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, grid, xp, bins, kernel, extra_scores, logger):\n"
                "    logger.info('coef %s', np.abs(np.fft.fft2(scores)))\n"
                "    weights = np.abs(np.fft.fft2(scores))\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(np.abs(np.fft.fft2(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.fft2(scores))[:2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=[w for w in np.abs(np.fft.fft2(scores)) if w > 0])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(set(np.abs(np.fft.fft2(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.concatenate([np.abs(np.fft.fft2(scores)), np.abs(np.fft.fft2(extra_scores))]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(np.abs(np.fft.fft2(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(np.abs(np.fft.fft2(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argpartition(np.abs(np.fft.fft2(scores)), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.partition(np.abs(np.fft.fft2(scores)), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gradient(np.abs(np.fft.fft2(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.flatnonzero(np.abs(np.fft.fft2(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.digitize(np.abs(np.fft.fft2(scores)), bins))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.bincount(np.abs(np.fft.fft2(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.convolve(np.abs(np.fft.fft2(scores)), kernel))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.interp(grid, xp, np.abs(np.fft.fft2(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.rfft(np.abs(np.fft.fft2(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dct(np.abs(np.fft.fft2(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dst(np.abs(np.fft.fft2(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.hfft(np.abs(np.fft.fft2(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dctn(np.abs(np.fft.fft2(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.fft2(np.diff(scores))))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=np.abs(np.fft.fft2(scores)))\n"
            ),
        })
        self.assertNotIn("INC047", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))
        self.assertIn("INC024", rule_ids(report))
        self.assertIn("INC025", rule_ids(report))
        self.assertIn("INC026", rule_ids(report))
        self.assertIn("INC027", rule_ids(report))
        self.assertIn("INC030", rule_ids(report))
        self.assertIn("INC032", rule_ids(report))
        self.assertIn("INC033", rule_ids(report))
        self.assertIn("INC034", rule_ids(report))
        self.assertIn("INC035", rule_ids(report))
        self.assertIn("INC036", rule_ids(report))
        self.assertIn("INC037", rule_ids(report))
        self.assertIn("INC038", rule_ids(report))
        self.assertIn("INC039", rule_ids(report))
        self.assertIn("INC040", rule_ids(report))
        self.assertIn("INC041", rule_ids(report))
        self.assertIn("INC042", rule_ids(report))
        self.assertIn("INC043", rule_ids(report))
        self.assertIn("INC044", rule_ids(report))
        self.assertIn("INC045", rule_ids(report))
        self.assertIn("INC046", rule_ids(report))

    def test_fftn_weights_flagged_inc047(self):
        # The n-dimensional FFT of the scores
        # themselves sent as weights: exactly one
        # medium INC048 at the first FFTN line, across
        # numpy/scipy/torch/bare-fft/keyword/axes/
        # power/real/fftshift spellings, an FFTN of a
        # digitize/argsort/argpartition/partition/
        # nonzero/count/convolution/interpolation/
        # FFT/DCT/DST/HFFT/DCTN/FFT2 result, an
        # axes=(0, 1, 2) spelling, and an FFTN on
        # the UID side after it. The inner index/
        # count/convolution/interpolation/transform
        # rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, grid, xp, bins, kernel):\n"
                "    vals = np.abs(np.fft.fftn(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.rfftn(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.fftn(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.abs(torch.fft.rfftn(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=fft.fftn(weights))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fftn(a=scores, axes=(-2, -1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.rfftn(x=scores, axes=(0,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.fft.fftn(input=scores, dim=(0, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.fftn(scores)) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fftn(scores).real)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.fftshift(np.fft.fftn(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(np.abs(np.fft.fftn(np.digitize(scores, bins)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fftn(np.argsort(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fftn(np.argpartition(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fftn(np.partition(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fftn(np.flatnonzero(scores > 0)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fftn(np.bincount(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fftn(np.convolve(scores, kernel)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fftn(np.interp(grid, xp, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fftn(np.abs(np.fft.rfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fftn(np.abs(scipy.fft.dct(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fftn(np.abs(scipy.fft.dst(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fftn(np.abs(np.fft.hfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fftn(np.abs(scipy.fft.dctn(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fftn(np.abs(np.fft.fft2(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fftn(a=scores, axes=(0, 1, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=np.fft.fftn(uids), weights=np.abs(np.fft.fftn(weights)))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC048"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047"):
            self.assertNotIn(rule, rule_ids(report))

    def test_fftn_analysis_or_inverse_not_flagged_inc047(self):
        # An FFTN/RFFTN only for logging/analysis
        # (including a dominant-entry argmax and a
        # mean entry), one value per miner from that
        # miner's own history, a scalar entry
        # extraction, and the inverse transform
        # (ifftn/irfftn) back to the miner domain are
        # the correct idioms and must not fire
        # INC048. scores.fftn, foo.fftn, and
        # scipy.fftpack.fftn do not exist, an extra
        # positional argument, a missing source, an
        # axis= keyword, dim=/axes= on the wrong API,
        # or non-miner axes is not a valid call, and
        # transforming an unknown series through a
        # neutral variable or the UID list itself is
        # not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger):\n"
                "    logger.info('coef %s', np.abs(np.fft.fftn(scores)))\n"
                "    logger.info('dom %s', np.argmax(np.abs(np.fft.fftn(scores))))\n"
                "    logger.info('mean %s', np.mean(np.abs(np.fft.rfftn(scores))))\n"
                "    weights = [np.mean(np.abs(np.fft.fftn(history))) for history in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [np.abs(np.fft.rfftn(history))[-1] for history in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = np.fft.ifftn(np.fft.fftn(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = np.fft.irfftn(np.fft.rfftn(scores) * values)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    vals = np.abs(np.fft.fftn(scores))\n"
                "    weights = np.fft.ifftn(vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scores.fftn()))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(foo.fftn(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fftpack.fftn(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fftn(scores, None, None, None, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.fftn(scores, None, None, None, False, None, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fftn())\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fftn(scores, axes=(1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fftn(scores, axes=(1, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fftn(scores, axis=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fftn(scores, dim=(0, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.fft.fftn(scores, axes=(0, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.fft.fftn(uids))\n"
                "    vals = np.fft.fftn(values)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC048", rule_ids(report))

    def test_fftn_reassigned_or_transformed_not_flagged_inc047(self):
        # Reassigning plain weights, a sorted
        # coefficient vector (INC022 only), a sliced
        # one (INC024 only), a filtered one (INC025
        # only), a deduplicated one (INC026 only), a
        # merged one (INC027 only), a cumulatively
        # summed one (INC030 only), an argsorted one
        # (INC033 only), an argpartitioned one
        # (INC035 only), a partitioned one (INC036
        # only), a gradient of one (INC034 only),
        # nonzero of one (INC037 only), binning one
        # (INC038 only), counting one (INC039 only),
        # convolving one (INC040 only), interpolating
        # one (INC041 only), an FFT magnitude of one
        # (INC042 only), a DCT magnitude of one
        # (INC043 only), a DST magnitude of one
        # (INC044 only), an HFFT magnitude of one
        # (INC045 only), a DCTN magnitude of one
        # (INC046 only), an FFTN of a bare successive
        # diff (INC032 only), and the pattern in a
        # test file: none fire INC048.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, grid, xp, bins, kernel, extra_scores, logger):\n"
                "    logger.info('coef %s', np.abs(np.fft.fftn(scores)))\n"
                "    weights = np.abs(np.fft.fftn(scores))\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(np.abs(np.fft.fftn(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.fftn(scores))[:2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=[w for w in np.abs(np.fft.fftn(scores)) if w > 0])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(set(np.abs(np.fft.fftn(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.concatenate([np.abs(np.fft.fftn(scores)), np.abs(np.fft.fftn(extra_scores))]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(np.abs(np.fft.fftn(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(np.abs(np.fft.fftn(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argpartition(np.abs(np.fft.fftn(scores)), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.partition(np.abs(np.fft.fftn(scores)), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gradient(np.abs(np.fft.fftn(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.flatnonzero(np.abs(np.fft.fftn(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.digitize(np.abs(np.fft.fftn(scores)), bins))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.bincount(np.abs(np.fft.fftn(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.convolve(np.abs(np.fft.fftn(scores)), kernel))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.interp(grid, xp, np.abs(np.fft.fftn(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.rfft(np.abs(np.fft.fftn(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dct(np.abs(np.fft.fftn(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dst(np.abs(np.fft.fftn(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.hfft(np.abs(np.fft.fftn(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dctn(np.abs(np.fft.fftn(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.fft2(np.abs(np.fft.fftn(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.fftn(np.diff(scores))))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=np.abs(np.fft.fftn(scores)))\n"
            ),
        })
        self.assertNotIn("INC048", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))
        self.assertIn("INC024", rule_ids(report))
        self.assertIn("INC025", rule_ids(report))
        self.assertIn("INC026", rule_ids(report))
        self.assertIn("INC027", rule_ids(report))
        self.assertIn("INC030", rule_ids(report))
        self.assertIn("INC032", rule_ids(report))
        self.assertIn("INC033", rule_ids(report))
        self.assertIn("INC034", rule_ids(report))
        self.assertIn("INC035", rule_ids(report))
        self.assertIn("INC036", rule_ids(report))
        self.assertIn("INC037", rule_ids(report))
        self.assertIn("INC038", rule_ids(report))
        self.assertIn("INC039", rule_ids(report))
        self.assertIn("INC040", rule_ids(report))
        self.assertIn("INC041", rule_ids(report))
        self.assertIn("INC042", rule_ids(report))
        self.assertIn("INC043", rule_ids(report))
        self.assertIn("INC044", rule_ids(report))
        self.assertIn("INC045", rule_ids(report))
        self.assertIn("INC046", rule_ids(report))
        self.assertIn("INC047", rule_ids(report))

    def test_hilbert_weights_flagged_inc049(self):
        # The Hilbert analytic signal of the scores
        # themselves sent as weights: exactly one
        # medium INC049 at the first Hilbert line,
        # across scipy.signal/signal/hilbert2/keyword/
        # axis/imag/angle/hypot/power spellings, a
        # Hilbert transform of a digitize/argsort/
        # argpartition/partition/nonzero/count/
        # convolution/interpolation/FFT/DCT/DST/HFFT/
        # DCTN/FFT2/FFTN result, and a Hilbert
        # transform on the UID side after it. The
        # inner index/count/convolution/interpolation/
        # transform rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, grid, xp, bins, kernel):\n"
                "    vals = np.abs(scipy.signal.hilbert(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.hilbert(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(signal.hilbert(weights)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert2(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.hilbert(x=scores, axis=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.hilbert(scores, None, 0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.hilbert2(scores, N=8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.hilbert(scores).imag)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.angle(scipy.signal.hilbert(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scores)) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(np.abs(scipy.signal.hilbert(np.digitize(scores, bins)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.hilbert(np.argsort(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.hilbert(np.argpartition(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.hilbert(np.partition(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.hilbert(np.flatnonzero(scores > 0)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.hilbert(np.bincount(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.hilbert(np.convolve(scores, kernel)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.hilbert(np.interp(grid, xp, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.hilbert(np.abs(np.fft.rfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.hilbert(np.abs(scipy.fft.dct(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.hilbert(np.abs(scipy.fft.dst(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.hilbert(np.abs(np.fft.hfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.hilbert(np.abs(scipy.fft.dctn(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.hilbert(np.abs(np.fft.fft2(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.hilbert(np.abs(np.fft.fftn(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.signal.hilbert(uids), weights=np.abs(scipy.signal.hilbert(weights)))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC049"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048"):
            self.assertNotIn(rule, rule_ids(report))

    def test_hilbert_analysis_or_real_not_flagged_inc049(self):
        # A Hilbert transform only for logging/analysis
        # (including a dominant-entry argmax and a
        # mean entry), one value per miner from that
        # miner's own history, a scalar entry
        # extraction, and the real component (the
        # original signal itself, directly or through
        # a variable) are the correct idioms and must
        # not fire INC049. scores.hilbert, foo.hilbert,
        # np.hilbert, torch.hilbert, scipy.fft.hilbert,
        # and a bare hilbert do not prove the API, an
        # extra positional argument, an axis= keyword
        # on hilbert2, a non-miner axis, an unknown
        # keyword, or a missing source is not a valid
        # call, and transforming an unknown series
        # through a neutral variable or the UID list
        # itself is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger):\n"
                "    logger.info('env %s', np.abs(scipy.signal.hilbert(scores)))\n"
                "    logger.info('dom %s', np.argmax(np.abs(scipy.signal.hilbert(scores))))\n"
                "    logger.info('mean %s', np.mean(np.abs(scipy.signal.hilbert(scores))))\n"
                "    weights = [np.mean(np.abs(scipy.signal.hilbert(history))) for history in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [np.abs(scipy.signal.hilbert(history))[-1] for history in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.signal.hilbert(scores).real\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.real(scipy.signal.hilbert(scores)))\n"
                "    vals = scipy.signal.hilbert(scores)\n"
                "    weights = vals.real\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = np.real(vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scores.hilbert()))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(foo.hilbert(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.hilbert(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(torch.hilbert(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.hilbert(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(hilbert(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.hilbert(scores, None, -1, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.hilbert2(scores, None, -1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.hilbert2(scores, axis=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.hilbert(scores, axis=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.hilbert(scores, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.hilbert())\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.hilbert(uids))\n"
                "    vals = scipy.signal.hilbert(values)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC049", rule_ids(report))

    def test_hilbert_reassigned_or_transformed_not_flagged_inc049(self):
        # Reassigning plain weights, a sorted envelope
        # (INC022 only), a sliced one (INC024 only), a
        # filtered one (INC025 only), a deduplicated
        # one (INC026 only), a merged one (INC027
        # only), a cumulatively summed one (INC030
        # only), an argsorted one (INC033 only), an
        # argpartitioned one (INC035 only), a
        # partitioned one (INC036 only), a gradient of
        # one (INC034 only), nonzero of one (INC037
        # only), binning one (INC038 only), counting
        # one (INC039 only), convolving one (INC040
        # only), interpolating one (INC041 only), an
        # FFT magnitude of one (INC042 only), a DCT
        # magnitude of one (INC043 only), a DST
        # magnitude of one (INC044 only), an HFFT
        # magnitude of one (INC045 only), a DCTN
        # magnitude of one (INC046 only), an FFT2
        # magnitude of one (INC047 only), an FFTN
        # magnitude of one (INC048 only), a Hilbert
        # transform of a bare successive diff (INC032
        # only), and the pattern in a test file: none
        # fire INC049.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, grid, xp, bins, kernel, extra_scores, logger):\n"
                "    logger.info('env %s', np.abs(scipy.signal.hilbert(scores)))\n"
                "    weights = np.abs(scipy.signal.hilbert(scores))\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(np.abs(scipy.signal.hilbert(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scores))[:2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=[w for w in np.abs(scipy.signal.hilbert(scores)) if w > 0])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(set(np.abs(scipy.signal.hilbert(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.concatenate([np.abs(scipy.signal.hilbert(scores)), np.abs(scipy.signal.hilbert(extra_scores))]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(np.abs(scipy.signal.hilbert(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(np.abs(scipy.signal.hilbert(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argpartition(np.abs(scipy.signal.hilbert(scores)), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.partition(np.abs(scipy.signal.hilbert(scores)), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gradient(np.abs(scipy.signal.hilbert(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.flatnonzero(np.abs(scipy.signal.hilbert(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.digitize(np.abs(scipy.signal.hilbert(scores)), bins))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.bincount(np.abs(scipy.signal.hilbert(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.convolve(np.abs(scipy.signal.hilbert(scores)), kernel))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.interp(grid, xp, np.abs(scipy.signal.hilbert(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.rfft(np.abs(scipy.signal.hilbert(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dct(np.abs(scipy.signal.hilbert(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dst(np.abs(scipy.signal.hilbert(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.hfft(np.abs(scipy.signal.hilbert(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dctn(np.abs(scipy.signal.hilbert(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.fft2(np.abs(scipy.signal.hilbert(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.fftn(np.abs(scipy.signal.hilbert(scores)))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(np.diff(scores))))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=np.abs(scipy.signal.hilbert(scores)))\n"
            ),
        })
        self.assertNotIn("INC049", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))
        self.assertIn("INC024", rule_ids(report))
        self.assertIn("INC025", rule_ids(report))
        self.assertIn("INC026", rule_ids(report))
        self.assertIn("INC027", rule_ids(report))
        self.assertIn("INC030", rule_ids(report))
        self.assertIn("INC032", rule_ids(report))
        self.assertIn("INC033", rule_ids(report))
        self.assertIn("INC034", rule_ids(report))
        self.assertIn("INC035", rule_ids(report))
        self.assertIn("INC036", rule_ids(report))
        self.assertIn("INC037", rule_ids(report))
        self.assertIn("INC038", rule_ids(report))
        self.assertIn("INC039", rule_ids(report))
        self.assertIn("INC040", rule_ids(report))
        self.assertIn("INC041", rule_ids(report))
        self.assertIn("INC042", rule_ids(report))
        self.assertIn("INC043", rule_ids(report))
        self.assertIn("INC044", rule_ids(report))
        self.assertIn("INC045", rule_ids(report))
        self.assertIn("INC046", rule_ids(report))
        self.assertIn("INC047", rule_ids(report))
        self.assertIn("INC048", rule_ids(report))



    def test_psd_weights_flagged_inc050(self):
        # The Welch/periodogram power spectral density
        # of the scores themselves sent as weights:
        # exactly one medium INC050 at the first PSD
        # line, across scipy.signal/signal/welch/
        # periodogram/[1]/[-1]/keyword/axis/sqrt/power,
        # unpacked (freqs, Pxx) and tuple-variable
        # forms, a PSD of a digitize/argsort/
        # argpartition/partition/nonzero/count/
        # convolution/interpolation/FFT/DCT/DST/HFFT/
        # DCTN/FFT2/FFTN/Hilbert result, and a PSD on
        # the UID side after it. The inner index/count/
        # convolution/interpolation/transform rules
        # must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, grid, xp, bins, kernel):\n"
                "    vals = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=signal.periodogram(weights)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scores)[-1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(x=scores, fs=2.0, axis=-1)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.periodogram(scores, 1.0, 'boxcar', None, 'constant', True, 'density', 0)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(scipy.signal.welch(scores)[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scores)[1] ** 2)\n"
                "    freqs, psd = scipy.signal.welch(scores)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=psd)\n"
                "    result = scipy.signal.periodogram(scores)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=result[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.signal.welch(np.digitize(scores, bins))[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(np.argsort(scores))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(np.argpartition(scores, 1))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(np.partition(scores, 1))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(np.flatnonzero(scores > 0))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(np.bincount(scores))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(np.convolve(scores, kernel))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(np.interp(grid, xp, scores))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(np.abs(np.fft.rfft(scores)))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(np.abs(scipy.fft.dct(scores)))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(np.abs(scipy.fft.dst(scores)))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(np.abs(np.fft.hfft(scores)))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(np.abs(scipy.fft.dctn(scores)))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(np.abs(np.fft.fft2(scores)))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(np.abs(np.fft.fftn(scores)))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(np.abs(scipy.signal.hilbert(scores)))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.signal.welch(uids)[1], weights=scipy.signal.welch(weights)[1])\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC050"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049"):
            self.assertNotIn(rule, rule_ids(report))

    def test_psd_analysis_or_freqs_not_flagged_inc050(self):
        # A PSD only for logging/analysis (including a
        # dominant-bin argmax and a mean entry), one
        # value per miner from that miner's own
        # history, a scalar entry extraction, and the
        # frequency axis element [0] (directly, through
        # a tuple variable, and as the first unpacked
        # element) are the correct idioms and must not
        # fire INC050. scores.welch, foo.welch,
        # np.welch, torch.welch, scipy.fft.welch, and a
        # bare welch do not prove the API, an extra
        # positional argument, an average= keyword on
        # periodogram, a non-miner axis, an unknown
        # keyword, or a missing source is not a valid
        # call, the bare (freqs, Pxx) tuple is not the
        # PSD vector, and transforming an unknown
        # series through a neutral variable or the UID
        # list itself is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger):\n"
                "    logger.info('psd %s', scipy.signal.welch(scores)[1])\n"
                "    logger.info('dom %s', np.argmax(scipy.signal.welch(scores)[1]))\n"
                "    logger.info('mean %s', np.mean(scipy.signal.welch(scores)[1]))\n"
                "    weights = [np.mean(scipy.signal.welch(history)[1]) for history in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.signal.welch(history)[1][-1] for history in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.signal.welch(scores)[0]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    result = scipy.signal.welch(scores)\n"
                "    weights = result[0]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    freqs, psd = scipy.signal.welch(scores)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=freqs)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.welch()[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.welch(scores)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.welch(scores)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.welch(scores)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.welch(scores)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=welch(scores)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.periodogram(scores, 1, 2, 3, 4, 5, 6, 7, 8)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.periodogram(scores, average='mean')[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scores, axis=1)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scores, foo=1)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch()[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(uids)[1])\n"
                "    vals = scipy.signal.welch(values)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    freqs, vals = scipy.signal.welch(values)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC050", rule_ids(report))

    def test_psd_reassigned_or_transformed_not_flagged_inc050(self):
        # Reassigning plain weights, a sorted PSD
        # (INC022 only), a sliced one (INC024 only), a
        # filtered one (INC025 only), a deduplicated
        # one (INC026 only), a merged one (INC027
        # only), a cumulatively summed one (INC030
        # only), an argsorted one (INC033 only), an
        # argpartitioned one (INC035 only), a
        # partitioned one (INC036 only), a gradient of
        # one (INC034 only), nonzero of one (INC037
        # only), binning one (INC038 only), counting
        # one (INC039 only), convolving one (INC040
        # only), interpolating one (INC041 only), an
        # FFT magnitude of one (INC042 only), a DCT
        # magnitude of one (INC043 only), a DST
        # magnitude of one (INC044 only), an HFFT
        # magnitude of one (INC045 only), a DCTN
        # magnitude of one (INC046 only), an FFT2
        # magnitude of one (INC047 only), an FFTN
        # magnitude of one (INC048 only), a Hilbert
        # envelope of one (INC049 only), a PSD of a
        # bare successive diff (INC032 only), and the
        # pattern in a test file: none fire INC050.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, grid, xp, bins, kernel, extra_scores, logger):\n"
                "    logger.info('psd %s', scipy.signal.welch(scores)[1])\n"
                "    weights = scipy.signal.welch(scores)[1]\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.signal.welch(scores)[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scores)[1][:2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=[w for w in scipy.signal.welch(scores)[1] if w > 0])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(set(scipy.signal.welch(scores)[1])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.concatenate([scipy.signal.welch(scores)[1], scipy.signal.welch(extra_scores)[1]]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.signal.welch(scores)[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.signal.welch(scores)[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argpartition(scipy.signal.welch(scores)[1], 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.partition(scipy.signal.welch(scores)[1], 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gradient(scipy.signal.welch(scores)[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.flatnonzero(scipy.signal.welch(scores)[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.digitize(scipy.signal.welch(scores)[1], bins))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.bincount(scipy.signal.welch(scores)[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.convolve(scipy.signal.welch(scores)[1], kernel))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.interp(grid, xp, scipy.signal.welch(scores)[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.rfft(scipy.signal.welch(scores)[1])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dct(scipy.signal.welch(scores)[1])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dst(scipy.signal.welch(scores)[1])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.hfft(scipy.signal.welch(scores)[1])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dctn(scipy.signal.welch(scores)[1])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.fft2(scipy.signal.welch(scores)[1])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.fftn(scipy.signal.welch(scores)[1])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.signal.welch(scores)[1])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(np.diff(scores))[1])\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.signal.welch(scores)[1])\n"
            ),
        })
        self.assertNotIn("INC050", rule_ids(report))
        self.assertIn("INC022", rule_ids(report))
        self.assertIn("INC024", rule_ids(report))
        self.assertIn("INC025", rule_ids(report))
        self.assertIn("INC026", rule_ids(report))
        self.assertIn("INC027", rule_ids(report))
        self.assertIn("INC030", rule_ids(report))
        self.assertIn("INC032", rule_ids(report))
        self.assertIn("INC033", rule_ids(report))
        self.assertIn("INC034", rule_ids(report))
        self.assertIn("INC035", rule_ids(report))
        self.assertIn("INC036", rule_ids(report))
        self.assertIn("INC037", rule_ids(report))
        self.assertIn("INC038", rule_ids(report))
        self.assertIn("INC039", rule_ids(report))
        self.assertIn("INC040", rule_ids(report))
        self.assertIn("INC041", rule_ids(report))
        self.assertIn("INC042", rule_ids(report))
        self.assertIn("INC043", rule_ids(report))
        self.assertIn("INC044", rule_ids(report))
        self.assertIn("INC045", rule_ids(report))
        self.assertIn("INC046", rule_ids(report))
        self.assertIn("INC047", rule_ids(report))
        self.assertIn("INC048", rule_ids(report))
        self.assertIn("INC049", rule_ids(report))

    def test_csd_weights_flagged_inc051(self):
        # The cross-spectral density / coherence of the
        # scores against a second series sent as
        # weights: exactly one medium INC051 at the
        # first cross-spectral line, across
        # scipy.signal/signal/csd/coherence/[1]/[-1]/
        # keyword/axis/sqrt/power, either series naming
        # the scores, unpacked (freqs, Pxy) and
        # tuple-variable forms, a cross-spectrum of a
        # digitize/argsort/argpartition/partition/
        # nonzero/count/convolution/interpolation/FFT/
        # DCT/DST/HFFT/DCTN/FFT2/FFTN/Hilbert/Welch-PSD
        # result on either side, and a cross-spectrum
        # on the UID side after it. The inner rules
        # must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, grid, xp, bins, kernel):\n"
                "    vals = scipy.signal.csd(scores, baseline)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=signal.coherence(weights, baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(baseline, scores)[-1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(x=scores, y=baseline, fs=2.0, axis=-1)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.coherence(scores, baseline, 1.0, 'hann', None, None, None, 'constant', 0)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(scipy.signal.csd(scores, baseline)[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.coherence(scores, baseline)[1] ** 2)\n"
                "    freqs, csd = scipy.signal.csd(scores, baseline)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=csd)\n"
                "    result = scipy.signal.coherence(scores, baseline)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=result[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.signal.csd(np.digitize(scores, bins), baseline)[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(np.argsort(scores), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(baseline, np.argpartition(scores, 1))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(np.partition(scores, 1), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(np.flatnonzero(scores > 0), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(baseline, np.bincount(scores))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(np.convolve(scores, kernel), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(np.interp(grid, xp, scores), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(np.abs(np.fft.rfft(scores)), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(baseline, np.abs(scipy.fft.dct(scores)))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(np.abs(scipy.fft.dst(scores)), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(np.abs(np.fft.hfft(scores)), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(baseline, np.abs(scipy.fft.dctn(scores)))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(np.abs(np.fft.fft2(scores)), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(np.abs(np.fft.fftn(scores)), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(baseline, np.abs(scipy.signal.hilbert(scores)))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.signal.welch(scores)[1], baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.signal.csd(uids, baseline)[1], weights=scipy.signal.csd(weights, baseline)[1])\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC051"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049",
                     "INC050"):
            self.assertNotIn(rule, rule_ids(report))

    def test_csd_analysis_or_freqs_not_flagged_inc051(self):
        # A cross-spectrum only for logging/analysis
        # (including a dominant-bin argmax and a mean
        # entry), one value per miner from that miner's
        # own histories, a scalar entry extraction, and
        # the frequency axis element [0] (directly,
        # through a tuple variable, and as the first
        # unpacked element) are the correct idioms and
        # must not fire INC051. scores.csd, foo.csd,
        # np.csd, torch.coherence, scipy.fft.csd, and a
        # bare csd do not prove the API, an extra
        # positional argument, an average=/scaling=
        # keyword on coherence, a non-miner axis, an
        # unknown keyword, a missing second series, or
        # a duplicated y is not a valid call, the bare
        # (freqs, Pxy) tuple is not the cross-spectral
        # vector, and transforming unknown series
        # through a neutral variable or the UID list
        # itself is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, values, histories, logger):\n"
                "    logger.info('csd %s', scipy.signal.csd(scores, baseline)[1])\n"
                "    logger.info('dom %s', np.argmax(scipy.signal.csd(scores, baseline)[1]))\n"
                "    logger.info('mean %s', np.mean(scipy.signal.coherence(scores, baseline)[1]))\n"
                "    weights = [np.mean(scipy.signal.csd(h, b)[1]) for h, b in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.signal.csd(h, b)[1][-1] for h, b in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.signal.csd(scores, baseline)[0]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    result = scipy.signal.csd(scores, baseline)\n"
                "    weights = result[0]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    freqs, csd = scipy.signal.csd(scores, baseline)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=freqs)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scores, baseline))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.csd(baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.csd(scores, baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.csd(scores, baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.coherence(scores, baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.csd(scores, baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=csd(scores, baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scores, baseline, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.coherence(scores, baseline, average='mean')[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.coherence(scores, baseline, scaling='density')[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scores, baseline, axis=1)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scores, baseline, foo=1)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scores)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scores, baseline, y=baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(uids, uids)[1])\n"
                "    vals = scipy.signal.csd(values, baseline)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    freqs, vals = scipy.signal.csd(values, baseline)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC051", rule_ids(report))

    def test_csd_reassigned_or_transformed_not_flagged_inc051(self):
        # Reassigning plain weights, a sorted
        # cross-spectrum (INC022 only), a sliced one
        # (INC024 only), a filtered one (INC025 only),
        # a deduplicated one (INC026 only), a merged
        # one (INC027 only), a cumulatively summed one
        # (INC030 only), an argsorted one (INC033
        # only), an argpartitioned one (INC035 only),
        # a partitioned one (INC036 only), a gradient
        # of one (INC034 only), nonzero of one (INC037
        # only), binning one (INC038 only), counting
        # one (INC039 only), convolving one (INC040
        # only), interpolating one (INC041 only), an
        # FFT magnitude of one (INC042 only), a DCT
        # magnitude of one (INC043 only), a DST
        # magnitude of one (INC044 only), an HFFT
        # magnitude of one (INC045 only), a DCTN
        # magnitude of one (INC046 only), an FFT2
        # magnitude of one (INC047 only), an FFTN
        # magnitude of one (INC048 only), a Hilbert
        # envelope of one (INC049 only), a Welch PSD
        # of one (INC050 only), a cross-spectrum of a
        # bare successive diff on either side (INC032
        # only), and the pattern in a test file: none
        # fire INC051.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, grid, xp, bins, kernel, extra_scores, logger):\n"
                "    logger.info('csd %s', scipy.signal.csd(scores, baseline)[1])\n"
                "    weights = scipy.signal.csd(scores, baseline)[1]\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.signal.csd(scores, baseline)[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scores, baseline)[1][:2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=[w for w in scipy.signal.csd(scores, baseline)[1] if w > 0])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(set(scipy.signal.csd(scores, baseline)[1])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.concatenate([scipy.signal.csd(scores, baseline)[1], scipy.signal.csd(extra_scores, baseline)[1]]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.signal.csd(scores, baseline)[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.signal.csd(scores, baseline)[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argpartition(scipy.signal.csd(scores, baseline)[1], 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.partition(scipy.signal.csd(scores, baseline)[1], 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gradient(scipy.signal.csd(scores, baseline)[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.flatnonzero(scipy.signal.csd(scores, baseline)[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.digitize(scipy.signal.csd(scores, baseline)[1], bins))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.bincount(scipy.signal.csd(scores, baseline)[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.convolve(scipy.signal.csd(scores, baseline)[1], kernel))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.interp(grid, xp, scipy.signal.csd(scores, baseline)[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.rfft(scipy.signal.csd(scores, baseline)[1])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dct(scipy.signal.csd(scores, baseline)[1])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dst(scipy.signal.csd(scores, baseline)[1])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.hfft(scipy.signal.csd(scores, baseline)[1])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dctn(scipy.signal.csd(scores, baseline)[1])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.fft2(scipy.signal.csd(scores, baseline)[1])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.fftn(scipy.signal.csd(scores, baseline)[1])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.signal.csd(scores, baseline)[1])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.signal.csd(scores, baseline)[1])[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(np.diff(scores), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(baseline, np.diff(scores))[1])\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores, baseline):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.signal.csd(scores, baseline)[1])\n"
            ),
        })
        self.assertNotIn("INC051", rule_ids(report))
        for rule in ("INC022", "INC024", "INC025", "INC026",
                     "INC027", "INC030", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049",
                     "INC050"):
            self.assertIn(rule, rule_ids(report))


    def test_spectrogram_weights_flagged_inc052(self):
        # The spectrogram of the scores themselves sent
        # as weights: exactly one medium INC052 at the
        # first spectrogram line, across
        # scipy.signal/signal/[2]/[-1]/keyword/axis/
        # mode/sqrt/power, unpacked (freqs, times, Sxx)
        # and tuple-variable forms, a spectrogram of a
        # digitize/argsort/argpartition/partition/
        # nonzero/count/convolution/interpolation/FFT/
        # DCT/DST/HFFT/DCTN/FFT2/FFTN/Hilbert/Welch-PSD/
        # cross-spectral result, and a spectrogram on
        # the UID side after it. The inner rules must
        # not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, grid, xp, bins, kernel):\n"
                "    vals = scipy.signal.spectrogram(scores)[2]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=signal.spectrogram(weights)[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scores)[-1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(x=scores, fs=2.0, axis=-1, mode='psd')[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scores, 1.0, 'hann', None, None, None, 'constant', True, 'density', 0, 'psd')[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(scipy.signal.spectrogram(scores)[2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scores)[2] ** 2)\n"
                "    freqs, times, sxx = scipy.signal.spectrogram(scores)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sxx)\n"
                "    result = scipy.signal.spectrogram(scores)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=result[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.signal.spectrogram(np.digitize(scores, bins))[2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(np.argsort(scores))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(np.argpartition(scores, 1))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(np.partition(scores, 1))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(np.flatnonzero(scores > 0))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(np.bincount(scores))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(np.convolve(scores, kernel))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(np.interp(grid, xp, scores))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(np.abs(np.fft.rfft(scores)))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(np.abs(scipy.fft.dct(scores)))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(np.abs(scipy.fft.dst(scores)))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(np.abs(np.fft.hfft(scores)))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(np.abs(scipy.fft.dctn(scores)))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(np.abs(np.fft.fft2(scores)))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(np.abs(np.fft.fftn(scores)))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(np.abs(scipy.signal.hilbert(scores)))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.signal.welch(scores)[1])[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.signal.csd(scores, baseline)[1])[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.signal.spectrogram(uids)[2], weights=scipy.signal.spectrogram(weights)[2])\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC052"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049",
                     "INC050", "INC051"):
            self.assertNotIn(rule, rule_ids(report))

    def test_spectrogram_analysis_or_axes_not_flagged_inc052(self):
        # A spectrogram only for logging/analysis
        # (including a dominant-cell argmax and a mean
        # entry), one value per miner from that miner's
        # own history, a scalar entry extraction, and
        # the frequency/time axis elements [0]/[1]
        # (directly, through a tuple variable, and as
        # the first unpacked elements) are the correct
        # idioms and must not fire INC052.
        # scores.spectrogram, foo.spectrogram,
        # np.spectrogram, torch.spectrogram,
        # scipy.fft.spectrogram, and a bare spectrogram
        # do not prove the API, an extra positional
        # argument, an average= keyword, a non-miner
        # axis, an unknown keyword, a missing source,
        # or a duplicated x is not a valid call, the
        # bare (freqs, times, Sxx) tuple is not the
        # spectrogram matrix, and transforming an
        # unknown series through a neutral variable or
        # the UID list itself is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger):\n"
                "    logger.info('sxx %s', scipy.signal.spectrogram(scores)[2])\n"
                "    logger.info('dom %s', np.argmax(scipy.signal.spectrogram(scores)[2]))\n"
                "    logger.info('mean %s', np.mean(scipy.signal.spectrogram(scores)[2]))\n"
                "    weights = [np.mean(scipy.signal.spectrogram(h)[2]) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.signal.spectrogram(h)[2][-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.signal.spectrogram(scores)[0]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.signal.spectrogram(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    result = scipy.signal.spectrogram(scores)\n"
                "    weights = result[0]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = result[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    freqs, times, sxx = scipy.signal.spectrogram(scores)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=freqs)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=times)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.spectrogram()[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.spectrogram(scores)[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.spectrogram(scores)[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=torch.spectrogram(scores)[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.fft.spectrogram(scores)[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=spectrogram(scores)[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scores, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scores, average='mean')[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scores, axis=1)[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scores, foo=1)[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram()[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scores, x=scores)[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(uids)[2])\n"
                "    vals = scipy.signal.spectrogram(values)[2]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    freqs, times, vals = scipy.signal.spectrogram(values)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC052", rule_ids(report))

    def test_spectrogram_reassigned_or_transformed_not_flagged_inc052(self):
        # Reassigning plain weights, a sorted
        # spectrogram (INC022 only), a sliced one
        # (INC024 only), a filtered one (INC025 only),
        # a deduplicated one (INC026 only), a merged
        # one (INC027 only), a cumulatively summed one
        # (INC030 only), an argsorted one (INC033
        # only), an argpartitioned one (INC035 only),
        # a partitioned one (INC036 only), a gradient
        # of one (INC034 only), nonzero of one (INC037
        # only), binning one (INC038 only), counting
        # one (INC039 only), convolving one (INC040
        # only), interpolating one (INC041 only), an
        # FFT magnitude of one (INC042 only), a DCT
        # magnitude of one (INC043 only), a DST
        # magnitude of one (INC044 only), an HFFT
        # magnitude of one (INC045 only), a DCTN
        # magnitude of one (INC046 only), an FFT2
        # magnitude of one (INC047 only), an FFTN
        # magnitude of one (INC048 only), a Hilbert
        # envelope of one (INC049 only), a Welch PSD
        # of one (INC050 only), a cross-spectrum of
        # one (INC051 only), a spectrogram of a bare
        # successive diff (INC032 only), and the
        # pattern in a test file: none fire INC052.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, grid, xp, bins, kernel, extra_scores, logger):\n"
                "    logger.info('sxx %s', scipy.signal.spectrogram(scores)[2])\n"
                "    weights = scipy.signal.spectrogram(scores)[2]\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.signal.spectrogram(scores)[2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scores)[2][:2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=[w for w in scipy.signal.spectrogram(scores)[2] if w > 0])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=list(set(scipy.signal.spectrogram(scores)[2])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.concatenate([scipy.signal.spectrogram(scores)[2], scipy.signal.spectrogram(extra_scores)[2]]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.signal.spectrogram(scores)[2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.signal.spectrogram(scores)[2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argpartition(scipy.signal.spectrogram(scores)[2], 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.partition(scipy.signal.spectrogram(scores)[2], 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gradient(scipy.signal.spectrogram(scores)[2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.flatnonzero(scipy.signal.spectrogram(scores)[2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.digitize(scipy.signal.spectrogram(scores)[2], bins))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.bincount(scipy.signal.spectrogram(scores)[2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.convolve(scipy.signal.spectrogram(scores)[2], kernel))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.interp(grid, xp, scipy.signal.spectrogram(scores)[2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.rfft(scipy.signal.spectrogram(scores)[2])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dct(scipy.signal.spectrogram(scores)[2])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dst(scipy.signal.spectrogram(scores)[2])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.hfft(scipy.signal.spectrogram(scores)[2])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.fft.dctn(scipy.signal.spectrogram(scores)[2])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.fft2(scipy.signal.spectrogram(scores)[2])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(np.fft.fftn(scipy.signal.spectrogram(scores)[2])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.signal.spectrogram(scores)[2])))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.signal.spectrogram(scores)[2])[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.signal.spectrogram(scores)[2], baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(np.diff(scores))[2])\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.signal.spectrogram(scores)[2])\n"
            ),
        })
        self.assertNotIn("INC052", rule_ids(report))
        for rule in ("INC022", "INC024", "INC025", "INC026",
                     "INC027", "INC030", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049",
                     "INC050", "INC051"):
            self.assertIn(rule, rule_ids(report))



    def test_detrended_weights_flagged_inc053(self):
        # Detrended scores sent as weights: exactly one
        # medium INC053 at the first detrend line, across
        # scipy.signal/signal/data=/axis/type/bp/abs/
        # sqrt/power forms, a detrend of a digitize/
        # argsort/cross-spectral/spectrogram/Hilbert/
        # FFT/convolution result (and of a Welch result
        # through a neutral variable), and a detrend on
        # the UID side after it. Inner rules must not
        # also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel):\n"
                "    vals = scipy.signal.detrend(scores)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=signal.detrend(weights))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(data=scores, axis=-1, type='constant'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scores, 0, 'linear', 0, False))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.detrend(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.signal.detrend(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scores) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.signal.detrend(np.digitize(scores, bins))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(np.argsort(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.signal.csd(scores, baseline)[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.signal.spectrogram(scores)[2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(np.abs(scipy.signal.hilbert(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(np.abs(np.fft.rfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(np.convolve(scores, kernel)))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(psd))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.signal.detrend(uids), weights=scipy.signal.detrend(weights))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC053"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049",
                     "INC050", "INC051", "INC052"):
            self.assertNotIn(rule, rule_ids(report))

    def test_detrend_analysis_or_unproven_not_flagged_inc053(self):
        # Detrending only for logging/analysis (including
        # a dominant-entry argmax and a mean entry), one
        # value per miner from that miner's own history,
        # and a scalar entry extraction are correct
        # idioms. scores.detrend, foo.detrend,
        # np.detrend, and a bare detrend do not prove
        # the API; an extra positional argument, a
        # non-miner axis, a literal type other than
        # linear/constant, an unknown keyword, a missing
        # source, or a duplicated data= is not a valid
        # call; detrending an unknown series through a
        # neutral variable or the UID list itself is
        # not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger):\n"
                "    logger.info('resid %s', scipy.signal.detrend(scores))\n"
                "    logger.info('dom %s', np.argmax(scipy.signal.detrend(scores)))\n"
                "    logger.info('mean %s', np.mean(scipy.signal.detrend(scores)))\n"
                "    weights = [np.mean(scipy.signal.detrend(h)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.signal.detrend(h)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.signal.detrend(scores)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.detrend())\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.detrend(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.detrend(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=detrend(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scores, -1, 'linear', 0, False, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scores, axis=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scores, type='quadratic'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scores, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend())\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scores, data=scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(uids))\n"
                "    vals = scipy.signal.detrend(values)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC053", rule_ids(report))

    def test_detrend_reassigned_or_transformed_not_flagged_inc053(self):
        # Reassigning plain weights, a sorted detrended
        # vector (INC022 only), a sliced one (INC024
        # only), a cumulatively summed one (INC030
        # only), an argsorted one (INC033 only), a
        # differenced one (INC032 only), a Welch PSD of
        # one (INC050 only), a spectrogram of one
        # (INC052 only), a Hilbert envelope of one
        # (INC049 only), a cross-spectrum of one
        # (INC051 only), detrending a bare successive
        # diff (INC032 only), and the pattern in a test
        # file: none fire INC053.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger):\n"
                "    logger.info('resid %s', scipy.signal.detrend(scores))\n"
                "    weights = scipy.signal.detrend(scores)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.signal.detrend(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scores)[:2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.signal.detrend(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.signal.detrend(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.signal.detrend(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.signal.detrend(scores))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.signal.detrend(scores))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.signal.detrend(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.signal.detrend(scores), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(np.diff(scores)))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.signal.detrend(scores))\n"
            ),
        })
        self.assertNotIn("INC053", rule_ids(report))
        for rule in ("INC022", "INC024", "INC030", "INC032",
                     "INC033", "INC049", "INC050", "INC051",
                     "INC052"):
            self.assertIn(rule, rule_ids(report))


    def test_filtered_weights_flagged_inc054(self):
        # Filtered/smoothed scores sent as weights:
        # exactly one medium INC054 at the first filter
        # line, across lfilter/filtfilt/savgol_filter,
        # scipy.signal/signal/keyword/axis/abs/sqrt/
        # power forms, a filter of a digitize/argsort/
        # cross-spectral/spectrogram/Hilbert/FFT/
        # convolution/detrend result (and of a Welch
        # result through a neutral variable), and a
        # filter on the UID side after it. Inner rules
        # must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a):\n"
                "    vals = scipy.signal.lfilter(b, a, scores)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=signal.filtfilt(b, a, weights))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.savgol_filter(scores, 5, 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b=b, a=a, x=scores, axis=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.filtfilt(b, a, scores, -1, 'odd', None, 'pad', None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.savgol_filter(x=scores, window_length=5, polyorder=2, axis=-1, mode='mirror'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.lfilter(b, a, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.signal.savgol_filter(scores, 5, 2))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.filtfilt(b, a, scores) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.signal.lfilter(b, a, np.digitize(scores, bins))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, np.argsort(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.signal.csd(scores, baseline)[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.signal.spectrogram(scores)[2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, np.abs(scipy.signal.hilbert(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, np.abs(np.fft.rfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, np.convolve(scores, kernel)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.signal.detrend(scores)))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, psd))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.signal.lfilter(b, a, uids), weights=scipy.signal.lfilter(b, a, weights))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC054"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049",
                     "INC050", "INC051", "INC052", "INC053"):
            self.assertNotIn(rule, rule_ids(report))

    def test_filter_analysis_or_unproven_not_flagged_inc054(self):
        # Filtering only for logging/analysis (including
        # a dominant-entry argmax and a mean entry), one
        # value per miner from that miner's own history,
        # and a scalar entry extraction are correct
        # idioms. scores.lfilter, foo.filtfilt,
        # np.savgol_filter, and bare filter names do not
        # prove the API; an extra positional argument, a
        # non-miner axis, a literal mode/padtype/method
        # that is not real, an unknown or duplicated
        # keyword, missing b/a or window/polyorder, or
        # lfilter with zi is not a provable call;
        # filtering an unknown series through a neutral
        # variable or the UID list itself is not this
        # rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger, b, a, zi):\n"
                "    logger.info('filt %s', scipy.signal.lfilter(b, a, scores))\n"
                "    logger.info('dom %s', np.argmax(scipy.signal.lfilter(b, a, scores)))\n"
                "    logger.info('mean %s', np.mean(scipy.signal.savgol_filter(scores, 5, 2)))\n"
                "    weights = [np.mean(scipy.signal.lfilter(b, a, h)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.signal.savgol_filter(h, 5, 2)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.signal.lfilter(b, a, scores)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.lfilter(b, a, scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.filtfilt(b, a, scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.savgol_filter(scores, 5, 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=lfilter(b, a, scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scores, -1, None, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scores, axis=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.savgol_filter(scores, 5, 2, mode='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.filtfilt(b, a, scores, padtype='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.filtfilt(b, a, scores, method='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scores, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scores, x=scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, x=scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.savgol_filter(scores, 5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scores, zi=zi))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, uids))\n"
                "    vals = scipy.signal.lfilter(b, a, values)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC054", rule_ids(report))

    def test_filter_reassigned_or_transformed_not_flagged_inc054(self):
        # Reassigning plain weights, a sorted filtered
        # vector (INC022 only), a sliced one (INC024
        # only), a cumulatively summed one (INC030
        # only), an argsorted one (INC033 only), a
        # differenced one (INC032 only), a Welch PSD of
        # one (INC050 only), a spectrogram of one
        # (INC052 only), a Hilbert envelope of one
        # (INC049 only), a cross-spectrum of one
        # (INC051 only), a detrended one (INC053 only),
        # filtering a bare successive diff (INC032
        # only), and the pattern in a test file: none
        # fire INC054.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a):\n"
                "    logger.info('filt %s', scipy.signal.lfilter(b, a, scores))\n"
                "    weights = scipy.signal.lfilter(b, a, scores)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.signal.lfilter(b, a, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scores)[:2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.signal.lfilter(b, a, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.signal.lfilter(b, a, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.signal.savgol_filter(scores, 5, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.signal.lfilter(b, a, scores))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.signal.lfilter(b, a, scores))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.signal.lfilter(b, a, scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.signal.lfilter(b, a, scores), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.signal.lfilter(b, a, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, np.diff(scores)))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores, b, a):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.signal.lfilter(b, a, scores))\n"
            ),
        })
        self.assertNotIn("INC054", rule_ids(report))
        for rule in ("INC022", "INC024", "INC030", "INC032",
                     "INC033", "INC049", "INC050", "INC051",
                     "INC052", "INC053"):
            self.assertIn(rule, rule_ids(report))


    def test_resampled_weights_flagged_inc055(self):
        # Resampled scores sent as weights: exactly
        # one medium INC055 at the first resample
        # line, across resample/resample_poly,
        # scipy.signal/signal/keyword/axis/domain/
        # padtype/abs/sqrt/power forms, a resample of
        # a digitize/argsort/cross-spectral/
        # spectrogram/Hilbert/FFT/convolution/
        # interpolation/detrend/filter result (and of
        # a Welch result through a neutral variable),
        # and a resample on the UID side after it.
        # Inner rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp):\n"
                "    vals = scipy.signal.resample(scores, len(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=signal.resample_poly(weights, 1, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(x=scores, num=8, axis=0, domain='time'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample_poly(x=scores, up=2, down=1, axis=-1, padtype='wrap'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.resample(scores, 8)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.signal.resample_poly(scores, 1, 1))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scores, 8) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.signal.resample(np.digitize(scores, bins), 8)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(np.argsort(scores), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.signal.csd(scores, baseline)[1], 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.signal.spectrogram(scores)[2], 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(np.abs(scipy.signal.hilbert(scores)), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(np.abs(np.fft.rfft(scores)), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(np.convolve(scores, kernel), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(np.interp(grid, xp, scores), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.signal.detrend(scores), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.signal.lfilter(b, a, scores), 8))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(psd, 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.signal.resample(uids, 8), weights=scipy.signal.resample(weights, 8))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC055"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049",
                     "INC050", "INC051", "INC052", "INC053",
                     "INC054"):
            self.assertNotIn(rule, rule_ids(report))

    def test_resample_analysis_or_unproven_not_flagged_inc055(self):
        # Resampling only for logging/analysis
        # (including a dominant-entry argmax and a
        # mean entry), one value per miner from that
        # miner's own history, and a scalar entry
        # extraction are correct idioms.
        # scores.resample, foo.resample_poly,
        # np.resample, and bare resample names do not
        # prove the API; an extra positional argument,
        # a non-miner axis, a literal domain/padtype
        # that is not real, an unknown or duplicated
        # keyword, missing num or up/down, or
        # resample with t is not a provable call;
        # resampling an unknown series through a
        # neutral variable or the UID list itself is
        # not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger, t):\n"
                "    logger.info('res %s', scipy.signal.resample(scores, 8))\n"
                "    logger.info('dom %s', np.argmax(scipy.signal.resample(scores, 8)))\n"
                "    logger.info('mean %s', np.mean(scipy.signal.resample_poly(scores, 1, 1)))\n"
                "    weights = [np.mean(scipy.signal.resample(h, 8)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.signal.resample_poly(h, 1, 1)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.signal.resample(scores, 8)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.resample(scores, 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.resample_poly(scores, 1, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.resample(scores, 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=resample(scores, 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scores, 8, None, 0, None, 'time', 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scores, 8, axis=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample_poly(scores, 1, 1, axis=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scores, 8, domain='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample_poly(scores, 1, 1, padtype='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scores, 8, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scores, 8, x=scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample_poly(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scores, 8, t))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(uids, 8))\n"
                "    vals = scipy.signal.resample(values, 8)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC055", rule_ids(report))

    def test_resample_reassigned_or_transformed_not_flagged_inc055(self):
        # Reassigning plain weights, a sorted
        # resampled vector (INC022 only), a sliced
        # one (INC024 only), a cumulatively summed
        # one (INC030 only), an argsorted one
        # (INC033 only), a differenced one (INC032
        # only), a Welch PSD of one (INC050 only), a
        # spectrogram of one (INC052 only), a
        # Hilbert envelope of one (INC049 only), a
        # cross-spectrum of one (INC051 only), a
        # detrended one (INC053 only), a filtered
        # one (INC054 only), resampling a bare
        # successive diff (INC032 only), and the
        # pattern in a test file: none fire INC055.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a):\n"
                "    logger.info('res %s', scipy.signal.resample(scores, 8))\n"
                "    weights = scipy.signal.resample(scores, 8)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.signal.resample(scores, 8)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scores, 8)[:2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.signal.resample(scores, 8)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.signal.resample(scores, 8)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.signal.resample_poly(scores, 1, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.signal.resample(scores, 8))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.signal.resample(scores, 8))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.signal.resample(scores, 8))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.signal.resample(scores, 8), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.signal.resample(scores, 8)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.signal.resample(scores, 8)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(np.diff(scores), 8))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.signal.resample(scores, 8))\n"
            ),
        })
        self.assertNotIn("INC055", rule_ids(report))
        for rule in ("INC022", "INC024", "INC030", "INC032",
                     "INC033", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054"):
            self.assertIn(rule, rule_ids(report))

    def test_decimated_weights_flagged_inc056(self):
        # Decimated scores sent as weights: exactly
        # one medium INC056 at the first decimate
        # line, across scipy.signal/signal/keyword/
        # n/ftype/axis/zero_phase/abs/sqrt/power
        # forms, a decimation of a digitize/argsort/
        # cross-spectral/spectrogram/Hilbert/FFT/
        # convolution/interpolation/detrend/filter/
        # resample result (and of a Welch result
        # through a neutral variable), and a
        # decimation on the UID side after it.
        # Inner rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp):\n"
                "    vals = scipy.signal.decimate(scores, 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=signal.decimate(weights, 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(x=scores, q=3, n=10, ftype='fir', axis=0, zero_phase=False))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scores, 2, None, 'iir', -1, True))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.decimate(scores, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.signal.decimate(scores, 2))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scores, 2) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.signal.decimate(np.digitize(scores, bins), 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(np.argsort(scores), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.signal.csd(scores, baseline)[1], 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.signal.spectrogram(scores)[2], 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(np.abs(scipy.signal.hilbert(scores)), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(np.abs(np.fft.rfft(scores)), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(np.convolve(scores, kernel), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(np.interp(grid, xp, scores), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.signal.detrend(scores), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.signal.lfilter(b, a, scores), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.signal.resample(scores, 8), 2))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(psd, 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.signal.decimate(uids, 2), weights=scipy.signal.decimate(weights, 2))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC056"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049",
                     "INC050", "INC051", "INC052", "INC053",
                     "INC054", "INC055"):
            self.assertNotIn(rule, rule_ids(report))

    def test_decimate_analysis_or_unproven_not_flagged_inc056(self):
        # Decimation only for logging/analysis
        # (including a dominant-entry argmax and a
        # mean entry), one value per miner from that
        # miner's own history, and a scalar entry
        # extraction are correct idioms.
        # scores.decimate, foo.decimate, np.decimate,
        # and a bare decimate name do not prove the
        # API; an extra positional argument, a
        # non-miner axis, a literal ftype/zero_phase
        # that is not real, an unknown or duplicated
        # keyword, missing q, or a literal q below 1
        # is not a provable call; decimating an
        # unknown series through a neutral variable
        # or the UID list itself is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger):\n"
                "    logger.info('dec %s', scipy.signal.decimate(scores, 2))\n"
                "    logger.info('dom %s', np.argmax(scipy.signal.decimate(scores, 2)))\n"
                "    logger.info('mean %s', np.mean(scipy.signal.decimate(scores, 2)))\n"
                "    weights = [np.mean(scipy.signal.decimate(h, 2)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.signal.decimate(h, 2)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.signal.decimate(scores, 2)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.decimate(2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.decimate(scores, 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.decimate(scores, 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=decimate(scores, 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scores, 2, None, 'iir', 0, True, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scores, 2, axis=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scores, 2, ftype='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scores, 2, zero_phase='yes'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scores, 2, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scores, 2, x=scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scores, 0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(uids, 2))\n"
                "    vals = scipy.signal.decimate(values, 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC056", rule_ids(report))

    def test_decimate_reassigned_or_transformed_not_flagged_inc056(self):
        # Reassigning plain weights, a sorted
        # decimated vector (INC022 only), a sliced
        # one (INC024 only), a cumulatively summed
        # one (INC030 only), an argsorted one
        # (INC033 only), a differenced one (INC032
        # only), a Welch PSD of one (INC050 only), a
        # spectrogram of one (INC052 only), a
        # Hilbert envelope of one (INC049 only), a
        # cross-spectrum of one (INC051 only), a
        # detrended one (INC053 only), a filtered
        # one (INC054 only), a resampled one
        # (INC055 only), decimating a bare
        # successive diff (INC032 only), and the
        # pattern in a test file: none fire INC056.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a):\n"
                "    logger.info('dec %s', scipy.signal.decimate(scores, 2))\n"
                "    weights = scipy.signal.decimate(scores, 2)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.signal.decimate(scores, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scores, 2)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.signal.decimate(scores, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.signal.decimate(scores, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.signal.decimate(scores, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.signal.decimate(scores, 2))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.signal.decimate(scores, 2))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.signal.decimate(scores, 2))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.signal.decimate(scores, 2), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.signal.decimate(scores, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.signal.decimate(scores, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.signal.decimate(scores, 2), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(np.diff(scores), 2))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.signal.decimate(scores, 2))\n"
            ),
        })
        self.assertNotIn("INC056", rule_ids(report))
        for rule in ("INC022", "INC024", "INC030", "INC032",
                     "INC033", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055"):
            self.assertIn(rule, rule_ids(report))


    def test_median_filtered_weights_flagged_inc057(self):
        # Median-filtered scores sent as weights:
        # exactly one medium INC057 at the first
        # medfilt line, across scipy.signal/signal/
        # keyword/default-kernel/tuple-kernel/
        # variable-kernel/abs/sqrt/power forms, a
        # medfilt of a digitize/argsort/cross-
        # spectral/spectrogram/Hilbert/FFT/
        # convolution/interpolation/detrend/filter/
        # resample/decimate result (and of a Welch
        # result through a neutral variable), and a
        # medfilt on the UID side after it. Inner
        # rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp, k):\n"
                "    vals = scipy.signal.medfilt(scores, 3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=signal.medfilt(weights))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(volume=scores, kernel_size=5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scores, kernel_size=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scores, (5,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scores, k))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.medfilt(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.signal.medfilt(scores, 3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scores, 3) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.signal.medfilt(np.digitize(scores, bins), 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(np.argsort(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.signal.csd(scores, baseline)[1], 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.signal.spectrogram(scores)[2], 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(np.abs(scipy.signal.hilbert(scores)), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(np.abs(np.fft.rfft(scores)), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(np.convolve(scores, kernel), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(np.interp(grid, xp, scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.signal.detrend(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.signal.lfilter(b, a, scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.signal.resample(scores, 8), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.signal.decimate(scores, 2), 3))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(psd, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.signal.medfilt(uids, 3), weights=scipy.signal.medfilt(weights, 3))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC057"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049",
                     "INC050", "INC051", "INC052", "INC053",
                     "INC054", "INC055", "INC056"):
            self.assertNotIn(rule, rule_ids(report))

    def test_medfilt_analysis_or_unproven_not_flagged_inc057(self):
        # Median filtering only for logging/
        # analysis (including a dominant-entry
        # argmax and a mean entry), one value per
        # miner from that miner's own history, and
        # a scalar entry extraction are correct
        # idioms. scores.medfilt, foo.medfilt,
        # np.medfilt, and a bare medfilt name do
        # not prove the API; an extra positional
        # argument, an identity (kernel_size=1),
        # even, zero, negative, float, string, or
        # multi-element-tuple literal kernel, an
        # unknown or duplicated keyword, or a
        # missing volume is not a provable call;
        # median filtering an unknown series
        # through a neutral variable or the UID
        # list itself is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger):\n"
                "    logger.info('med %s', scipy.signal.medfilt(scores, 3))\n"
                "    logger.info('dom %s', np.argmax(scipy.signal.medfilt(scores, 3)))\n"
                "    logger.info('mean %s', np.mean(scipy.signal.medfilt(scores, 3)))\n"
                "    weights = [np.mean(scipy.signal.medfilt(h, 3)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.signal.medfilt(h, 3)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.signal.medfilt(scores, 3)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.medfilt(3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.medfilt(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.medfilt(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=medfilt(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scores, 3, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scores, 4))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scores, 0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scores, -3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scores, 3.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scores, '3'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scores, (3, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scores, 3, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scores, 3, volume=scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(kernel_size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(uids, 3))\n"
                "    vals = scipy.signal.medfilt(values, 3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC057", rule_ids(report))

    def test_medfilt_reassigned_or_transformed_not_flagged_inc057(self):
        # Reassigning plain weights, a sorted
        # median-filtered vector (INC022 only), a
        # sliced one (INC024 only), a cumulatively
        # summed one (INC030 only), an argsorted
        # one (INC033 only), a differenced one
        # (INC032 only), a Welch PSD of one
        # (INC050 only), a spectrogram of one
        # (INC052 only), a Hilbert envelope of one
        # (INC049 only), a cross-spectrum of one
        # (INC051 only), a detrended one (INC053
        # only), a filtered one (INC054 only), a
        # resampled one (INC055 only), a decimated
        # one (INC056 only), median filtering a
        # bare successive diff (INC032 only), and
        # the pattern in a test file: none fire
        # INC057.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a):\n"
                "    logger.info('med %s', scipy.signal.medfilt(scores, 3))\n"
                "    weights = scipy.signal.medfilt(scores, 3)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.signal.medfilt(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scores, 3)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.signal.medfilt(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.signal.medfilt(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.signal.medfilt(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.signal.medfilt(scores, 3))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.signal.medfilt(scores, 3))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.signal.medfilt(scores, 3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.signal.medfilt(scores, 3), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.signal.medfilt(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.signal.medfilt(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.signal.medfilt(scores, 3), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.signal.medfilt(scores, 3), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(np.diff(scores), 3))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.signal.medfilt(scores, 3))\n"
            ),
        })
        self.assertNotIn("INC057", rule_ids(report))
        for rule in ("INC022", "INC024", "INC030", "INC032",
                     "INC033", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055",
                     "INC056"):
            self.assertIn(rule, rule_ids(report))


    def test_Wiener_filtered_weights_flagged_inc058(self):
        # Wiener-filtered scores sent as weights:
        # exactly one medium INC058 at the first
        # wiener line, across scipy.signal/signal/
        # keyword/default-mysize/tuple-mysize/
        # variable-mysize-noise/abs/sqrt/power forms, a
        # wiener of a digitize/argsort/cross-
        # spectral/spectrogram/Hilbert/FFT/
        # convolution/interpolation/detrend/filter/
        # resample/decimate/medfilt result (and of a Welch
        # result through a neutral variable), and a
        # wiener on the UID side after it. Inner
        # rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp, k, nz):\n"
                "    vals = scipy.signal.wiener(scores, 3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=signal.wiener(weights))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(im=scores, mysize=5, noise=0.1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scores, mysize=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scores, (5,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scores, k, nz))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.wiener(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.signal.wiener(scores, 3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scores, 3) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.signal.wiener(np.digitize(scores, bins), 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(np.argsort(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.signal.csd(scores, baseline)[1], 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.signal.spectrogram(scores)[2], 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(np.abs(scipy.signal.hilbert(scores)), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(np.abs(np.fft.rfft(scores)), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(np.convolve(scores, kernel), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(np.interp(grid, xp, scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.signal.detrend(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.signal.lfilter(b, a, scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.signal.resample(scores, 8), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.signal.decimate(scores, 2), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.signal.medfilt(scores, 3), 3))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(psd, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.signal.wiener(uids, 3), weights=scipy.signal.wiener(weights, 3))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC058"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049",
                     "INC050", "INC051", "INC052", "INC053",
                     "INC054", "INC055", "INC056", "INC057"):
            self.assertNotIn(rule, rule_ids(report))

    def test_wiener_analysis_or_unproven_not_flagged_inc058(self):
        # Wiener filtering only for logging/
        # analysis (including a dominant-entry
        # argmax and a mean entry), one value per
        # miner from that miner's own history, and
        # a scalar entry extraction are correct
        # idioms. scores.wiener, foo.wiener,
        # np.wiener, and a bare wiener name do
        # not prove the API; an extra positional
        # argument, a mysize=1 (all-NaN), even,
        # zero, negative, float, string, or
        # multi-element-tuple literal mysize, an
        # identity noise=0 or string noise, an
        # unknown or duplicated keyword, or a
        # missing im is not a provable call;
        # Wiener filtering an unknown series
        # through a neutral variable or the UID
        # list itself is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger):\n"
                "    logger.info('wie %s', scipy.signal.wiener(scores, 3))\n"
                "    logger.info('dom %s', np.argmax(scipy.signal.wiener(scores, 3)))\n"
                "    logger.info('mean %s', np.mean(scipy.signal.wiener(scores, 3)))\n"
                "    weights = [np.mean(scipy.signal.wiener(h, 3)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.signal.wiener(h, 3)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.signal.wiener(scores, 3)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.wiener(3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.wiener(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.wiener(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=wiener(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scores, 3, 0.1, 4))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scores, 4))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scores, 0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scores, -3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scores, 3.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scores, '3'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scores, (3, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scores, 3, 0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scores, 3, noise=0.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scores, 3, 'x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scores, 3, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scores, im=scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(mysize=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(uids, 3))\n"
                "    vals = scipy.signal.wiener(values, 3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC058", rule_ids(report))

    def test_wiener_reassigned_or_transformed_not_flagged_inc058(self):
        # Reassigning plain weights, a sorted
        # Wiener-filtered vector (INC022 only), a
        # sliced one (INC024 only), a cumulatively
        # summed one (INC030 only), an argsorted
        # one (INC033 only), a differenced one
        # (INC032 only), a Welch PSD of one
        # (INC050 only), a spectrogram of one
        # (INC052 only), a Hilbert envelope of one
        # (INC049 only), a cross-spectrum of one
        # (INC051 only), a detrended one (INC053
        # only), a filtered one (INC054 only), a
        # resampled one (INC055 only), a decimated
        # one (INC056 only), a Wiener-filtered
        # one (INC057 only), Wiener filtering a
        # bare successive diff (INC032 only), and
        # the pattern in a test file: none fire
        # INC058.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a):\n"
                "    logger.info('wie %s', scipy.signal.wiener(scores, 3))\n"
                "    weights = scipy.signal.wiener(scores, 3)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.signal.wiener(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scores, 3)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.signal.wiener(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.signal.wiener(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.signal.wiener(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.signal.wiener(scores, 3))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.signal.wiener(scores, 3))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.signal.wiener(scores, 3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.signal.wiener(scores, 3), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.signal.wiener(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.signal.wiener(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.signal.wiener(scores, 3), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.signal.wiener(scores, 3), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.signal.wiener(scores, 3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(np.diff(scores), 3))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.signal.wiener(scores, 3))\n"
            ),
        })
        self.assertNotIn("INC058", rule_ids(report))
        for rule in ("INC022", "INC024", "INC030", "INC032",
                     "INC033", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055",
                     "INC056", "INC057"):
            self.assertIn(rule, rule_ids(report))


    def test_gaussian_smoothed_weights_flagged_inc059(self):
        # Gaussian-smoothed scores sent as weights:
        # exactly one medium INC059 at the first
        # gaussian_filter1d line, across
        # scipy.ndimage/ndimage/keyword/full-signature/
        # variable-sigma/abs/sqrt/power forms, a
        # gaussian_filter1d of a digitize/argsort/
        # cross-spectral/spectrogram/Hilbert/FFT/
        # convolution/interpolation/detrend/filter/
        # resample/decimate/medfilt/wiener result (and
        # of a Welch result through a neutral
        # variable), and a gaussian_filter1d on the
        # UID side after it. Inner rules must not
        # also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp, sg):\n"
                "    vals = scipy.ndimage.gaussian_filter1d(scores, 1)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=ndimage.gaussian_filter1d(weights, sigma=1.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(input=scores, sigma=2, axis=-1, order=0, mode='nearest', cval=0.0, truncate=3.0, radius=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scores, 1, axis=0, order=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scores, sg))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.ndimage.gaussian_filter1d(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.ndimage.gaussian_filter1d(scores, 1))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scores, 1) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.ndimage.gaussian_filter1d(np.digitize(scores, bins), 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(np.argsort(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.signal.csd(scores, baseline)[1], 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.signal.spectrogram(scores)[2], 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(np.abs(scipy.signal.hilbert(scores)), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(np.abs(np.fft.rfft(scores)), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(np.convolve(scores, kernel), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(np.interp(grid, xp, scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.signal.detrend(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.signal.lfilter(b, a, scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.signal.resample(scores, 8), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.signal.decimate(scores, 2), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.signal.medfilt(scores, 3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.signal.wiener(scores, 3), 1))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(psd, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.ndimage.gaussian_filter1d(uids, 1), weights=scipy.ndimage.gaussian_filter1d(weights, 1))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC059"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049",
                     "INC050", "INC051", "INC052", "INC053",
                     "INC054", "INC055", "INC056", "INC057",
                     "INC058"):
            self.assertNotIn(rule, rule_ids(report))

    def test_gaussian_analysis_or_unproven_not_flagged_inc059(self):
        # Gaussian smoothing only for logging/
        # analysis (including a dominant-entry
        # argmax and a mean entry), one value per
        # miner from that miner's own history, and
        # a scalar entry extraction are correct
        # idioms. scores.gaussian_filter1d,
        # foo.gaussian_filter1d, np.gaussian_filter1d,
        # scipy.signal.gaussian_filter1d, and a bare
        # gaussian_filter1d name do not prove the
        # API; a missing input or sigma, a literal
        # sigma=0/negative/str, axis=1/str,
        # order negative/float, an unknown mode, a
        # str cval, truncate<=0 (identity),
        # radius=0 (identity)/float, an extra
        # positional argument (radius is
        # keyword-only), or an unknown or duplicated
        # keyword is not a provable call; Gaussian
        # smoothing an unknown series through a
        # neutral variable or the UID list itself
        # is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger):\n"
                "    logger.info('g %s', scipy.ndimage.gaussian_filter1d(scores, 1))\n"
                "    logger.info('dom %s', np.argmax(scipy.ndimage.gaussian_filter1d(scores, 1)))\n"
                "    logger.info('mean %s', np.mean(scipy.ndimage.gaussian_filter1d(scores, 1)))\n"
                "    weights = [np.mean(scipy.ndimage.gaussian_filter1d(h, 1)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.ndimage.gaussian_filter1d(h, 1)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.ndimage.gaussian_filter1d(scores, 1)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.gaussian_filter1d(1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.gaussian_filter1d(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gaussian_filter1d(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.gaussian_filter1d(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=gaussian_filter1d(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scores, 0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scores, -1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scores, '1'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scores, 1, axis=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scores, 1, axis='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scores, 1, order=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scores, 1, order=1.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scores, 1, mode='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scores, 1, mode='constant', cval='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scores, 1, truncate=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scores, 1, truncate=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scores, 1, radius=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scores, 1, radius=1.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scores, 1, -1, 0, None, 'reflect', 0.0, 4.0, 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scores, 1, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scores, 1, sigma=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(uids, 1))\n"
                "    vals = scipy.ndimage.gaussian_filter1d(values, 1)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC059", rule_ids(report))

    def test_gaussian_reassigned_or_transformed_not_flagged_inc059(self):
        # Reassigning plain weights, a sorted
        # Gaussian-smoothed vector (INC022 only), a
        # sliced one (INC024 only), a cumulatively
        # summed one (INC030 only), an argsorted
        # one (INC033 only), a differenced one
        # (INC032 only), a Welch PSD of one
        # (INC050 only), a spectrogram of one
        # (INC052 only), a Hilbert envelope of one
        # (INC049 only), a cross-spectrum of one
        # (INC051 only), a detrended one (INC053
        # only), a filtered one (INC054 only), a
        # resampled one (INC055 only), a decimated
        # one (INC056 only), a median-filtered one
        # (INC057 only), a Wiener-filtered one
        # (INC058 only), Gaussian smoothing a bare
        # successive diff (INC032 only), and the
        # pattern in a test file: none fire
        # INC059.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a):\n"
                "    logger.info('g %s', scipy.ndimage.gaussian_filter1d(scores, 1))\n"
                "    weights = scipy.ndimage.gaussian_filter1d(scores, 1)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.ndimage.gaussian_filter1d(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scores, 1)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.ndimage.gaussian_filter1d(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.ndimage.gaussian_filter1d(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.ndimage.gaussian_filter1d(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.ndimage.gaussian_filter1d(scores, 1))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.ndimage.gaussian_filter1d(scores, 1))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.ndimage.gaussian_filter1d(scores, 1))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.ndimage.gaussian_filter1d(scores, 1), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.ndimage.gaussian_filter1d(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.ndimage.gaussian_filter1d(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.ndimage.gaussian_filter1d(scores, 1), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.ndimage.gaussian_filter1d(scores, 1), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.ndimage.gaussian_filter1d(scores, 1), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.ndimage.gaussian_filter1d(scores, 1), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(np.diff(scores), 1))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.ndimage.gaussian_filter1d(scores, 1))\n"
            ),
        })
        self.assertNotIn("INC059", rule_ids(report))
        for rule in ("INC022", "INC024", "INC030", "INC032",
                     "INC033", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055",
                     "INC056", "INC057", "INC058"):
            self.assertIn(rule, rule_ids(report))


    def test_uniform_filtered_weights_flagged_inc060(self):
        # Uniform-filtered scores sent as weights:
        # exactly one medium INC060 at the first
        # uniform_filter1d line, across
        # scipy.ndimage/ndimage/keyword/full-signature/
        # variable-size/abs/sqrt/power forms, a
        # uniform_filter1d of a digitize/argsort/
        # cross-spectral/spectrogram/Hilbert/FFT/
        # convolution/interpolation/detrend/filter/
        # resample/decimate/medfilt/wiener/gaussian
        # result (and of a Welch result through a
        # neutral variable), and a uniform_filter1d
        # on the UID side after it. Inner rules must
        # not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp, sz):\n"
                "    vals = scipy.ndimage.uniform_filter1d(scores, 3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=ndimage.uniform_filter1d(weights, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(input=scores, size=3, axis=-1, mode='nearest', cval=0.0, origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 3, 0, None, 'reflect', 0.0, -1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, sz))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.ndimage.uniform_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.ndimage.uniform_filter1d(scores, 3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 3) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.ndimage.uniform_filter1d(np.digitize(scores, bins), 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(np.argsort(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.signal.csd(scores, baseline)[1], 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.signal.spectrogram(scores)[2], 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(np.abs(scipy.signal.hilbert(scores)), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(np.abs(np.fft.rfft(scores)), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(np.convolve(scores, kernel), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(np.interp(grid, xp, scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.signal.detrend(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.signal.lfilter(b, a, scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.signal.resample(scores, 8), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.signal.decimate(scores, 2), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.signal.medfilt(scores, 3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.signal.wiener(scores, 3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.ndimage.gaussian_filter1d(scores, 1), 3))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(psd, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.ndimage.uniform_filter1d(uids, 3), weights=scipy.ndimage.uniform_filter1d(weights, 3))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC060"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049",
                     "INC050", "INC051", "INC052", "INC053",
                     "INC054", "INC055", "INC056", "INC057",
                     "INC058", "INC059"):
            self.assertNotIn(rule, rule_ids(report))

    def test_uniform_analysis_or_unproven_not_flagged_inc060(self):
        # Uniform filtering only for logging/
        # analysis (including a dominant-entry
        # argmax and a mean entry), one value per
        # miner from that miner's own history, and
        # a scalar entry extraction are correct
        # idioms. scores.uniform_filter1d,
        # foo.uniform_filter1d, np.uniform_filter1d,
        # scipy.signal.uniform_filter1d, and a bare
        # uniform_filter1d name do not prove the
        # API; a missing input or size, a literal
        # size=1 (identity)/0/negative/float/str,
        # axis=1/str, an unknown mode, a str cval,
        # an origin outside the valid range for a
        # literal size or origin float/str, an
        # extra positional argument, or an unknown
        # or duplicated keyword is not a provable
        # call; uniform filtering an unknown series
        # through a neutral variable or the UID
        # list itself is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger):\n"
                "    logger.info('u %s', scipy.ndimage.uniform_filter1d(scores, 3))\n"
                "    logger.info('dom %s', np.argmax(scipy.ndimage.uniform_filter1d(scores, 3)))\n"
                "    logger.info('mean %s', np.mean(scipy.ndimage.uniform_filter1d(scores, 3)))\n"
                "    weights = [np.mean(scipy.ndimage.uniform_filter1d(h, 3)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.ndimage.uniform_filter1d(h, 3)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.ndimage.uniform_filter1d(scores, 3)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.uniform_filter1d(3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.uniform_filter1d(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.uniform_filter1d(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.uniform_filter1d(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=uniform_filter1d(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, -3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 2.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, '3'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 3, axis=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 3, axis='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 3, mode='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 3, mode='constant', cval='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 3, origin=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 3, origin=-2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 3, origin=1.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 3, origin='1'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 3, -1, None, 'reflect', 0.0, 0, 9))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 3, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 3, size=5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(uids, 3))\n"
                "    vals = scipy.ndimage.uniform_filter1d(values, 3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC060", rule_ids(report))

    def test_uniform_reassigned_or_transformed_not_flagged_inc060(self):
        # Reassigning plain weights, a sorted
        # uniform-filtered vector (INC022 only), a
        # sliced one (INC024 only), a cumulatively
        # summed one (INC030 only), an argsorted
        # one (INC033 only), a differenced one
        # (INC032 only), a Welch PSD of one
        # (INC050 only), a spectrogram of one
        # (INC052 only), a Hilbert envelope of one
        # (INC049 only), a cross-spectrum of one
        # (INC051 only), a detrended one (INC053
        # only), a filtered one (INC054 only), a
        # resampled one (INC055 only), a decimated
        # one (INC056 only), a median-filtered one
        # (INC057 only), a Wiener-filtered one
        # (INC058 only), a Gaussian-smoothed one
        # (INC059 only), uniform filtering a bare
        # successive diff (INC032 only), and the
        # pattern in a test file: none fire
        # INC060.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a):\n"
                "    logger.info('u %s', scipy.ndimage.uniform_filter1d(scores, 3))\n"
                "    weights = scipy.ndimage.uniform_filter1d(scores, 3)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.ndimage.uniform_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 3)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.ndimage.uniform_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.ndimage.uniform_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.ndimage.uniform_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.ndimage.uniform_filter1d(scores, 3))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.ndimage.uniform_filter1d(scores, 3))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.ndimage.uniform_filter1d(scores, 3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.ndimage.uniform_filter1d(scores, 3), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.ndimage.uniform_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.ndimage.uniform_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.ndimage.uniform_filter1d(scores, 3), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.ndimage.uniform_filter1d(scores, 3), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.ndimage.uniform_filter1d(scores, 3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.ndimage.uniform_filter1d(scores, 3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.ndimage.uniform_filter1d(scores, 3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(np.diff(scores), 3))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 3))\n"
            ),
        })
        self.assertNotIn("INC060", rule_ids(report))
        for rule in ("INC022", "INC024", "INC030", "INC032",
                     "INC033", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055",
                     "INC056", "INC057", "INC058", "INC059"):
            self.assertIn(rule, rule_ids(report))

    def test_maximum_filtered_weights_flagged_inc061(self):
        # Maximum-filtered scores sent as weights:
        # exactly one medium INC061 at the first
        # maximum_filter1d line, across
        # scipy.ndimage/ndimage/keyword/full-signature/
        # variable-size/abs/sqrt/power forms, a
        # maximum_filter1d of a digitize/argsort/
        # cross-spectral/spectrogram/Hilbert/FFT/
        # convolution/interpolation/detrend/filter/
        # resample/decimate/medfilt/wiener/gaussian/
        # uniform
        # result (and of a Welch result through a
        # neutral variable), and a maximum_filter1d
        # on the UID side after it. Inner rules must
        # not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp, sz):\n"
                "    vals = scipy.ndimage.maximum_filter1d(scores, 3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=ndimage.maximum_filter1d(weights, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(input=scores, size=3, axis=-1, mode='nearest', cval=0.0, origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scores, 3, 0, None, 'reflect', 0.0, -1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scores, sz))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.ndimage.maximum_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.ndimage.maximum_filter1d(scores, 3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scores, 3) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.ndimage.maximum_filter1d(np.digitize(scores, bins), 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(np.argsort(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.signal.csd(scores, baseline)[1], 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.signal.spectrogram(scores)[2], 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(np.abs(scipy.signal.hilbert(scores)), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(np.abs(np.fft.rfft(scores)), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(np.convolve(scores, kernel), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(np.interp(grid, xp, scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.signal.detrend(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.signal.lfilter(b, a, scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.signal.resample(scores, 8), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.signal.decimate(scores, 2), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.signal.medfilt(scores, 3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.signal.wiener(scores, 3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.ndimage.gaussian_filter1d(scores, 1), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.ndimage.uniform_filter1d(scores, 3), 3))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(psd, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.ndimage.maximum_filter1d(uids, 3), weights=scipy.ndimage.maximum_filter1d(weights, 3))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC061"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049",
                     "INC050", "INC051", "INC052", "INC053",
                     "INC054", "INC055", "INC056", "INC057",
                     "INC058", "INC059", "INC060"):
            self.assertNotIn(rule, rule_ids(report))

    def test_maximum_analysis_or_unproven_not_flagged_inc061(self):
        # Maximum filtering only for logging/
        # analysis (including a dominant-entry
        # argmax and a mean entry), one value per
        # miner from that miner's own history, and
        # a scalar entry extraction are correct
        # idioms. scores.maximum_filter1d,
        # foo.maximum_filter1d, np.maximum_filter1d,
        # scipy.signal.maximum_filter1d, and a bare
        # maximum_filter1d name do not prove the
        # API; a missing input or size, a literal
        # size=1 (identity)/0/negative/float/str,
        # axis=1/str, an unknown mode, a str cval,
        # an origin outside the valid range for a
        # literal size or origin float/str, an
        # extra positional argument, or an unknown
        # or duplicated keyword is not a provable
        # call; maximum filtering an unknown series
        # through a neutral variable or the UID
        # list itself is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger):\n"
                "    logger.info('m %s', scipy.ndimage.maximum_filter1d(scores, 3))\n"
                "    logger.info('dom %s', np.argmax(scipy.ndimage.maximum_filter1d(scores, 3)))\n"
                "    logger.info('mean %s', np.mean(scipy.ndimage.maximum_filter1d(scores, 3)))\n"
                "    weights = [np.mean(scipy.ndimage.maximum_filter1d(h, 3)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.ndimage.maximum_filter1d(h, 3)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.ndimage.maximum_filter1d(scores, 3)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.maximum_filter1d(3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.maximum_filter1d(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.maximum_filter1d(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.maximum_filter1d(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=maximum_filter1d(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scores, 0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scores, -3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scores, 2.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scores, '3'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scores, True))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scores, 3, axis=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scores, 3, axis='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scores, 3, mode='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scores, 3, mode='constant', cval='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scores, 3, origin=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scores, 3, origin=-2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scores, 3, origin=1.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scores, 3, origin='1'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scores, 3, -1, None, 'reflect', 0.0, 0, 9))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scores, 3, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scores, 3, size=5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(uids, 3))\n"
                "    vals = scipy.ndimage.maximum_filter1d(values, 3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC061", rule_ids(report))

    def test_maximum_reassigned_or_transformed_not_flagged_inc061(self):
        # Reassigning plain weights, a sorted
        # maximum-filtered vector (INC022 only), a
        # sliced one (INC024 only), a cumulatively
        # summed one (INC030 only), an argsorted
        # one (INC033 only), a differenced one
        # (INC032 only), a Welch PSD of one
        # (INC050 only), a spectrogram of one
        # (INC052 only), a Hilbert envelope of one
        # (INC049 only), a cross-spectrum of one
        # (INC051 only), a detrended one (INC053
        # only), a filtered one (INC054 only), a
        # resampled one (INC055 only), a decimated
        # one (INC056 only), a median-filtered one
        # (INC057 only), a Wiener-filtered one
        # (INC058 only), a Gaussian-smoothed one
        # (INC059 only), a uniform-filtered one
        # (INC060 only), maximum filtering a bare
        # successive diff (INC032 only), and the
        # pattern in a test file: none fire
        # INC061.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a):\n"
                "    logger.info('m %s', scipy.ndimage.maximum_filter1d(scores, 3))\n"
                "    weights = scipy.ndimage.maximum_filter1d(scores, 3)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.ndimage.maximum_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scores, 3)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.ndimage.maximum_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.ndimage.maximum_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.ndimage.maximum_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.ndimage.maximum_filter1d(scores, 3))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.ndimage.maximum_filter1d(scores, 3))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.ndimage.maximum_filter1d(scores, 3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.ndimage.maximum_filter1d(scores, 3), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.ndimage.maximum_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.ndimage.maximum_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.ndimage.maximum_filter1d(scores, 3), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.ndimage.maximum_filter1d(scores, 3), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.ndimage.maximum_filter1d(scores, 3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.ndimage.maximum_filter1d(scores, 3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.ndimage.maximum_filter1d(scores, 3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.ndimage.maximum_filter1d(scores, 3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(np.diff(scores), 3))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.ndimage.maximum_filter1d(scores, 3))\n"
            ),
        })
        self.assertNotIn("INC061", rule_ids(report))
        for rule in ("INC022", "INC024", "INC030", "INC032",
                     "INC033", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055",
                     "INC056", "INC057", "INC058", "INC059", "INC060"):
            self.assertIn(rule, rule_ids(report))

    def test_minimum_filtered_weights_flagged_inc062(self):
        # Minimum-filtered scores sent as weights:
        # exactly one medium INC062 at the first
        # minimum_filter1d line, across
        # scipy.ndimage/ndimage/keyword/full-signature/
        # variable-size/abs/sqrt/power forms, a
        # minimum_filter1d of a digitize/argsort/
        # cross-spectral/spectrogram/Hilbert/FFT/
        # convolution/interpolation/detrend/filter/
        # resample/decimate/medfilt/wiener/gaussian/
        # uniform/maximum
        # result (and of a Welch result through a
        # neutral variable), and a minimum_filter1d
        # on the UID side after it. Inner rules must
        # not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp, sz):\n"
                "    vals = scipy.ndimage.minimum_filter1d(scores, 3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=ndimage.minimum_filter1d(weights, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(input=scores, size=3, axis=-1, mode='nearest', cval=0.0, origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scores, 3, 0, None, 'reflect', 0.0, -1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scores, sz))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.ndimage.minimum_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.ndimage.minimum_filter1d(scores, 3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scores, 3) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.ndimage.minimum_filter1d(np.digitize(scores, bins), 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(np.argsort(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.signal.csd(scores, baseline)[1], 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.signal.spectrogram(scores)[2], 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(np.abs(scipy.signal.hilbert(scores)), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(np.abs(np.fft.rfft(scores)), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(np.convolve(scores, kernel), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(np.interp(grid, xp, scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.signal.detrend(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.signal.lfilter(b, a, scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.signal.resample(scores, 8), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.signal.decimate(scores, 2), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.signal.medfilt(scores, 3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.signal.wiener(scores, 3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.ndimage.gaussian_filter1d(scores, 1), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.ndimage.uniform_filter1d(scores, 3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.ndimage.maximum_filter1d(scores, 3), 3))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(psd, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.ndimage.minimum_filter1d(uids, 3), weights=scipy.ndimage.minimum_filter1d(weights, 3))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC062"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049",
                     "INC050", "INC051", "INC052", "INC053",
                     "INC054", "INC055", "INC056", "INC057",
                     "INC058", "INC059", "INC060", "INC061"):
            self.assertNotIn(rule, rule_ids(report))

    def test_minimum_analysis_or_unproven_not_flagged_inc062(self):
        # Minimum filtering only for logging/
        # analysis (including a dominant-entry
        # argmax and a mean entry), one value per
        # miner from that miner's own history, and
        # a scalar entry extraction are correct
        # idioms. scores.minimum_filter1d,
        # foo.minimum_filter1d, np.minimum_filter1d,
        # scipy.signal.minimum_filter1d, and a bare
        # minimum_filter1d name do not prove the
        # API; a missing input or size, a literal
        # size=1 (identity)/0/negative/float/str,
        # axis=1/str, an unknown mode, a str cval,
        # an origin outside the valid range for a
        # literal size or origin float/str, an
        # extra positional argument, or an unknown
        # or duplicated keyword is not a provable
        # call; minimum filtering an unknown series
        # through a neutral variable or the UID
        # list itself is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger):\n"
                "    logger.info('m %s', scipy.ndimage.minimum_filter1d(scores, 3))\n"
                "    logger.info('dom %s', np.argmax(scipy.ndimage.minimum_filter1d(scores, 3)))\n"
                "    logger.info('mean %s', np.mean(scipy.ndimage.minimum_filter1d(scores, 3)))\n"
                "    weights = [np.mean(scipy.ndimage.minimum_filter1d(h, 3)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.ndimage.minimum_filter1d(h, 3)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.ndimage.minimum_filter1d(scores, 3)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.minimum_filter1d(3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.minimum_filter1d(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.minimum_filter1d(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.minimum_filter1d(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=minimum_filter1d(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scores, 0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scores, -3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scores, 2.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scores, '3'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scores, True))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scores, 3, axis=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scores, 3, axis='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scores, 3, mode='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scores, 3, mode='constant', cval='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scores, 3, origin=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scores, 3, origin=-2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scores, 3, origin=1.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scores, 3, origin='1'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scores, 3, -1, None, 'reflect', 0.0, 0, 9))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scores, 3, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scores, 3, size=5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(uids, 3))\n"
                "    vals = scipy.ndimage.minimum_filter1d(values, 3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC062", rule_ids(report))

    def test_minimum_reassigned_or_transformed_not_flagged_inc062(self):
        # Reassigning plain weights, a sorted
        # minimum-filtered vector (INC022 only), a
        # sliced one (INC024 only), a cumulatively
        # summed one (INC030 only), an argsorted
        # one (INC033 only), a differenced one
        # (INC032 only), a Welch PSD of one
        # (INC050 only), a spectrogram of one
        # (INC052 only), a Hilbert envelope of one
        # (INC049 only), a cross-spectrum of one
        # (INC051 only), a detrended one (INC053
        # only), a filtered one (INC054 only), a
        # resampled one (INC055 only), a decimated
        # one (INC056 only), a median-filtered one
        # (INC057 only), a Wiener-filtered one
        # (INC058 only), a Gaussian-smoothed one
        # (INC059 only), a uniform-filtered one
        # (INC060 only), a maximum-filtered one
        # (INC061 only), minimum filtering a bare
        # successive diff (INC032 only), and the
        # pattern in a test file: none fire
        # INC062.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a):\n"
                "    logger.info('m %s', scipy.ndimage.minimum_filter1d(scores, 3))\n"
                "    weights = scipy.ndimage.minimum_filter1d(scores, 3)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.ndimage.minimum_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scores, 3)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.ndimage.minimum_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.ndimage.minimum_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.ndimage.minimum_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.ndimage.minimum_filter1d(scores, 3))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.ndimage.minimum_filter1d(scores, 3))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.ndimage.minimum_filter1d(scores, 3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.ndimage.minimum_filter1d(scores, 3), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.ndimage.minimum_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.ndimage.minimum_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.ndimage.minimum_filter1d(scores, 3), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.ndimage.minimum_filter1d(scores, 3), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.ndimage.minimum_filter1d(scores, 3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.ndimage.minimum_filter1d(scores, 3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.ndimage.minimum_filter1d(scores, 3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.ndimage.minimum_filter1d(scores, 3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.ndimage.minimum_filter1d(scores, 3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(np.diff(scores), 3))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.ndimage.minimum_filter1d(scores, 3))\n"
            ),
        })
        self.assertNotIn("INC062", rule_ids(report))
        for rule in ("INC022", "INC024", "INC030", "INC032",
                     "INC033", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055",
                     "INC056", "INC057", "INC058", "INC059", "INC060", "INC061"):
            self.assertIn(rule, rule_ids(report))


    def test_percentile_filtered_weights_flagged_inc063(self):
        # Percentile-filtered scores sent as
        # weights: exactly one medium INC063 at the
        # first percentile_filter line, across
        # scipy.ndimage/ndimage/keyword/full-
        # signature/footprint/size-tuple/variable-
        # percentile-and-size/abs/sqrt/power forms,
        # a percentile_filter of a digitize/
        # argsort/cross-spectral/spectrogram/
        # Hilbert/FFT/convolution/interpolation/
        # detrend/filter/resample/decimate/medfilt/
        # wiener/gaussian/uniform/maximum/minimum
        # result (and of a Welch result through a
        # neutral variable), and a
        # percentile_filter on the UID side after
        # it. Inner rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp, sz, pct, fp):\n"
                "    vals = scipy.ndimage.percentile_filter(scores, 75, size=3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=ndimage.percentile_filter(weights, percentile=25, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(input=scores, percentile=75, size=3, footprint=None, output=None, mode='nearest', cval=0.0, origin=1, axes=(0,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, 3, None, None, 'reflect', 0.0, -1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, footprint=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, footprint=np.ones(3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, pct, size=sz))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 62.5, size=(3,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.ndimage.percentile_filter(scores, 75, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.ndimage.percentile_filter(scores, 75, size=3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, size=3) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.ndimage.percentile_filter(np.digitize(scores, bins), 75, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(np.argsort(scores), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.signal.csd(scores, baseline)[1], 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.signal.spectrogram(scores)[2], 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(np.abs(scipy.signal.hilbert(scores)), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(np.abs(np.fft.rfft(scores)), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(np.convolve(scores, kernel), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(np.interp(grid, xp, scores), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.signal.detrend(scores), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.signal.lfilter(b, a, scores), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.signal.resample(scores, 8), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.signal.decimate(scores, 2), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.signal.medfilt(scores, 3), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.signal.wiener(scores, 3), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.ndimage.gaussian_filter1d(scores, 1), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.ndimage.uniform_filter1d(scores, 3), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.ndimage.maximum_filter1d(scores, 3), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.ndimage.minimum_filter1d(scores, 3), 75, size=3))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(psd, 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.ndimage.percentile_filter(uids, 75, size=3), weights=scipy.ndimage.percentile_filter(weights, 75, size=3))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC063"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049",
                     "INC050", "INC051", "INC052", "INC053",
                     "INC054", "INC055", "INC056", "INC057",
                     "INC058", "INC059", "INC060", "INC061",
                     "INC062"):
            self.assertNotIn(rule, rule_ids(report))

    def test_percentile_analysis_or_unproven_not_flagged_inc063(self):
        # Percentile filtering only for logging/
        # analysis (including a dominant-entry
        # argmax and a mean entry), one value per
        # miner from that miner's own history, and
        # a scalar entry extraction are correct
        # idioms. scores.percentile_filter,
        # foo.percentile_filter,
        # np.percentile_filter,
        # scipy.signal.percentile_filter, and a
        # bare percentile_filter name do not prove
        # the API; a missing input or percentile,
        # neither size nor footprint, a literal
        # percentile outside 0..100 or str/bool/
        # None, a literal size=1 (identity)/0/
        # negative/float/str/bool or a size
        # sequence that is not one integer >= 2, a
        # footprint with fewer than two nonzero
        # entries or a nested/str footprint, a
        # literal axes other than the miner axis,
        # an unknown mode, a str cval, an origin
        # outside the valid range for a literal
        # window or origin float/str, an extra
        # positional argument, or an unknown or
        # duplicated keyword is not a provable
        # call; percentile filtering an unknown
        # series through a neutral variable or the
        # UID list itself is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger):\n"
                "    logger.info('p %s', scipy.ndimage.percentile_filter(scores, 75, size=3))\n"
                "    logger.info('dom %s', np.argmax(scipy.ndimage.percentile_filter(scores, 75, size=3)))\n"
                "    logger.info('mean %s', np.mean(scipy.ndimage.percentile_filter(scores, 75, size=3)))\n"
                "    weights = [np.mean(scipy.ndimage.percentile_filter(h, 75, size=3)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.ndimage.percentile_filter(h, 75, size=3)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.ndimage.percentile_filter(scores, 75, size=3)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.percentile_filter(75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.percentile_filter(scores, 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.percentile_filter(scores, 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.percentile_filter(scores, 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=percentile_filter(scores, 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(percentile=75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, size=None, footprint=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, -1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 101, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, '75', size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, True, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, None, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, size=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, size=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, size=-3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, size=2.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, size='3'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, size=True))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, size=(1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, size=(3, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, size=()))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, footprint=[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, footprint=[0, 1, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, footprint=[0, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, footprint='abc'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, footprint=((1, 1, 1),)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, size=3, axes=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, size=3, axes=(1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, size=3, axes=()))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, size=3, axes=(0, 0)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, size=3, axes='0'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, size=3, mode='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, size=3, mode='constant', cval='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, size=3, origin=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, size=3, origin=-2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, size=3, origin=1.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, size=3, origin='1'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, 3, None, None, 'reflect', 0.0, 0, 9))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, size=3, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, 3, size=5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(uids, 75, size=3))\n"
                "    vals = scipy.ndimage.percentile_filter(values, 75, size=3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC063", rule_ids(report))

    def test_percentile_reassigned_or_transformed_not_flagged_inc063(self):
        # Reassigning plain weights, a sorted
        # percentile-filtered vector (INC022 only),
        # a sliced one (INC024 only), a
        # cumulatively summed one (INC030 only),
        # an argsorted one (INC033 only), a
        # differenced one (INC032 only), a Welch
        # PSD of one (INC050 only), a spectrogram
        # of one (INC052 only), a Hilbert envelope
        # of one (INC049 only), a cross-spectrum
        # of one (INC051 only), a detrended one
        # (INC053 only), a filtered one (INC054
        # only), a resampled one (INC055 only), a
        # decimated one (INC056 only), a
        # median-filtered one (INC057 only), a
        # Wiener-filtered one (INC058 only), a
        # Gaussian-smoothed one (INC059 only), a
        # uniform-filtered one (INC060 only), a
        # maximum-filtered one (INC061 only), a
        # minimum-filtered one (INC062 only),
        # percentile filtering a bare successive
        # diff (INC032 only), and the pattern in a
        # test file: none fire INC063.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a):\n"
                "    logger.info('p %s', scipy.ndimage.percentile_filter(scores, 75, size=3))\n"
                "    weights = scipy.ndimage.percentile_filter(scores, 75, size=3)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.ndimage.percentile_filter(scores, 75, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, size=3)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.ndimage.percentile_filter(scores, 75, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.ndimage.percentile_filter(scores, 75, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.ndimage.percentile_filter(scores, 75, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.ndimage.percentile_filter(scores, 75, size=3))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.ndimage.percentile_filter(scores, 75, size=3))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.ndimage.percentile_filter(scores, 75, size=3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.ndimage.percentile_filter(scores, 75, size=3), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.ndimage.percentile_filter(scores, 75, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.ndimage.percentile_filter(scores, 75, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.ndimage.percentile_filter(scores, 75, size=3), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.ndimage.percentile_filter(scores, 75, size=3), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.ndimage.percentile_filter(scores, 75, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.ndimage.percentile_filter(scores, 75, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.ndimage.percentile_filter(scores, 75, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.ndimage.percentile_filter(scores, 75, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.ndimage.percentile_filter(scores, 75, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.ndimage.percentile_filter(scores, 75, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(np.diff(scores), 75, size=3))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.ndimage.percentile_filter(scores, 75, size=3))\n"
            ),
        })
        self.assertNotIn("INC063", rule_ids(report))
        for rule in ("INC022", "INC024", "INC030", "INC032",
                     "INC033", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055",
                     "INC056", "INC057", "INC058", "INC059", "INC060",
                     "INC061", "INC062"):
            self.assertIn(rule, rule_ids(report))

    def test_rank_filtered_weights_flagged_inc064(self):
        # Rank-filtered scores sent as
        # weights: exactly one medium INC064 at the
        # first rank_filter line, across
        # scipy.ndimage/ndimage/keyword/full-
        # signature/footprint/size-tuple/variable-
        # rank-and-size/abs/sqrt/power forms,
        # a rank_filter of a digitize/
        # argsort/cross-spectral/spectrogram/
        # Hilbert/FFT/convolution/interpolation/
        # detrend/filter/resample/decimate/medfilt/
        # wiener/gaussian/uniform/maximum/minimum/
        # percentile
        # result (and of a Welch result through a
        # neutral variable), and a
        # rank_filter on the UID side after
        # it. Inner rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp, sz, rk, fp):\n"
                "    vals = scipy.ndimage.rank_filter(scores, 1, size=3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=ndimage.rank_filter(weights, rank=0, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(input=scores, rank=1, size=3, footprint=None, output=None, mode='nearest', cval=0.0, origin=1, axes=(0,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, 3, None, None, 'reflect', 0.0, -1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, footprint=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, footprint=np.ones(3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, rk, size=sz))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, -1, size=(3,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.ndimage.rank_filter(scores, 1, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.ndimage.rank_filter(scores, 1, size=3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, size=3) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.ndimage.rank_filter(np.digitize(scores, bins), 1, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(np.argsort(scores), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.signal.csd(scores, baseline)[1], 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.signal.spectrogram(scores)[2], 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(np.abs(scipy.signal.hilbert(scores)), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(np.abs(np.fft.rfft(scores)), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(np.convolve(scores, kernel), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(np.interp(grid, xp, scores), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.signal.detrend(scores), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.signal.lfilter(b, a, scores), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.signal.resample(scores, 8), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.signal.decimate(scores, 2), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.signal.medfilt(scores, 3), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.signal.wiener(scores, 3), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.ndimage.gaussian_filter1d(scores, 1), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.ndimage.uniform_filter1d(scores, 3), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.ndimage.maximum_filter1d(scores, 3), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.ndimage.minimum_filter1d(scores, 3), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.ndimage.percentile_filter(scores, 75, size=3), 1, size=3))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(psd, 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.ndimage.rank_filter(uids, 1, size=3), weights=scipy.ndimage.rank_filter(weights, 1, size=3))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC064"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049",
                     "INC050", "INC051", "INC052", "INC053",
                     "INC054", "INC055", "INC056", "INC057",
                     "INC058", "INC059", "INC060", "INC061",
                     "INC062", "INC063"):
            self.assertNotIn(rule, rule_ids(report))

    def test_rank_analysis_or_unproven_not_flagged_inc064(self):
        # Rank filtering only for logging/
        # analysis (including a dominant-entry
        # argmax and a mean entry), one value per
        # miner from that miner's own history, and
        # a scalar entry extraction are correct
        # idioms. scores.rank_filter,
        # foo.rank_filter,
        # np.rank_filter,
        # scipy.signal.rank_filter, and a
        # bare rank_filter name (and a
        # median_filter form) do not prove
        # the API; a missing input or rank,
        # neither size nor footprint, a literal
        # rank outside the window or float/str/bool/
        # None, a literal size=1 (identity)/0/
        # negative/float/str/bool or a size
        # sequence that is not one integer >= 2, a
        # footprint with fewer than two nonzero
        # entries or a nested/str footprint, a
        # literal axes other than the miner axis,
        # an unknown mode, a str cval, an origin
        # outside the valid range for a literal
        # window or origin float/str, an extra
        # positional argument, or an unknown or
        # duplicated keyword is not a provable
        # call; rank filtering an unknown
        # series through a neutral variable or the
        # UID list itself is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger):\n"
                "    logger.info('r %s', scipy.ndimage.rank_filter(scores, 1, size=3))\n"
                "    logger.info('dom %s', np.argmax(scipy.ndimage.rank_filter(scores, 1, size=3)))\n"
                "    logger.info('mean %s', np.mean(scipy.ndimage.rank_filter(scores, 1, size=3)))\n"
                "    weights = [np.mean(scipy.ndimage.rank_filter(h, 1, size=3)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.ndimage.rank_filter(h, 1, size=3)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.ndimage.rank_filter(scores, 1, size=3)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.rank_filter(1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.rank_filter(scores, 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.rank_filter(scores, 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.rank_filter(scores, 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=rank_filter(scores, 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(rank=1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, size=None, footprint=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 3, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, -4, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, '1', size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, True, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, None, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1.0, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 2, footprint=[1, 0, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, -3, footprint=[1, 0, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, size=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, size=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, size=-3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, size=2.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, size='3'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, size=True))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, size=(1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, size=(3, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, size=()))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, footprint=[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, footprint=[0, 1, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, footprint=[0, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, footprint='abc'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, footprint=((1, 1, 1),)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, size=3, axes=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, size=3, axes=(1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, size=3, axes=()))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, size=3, axes=(0, 0)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, size=3, axes='0'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, size=3, mode='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, size=3, mode='constant', cval='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, size=3, origin=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, size=3, origin=-2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, size=3, origin=1.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, size=3, origin='1'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, 3, None, None, 'reflect', 0.0, 0, 9))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, size=3, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, 3, size=5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(uids, 1, size=3))\n"
                "    vals = scipy.ndimage.rank_filter(values, 1, size=3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC064", rule_ids(report))

    def test_rank_reassigned_or_transformed_not_flagged_inc064(self):
        # Reassigning plain weights, a sorted
        # rank-filtered vector (INC022 only),
        # a sliced one (INC024 only), a
        # cumulatively summed one (INC030 only),
        # an argsorted one (INC033 only), a
        # differenced one (INC032 only), a Welch
        # PSD of one (INC050 only), a spectrogram
        # of one (INC052 only), a Hilbert envelope
        # of one (INC049 only), a cross-spectrum
        # of one (INC051 only), a detrended one
        # (INC053 only), a filtered one (INC054
        # only), a resampled one (INC055 only), a
        # decimated one (INC056 only), a
        # median-filtered one (INC057 only), a
        # Wiener-filtered one (INC058 only), a
        # Gaussian-smoothed one (INC059 only), a
        # uniform-filtered one (INC060 only), a
        # maximum-filtered one (INC061 only), a
        # minimum-filtered one (INC062 only), a
        # percentile-filtered one (INC063 only),
        # rank filtering a bare successive
        # diff (INC032 only), and the pattern in a
        # test file: none fire INC064.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a):\n"
                "    logger.info('r %s', scipy.ndimage.rank_filter(scores, 1, size=3))\n"
                "    weights = scipy.ndimage.rank_filter(scores, 1, size=3)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.ndimage.rank_filter(scores, 1, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, size=3)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.ndimage.rank_filter(scores, 1, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.ndimage.rank_filter(scores, 1, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.ndimage.rank_filter(scores, 1, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.ndimage.rank_filter(scores, 1, size=3))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.ndimage.rank_filter(scores, 1, size=3))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.ndimage.rank_filter(scores, 1, size=3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.ndimage.rank_filter(scores, 1, size=3), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.ndimage.rank_filter(scores, 1, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.ndimage.rank_filter(scores, 1, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.ndimage.rank_filter(scores, 1, size=3), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.ndimage.rank_filter(scores, 1, size=3), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.ndimage.rank_filter(scores, 1, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.ndimage.rank_filter(scores, 1, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.ndimage.rank_filter(scores, 1, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.ndimage.rank_filter(scores, 1, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.ndimage.rank_filter(scores, 1, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.ndimage.rank_filter(scores, 1, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.ndimage.rank_filter(scores, 1, size=3), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(np.diff(scores), 1, size=3))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.ndimage.rank_filter(scores, 1, size=3))\n"
            ),
        })
        self.assertNotIn("INC064", rule_ids(report))
        for rule in ("INC022", "INC024", "INC030", "INC032",
                     "INC033", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055",
                     "INC056", "INC057", "INC058", "INC059", "INC060",
                     "INC061", "INC062", "INC063"):
            self.assertIn(rule, rule_ids(report))


    def test_generic_filtered_weights_flagged_inc065(self):
        # Generic-filtered scores sent as
        # weights: exactly one medium INC065 at
        # the first generic_filter1d line, across
        # scipy.ndimage/ndimage/keyword/full-
        # signature/lambda/variable-function-and-
        # size/abs/sqrt/power forms, a
        # generic_filter1d of a digitize/argsort/
        # cross-spectral/spectrogram/Hilbert/FFT/
        # convolution/interpolation/detrend/
        # filter/resample/decimate/medfilt/wiener/
        # gaussian/uniform/maximum/minimum/
        # percentile/rank result (and of a Welch
        # result through a neutral variable), and
        # a generic_filter1d on the UID side after
        # it. Inner rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp, sz, fn):\n"
                "    vals = scipy.ndimage.generic_filter1d(scores, fn, 3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=ndimage.generic_filter1d(weights, function=fn, filter_size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(input=scores, function=fn, filter_size=3, axis=0, output=None, mode='nearest', cval=0.0, origin=1, extra_arguments=(), extra_keywords=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, 3, -1, None, 'reflect', 0.0, -1, (), None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, lambda i, o: o.__setitem__(slice(None), i.max()), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, lambda i, o, k: None, 3, extra_arguments=(1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, sz))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.ndimage.generic_filter1d(scores, fn, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.ndimage.generic_filter1d(scores, fn, 3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, 3) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.ndimage.generic_filter1d(np.digitize(scores, bins), fn, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(np.argsort(scores), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.signal.csd(scores, baseline)[1], fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.signal.spectrogram(scores)[2], fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(np.abs(scipy.signal.hilbert(scores)), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(np.abs(np.fft.rfft(scores)), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(np.convolve(scores, kernel), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(np.interp(grid, xp, scores), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.signal.detrend(scores), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.signal.lfilter(b, a, scores), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.signal.resample(scores, 8), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.signal.decimate(scores, 2), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.signal.medfilt(scores, 3), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.signal.wiener(scores, 3), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.ndimage.gaussian_filter1d(scores, 1), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.ndimage.uniform_filter1d(scores, 3), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.ndimage.maximum_filter1d(scores, 3), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.ndimage.minimum_filter1d(scores, 3), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.ndimage.percentile_filter(scores, 75, size=3), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.ndimage.rank_filter(scores, 1, size=3), fn, 3))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(psd, fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.ndimage.generic_filter1d(uids, fn, 3), weights=scipy.ndimage.generic_filter1d(weights, fn, 3))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC065"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049",
                     "INC050", "INC051", "INC052", "INC053",
                     "INC054", "INC055", "INC056", "INC057",
                     "INC058", "INC059", "INC060", "INC061",
                     "INC062", "INC063", "INC064"):
            self.assertNotIn(rule, rule_ids(report))

    def test_generic_analysis_or_unproven_not_flagged_inc065(self):
        # Generic filtering only for logging/
        # analysis (including a dominant-entry
        # argmax and a mean entry), one value per
        # miner from that miner's own history, and
        # a scalar entry extraction are correct
        # idioms. scores.generic_filter1d,
        # foo.generic_filter1d,
        # np.generic_filter1d,
        # scipy.signal.generic_filter1d, and a
        # bare generic_filter1d name (and a
        # median_filter form) do not prove the API;
        # a missing input, function, or
        # filter_size, a literal non-callable
        # function or a lambda that cannot accept
        # the input/output lines plus literal
        # extras, a literal filter_size <= 0 or
        # float/str/bool/None/tuple, a literal
        # axis other than the miner axis, an
        # unknown mode, a str cval, an origin
        # outside the valid range for a literal
        # filter_size or origin float/str, literal
        # extra_arguments that is not a tuple or
        # extra_keywords that is not a str-keyed
        # dict, an extra positional argument, or
        # an unknown or duplicated keyword is not
        # a provable call; generic filtering an
        # unknown series through a neutral
        # variable or the UID list itself is not
        # this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger, fn):\n"
                "    logger.info('g %s', scipy.ndimage.generic_filter1d(scores, fn, 3))\n"
                "    logger.info('dom %s', np.argmax(scipy.ndimage.generic_filter1d(scores, fn, 3)))\n"
                "    logger.info('mean %s', np.mean(scipy.ndimage.generic_filter1d(scores, fn, 3)))\n"
                "    weights = [np.mean(scipy.ndimage.generic_filter1d(h, fn, 3)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.ndimage.generic_filter1d(h, fn, 3)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.ndimage.generic_filter1d(scores, fn, 3)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.generic_filter1d(fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.generic_filter1d(scores, fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.generic_filter1d(scores, fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.generic_filter1d(scores, fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=generic_filter1d(scores, fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(function=fn, filter_size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, filter_size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, None, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, 'max', 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, 3, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, True, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, [fn], 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, lambda w: w.max(), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, lambda i, o, k: None, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, lambda i, o: None, 3, extra_arguments=(1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, lambda i, o: None, 3, extra_keywords={'k': 1}))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, lambda i, o, *, k: None, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, 0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, -3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, 3.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, '3'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, True))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, (3,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, 3, axis=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, 3, axis=-2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, 3, axis=0.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, 3, axis=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, 3, axis=(0,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, 3, mode='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, 3, mode='constant', cval='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, 3, origin=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, 3, origin=-2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, 3, origin=1.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, 3, origin='1'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, 3, extra_arguments=[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, 3, extra_arguments=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, 3, extra_keywords=[]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, 3, extra_keywords={1: 2}))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, 3, 0, None, 'reflect', 0.0, 0, (), None, 9))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, 3, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, 3, filter_size=5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(uids, fn, 3))\n"
                "    vals = scipy.ndimage.generic_filter1d(values, fn, 3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC065", rule_ids(report))

    def test_generic_reassigned_or_transformed_not_flagged_inc065(self):
        # Reassigning plain weights, a sorted
        # generic-filtered vector (INC022 only),
        # a sliced one (INC024 only), a
        # cumulatively summed one (INC030 only),
        # an argsorted one (INC033 only), a
        # differenced one (INC032 only), a Welch
        # PSD of one (INC050 only), a spectrogram
        # of one (INC052 only), a Hilbert envelope
        # of one (INC049 only), a cross-spectrum
        # of one (INC051 only), a detrended one
        # (INC053 only), a filtered one (INC054
        # only), a resampled one (INC055 only), a
        # decimated one (INC056 only), a
        # median-filtered one (INC057 only), a
        # Wiener-filtered one (INC058 only), a
        # Gaussian-smoothed one (INC059 only), a
        # uniform-filtered one (INC060 only), a
        # maximum-filtered one (INC061 only), a
        # minimum-filtered one (INC062 only), a
        # percentile-filtered one (INC063 only),
        # a rank-filtered one (INC064 only),
        # generic filtering a bare successive
        # diff (INC032 only), and the pattern in a
        # test file: none fire INC065.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a, fn):\n"
                "    logger.info('g %s', scipy.ndimage.generic_filter1d(scores, fn, 3))\n"
                "    weights = scipy.ndimage.generic_filter1d(scores, fn, 3)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.ndimage.generic_filter1d(scores, fn, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, 3)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.ndimage.generic_filter1d(scores, fn, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.ndimage.generic_filter1d(scores, fn, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.ndimage.generic_filter1d(scores, fn, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.ndimage.generic_filter1d(scores, fn, 3))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.ndimage.generic_filter1d(scores, fn, 3))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.ndimage.generic_filter1d(scores, fn, 3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.ndimage.generic_filter1d(scores, fn, 3), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.ndimage.generic_filter1d(scores, fn, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.ndimage.generic_filter1d(scores, fn, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.ndimage.generic_filter1d(scores, fn, 3), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.ndimage.generic_filter1d(scores, fn, 3), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.ndimage.generic_filter1d(scores, fn, 3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.ndimage.generic_filter1d(scores, fn, 3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.ndimage.generic_filter1d(scores, fn, 3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.ndimage.generic_filter1d(scores, fn, 3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.ndimage.generic_filter1d(scores, fn, 3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.ndimage.generic_filter1d(scores, fn, 3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.ndimage.generic_filter1d(scores, fn, 3), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.ndimage.generic_filter1d(scores, fn, 3), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(np.diff(scores), fn, 3))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores, fn):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, 3))\n"
            ),
        })
        self.assertNotIn("INC065", rule_ids(report))
        for rule in ("INC022", "INC024", "INC030", "INC032",
                     "INC033", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055",
                     "INC056", "INC057", "INC058", "INC059", "INC060",
                     "INC061", "INC062", "INC063", "INC064"):
            self.assertIn(rule, rule_ids(report))


    def test_grey_eroded_weights_flagged_inc066(self):
        # Grey-eroded scores sent as weights:
        # exactly one medium INC066 at the first
        # grey_erosion line, across scipy.ndimage/
        # ndimage/keyword/full-signature/size/
        # footprint/structure/variable/abs/sqrt/
        # power forms, a grey_erosion of a
        # digitize/argsort/cross-spectral/
        # spectrogram/Hilbert/FFT/convolution/
        # interpolation/detrend/filter/resample/
        # decimate/medfilt/wiener/gaussian/
        # uniform/maximum/minimum/percentile/
        # rank/generic result (and of a Welch
        # result through a neutral variable), and
        # a grey_erosion on the UID side after it.
        # Inner rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp, sz, fp, st, fn):\n"
                "    vals = scipy.ndimage.grey_erosion(scores, size=3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=ndimage.grey_erosion(weights, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(input=scores, size=3, footprint=None, structure=None, output=None, mode='nearest', cval=0.0, origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, 3, None, None, None, 'reflect', 0.0, -1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, footprint=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, footprint=[1, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, structure=[0.2, 0, 0.2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, structure=[0.2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, size=(3,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, size=sz))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, footprint=fp))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, structure=st))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, size=1, structure=[0.2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, footprint=[0, 1, 0], structure=[0, 0.2, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.ndimage.grey_erosion(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.ndimage.grey_erosion(scores, size=3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, size=3) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.ndimage.grey_erosion(np.digitize(scores, bins), size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(np.argsort(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.signal.csd(scores, baseline)[1], size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.signal.spectrogram(scores)[2], size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(np.abs(scipy.signal.hilbert(scores)), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(np.abs(np.fft.rfft(scores)), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(np.convolve(scores, kernel), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(np.interp(grid, xp, scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.signal.detrend(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.signal.lfilter(b, a, scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.signal.resample(scores, 8), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.signal.decimate(scores, 2), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.signal.medfilt(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.signal.wiener(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.ndimage.gaussian_filter1d(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.ndimage.uniform_filter1d(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.ndimage.maximum_filter1d(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.ndimage.minimum_filter1d(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.ndimage.percentile_filter(scores, 75, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.ndimage.rank_filter(scores, 1, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.ndimage.generic_filter1d(scores, fn, 3), size=3))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(psd, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.ndimage.grey_erosion(uids, size=3), weights=scipy.ndimage.grey_erosion(weights, size=3))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC066"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049",
                     "INC050", "INC051", "INC052", "INC053",
                     "INC054", "INC055", "INC056", "INC057",
                     "INC058", "INC059", "INC060", "INC061",
                     "INC062", "INC063", "INC064", "INC065"):
            self.assertNotIn(rule, rule_ids(report))

    def test_grey_erosion_analysis_or_unproven_not_flagged_inc066(self):
        # Grey erosion only for logging/analysis
        # (including a dominant-entry argmax and
        # a mean entry), one value per miner from
        # that miner's own history, and a scalar
        # entry extraction are correct idioms.
        # scores.grey_erosion, foo.grey_erosion,
        # np.grey_erosion,
        # scipy.signal.grey_erosion, and a bare
        # grey_erosion name (and a median_filter
        # form) do not prove the API; a missing
        # input, no size/footprint/structure, an
        # identity size/footprint/structure, a
        # literal size float/str/bool or longer
        # tuple, an all-zero/empty/scalar/str/2-D
        # footprint, an empty/scalar/str/non-
        # numeric structure, an unknown mode, a
        # str cval, an origin outside the valid
        # range for a literal window or origin
        # float/str/bool, an extra positional
        # argument, or an unknown or duplicated
        # keyword is not a provable call; grey-
        # eroding an unknown series through a
        # neutral variable or the UID list itself
        # is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger):\n"
                "    logger.info('g %s', scipy.ndimage.grey_erosion(scores, size=3))\n"
                "    logger.info('dom %s', np.argmax(scipy.ndimage.grey_erosion(scores, size=3)))\n"
                "    logger.info('mean %s', np.mean(scipy.ndimage.grey_erosion(scores, size=3)))\n"
                "    weights = [np.mean(scipy.ndimage.grey_erosion(h, size=3)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.ndimage.grey_erosion(h, size=3)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.ndimage.grey_erosion(scores, size=3)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.grey_erosion(size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.grey_erosion(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.grey_erosion(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.grey_erosion(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=grey_erosion(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(None, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, size=None, footprint=None, structure=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, size=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, size=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, size=-3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, size=3.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, size='3'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, size=True))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, size=(3, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, footprint=[0, 1, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, footprint=[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, footprint=[0, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, footprint=[]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, footprint=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, footprint='abc'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, footprint=[[1, 1, 1]]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, footprint=[0, 1, 0], structure=[0, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, structure=[0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, structure=[]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, structure=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, structure='a'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, structure=[None, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, size=3, mode='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, size=3, mode='constant', cval='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, size=3, origin=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, size=3, origin=-2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, size=3, origin=1.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, size=3, origin='1'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, structure=[0.2], origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, 3, None, None, None, 'reflect', 0.0, 0, 9))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, size=3, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, 3, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(uids, size=3))\n"
                "    vals = scipy.ndimage.grey_erosion(values, size=3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC066", rule_ids(report))

    def test_grey_erosion_reassigned_or_transformed_not_flagged_inc066(self):
        # Reassigning plain weights, a sorted
        # grey-eroded vector (INC022 only), a
        # sliced one (INC024 only), a
        # cumulatively summed one (INC030 only),
        # an argsorted one (INC033 only), a
        # differenced one (INC032 only), a Welch
        # PSD of one (INC050 only), a spectrogram
        # of one (INC052 only), a Hilbert envelope
        # of one (INC049 only), a cross-spectrum
        # of one (INC051 only), a detrended one
        # (INC053 only), a filtered one (INC054
        # only), a resampled one (INC055 only), a
        # decimated one (INC056 only), a
        # median-filtered one (INC057 only), a
        # Wiener-filtered one (INC058 only), a
        # Gaussian-smoothed one (INC059 only), a
        # uniform-filtered one (INC060 only), a
        # maximum-filtered one (INC061 only), a
        # minimum-filtered one (INC062 only), a
        # percentile-filtered one (INC063 only),
        # a rank-filtered one (INC064 only), a
        # generic-filtered one (INC065 only),
        # grey-eroding a bare successive diff
        # (INC032 only), and the pattern in a
        # test file: none fire INC066.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a, fn):\n"
                "    logger.info('g %s', scipy.ndimage.grey_erosion(scores, size=3))\n"
                "    weights = scipy.ndimage.grey_erosion(scores, size=3)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.ndimage.grey_erosion(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, size=3)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.ndimage.grey_erosion(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.ndimage.grey_erosion(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.ndimage.grey_erosion(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.ndimage.grey_erosion(scores, size=3))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.ndimage.grey_erosion(scores, size=3))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.ndimage.grey_erosion(scores, size=3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.ndimage.grey_erosion(scores, size=3), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.ndimage.grey_erosion(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.ndimage.grey_erosion(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.ndimage.grey_erosion(scores, size=3), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.ndimage.grey_erosion(scores, size=3), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.ndimage.grey_erosion(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.ndimage.grey_erosion(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.ndimage.grey_erosion(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.ndimage.grey_erosion(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.ndimage.grey_erosion(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.ndimage.grey_erosion(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.ndimage.grey_erosion(scores, size=3), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.ndimage.grey_erosion(scores, size=3), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.ndimage.grey_erosion(scores, size=3), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(np.diff(scores), size=3))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.ndimage.grey_erosion(scores, size=3))\n"
            ),
        })
        self.assertNotIn("INC066", rule_ids(report))
        for rule in ("INC022", "INC024", "INC030", "INC032",
                     "INC033", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055",
                     "INC056", "INC057", "INC058", "INC059", "INC060",
                     "INC061", "INC062", "INC063", "INC064", "INC065"):
            self.assertIn(rule, rule_ids(report))


    def test_grey_dilated_weights_flagged_inc066(self):
        # Grey-eroded scores sent as weights:
        # exactly one medium INC067 at the first
        # grey_dilation line, across scipy.ndimage/
        # ndimage/keyword/full-signature/size/
        # footprint/structure/variable/abs/sqrt/
        # power forms, a grey_dilation of a
        # digitize/argsort/cross-spectral/
        # spectrogram/Hilbert/FFT/convolution/
        # interpolation/detrend/filter/resample/
        # decimate/medfilt/wiener/gaussian/
        # uniform/maximum/minimum/percentile/
        # rank/generic/grey-erosion result (and
        # of a Welch
        # result through a neutral variable), and
        # a grey_dilation on the UID side after it.
        # Inner rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp, sz, fp, st, fn):\n"
                "    vals = scipy.ndimage.grey_dilation(scores, size=3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=ndimage.grey_dilation(weights, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(input=scores, size=3, footprint=None, structure=None, output=None, mode='nearest', cval=0.0, origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, 3, None, None, None, 'reflect', 0.0, -1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, footprint=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, footprint=[1, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, structure=[0.2, 0, 0.2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, structure=[0.2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, size=(3,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, size=sz))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, footprint=fp))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, structure=st))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, size=1, structure=[0.2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, footprint=[0, 1, 0], structure=[0, 0.2, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.ndimage.grey_dilation(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.ndimage.grey_dilation(scores, size=3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, size=3) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.ndimage.grey_dilation(np.digitize(scores, bins), size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(np.argsort(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.signal.csd(scores, baseline)[1], size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.signal.spectrogram(scores)[2], size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(np.abs(scipy.signal.hilbert(scores)), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(np.abs(np.fft.rfft(scores)), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(np.convolve(scores, kernel), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(np.interp(grid, xp, scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.signal.detrend(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.signal.lfilter(b, a, scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.signal.resample(scores, 8), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.signal.decimate(scores, 2), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.signal.medfilt(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.signal.wiener(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.ndimage.gaussian_filter1d(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.ndimage.uniform_filter1d(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.ndimage.maximum_filter1d(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.ndimage.minimum_filter1d(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.ndimage.percentile_filter(scores, 75, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.ndimage.rank_filter(scores, 1, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.ndimage.generic_filter1d(scores, fn, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.ndimage.grey_erosion(scores, size=3), size=3))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(psd, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.ndimage.grey_dilation(uids, size=3), weights=scipy.ndimage.grey_dilation(weights, size=3))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC067"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049",
                     "INC050", "INC051", "INC052", "INC053",
                     "INC054", "INC055", "INC056", "INC057",
                     "INC058", "INC059", "INC060", "INC061",
                     "INC062", "INC063", "INC064", "INC065",
                     "INC066"):
            self.assertNotIn(rule, rule_ids(report))

    def test_grey_dilation_analysis_or_unproven_not_flagged_inc066(self):
        # Grey dilation only for logging/analysis
        # (including a dominant-entry argmax and
        # a mean entry), one value per miner from
        # that miner's own history, and a scalar
        # entry extraction are correct idioms.
        # scores.grey_dilation, foo.grey_dilation,
        # np.grey_dilation,
        # scipy.signal.grey_dilation, and a bare
        # grey_dilation name (and a grey_erosion
        # form) do not prove the API; a missing
        # input, no size/footprint/structure, an
        # identity size/footprint/structure, a
        # literal size float/str/bool or longer
        # tuple, an all-zero/empty/scalar/str/2-D
        # footprint, an empty/scalar/str/non-
        # numeric structure, an unknown mode, a
        # str cval, an origin outside the valid
        # range for a literal window or origin
        # float/str/bool, an extra positional
        # argument, or an unknown or duplicated
        # keyword is not a provable call; grey-
        # eroding an unknown series through a
        # neutral variable or the UID list itself
        # is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger):\n"
                "    logger.info('g %s', scipy.ndimage.grey_dilation(scores, size=3))\n"
                "    logger.info('dom %s', np.argmax(scipy.ndimage.grey_dilation(scores, size=3)))\n"
                "    logger.info('mean %s', np.mean(scipy.ndimage.grey_dilation(scores, size=3)))\n"
                "    weights = [np.mean(scipy.ndimage.grey_dilation(h, size=3)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.ndimage.grey_dilation(h, size=3)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.ndimage.grey_dilation(scores, size=3)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.grey_dilation(size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.grey_dilation(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.grey_dilation(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.grey_dilation(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=grey_dilation(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(None, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, size=None, footprint=None, structure=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, size=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, size=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, size=-3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, size=3.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, size='3'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, size=True))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, size=(3, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, footprint=[0, 1, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, footprint=[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, footprint=[0, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, footprint=[]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, footprint=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, footprint='abc'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, footprint=[[1, 1, 1]]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, footprint=[0, 1, 0], structure=[0, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, structure=[0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, structure=[]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, structure=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, structure='a'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, structure=[None, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, size=3, mode='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, size=3, mode='constant', cval='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, size=3, origin=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, size=3, origin=-2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, size=3, origin=1.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, size=3, origin='1'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, structure=[0.2], origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, 3, None, None, None, 'reflect', 0.0, 0, 9))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, size=3, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, 3, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(uids, size=3))\n"
                "    vals = scipy.ndimage.grey_dilation(values, size=3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC067", rule_ids(report))

    def test_grey_dilation_reassigned_or_transformed_not_flagged_inc066(self):
        # Reassigning plain weights, a sorted
        # grey-dilated vector (INC022 only), a
        # sliced one (INC024 only), a
        # cumulatively summed one (INC030 only),
        # an argsorted one (INC033 only), a
        # differenced one (INC032 only), a Welch
        # PSD of one (INC050 only), a spectrogram
        # of one (INC052 only), a Hilbert envelope
        # of one (INC049 only), a cross-spectrum
        # of one (INC051 only), a detrended one
        # (INC053 only), a filtered one (INC054
        # only), a resampled one (INC055 only), a
        # decimated one (INC056 only), a
        # median-filtered one (INC057 only), a
        # Wiener-filtered one (INC058 only), a
        # Gaussian-smoothed one (INC059 only), a
        # uniform-filtered one (INC060 only), a
        # maximum-filtered one (INC061 only), a
        # minimum-filtered one (INC062 only), a
        # percentile-filtered one (INC063 only),
        # a rank-filtered one (INC064 only), a
        # generic-filtered one (INC065 only), a
        # grey-eroded one (INC066 only),
        # grey-dilating a bare successive diff
        # (INC032 only), and the pattern in a
        # test file: none fire INC067.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a, fn):\n"
                "    logger.info('g %s', scipy.ndimage.grey_dilation(scores, size=3))\n"
                "    weights = scipy.ndimage.grey_dilation(scores, size=3)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.ndimage.grey_dilation(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, size=3)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.ndimage.grey_dilation(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.ndimage.grey_dilation(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.ndimage.grey_dilation(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.ndimage.grey_dilation(scores, size=3))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.ndimage.grey_dilation(scores, size=3))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.ndimage.grey_dilation(scores, size=3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.ndimage.grey_dilation(scores, size=3), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.ndimage.grey_dilation(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.ndimage.grey_dilation(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.ndimage.grey_dilation(scores, size=3), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.ndimage.grey_dilation(scores, size=3), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.ndimage.grey_dilation(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.ndimage.grey_dilation(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.ndimage.grey_dilation(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.ndimage.grey_dilation(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.ndimage.grey_dilation(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.ndimage.grey_dilation(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.ndimage.grey_dilation(scores, size=3), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.ndimage.grey_dilation(scores, size=3), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.ndimage.grey_dilation(scores, size=3), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.ndimage.grey_dilation(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(np.diff(scores), size=3))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.ndimage.grey_dilation(scores, size=3))\n"
            ),
        })
        self.assertNotIn("INC067", rule_ids(report))
        for rule in ("INC022", "INC024", "INC030", "INC032",
                     "INC033", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055",
                     "INC056", "INC057", "INC058", "INC059", "INC060",
                     "INC061", "INC062", "INC063", "INC064", "INC065",
                     "INC066"):
            self.assertIn(rule, rule_ids(report))

    def test_grey_opened_weights_flagged_inc068(self):
        # Grey-opened scores sent as weights:
        # exactly one medium INC068 at the first
        # grey_opening line, across scipy.ndimage/
        # ndimage/keyword/full-signature/size/
        # footprint/structure/variable/abs/sqrt/
        # power forms, a grey_opening of a
        # digitize/argsort/cross-spectral/
        # spectrogram/Hilbert/FFT/convolution/
        # interpolation/detrend/filter/resample/
        # decimate/medfilt/wiener/gaussian/
        # uniform/maximum/minimum/percentile/
        # rank/generic/grey-erosion/grey-dilation result (and
        # of a Welch
        # result through a neutral variable), and
        # a grey_opening on the UID side after it.
        # Inner rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp, sz, fp, st, fn):\n"
                "    vals = scipy.ndimage.grey_opening(scores, size=3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=ndimage.grey_opening(weights, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(input=scores, size=3, footprint=None, structure=None, output=None, mode='nearest', cval=0.0, origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, 3, None, None, None, 'reflect', 0.0, -1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, footprint=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, footprint=[1, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, structure=[0.2, 0, 0.2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, structure=[0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, size=(3,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, size=sz))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, footprint=fp))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, structure=st))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, size=1, structure=[0.2, 0, 0.2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, footprint=[0, 1, 0], origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.ndimage.grey_opening(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.ndimage.grey_opening(scores, size=3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, size=3) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.ndimage.grey_opening(np.digitize(scores, bins), size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(np.argsort(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.signal.csd(scores, baseline)[1], size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.signal.spectrogram(scores)[2], size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(np.abs(scipy.signal.hilbert(scores)), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(np.abs(np.fft.rfft(scores)), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(np.convolve(scores, kernel), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(np.interp(grid, xp, scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.signal.detrend(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.signal.lfilter(b, a, scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.signal.resample(scores, 8), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.signal.decimate(scores, 2), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.signal.medfilt(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.signal.wiener(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.ndimage.gaussian_filter1d(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.ndimage.uniform_filter1d(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.ndimage.maximum_filter1d(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.ndimage.minimum_filter1d(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.ndimage.percentile_filter(scores, 75, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.ndimage.rank_filter(scores, 1, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.ndimage.generic_filter1d(scores, fn, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.ndimage.grey_erosion(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.ndimage.grey_dilation(scores, size=3), size=3))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(psd, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.ndimage.grey_opening(uids, size=3), weights=scipy.ndimage.grey_opening(weights, size=3))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC068"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049",
                     "INC050", "INC051", "INC052", "INC053",
                     "INC054", "INC055", "INC056", "INC057",
                     "INC058", "INC059", "INC060", "INC061",
                     "INC062", "INC063", "INC064", "INC065",
                     "INC066", "INC067"):
            self.assertNotIn(rule, rule_ids(report))

    def test_grey_opening_analysis_or_unproven_not_flagged_inc068(self):
        # Grey opening only for logging/analysis
        # (including a dominant-entry argmax and
        # a mean entry), one value per miner from
        # that miner's own history, and a scalar
        # entry extraction are correct idioms.
        # scores.grey_opening, foo.grey_opening,
        # np.grey_opening,
        # scipy.signal.grey_opening, and a bare
        # grey_opening name (and a grey_erosion
        # form) do not prove the API; a missing
        # input, no size/footprint/structure, an
        # identity size/footprint/structure, a
        # literal size float/str/bool or longer
        # tuple, an all-zero/empty/scalar/str/2-D
        # footprint, an empty/scalar/str/non-
        # numeric structure, an unknown mode, a
        # str cval, an origin outside the valid
        # range for a literal window or origin
        # float/str/bool, an extra positional
        # argument, or an unknown or duplicated
        # keyword is not a provable call; grey-
        # eroding an unknown series through a
        # neutral variable or the UID list itself
        # is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger):\n"
                "    logger.info('g %s', scipy.ndimage.grey_opening(scores, size=3))\n"
                "    logger.info('dom %s', np.argmax(scipy.ndimage.grey_opening(scores, size=3)))\n"
                "    logger.info('mean %s', np.mean(scipy.ndimage.grey_opening(scores, size=3)))\n"
                "    weights = [np.mean(scipy.ndimage.grey_opening(h, size=3)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.ndimage.grey_opening(h, size=3)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.ndimage.grey_opening(scores, size=3)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.grey_opening(size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.grey_opening(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.grey_opening(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.grey_opening(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=grey_opening(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(None, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, size=None, footprint=None, structure=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, size=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, size=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, size=-3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, size=3.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, size='3'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, size=True))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, size=(3, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, footprint=[0, 1, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, footprint=[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, footprint=[0, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, footprint=[]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, footprint=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, footprint='abc'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, footprint=[[1, 1, 1]]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, footprint=[0, 1, 0], structure=[0, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, structure=[0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, structure=[0.2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, structure=[-0.2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, footprint=[0, 1, 0], structure=[0, 0.2, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, footprint=[1], structure=[0.2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, size=1, structure=[0.2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, structure=[]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, structure=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, structure='a'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, structure=[None, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, size=3, mode='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, size=3, mode='constant', cval='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, size=3, origin=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, size=3, origin=-2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, size=3, origin=1.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, size=3, origin='1'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, structure=[0.2], origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, 3, None, None, None, 'reflect', 0.0, 0, 9))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, size=3, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, 3, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(uids, size=3))\n"
                "    vals = scipy.ndimage.grey_opening(values, size=3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC068", rule_ids(report))

    def test_grey_opening_reassigned_or_transformed_not_flagged_inc068(self):
        # Reassigning plain weights, a sorted
        # grey-opened vector (INC022 only), a
        # sliced one (INC024 only), a
        # cumulatively summed one (INC030 only),
        # an argsorted one (INC033 only), a
        # differenced one (INC032 only), a Welch
        # PSD of one (INC050 only), a spectrogram
        # of one (INC052 only), a Hilbert envelope
        # of one (INC049 only), a cross-spectrum
        # of one (INC051 only), a detrended one
        # (INC053 only), a filtered one (INC054
        # only), a resampled one (INC055 only), a
        # decimated one (INC056 only), a
        # median-filtered one (INC057 only), a
        # Wiener-filtered one (INC058 only), a
        # Gaussian-smoothed one (INC059 only), a
        # uniform-filtered one (INC060 only), a
        # maximum-filtered one (INC061 only), a
        # minimum-filtered one (INC062 only), a
        # percentile-filtered one (INC063 only),
        # a rank-filtered one (INC064 only), a
        # generic-filtered one (INC065 only), a
        # grey-eroded one (INC066 only), a
        # grey-dilated one (INC067 only),
        # grey-opening a bare successive diff
        # (INC032 only), and the pattern in a
        # test file: none fire INC068.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a, fn):\n"
                "    logger.info('g %s', scipy.ndimage.grey_opening(scores, size=3))\n"
                "    weights = scipy.ndimage.grey_opening(scores, size=3)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.ndimage.grey_opening(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, size=3)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.ndimage.grey_opening(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.ndimage.grey_opening(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.ndimage.grey_opening(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.ndimage.grey_opening(scores, size=3))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.ndimage.grey_opening(scores, size=3))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.ndimage.grey_opening(scores, size=3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.ndimage.grey_opening(scores, size=3), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.ndimage.grey_opening(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.ndimage.grey_opening(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.ndimage.grey_opening(scores, size=3), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.ndimage.grey_opening(scores, size=3), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.ndimage.grey_opening(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.ndimage.grey_opening(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.ndimage.grey_opening(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.ndimage.grey_opening(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.ndimage.grey_opening(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.ndimage.grey_opening(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.ndimage.grey_opening(scores, size=3), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.ndimage.grey_opening(scores, size=3), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.ndimage.grey_opening(scores, size=3), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.ndimage.grey_opening(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.ndimage.grey_opening(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(np.diff(scores), size=3))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.ndimage.grey_opening(scores, size=3))\n"
            ),
        })
        self.assertNotIn("INC068", rule_ids(report))
        for rule in ("INC022", "INC024", "INC030", "INC032",
                     "INC033", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055",
                     "INC056", "INC057", "INC058", "INC059", "INC060",
                     "INC061", "INC062", "INC063", "INC064", "INC065",
                     "INC066", "INC067"):
            self.assertIn(rule, rule_ids(report))

    def test_grey_closed_weights_flagged_inc069(self):
        # Grey-closed scores sent as weights:
        # exactly one medium INC068 at the first
        # grey_closing line, across scipy.ndimage/
        # ndimage/keyword/full-signature/size/
        # footprint/structure/variable/abs/sqrt/
        # power forms, a grey_closing of a
        # digitize/argsort/cross-spectral/
        # spectrogram/Hilbert/FFT/convolution/
        # interpolation/detrend/filter/resample/
        # decimate/medfilt/wiener/gaussian/
        # uniform/maximum/minimum/percentile/
        # rank/generic/grey-erosion/grey-dilation/
        # grey-opening result (and
        # of a Welch
        # result through a neutral variable), and
        # a grey_closing on the UID side after it.
        # Inner rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp, sz, fp, st, fn):\n"
                "    vals = scipy.ndimage.grey_closing(scores, size=3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=ndimage.grey_closing(weights, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(input=scores, size=3, footprint=None, structure=None, output=None, mode='nearest', cval=0.0, origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, 3, None, None, None, 'reflect', 0.0, -1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, footprint=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, footprint=[1, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, structure=[0.2, 0, 0.2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, structure=[0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, size=(3,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, size=sz))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, footprint=fp))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, structure=st))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, size=1, structure=[0.2, 0, 0.2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, footprint=[0, 1, 0], origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.ndimage.grey_closing(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.ndimage.grey_closing(scores, size=3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, size=3) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.ndimage.grey_closing(np.digitize(scores, bins), size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(np.argsort(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.signal.csd(scores, baseline)[1], size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.signal.spectrogram(scores)[2], size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(np.abs(scipy.signal.hilbert(scores)), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(np.abs(np.fft.rfft(scores)), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(np.convolve(scores, kernel), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(np.interp(grid, xp, scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.signal.detrend(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.signal.lfilter(b, a, scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.signal.resample(scores, 8), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.signal.decimate(scores, 2), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.signal.medfilt(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.signal.wiener(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.ndimage.gaussian_filter1d(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.ndimage.uniform_filter1d(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.ndimage.maximum_filter1d(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.ndimage.minimum_filter1d(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.ndimage.percentile_filter(scores, 75, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.ndimage.rank_filter(scores, 1, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.ndimage.generic_filter1d(scores, fn, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.ndimage.grey_erosion(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.ndimage.grey_dilation(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.ndimage.grey_opening(scores, size=3), size=3))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(psd, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.ndimage.grey_closing(uids, size=3), weights=scipy.ndimage.grey_closing(weights, size=3))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC069"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049",
                     "INC050", "INC051", "INC052", "INC053",
                     "INC054", "INC055", "INC056", "INC057",
                     "INC058", "INC059", "INC060", "INC061",
                     "INC062", "INC063", "INC064", "INC065",
                     "INC066", "INC067", "INC068"):
            self.assertNotIn(rule, rule_ids(report))

    def test_grey_closing_analysis_or_unproven_not_flagged_inc069(self):
        # Grey closing only for logging/analysis
        # (including a dominant-entry argmax and
        # a mean entry), one value per miner from
        # that miner's own history, and a scalar
        # entry extraction are correct idioms.
        # scores.grey_closing, foo.grey_closing,
        # np.grey_closing,
        # scipy.signal.grey_closing, and a bare
        # grey_closing name (and a grey_erosion
        # form) do not prove the API; a missing
        # input, no size/footprint/structure, an
        # identity size/footprint/structure, a
        # literal size float/str/bool or longer
        # tuple, an all-zero/empty/scalar/str/2-D
        # footprint, an empty/scalar/str/non-
        # numeric structure, an unknown mode, a
        # str cval, an origin outside the valid
        # range for a literal window or origin
        # float/str/bool, an extra positional
        # argument, or an unknown or duplicated
        # keyword is not a provable call; grey-
        # closing an unknown series through a
        # neutral variable or the UID list itself
        # is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger):\n"
                "    logger.info('g %s', scipy.ndimage.grey_closing(scores, size=3))\n"
                "    logger.info('dom %s', np.argmax(scipy.ndimage.grey_closing(scores, size=3)))\n"
                "    logger.info('mean %s', np.mean(scipy.ndimage.grey_closing(scores, size=3)))\n"
                "    weights = [np.mean(scipy.ndimage.grey_closing(h, size=3)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.ndimage.grey_closing(h, size=3)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.ndimage.grey_closing(scores, size=3)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.grey_closing(size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.grey_closing(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.grey_closing(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.grey_closing(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=grey_closing(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(None, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, size=None, footprint=None, structure=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, size=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, size=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, size=-3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, size=3.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, size='3'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, size=True))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, size=(3, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, footprint=[0, 1, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, footprint=[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, footprint=[0, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, footprint=[]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, footprint=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, footprint='abc'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, footprint=[[1, 1, 1]]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, footprint=[0, 1, 0], structure=[0, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, structure=[0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, structure=[0.2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, structure=[-0.2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, footprint=[0, 1, 0], structure=[0, 0.2, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, footprint=[1], structure=[0.2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, size=1, structure=[0.2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, structure=[]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, structure=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, structure='a'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, structure=[None, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, size=3, mode='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, size=3, mode='constant', cval='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, size=3, origin=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, size=3, origin=-2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, size=3, origin=1.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, size=3, origin='1'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, structure=[0.2], origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, 3, None, None, None, 'reflect', 0.0, 0, 9))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, size=3, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, 3, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(uids, size=3))\n"
                "    vals = scipy.ndimage.grey_closing(values, size=3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC069", rule_ids(report))

    def test_grey_closing_reassigned_or_transformed_not_flagged_inc069(self):
        # Reassigning plain weights, a sorted
        # grey-closed vector (INC022 only), a
        # sliced one (INC024 only), a
        # cumulatively summed one (INC030 only),
        # an argsorted one (INC033 only), a
        # differenced one (INC032 only), a Welch
        # PSD of one (INC050 only), a spectrogram
        # of one (INC052 only), a Hilbert envelope
        # of one (INC049 only), a cross-spectrum
        # of one (INC051 only), a detrended one
        # (INC053 only), a filtered one (INC054
        # only), a resampled one (INC055 only), a
        # decimated one (INC056 only), a
        # median-filtered one (INC057 only), a
        # Wiener-filtered one (INC058 only), a
        # Gaussian-smoothed one (INC059 only), a
        # uniform-filtered one (INC060 only), a
        # maximum-filtered one (INC061 only), a
        # minimum-filtered one (INC062 only), a
        # percentile-filtered one (INC063 only),
        # a rank-filtered one (INC064 only), a
        # generic-filtered one (INC065 only), a
        # grey-eroded one (INC066 only), a
        # grey-dilated one (INC067 only), a
        # grey-opened one (INC068 only),
        # grey-closing a bare successive diff
        # (INC032 only), and the pattern in a
        # test file: none fire INC069.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a, fn):\n"
                "    logger.info('g %s', scipy.ndimage.grey_closing(scores, size=3))\n"
                "    weights = scipy.ndimage.grey_closing(scores, size=3)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.ndimage.grey_closing(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, size=3)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.ndimage.grey_closing(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.ndimage.grey_closing(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.ndimage.grey_closing(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.ndimage.grey_closing(scores, size=3))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.ndimage.grey_closing(scores, size=3))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.ndimage.grey_closing(scores, size=3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.ndimage.grey_closing(scores, size=3), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.ndimage.grey_closing(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.ndimage.grey_closing(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.ndimage.grey_closing(scores, size=3), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.ndimage.grey_closing(scores, size=3), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.ndimage.grey_closing(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.ndimage.grey_closing(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.ndimage.grey_closing(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.ndimage.grey_closing(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.ndimage.grey_closing(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.ndimage.grey_closing(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.ndimage.grey_closing(scores, size=3), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.ndimage.grey_closing(scores, size=3), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.ndimage.grey_closing(scores, size=3), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.ndimage.grey_closing(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.ndimage.grey_closing(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.ndimage.grey_closing(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(np.diff(scores), size=3))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.ndimage.grey_closing(scores, size=3))\n"
            ),
        })
        self.assertNotIn("INC069", rule_ids(report))
        for rule in ("INC022", "INC024", "INC030", "INC032",
                     "INC033", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055",
                     "INC056", "INC057", "INC058", "INC059", "INC060",
                     "INC061", "INC062", "INC063", "INC064", "INC065",
                     "INC066", "INC067", "INC068"):
            self.assertIn(rule, rule_ids(report))

    def test_morphological_gradient_weights_flagged_inc070(self):
        # Morphological-gradient scores sent as weights:
        # exactly one medium INC070 at the first
        # morphological_gradient line, across scipy.ndimage/
        # ndimage/keyword/full-signature/size/
        # footprint/structure/variable/abs/sqrt/
        # power forms, a morphological_gradient of a
        # digitize/argsort/cross-spectral/
        # spectrogram/Hilbert/FFT/convolution/
        # interpolation/detrend/filter/resample/
        # decimate/medfilt/wiener/gaussian/
        # uniform/maximum/minimum/percentile/
        # rank/generic/grey-erosion/grey-dilation/
        # grey-opening/grey-closing/
        # morphological-gradient result (and
        # of a Welch
        # result through a neutral variable), and
        # a morphological_gradient on the UID side after it.
        # Inner rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp, sz, fp, st, fn):\n"
                "    vals = scipy.ndimage.morphological_gradient(scores, size=3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=ndimage.morphological_gradient(weights, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(input=scores, size=3, footprint=None, structure=None, output=None, mode='nearest', cval=0.0, origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, 3, None, None, None, 'reflect', 0.0, -1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, footprint=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, footprint=[1, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, structure=[0.2, 0, 0.2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, structure=[0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, size=(3,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, size=sz))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, footprint=fp))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, structure=st))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, size=1, structure=[0.2, 0, 0.2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, footprint=[0, 1, 0], origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.ndimage.morphological_gradient(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.ndimage.morphological_gradient(scores, size=3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, size=3) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.ndimage.morphological_gradient(np.digitize(scores, bins), size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(np.argsort(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.signal.csd(scores, baseline)[1], size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.signal.spectrogram(scores)[2], size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(np.abs(scipy.signal.hilbert(scores)), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(np.abs(np.fft.rfft(scores)), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(np.convolve(scores, kernel), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(np.interp(grid, xp, scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.signal.detrend(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.signal.lfilter(b, a, scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.signal.resample(scores, 8), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.signal.decimate(scores, 2), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.signal.medfilt(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.signal.wiener(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.ndimage.gaussian_filter1d(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.ndimage.uniform_filter1d(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.ndimage.maximum_filter1d(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.ndimage.minimum_filter1d(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.ndimage.percentile_filter(scores, 75, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.ndimage.rank_filter(scores, 1, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.ndimage.generic_filter1d(scores, fn, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.ndimage.grey_erosion(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.ndimage.grey_dilation(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.ndimage.grey_opening(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.ndimage.grey_closing(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.ndimage.morphological_gradient(scores, size=3), size=3))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(psd, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.ndimage.morphological_gradient(uids, size=3), weights=scipy.ndimage.morphological_gradient(weights, size=3))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC070"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049",
                     "INC050", "INC051", "INC052", "INC053",
                     "INC054", "INC055", "INC056", "INC057",
                     "INC058", "INC059", "INC060", "INC061",
                     "INC062", "INC063", "INC064", "INC065",
                     "INC066", "INC067", "INC068", "INC069"):
            self.assertNotIn(rule, rule_ids(report))

    def test_morphological_gradient_analysis_or_unproven_not_flagged_inc070(self):
        # Morphological gradient only for logging/analysis
        # (including a dominant-entry argmax and
        # a mean entry), one value per miner from
        # that miner's own history, and a scalar
        # entry extraction are correct idioms.
        # scores.morphological_gradient, foo.morphological_gradient,
        # np.morphological_gradient,
        # scipy.signal.morphological_gradient, and a bare
        # morphological_gradient name (and a grey_erosion
        # form) do not prove the API; a missing
        # input, no size/footprint/structure, an
        # degenerate no-neighbour
        # size/footprint/structure (zero or
        # constant vector), a
        # literal size float/str/bool or longer
        # tuple, an all-zero/empty/scalar/str/2-D
        # footprint, an empty/scalar/str/non-
        # numeric structure, an unknown mode, a
        # str cval, an origin outside the valid
        # range for a literal window or origin
        # float/str/bool, an extra positional
        # argument, or an unknown or duplicated
        # keyword is not a provable call; grey-
        # closing an unknown series through a
        # neutral variable or the UID list itself
        # is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger):\n"
                "    logger.info('g %s', scipy.ndimage.morphological_gradient(scores, size=3))\n"
                "    logger.info('dom %s', np.argmax(scipy.ndimage.morphological_gradient(scores, size=3)))\n"
                "    logger.info('mean %s', np.mean(scipy.ndimage.morphological_gradient(scores, size=3)))\n"
                "    weights = [np.mean(scipy.ndimage.morphological_gradient(h, size=3)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.ndimage.morphological_gradient(h, size=3)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.ndimage.morphological_gradient(scores, size=3)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.morphological_gradient(size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.morphological_gradient(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.morphological_gradient(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.morphological_gradient(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=morphological_gradient(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(None, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, size=None, footprint=None, structure=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, size=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, size=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, size=-3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, size=3.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, size='3'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, size=True))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, size=(3, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, footprint=[0, 1, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, footprint=[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, footprint=[0, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, footprint=[]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, footprint=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, footprint='abc'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, footprint=[[1, 1, 1]]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, footprint=[0, 1, 0], structure=[0, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, structure=[0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, structure=[0.2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, structure=[-0.2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, footprint=[0, 1, 0], structure=[0, 0.2, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, footprint=[1], structure=[0.2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, size=1, structure=[0.2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, structure=[]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, structure=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, structure='a'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, structure=[None, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, size=3, mode='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, size=3, mode='constant', cval='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, size=3, origin=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, size=3, origin=-2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, size=3, origin=1.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, size=3, origin='1'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, structure=[0.2], origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, 3, None, None, None, 'reflect', 0.0, 0, 9))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, size=3, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, 3, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(uids, size=3))\n"
                "    vals = scipy.ndimage.morphological_gradient(values, size=3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC070", rule_ids(report))

    def test_morphological_gradient_reassigned_or_transformed_not_flagged_inc070(self):
        # Reassigning plain weights, a sorted
        # morphological-gradient vector (INC022 only), a
        # sliced one (INC024 only), a
        # cumulatively summed one (INC030 only),
        # an argsorted one (INC033 only), a
        # differenced one (INC032 only), a Welch
        # PSD of one (INC050 only), a spectrogram
        # of one (INC052 only), a Hilbert envelope
        # of one (INC049 only), a cross-spectrum
        # of one (INC051 only), a detrended one
        # (INC053 only), a filtered one (INC054
        # only), a resampled one (INC055 only), a
        # decimated one (INC056 only), a
        # median-filtered one (INC057 only), a
        # Wiener-filtered one (INC058 only), a
        # Gaussian-smoothed one (INC059 only), a
        # uniform-filtered one (INC060 only), a
        # maximum-filtered one (INC061 only), a
        # minimum-filtered one (INC062 only), a
        # percentile-filtered one (INC063 only),
        # a rank-filtered one (INC064 only), a
        # generic-filtered one (INC065 only), a
        # grey-eroded one (INC066 only), a
        # grey-dilated one (INC067 only), a
        # grey-opened one (INC068 only), a
        # grey-closed one (INC069 only),
        # morphological-gradient a bare successive diff
        # (INC032 only), and the pattern in a
        # test file: none fire INC070.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a, fn):\n"
                "    logger.info('g %s', scipy.ndimage.morphological_gradient(scores, size=3))\n"
                "    weights = scipy.ndimage.morphological_gradient(scores, size=3)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.ndimage.morphological_gradient(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, size=3)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.ndimage.morphological_gradient(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.ndimage.morphological_gradient(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.ndimage.morphological_gradient(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.ndimage.morphological_gradient(scores, size=3))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.ndimage.morphological_gradient(scores, size=3))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.ndimage.morphological_gradient(scores, size=3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.ndimage.morphological_gradient(scores, size=3), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.ndimage.morphological_gradient(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.ndimage.morphological_gradient(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.ndimage.morphological_gradient(scores, size=3), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.ndimage.morphological_gradient(scores, size=3), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.ndimage.morphological_gradient(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.ndimage.morphological_gradient(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.ndimage.morphological_gradient(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.ndimage.morphological_gradient(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.ndimage.morphological_gradient(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.ndimage.morphological_gradient(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.ndimage.morphological_gradient(scores, size=3), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.ndimage.morphological_gradient(scores, size=3), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.ndimage.morphological_gradient(scores, size=3), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.ndimage.morphological_gradient(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.ndimage.morphological_gradient(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.ndimage.morphological_gradient(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.ndimage.morphological_gradient(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(np.diff(scores), size=3))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.ndimage.morphological_gradient(scores, size=3))\n"
            ),
        })
        self.assertNotIn("INC070", rule_ids(report))
        for rule in ("INC022", "INC024", "INC030", "INC032",
                     "INC033", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055",
                     "INC056", "INC057", "INC058", "INC059", "INC060",
                     "INC061", "INC062", "INC063", "INC064", "INC065",
                     "INC066", "INC067", "INC068", "INC069"):
            self.assertIn(rule, rule_ids(report))

    def test_median_filter_nd_weights_flagged_inc071(self):
        # N-d median-filtered scores sent as weights:
        # exactly one medium INC071 at the first
        # median_filter line, across scipy.ndimage/
        # ndimage/keyword/full-signature/size/
        # footprint/axes/variable/abs/sqrt/
        # power forms, a median_filter of a
        # digitize/argsort/cross-spectral/
        # spectrogram/Hilbert/FFT/convolution/
        # interpolation/detrend/filter/resample/
        # decimate/medfilt/wiener/gaussian/
        # uniform/maximum/minimum/percentile/
        # rank/generic/grey-erosion/grey-dilation/
        # grey-opening/grey-closing/
        # morphological-gradient/n-d median-filter result (and
        # of a Welch
        # result through a neutral variable), and
        # a median_filter on the UID side after it.
        # Inner rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp, sz, fp, st, fn):\n"
                "    vals = scipy.ndimage.median_filter(scores, size=3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=ndimage.median_filter(weights, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(input=scores, size=3, footprint=None, output=None, mode='nearest', cval=0.0, origin=1, axes=(0,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, 3, None, None, 'reflect', 0.0, -1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, footprint=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, footprint=[1, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, footprint=[1, 0, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3, axes=(-1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=(3,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=sz))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, footprint=fp))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3, axes=[0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size='bad', footprint=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, footprint=[0, 1, 0], origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.ndimage.median_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.ndimage.median_filter(scores, size=3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.ndimage.median_filter(np.digitize(scores, bins), size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(np.argsort(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.signal.csd(scores, baseline)[1], size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.signal.spectrogram(scores)[2], size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(np.abs(scipy.signal.hilbert(scores)), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(np.abs(np.fft.rfft(scores)), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(np.convolve(scores, kernel), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(np.interp(grid, xp, scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.signal.detrend(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.signal.lfilter(b, a, scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.signal.resample(scores, 8), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.signal.decimate(scores, 2), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.signal.medfilt(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.signal.wiener(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.ndimage.gaussian_filter1d(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.ndimage.uniform_filter1d(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.ndimage.maximum_filter1d(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.ndimage.minimum_filter1d(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.ndimage.percentile_filter(scores, 75, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.ndimage.rank_filter(scores, 1, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.ndimage.generic_filter1d(scores, fn, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.ndimage.grey_erosion(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.ndimage.grey_dilation(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.ndimage.grey_opening(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.ndimage.grey_closing(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.ndimage.morphological_gradient(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.ndimage.median_filter(scores, size=3), size=3))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(psd, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.ndimage.median_filter(uids, size=3), weights=scipy.ndimage.median_filter(weights, size=3))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC071"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049",
                     "INC050", "INC051", "INC052", "INC053",
                     "INC054", "INC055", "INC056", "INC057",
                     "INC058", "INC059", "INC060", "INC061",
                     "INC062", "INC063", "INC064", "INC065",
                     "INC066", "INC067", "INC068", "INC069", "INC070"):
            self.assertNotIn(rule, rule_ids(report))

    def test_median_filter_nd_analysis_or_unproven_not_flagged_inc071(self):
        # N-d median filter only for logging/analysis
        # (including a dominant-entry argmax and
        # a mean entry), one value per miner from
        # that miner's own history, and a scalar
        # entry extraction are correct idioms.
        # scores.median_filter, foo.median_filter,
        # np.median_filter,
        # scipy.signal.median_filter, and a bare
        # median_filter name (and a grey_erosion
        # form) do not prove the API; a missing
        # input, no size/footprint, a
        # structure keyword, an
        # degenerate no-neighbour
        # size/footprint (identity
        # vector), a
        # literal size float/str/bool or longer
        # tuple, an all-zero/empty/scalar/str/2-D
        # footprint, an axes form that does not
        # prove the miner axis, an unknown mode, a
        # str cval, an origin outside the valid
        # range for a literal window or origin
        # float/str/bool, an extra positional
        # argument, or an unknown or duplicated
        # keyword is not a provable call; median-
        # filtering an unknown series through a
        # neutral variable or the UID list itself
        # is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger):\n"
                "    logger.info('g %s', scipy.ndimage.median_filter(scores, size=3))\n"
                "    logger.info('dom %s', np.argmax(scipy.ndimage.median_filter(scores, size=3)))\n"
                "    logger.info('mean %s', np.mean(scipy.ndimage.median_filter(scores, size=3)))\n"
                "    weights = [np.mean(scipy.ndimage.median_filter(h, size=3)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.ndimage.median_filter(h, size=3)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.ndimage.median_filter(scores, size=3)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.median_filter(size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.median_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.median_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.median_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=median_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(None, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=None, footprint=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=-3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size='3'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=True))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=(3, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, footprint=[0, 1, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, footprint=[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, footprint=[0, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, footprint=[]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, footprint=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, footprint='abc'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, footprint=[[1, 1, 1]]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3, structure=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3, axes=()))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3, axes=(1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3, axes=(0, 0)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, footprint=[0, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3, axes=ax))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3, axes=[]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3, axes='0'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3, axes=(0.0,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3, axes=(True,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, footprint=[0, 1, 0], origin=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3, mode='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3, mode='constant', cval='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3, origin=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3, origin=-2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3, origin=1.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3, origin='1'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, footprint=[1], origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, 3, None, None, 'reflect', 0.0, 0, (0,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, 3, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(uids, size=3))\n"
                "    vals = scipy.ndimage.median_filter(values, size=3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC071", rule_ids(report))

    def test_median_filter_nd_reassigned_or_transformed_not_flagged_inc071(self):
        # Reassigning plain weights, a sorted
        # n-d median-filter vector (INC022 only), a
        # sliced one (INC024 only), a
        # cumulatively summed one (INC030 only),
        # an argsorted one (INC033 only), a
        # differenced one (INC032 only), a Welch
        # PSD of one (INC050 only), a spectrogram
        # of one (INC052 only), a Hilbert envelope
        # of one (INC049 only), a cross-spectrum
        # of one (INC051 only), a detrended one
        # (INC053 only), a filtered one (INC054
        # only), a resampled one (INC055 only), a
        # decimated one (INC056 only), a
        # median-filtered one (INC057 only), a
        # Wiener-filtered one (INC058 only), a
        # Gaussian-smoothed one (INC059 only), a
        # uniform-filtered one (INC060 only), a
        # maximum-filtered one (INC061 only), a
        # minimum-filtered one (INC062 only), a
        # percentile-filtered one (INC063 only),
        # a rank-filtered one (INC064 only), a
        # generic-filtered one (INC065 only), a
        # grey-eroded one (INC066 only), a
        # grey-dilated one (INC067 only), a
        # grey-opened one (INC068 only), a
        # grey-closed one (INC069 only), a
        # morphological-gradient one (INC070 only),
        # n-d median-filter a bare successive diff
        # (INC032 only), and the pattern in a
        # test file: none fire INC071.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a, fn):\n"
                "    logger.info('g %s', scipy.ndimage.median_filter(scores, size=3))\n"
                "    weights = scipy.ndimage.median_filter(scores, size=3)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.ndimage.median_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.ndimage.median_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.ndimage.median_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.ndimage.median_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.ndimage.median_filter(scores, size=3))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.ndimage.median_filter(scores, size=3))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.ndimage.median_filter(scores, size=3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.ndimage.median_filter(scores, size=3), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.ndimage.median_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.ndimage.median_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.ndimage.median_filter(scores, size=3), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.ndimage.median_filter(scores, size=3), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.ndimage.median_filter(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.ndimage.median_filter(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.ndimage.median_filter(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.ndimage.median_filter(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.ndimage.median_filter(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.ndimage.median_filter(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.ndimage.median_filter(scores, size=3), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.ndimage.median_filter(scores, size=3), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.ndimage.median_filter(scores, size=3), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.ndimage.median_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.ndimage.median_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.ndimage.median_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.ndimage.median_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.ndimage.median_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(np.diff(scores), size=3))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.ndimage.median_filter(scores, size=3))\n"
            ),
        })
        self.assertNotIn("INC071", rule_ids(report))
        for rule in ("INC022", "INC024", "INC030", "INC032",
                     "INC033", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055",
                     "INC056", "INC057", "INC058", "INC059", "INC060",
                     "INC061", "INC062", "INC063", "INC064", "INC065",
                     "INC066", "INC067", "INC068", "INC069", "INC070"):
            self.assertIn(rule, rule_ids(report))


    def test_generic_filter_nd_weights_flagged_inc072(self):
        # N-d generic-filtered scores sent as weights:
        # exactly one medium INC072 at the first
        # generic_filter line, across scipy.ndimage/
        # ndimage/keyword/full-signature/size/
        # footprint/lambda/extra-arguments/
        # extra-keywords/variable/abs/sqrt/power
        # forms, a generic_filter of a digitize/
        # argsort/cross-spectral/spectrogram/
        # Hilbert/FFT/convolution/interpolation/
        # detrend/filter/resample/decimate/medfilt/
        # wiener/gaussian/uniform/maximum/minimum/
        # percentile/rank/generic1d/grey-erosion/
        # grey-dilation/grey-opening/grey-closing/
        # morphological-gradient/n-d median-filter/
        # n-d generic-filter result (and of a Welch
        # result through a neutral variable), and
        # a generic_filter on the UID side after it.
        # Inner rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp, sz, fp, fn):\n"
                "    vals = scipy.ndimage.generic_filter(scores, fn, size=3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(weights, fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=ndimage.generic_filter(weights, fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(input=scores, function=fn, size=3, footprint=None, output=None, mode='nearest', cval=0.0, origin=1, extra_arguments=(), extra_keywords=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, 3, None, None, 'reflect', 0.0, -1, (), None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, lambda w: w.mean(), footprint=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, footprint=[1, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, footprint=[1, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, footprint=[1, 0, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=(3,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=[3]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=sz))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, footprint=fp))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size='bad', footprint=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, footprint=[0, 1, 0], origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, lambda w, a: w.mean() + a, size=3, extra_arguments=(1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, lambda w, a=0: w.mean() + a, size=3, extra_keywords={'a': 1}))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.ndimage.generic_filter(scores, fn, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.ndimage.generic_filter(scores, fn, size=3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=3) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.ndimage.generic_filter(np.digitize(scores, bins), fn, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(np.argsort(scores), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.signal.csd(scores, baseline)[1], fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.signal.spectrogram(scores)[2], fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(np.abs(scipy.signal.hilbert(scores)), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(np.abs(np.fft.rfft(scores)), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(np.convolve(scores, kernel), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(np.interp(grid, xp, scores), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.signal.detrend(scores), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.signal.lfilter(b, a, scores), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.signal.resample(scores, 8), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.signal.decimate(scores, 2), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.signal.medfilt(scores, 3), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.signal.wiener(scores, 3), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.ndimage.gaussian_filter1d(scores, 1), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.ndimage.uniform_filter1d(scores, 3), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.ndimage.maximum_filter1d(scores, 3), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.ndimage.minimum_filter1d(scores, 3), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.ndimage.percentile_filter(scores, 75, size=3), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.ndimage.rank_filter(scores, 1, size=3), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.ndimage.generic_filter1d(scores, fn, 3), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.ndimage.grey_erosion(scores, size=3), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.ndimage.grey_dilation(scores, size=3), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.ndimage.grey_opening(scores, size=3), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.ndimage.grey_closing(scores, size=3), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.ndimage.morphological_gradient(scores, size=3), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.ndimage.median_filter(scores, size=3), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.ndimage.generic_filter(scores, fn, size=3), fn, size=3))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(psd, fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.ndimage.generic_filter(uids, fn, size=3), weights=scipy.ndimage.generic_filter(weights, fn, size=3))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC072"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in ("INC022", "INC023", "INC024", "INC025",
                     "INC026", "INC027", "INC028", "INC029",
                     "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037",
                     "INC038", "INC039", "INC040", "INC041",
                     "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049",
                     "INC050", "INC051", "INC052", "INC053",
                     "INC054", "INC055", "INC056", "INC057",
                     "INC058", "INC059", "INC060", "INC061",
                     "INC062", "INC063", "INC064", "INC065",
                     "INC066", "INC067", "INC068", "INC069",
                     "INC070", "INC071"):
            self.assertNotIn(rule, rule_ids(report))

    def test_generic_filter_nd_analysis_or_unproven_not_flagged_inc072(self):
        # N-d generic filter only for logging/analysis
        # (including a dominant-entry argmax and
        # a mean entry), one value per miner from
        # that miner's own history, and a scalar
        # entry extraction are correct idioms.
        # scores.generic_filter, foo.generic_filter,
        # np.generic_filter,
        # scipy.signal.generic_filter, and a bare
        # generic_filter name (and median_filter/
        # generic_filter1d/grey_erosion forms) do
        # not prove this API; a missing input or
        # function, no size/footprint, an axes or
        # structure keyword, a literal non-callable
        # or wrong-arity lambda function, a
        # degenerate no-neighbour size/footprint
        # (per-element), a literal size
        # float/str/bool or longer tuple, an
        # all-zero/empty/scalar/str/2-D footprint,
        # an unknown mode, a str cval, an origin
        # outside the valid range for a literal
        # window or origin float/str, a non-tuple
        # extra_arguments or non-dict
        # extra_keywords, an extra positional
        # argument, or an unknown or duplicated
        # keyword is not a provable call; generic-
        # filtering an unknown series through a
        # neutral variable or the UID list itself
        # is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger, fn):\n"
                "    logger.info('g %s', scipy.ndimage.generic_filter(scores, fn, size=3))\n"
                "    logger.info('dom %s', np.argmax(scipy.ndimage.generic_filter(scores, fn, size=3)))\n"
                "    logger.info('mean %s', np.mean(scipy.ndimage.generic_filter(scores, fn, size=3)))\n"
                "    weights = [np.mean(scipy.ndimage.generic_filter(h, fn, size=3)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.ndimage.generic_filter(h, fn, size=3)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.ndimage.generic_filter(scores, fn, size=3)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.generic_filter(fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.generic_filter(scores, fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.generic_filter(scores, fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.generic_filter(scores, fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=generic_filter(scores, fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scores, fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(None, fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=None, footprint=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, None, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, 'mean', size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, 3, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, lambda: 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, lambda w, y: w.mean(), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=-3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=3.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size='3'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=True))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=(3, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, footprint=[0, 1, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, footprint=[0, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, footprint=[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, footprint=[0, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, footprint=[]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, footprint=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, footprint='abc'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, footprint=[[1, 1, 1]]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, footprint=[0, 1, 0], origin=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, footprint=[1], origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=3, axes=(0,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=3, structure=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=3, mode='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=3, mode='constant', cval='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=3, origin=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=3, origin=-2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=3, origin=1.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=3, origin='1'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=3, extra_arguments=[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=3, extra_arguments=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=3, extra_keywords=[('a', 1)]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, 3, None, None, 'reflect', 0.0, 0, (), None, 9))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=3, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, 3, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(uids, fn, size=3))\n"
                "    vals = scipy.ndimage.generic_filter(values, fn, size=3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC072", rule_ids(report))

    def test_generic_filter_nd_reassigned_or_transformed_not_flagged_inc072(self):
        # Reassigning plain weights, a sorted
        # n-d generic-filter vector (INC022 only), a
        # sliced one (INC024 only), a
        # cumulatively summed one (INC030 only),
        # an argsorted one (INC033 only), a
        # differenced one (INC032 only), a Welch
        # PSD of one (INC050 only), a spectrogram
        # of one (INC052 only), a Hilbert envelope
        # of one (INC049 only), a cross-spectrum
        # of one (INC051 only), a detrended one
        # (INC053 only), a filtered one (INC054
        # only), a resampled one (INC055 only), a
        # decimated one (INC056 only), a
        # median-filtered one (INC057 only), a
        # Wiener-filtered one (INC058 only), a
        # Gaussian-smoothed one (INC059 only), a
        # uniform-filtered one (INC060 only), a
        # maximum-filtered one (INC061 only), a
        # minimum-filtered one (INC062 only), a
        # percentile-filtered one (INC063 only),
        # a rank-filtered one (INC064 only), a
        # generic-filtered one (INC065 only), a
        # grey-eroded one (INC066 only), a
        # grey-dilated one (INC067 only), a
        # grey-opened one (INC068 only), a
        # grey-closed one (INC069 only), a
        # morphological-gradient one (INC070 only),
        # an n-d median-filtered one (INC071 only),
        # n-d generic-filter a bare successive diff
        # (INC032 only), and the pattern in a
        # test file: none fire INC072.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a, fn):\n"
                "    logger.info('g %s', scipy.ndimage.generic_filter(scores, fn, size=3))\n"
                "    weights = scipy.ndimage.generic_filter(scores, fn, size=3)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.ndimage.generic_filter(scores, fn, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=3)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.ndimage.generic_filter(scores, fn, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.ndimage.generic_filter(scores, fn, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.ndimage.generic_filter(scores, fn, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.ndimage.generic_filter(scores, fn, size=3))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.ndimage.generic_filter(scores, fn, size=3))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.ndimage.generic_filter(scores, fn, size=3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.ndimage.generic_filter(scores, fn, size=3), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.ndimage.generic_filter(scores, fn, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.ndimage.generic_filter(scores, fn, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.ndimage.generic_filter(scores, fn, size=3), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.ndimage.generic_filter(scores, fn, size=3), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.ndimage.generic_filter(scores, fn, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.ndimage.generic_filter(scores, fn, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.ndimage.generic_filter(scores, fn, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.ndimage.generic_filter(scores, fn, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.ndimage.generic_filter(scores, fn, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.ndimage.generic_filter(scores, fn, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.ndimage.generic_filter(scores, fn, size=3), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.ndimage.generic_filter(scores, fn, size=3), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.ndimage.generic_filter(scores, fn, size=3), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.ndimage.generic_filter(scores, fn, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.ndimage.generic_filter(scores, fn, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.ndimage.generic_filter(scores, fn, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.ndimage.generic_filter(scores, fn, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.ndimage.generic_filter(scores, fn, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.ndimage.generic_filter(scores, fn, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(np.diff(scores), fn, size=3))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores, fn):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=3))\n"
            ),
        })
        self.assertNotIn("INC072", rule_ids(report))
        for rule in ("INC022", "INC024", "INC030", "INC032",
                     "INC033", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055",
                     "INC056", "INC057", "INC058", "INC059", "INC060",
                     "INC061", "INC062", "INC063", "INC064", "INC065",
                     "INC066", "INC067", "INC068", "INC069", "INC070",
                     "INC071"):
            self.assertIn(rule, rule_ids(report))

    def test_gaussian_filter_nd_weights_flagged_inc073(self):
        # N-d Gaussian-filtered scores sent as weights:
        # exactly one medium INC073 at the first
        # gaussian_filter line, across scipy.ndimage/
        # ndimage/keyword/full-signature (radius/axes
        # keyword-only)/sigma-sequence/order-derivative/
        # radius-overrides-truncate/axes/variable/
        # abs/sqrt/power forms, a gaussian_filter of a
        # digitize/argsort/cross-spectral/spectrogram/
        # Hilbert/FFT/convolution/interpolation/
        # detrend/filter/resample/decimate/medfilt/
        # wiener/gaussian1d/uniform/maximum/minimum/
        # percentile/rank/generic1d/grey-erosion/
        # grey-dilation/grey-opening/grey-closing/
        # morphological-gradient/n-d median-filter/
        # n-d generic-filter/n-d gaussian-filter result
        # (and of a Welch result through a neutral
        # variable), and a gaussian_filter on the UID
        # side after it. Inner rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp, sg, od, md, cv, tr, rd, ax, fn):\n"
                "    vals = scipy.ndimage.gaussian_filter(scores, 1)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(weights, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=ndimage.gaussian_filter(weights, sigma=1.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(input=scores, sigma=2, order=0, output=None, mode='nearest', cval=0.0, truncate=3.0, radius=2, axes=(0,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, 0, None, 'reflect', 0.0, 4.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, (1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, [1.5]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, order=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, order=(1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, truncate=-1, radius=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, radius=(2,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, axes=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, axes=[0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, sg))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, order=od, mode=md, cval=cv, truncate=tr, radius=rd, axes=ax))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.ndimage.gaussian_filter(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.ndimage.gaussian_filter(scores, 1))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.ndimage.gaussian_filter(np.digitize(scores, bins), 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(np.argsort(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.signal.csd(scores, baseline)[1], 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.signal.spectrogram(scores)[2], 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(np.abs(scipy.signal.hilbert(scores)), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(np.abs(np.fft.rfft(scores)), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(np.convolve(scores, kernel), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(np.interp(grid, xp, scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.signal.detrend(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.signal.lfilter(b, a, scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.signal.resample(scores, 8), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.signal.decimate(scores, 2), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.signal.medfilt(scores, 3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.signal.wiener(scores, 3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.ndimage.gaussian_filter1d(scores, 1), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.ndimage.uniform_filter1d(scores, 3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.ndimage.maximum_filter1d(scores, 3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.ndimage.minimum_filter1d(scores, 3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.ndimage.percentile_filter(scores, 75, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.ndimage.rank_filter(scores, 1, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.ndimage.generic_filter1d(scores, fn, 3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.ndimage.grey_erosion(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.ndimage.grey_dilation(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.ndimage.grey_opening(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.ndimage.grey_closing(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.ndimage.morphological_gradient(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.ndimage.median_filter(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.ndimage.generic_filter(scores, fn, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.ndimage.gaussian_filter(scores, 1), 1))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(psd, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.ndimage.gaussian_filter(uids, 1), weights=scipy.ndimage.gaussian_filter(weights, 1))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC073"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in (
                     "INC022", "INC023", "INC024", "INC025", "INC026", "INC027",
                     "INC028", "INC029", "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037", "INC038", "INC039",
                     "INC040", "INC041", "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055", "INC056", "INC057",
                     "INC058", "INC059", "INC060", "INC061", "INC062", "INC063",
                     "INC064", "INC065", "INC066", "INC067", "INC068", "INC069",
                     "INC070", "INC071", "INC072",):
            self.assertNotIn(rule, rule_ids(report))

    def test_gaussian_filter_nd_analysis_or_unproven_not_flagged_inc073(self):
        # N-d Gaussian filter only for logging/analysis
        # (including a dominant-entry argmax and a mean
        # entry), one value per miner from that miner's
        # own history, and a scalar entry extraction are
        # correct idioms. scores.gaussian_filter,
        # foo.gaussian_filter, np.gaussian_filter,
        # scipy.signal.gaussian_filter, and a bare
        # gaussian_filter name (and gaussian_filter1d/
        # median_filter/generic_filter/uniform_filter
        # forms) do not prove this API; a missing input
        # or sigma, a literal sigma that is the identity
        # (zero/negative/effective radius 0) or not a
        # number, a negative/float/str order, an unknown
        # mode, a str cval, a non-positive or
        # radius-0 truncate, a radius below 1, an axes
        # selecting no/other/duplicated axis, a
        # size/footprint/structure keyword, an extra
        # positional argument (radius/axes are
        # keyword-only), or an unknown or duplicated
        # keyword is not a provable call; Gaussian-
        # filtering an unknown series through a neutral
        # variable or the UID list itself is not this
        # rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger, fn):\n"
                "    logger.info('g %s', scipy.ndimage.gaussian_filter(scores, 1))\n"
                "    logger.info('dom %s', np.argmax(scipy.ndimage.gaussian_filter(scores, 1)))\n"
                "    logger.info('mean %s', np.mean(scipy.ndimage.gaussian_filter(scores, 1)))\n"
                "    weights = [np.mean(scipy.ndimage.gaussian_filter(h, 1)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.ndimage.gaussian_filter(h, 1)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.ndimage.gaussian_filter(scores, 1)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.gaussian_filter(1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.gaussian_filter(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gaussian_filter(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.gaussian_filter(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=gaussian_filter(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(None, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, -1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 0.1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, '1'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, True))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, (1, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, order=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, order=0.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, order='1'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, mode='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, mode=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, mode='constant', cval='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, truncate=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, truncate=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, truncate=0.4))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, truncate='4'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, radius=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, radius=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, radius=0.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, axes=()))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, axes=[]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, axes=(1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, axes=(0, 0)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, axes='0'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, footprint=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, structure=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, 0, None, 'reflect', 0.0, 4.0, 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1, sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(uids, 1))\n"
                "    vals = scipy.ndimage.gaussian_filter(values, 1)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC073", rule_ids(report))

    def test_gaussian_filter_nd_reassigned_or_transformed_not_flagged_inc073(self):
        # Reassigning plain weights, a sorted/sliced/
        # cumulatively summed/argsorted/differenced
        # n-d Gaussian-filter vector, a Welch PSD/
        # spectrogram/Hilbert envelope/cross-spectrum/
        # detrended/filtered/resampled/decimated/
        # median-filtered/Wiener-filtered/Gaussian1d-
        # smoothed/uniform-filtered/maximum-filtered/
        # minimum-filtered/percentile-filtered/rank-
        # filtered/generic1d-filtered/grey-eroded/
        # grey-dilated/grey-opened/grey-closed/
        # morphological-gradient/n-d median-filtered/
        # n-d generic-filtered one (only the outer rule
        # fires), n-d gaussian_filter a bare successive
        # diff (INC032 only), and the pattern in a test
        # file: none fire INC073.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a, fn):\n"
                "    logger.info('g %s', scipy.ndimage.gaussian_filter(scores, 1))\n"
                "    weights = scipy.ndimage.gaussian_filter(scores, 1)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.ndimage.gaussian_filter(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.ndimage.gaussian_filter(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.ndimage.gaussian_filter(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.ndimage.gaussian_filter(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.ndimage.gaussian_filter(scores, 1))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.ndimage.gaussian_filter(scores, 1))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.ndimage.gaussian_filter(scores, 1))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.ndimage.gaussian_filter(scores, 1), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.ndimage.gaussian_filter(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.ndimage.gaussian_filter(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.ndimage.gaussian_filter(scores, 1), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.ndimage.gaussian_filter(scores, 1), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.ndimage.gaussian_filter(scores, 1), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.ndimage.gaussian_filter(scores, 1), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.ndimage.gaussian_filter(scores, 1), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.ndimage.gaussian_filter(scores, 1), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.ndimage.gaussian_filter(scores, 1), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.ndimage.gaussian_filter(scores, 1), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.ndimage.gaussian_filter(scores, 1), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.ndimage.gaussian_filter(scores, 1), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.ndimage.gaussian_filter(scores, 1), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.ndimage.gaussian_filter(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.ndimage.gaussian_filter(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.ndimage.gaussian_filter(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.ndimage.gaussian_filter(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.ndimage.gaussian_filter(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.ndimage.gaussian_filter(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.ndimage.gaussian_filter(scores, 1), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(np.diff(scores), 1))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1))\n"
            ),
        })
        self.assertNotIn("INC073", rule_ids(report))
        for rule in (
                     "INC022", "INC024", "INC030", "INC032", "INC033", "INC049",
                     "INC050", "INC051", "INC052", "INC053", "INC054", "INC055",
                     "INC056", "INC057", "INC058", "INC059", "INC060", "INC061",
                     "INC062", "INC063", "INC064", "INC065", "INC066", "INC067",
                     "INC068", "INC069", "INC070", "INC071", "INC072",):
            self.assertIn(rule, rule_ids(report))

    def test_uniform_filter_nd_weights_flagged_inc074(self):
        # N-d uniform-filtered scores sent as weights:
        # exactly one medium INC074 at the first
        # uniform_filter line, across scipy.ndimage/
        # ndimage/default-size/keyword/full-signature
        # (axes keyword-only)/size-sequence/size-float/
        # origin/axes/variable/abs/sqrt/power forms, a
        # uniform_filter of a digitize/argsort/
        # cross-spectral/spectrogram/Hilbert/FFT/
        # convolution/interpolation/detrend/filter/
        # resample/decimate/medfilt/wiener/gaussian1d/
        # uniform1d/maximum/minimum/percentile/rank/
        # generic1d/grey-erosion/grey-dilation/
        # grey-opening/grey-closing/morphological-
        # gradient/n-d median-filter/n-d generic-filter/
        # n-d gaussian-filter/n-d uniform-filter result
        # (and of a Welch result through a neutral
        # variable), and a uniform_filter on the UID
        # side after it. Inner rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp, sz, md, cv, og, ax, fn):\n"
                "    vals = scipy.ndimage.uniform_filter(scores)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(weights, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=ndimage.uniform_filter(weights, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(input=scores, size=5, output=None, mode='nearest', cval=0.0, origin=1, axes=(0,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, 3, None, 'reflect', 0.0, 0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, (3,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, [3]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, size=3.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, size=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, size=2.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, origin=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, size=5, origin=(2,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, axes=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, axes=[0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, axes=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, sz))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, size=sz, mode=md, cval=cv, origin=og, axes=ax))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.ndimage.uniform_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.ndimage.uniform_filter(scores, size=3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, size=3) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.ndimage.uniform_filter(np.digitize(scores, bins), size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(np.argsort(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.signal.csd(scores, baseline)[1], size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.signal.spectrogram(scores)[2], size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(np.abs(scipy.signal.hilbert(scores)), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(np.abs(np.fft.rfft(scores)), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(np.convolve(scores, kernel), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(np.interp(grid, xp, scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.signal.detrend(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.signal.lfilter(b, a, scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.signal.resample(scores, 8), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.signal.decimate(scores, 2), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.signal.medfilt(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.signal.wiener(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.ndimage.gaussian_filter1d(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.ndimage.uniform_filter1d(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.ndimage.maximum_filter1d(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.ndimage.minimum_filter1d(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.ndimage.percentile_filter(scores, 75, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.ndimage.rank_filter(scores, 1, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.ndimage.generic_filter1d(scores, fn, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.ndimage.grey_erosion(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.ndimage.grey_dilation(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.ndimage.grey_opening(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.ndimage.grey_closing(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.ndimage.morphological_gradient(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.ndimage.median_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.ndimage.generic_filter(scores, fn, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.ndimage.gaussian_filter(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.ndimage.uniform_filter(scores, size=3), size=3))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(psd, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.ndimage.uniform_filter(uids, size=3), weights=scipy.ndimage.uniform_filter(weights, size=3))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC074"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in (
                     "INC022", "INC023", "INC024", "INC025", "INC026", "INC027",
                     "INC028", "INC029", "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037", "INC038", "INC039",
                     "INC040", "INC041", "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055", "INC056", "INC057",
                     "INC058", "INC059", "INC060", "INC061", "INC062", "INC063",
                     "INC064", "INC065", "INC066", "INC067", "INC068", "INC069",
                     "INC070", "INC071", "INC072", "INC073",):
            self.assertNotIn(rule, rule_ids(report))

    def test_uniform_filter_nd_analysis_or_unproven_not_flagged_inc074(self):
        # N-d uniform filter only for logging/analysis
        # (including a dominant-entry argmax and a mean
        # entry), one value per miner from that miner's
        # own history, and a scalar entry extraction are
        # correct idioms. scores.uniform_filter,
        # foo.uniform_filter, np.uniform_filter,
        # scipy.signal.uniform_filter, and a bare
        # uniform_filter name (and uniform_filter1d/
        # median_filter/generic_filter/gaussian_filter/
        # maximum_filter forms) do not prove this API; a
        # missing input, a literal size that is the
        # identity (int(size) < 2) or not a number, an
        # origin outside the size's valid range or not
        # an integer, an unknown mode, a str cval, an
        # axes selecting no/other/duplicated axis, a
        # footprint/sigma/order keyword, an extra
        # positional argument (axes is keyword-only), or
        # an unknown or duplicated keyword is not a
        # provable call; uniform-filtering an unknown
        # series through a neutral variable or the UID
        # list itself is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger, fn):\n"
                "    logger.info('u %s', scipy.ndimage.uniform_filter(scores, size=3))\n"
                "    logger.info('dom %s', np.argmax(scipy.ndimage.uniform_filter(scores, size=3)))\n"
                "    logger.info('mean %s', np.mean(scipy.ndimage.uniform_filter(scores, size=3)))\n"
                "    weights = [np.mean(scipy.ndimage.uniform_filter(h, size=3)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.ndimage.uniform_filter(h, size=3)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.ndimage.uniform_filter(scores, size=3)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.uniform_filter(3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.uniform_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.uniform_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.uniform_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=uniform_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(None, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, size=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, size=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, size=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, size=1.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, size='3'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, size=True))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, size=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, size=(3, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, origin=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, origin=-2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, size=2, origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, origin=0.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, origin='1'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, mode='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, mode=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, mode='constant', cval='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, axes=()))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, axes=[]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, axes=(1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, axes=(0, 0)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, axes='0'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, footprint=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, order=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, 3, None, 'reflect', 0.0, 0, (0,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, 3, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(uids, size=3))\n"
                "    vals = scipy.ndimage.uniform_filter(values, size=3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC074", rule_ids(report))

    def test_uniform_filter_nd_reassigned_or_transformed_not_flagged_inc074(self):
        # Reassigning plain weights, a sorted/sliced/
        # cumulatively summed/argsorted/differenced
        # n-d uniform-filter vector, a Welch PSD/
        # spectrogram/Hilbert envelope/cross-spectrum/
        # detrended/filtered/resampled/decimated/
        # median-filtered/Wiener-filtered/Gaussian1d-
        # smoothed/uniform1d-filtered/maximum1d-filtered/
        # minimum1d-filtered/percentile-filtered/rank-
        # filtered/generic1d-filtered/grey-eroded/
        # grey-dilated/grey-opened/grey-closed/
        # morphological-gradient/n-d median-filtered/
        # n-d generic-filtered/n-d Gaussian-filtered one
        # (only the outer rule fires), n-d uniform_filter
        # a bare successive diff (INC032 only), and the
        # pattern in a test file: none fire INC074.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a, fn):\n"
                "    logger.info('u %s', scipy.ndimage.uniform_filter(scores, size=3))\n"
                "    weights = scipy.ndimage.uniform_filter(scores, size=3)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.ndimage.uniform_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, size=3)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.ndimage.uniform_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.ndimage.uniform_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.ndimage.uniform_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.ndimage.uniform_filter(scores, size=3))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.ndimage.uniform_filter(scores, size=3))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.ndimage.uniform_filter(scores, size=3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.ndimage.uniform_filter(scores, size=3), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.ndimage.uniform_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.ndimage.uniform_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.ndimage.uniform_filter(scores, size=3), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.ndimage.uniform_filter(scores, size=3), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.ndimage.uniform_filter(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.ndimage.uniform_filter(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.ndimage.uniform_filter(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.ndimage.uniform_filter(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.ndimage.uniform_filter(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.ndimage.uniform_filter(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.ndimage.uniform_filter(scores, size=3), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.ndimage.uniform_filter(scores, size=3), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.ndimage.uniform_filter(scores, size=3), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.ndimage.uniform_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.ndimage.uniform_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.ndimage.uniform_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.ndimage.uniform_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.ndimage.uniform_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.ndimage.uniform_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.ndimage.uniform_filter(scores, size=3), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.ndimage.uniform_filter(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(np.diff(scores), size=3))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.ndimage.uniform_filter(scores, size=3))\n"
            ),
        })
        self.assertNotIn("INC074", rule_ids(report))
        for rule in (
                     "INC022", "INC024", "INC030", "INC032", "INC033", "INC049",
                     "INC050", "INC051", "INC052", "INC053", "INC054", "INC055",
                     "INC056", "INC057", "INC058", "INC059", "INC060", "INC061",
                     "INC062", "INC063", "INC064", "INC065", "INC066", "INC067",
                     "INC068", "INC069", "INC070", "INC071", "INC072", "INC073",):
            self.assertIn(rule, rule_ids(report))

    def test_maximum_filter_nd_weights_flagged_inc075(self):
        # N-d maximum-filtered scores sent as weights:
        # exactly one medium INC075 at the first
        # maximum_filter line, across scipy.ndimage/
        # ndimage/size/footprint/keyword/full-signature
        # (axes keyword-only)/size-sequence/size-float/
        # origin/axes/variable/abs/sqrt/power forms, a
        # maximum_filter of a digitize/argsort/
        # cross-spectral/spectrogram/Hilbert/FFT/
        # convolution/interpolation/detrend/filter/
        # resample/decimate/medfilt/wiener/gaussian1d/
        # uniform1d/maximum/minimum/percentile/rank/
        # generic1d/grey-erosion/grey-dilation/
        # grey-opening/grey-closing/morphological-
        # gradient/n-d median-filter/n-d generic-filter/
        # n-d gaussian-filter/n-d uniform-filter/
        # n-d maximum-filter result
        # (and of a Welch result through a neutral
        # variable), and a maximum_filter on the UID
        # side after it. Inner rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp, sz, md, cv, og, ax, fn, fp):\n"
                "    vals = scipy.ndimage.maximum_filter(scores, size=3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(weights, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=ndimage.maximum_filter(weights, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(input=scores, size=5, footprint=None, output=None, mode='nearest', cval=0.0, origin=1, axes=(0,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, 3, None, None, 'reflect', 0.0, 0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, (3,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, [3]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=2.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3, origin=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=5, origin=(2,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3, axes=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3, axes=[0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3, axes=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, sz))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=sz, mode=md, cval=cv, origin=og, axes=ax))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, footprint=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, footprint=[1, 0, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=1, footprint=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, footprint=[0, 1, 0], origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, footprint=fp))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.ndimage.maximum_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.ndimage.maximum_filter(scores, size=3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.ndimage.maximum_filter(np.digitize(scores, bins), size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(np.argsort(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.signal.csd(scores, baseline)[1], size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.signal.spectrogram(scores)[2], size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(np.abs(scipy.signal.hilbert(scores)), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(np.abs(np.fft.rfft(scores)), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(np.convolve(scores, kernel), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(np.interp(grid, xp, scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.signal.detrend(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.signal.lfilter(b, a, scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.signal.resample(scores, 8), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.signal.decimate(scores, 2), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.signal.medfilt(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.signal.wiener(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.ndimage.gaussian_filter1d(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.ndimage.uniform_filter1d(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.ndimage.maximum_filter1d(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.ndimage.minimum_filter1d(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.ndimage.percentile_filter(scores, 75, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.ndimage.rank_filter(scores, 1, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.ndimage.generic_filter1d(scores, fn, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.ndimage.grey_erosion(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.ndimage.grey_dilation(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.ndimage.grey_opening(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.ndimage.grey_closing(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.ndimage.morphological_gradient(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.ndimage.median_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.ndimage.generic_filter(scores, fn, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.ndimage.gaussian_filter(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.ndimage.uniform_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.ndimage.maximum_filter(scores, size=3), size=3))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(psd, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.ndimage.maximum_filter(uids, size=3), weights=scipy.ndimage.maximum_filter(weights, size=3))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC075"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in (
                     "INC022", "INC023", "INC024", "INC025", "INC026", "INC027",
                     "INC028", "INC029", "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037", "INC038", "INC039",
                     "INC040", "INC041", "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055", "INC056", "INC057",
                     "INC058", "INC059", "INC060", "INC061", "INC062", "INC063",
                     "INC064", "INC065", "INC066", "INC067", "INC068", "INC069",
                     "INC070", "INC071", "INC072", "INC073", "INC074",):
            self.assertNotIn(rule, rule_ids(report))

    def test_maximum_filter_nd_analysis_or_unproven_not_flagged_inc075(self):
        # N-d maximum filter only for logging/analysis
        # (including a dominant-entry argmax and a mean
        # entry), one value per miner from that miner's
        # own history, and a scalar entry extraction are
        # correct idioms. scores.maximum_filter,
        # foo.maximum_filter, np.maximum_filter,
        # scipy.signal.maximum_filter, and a bare
        # maximum_filter name (and maximum_filter1d/
        # median_filter/generic_filter/gaussian_filter/
        # maximum_filter forms) do not prove this API; a
        # missing input, a literal size that is the
        # identity (int(size) < 2) or not a number, an
        # origin outside the size's valid range or not
        # an integer, an unknown mode, a str cval, an
        # axes selecting no/other/duplicated axis, a
        # footprint/sigma/order keyword, an extra
        # positional argument (axes is keyword-only), or
        # an unknown or duplicated keyword is not a
        # provable call; maximum-filtering an unknown
        # series through a neutral variable or the UID
        # list itself is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger, fn):\n"
                "    logger.info('u %s', scipy.ndimage.maximum_filter(scores, size=3))\n"
                "    logger.info('dom %s', np.argmax(scipy.ndimage.maximum_filter(scores, size=3)))\n"
                "    logger.info('mean %s', np.mean(scipy.ndimage.maximum_filter(scores, size=3)))\n"
                "    weights = [np.mean(scipy.ndimage.maximum_filter(h, size=3)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.ndimage.maximum_filter(h, size=3)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.ndimage.maximum_filter(scores, size=3)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.maximum_filter(3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.maximum_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.maximum_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.maximum_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=maximum_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(None, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=1.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size='3'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=True))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, footprint=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, footprint=[0, 1, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3, footprint=[0, 1, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, footprint=[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, footprint=[]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, footprint=[0, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, footprint=[[1, 1, 1]]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, footprint='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=(3, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3, origin=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3, origin=-2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=2, origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3, origin=0.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3, origin='1'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3, mode='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3, mode=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3, mode='constant', cval='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3, axes=()))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3, axes=[]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3, axes=(1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3, axes=(0, 0)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3, axes='0'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, structure=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3, sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3, order=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, 3, None, None, 'reflect', 0.0, 0, (0,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, 3, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(uids, size=3))\n"
                "    vals = scipy.ndimage.maximum_filter(values, size=3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC075", rule_ids(report))

    def test_maximum_filter_nd_reassigned_or_transformed_not_flagged_inc075(self):
        # Reassigning plain weights, a sorted/sliced/
        # cumulatively summed/argsorted/differenced
        # n-d maximum-filter vector, a Welch PSD/
        # spectrogram/Hilbert envelope/cross-spectrum/
        # detrended/filtered/resampled/decimated/
        # median-filtered/Wiener-filtered/Gaussian1d-
        # smoothed/uniform1d-filtered/maximum1d-filtered/
        # minimum1d-filtered/percentile-filtered/rank-
        # filtered/generic1d-filtered/grey-eroded/
        # grey-dilated/grey-opened/grey-closed/
        # morphological-gradient/n-d median-filtered/
        # n-d generic-filtered/n-d Gaussian-filtered one
        # (only the outer rule fires), n-d maximum_filter
        # a bare successive diff (INC032 only), and the
        # pattern in a test file: none fire INC075.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a, fn):\n"
                "    logger.info('u %s', scipy.ndimage.maximum_filter(scores, size=3))\n"
                "    weights = scipy.ndimage.maximum_filter(scores, size=3)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.ndimage.maximum_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.ndimage.maximum_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.ndimage.maximum_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.ndimage.maximum_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.ndimage.maximum_filter(scores, size=3))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.ndimage.maximum_filter(scores, size=3))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.ndimage.maximum_filter(scores, size=3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.ndimage.maximum_filter(scores, size=3), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.ndimage.maximum_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.ndimage.maximum_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.ndimage.maximum_filter(scores, size=3), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.ndimage.maximum_filter(scores, size=3), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.ndimage.maximum_filter(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.ndimage.maximum_filter(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.ndimage.maximum_filter(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.ndimage.maximum_filter(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.ndimage.maximum_filter(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.ndimage.maximum_filter(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.ndimage.maximum_filter(scores, size=3), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.ndimage.maximum_filter(scores, size=3), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.ndimage.maximum_filter(scores, size=3), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.ndimage.maximum_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.ndimage.maximum_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.ndimage.maximum_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.ndimage.maximum_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.ndimage.maximum_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.ndimage.maximum_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.ndimage.maximum_filter(scores, size=3), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.ndimage.maximum_filter(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.ndimage.maximum_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(np.diff(scores), size=3))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3))\n"
            ),
        })
        self.assertNotIn("INC075", rule_ids(report))
        for rule in (
                     "INC022", "INC024", "INC030", "INC032", "INC033", "INC049",
                     "INC050", "INC051", "INC052", "INC053", "INC054", "INC055",
                     "INC056", "INC057", "INC058", "INC059", "INC060", "INC061",
                     "INC062", "INC063", "INC064", "INC065", "INC066", "INC067",
                     "INC068", "INC069", "INC070", "INC071", "INC072", "INC073", "INC074",):
            self.assertIn(rule, rule_ids(report))

    def test_minimum_filter_nd_weights_flagged_inc076(self):
        # N-d minimum-filtered scores sent as weights:
        # exactly one medium INC076 at the first
        # minimum_filter line, across scipy.ndimage/
        # ndimage/size/footprint/keyword/full-signature
        # (axes keyword-only)/size-sequence/size-float/
        # origin/axes/variable/abs/sqrt/power forms, a
        # minimum_filter of a digitize/argsort/
        # cross-spectral/spectrogram/Hilbert/FFT/
        # convolution/interpolation/detrend/filter/
        # resample/decimate/medfilt/wiener/gaussian1d/
        # uniform1d/maximum/minimum/percentile/rank/
        # generic1d/grey-erosion/grey-dilation/
        # grey-opening/grey-closing/morphological-
        # gradient/n-d median-filter/n-d generic-filter/
        # n-d gaussian-filter/n-d uniform-filter/
        # n-d minimum-filter/n-d maximum-filter result
        # (and of a Welch result through a neutral
        # variable), and a minimum_filter on the UID
        # side after it. Inner rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp, sz, md, cv, og, ax, fn, fp):\n"
                "    vals = scipy.ndimage.minimum_filter(scores, size=3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(weights, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=ndimage.minimum_filter(weights, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(input=scores, size=5, footprint=None, output=None, mode='nearest', cval=0.0, origin=1, axes=(0,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, 3, None, None, 'reflect', 0.0, 0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, (3,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, [3]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=2.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3, origin=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=5, origin=(2,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3, axes=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3, axes=[0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3, axes=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, sz))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=sz, mode=md, cval=cv, origin=og, axes=ax))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, footprint=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, footprint=[1, 0, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=1, footprint=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, footprint=[0, 1, 0], origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, footprint=fp))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.ndimage.minimum_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.ndimage.minimum_filter(scores, size=3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.ndimage.minimum_filter(np.digitize(scores, bins), size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(np.argsort(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.signal.csd(scores, baseline)[1], size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.signal.spectrogram(scores)[2], size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(np.abs(scipy.signal.hilbert(scores)), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(np.abs(np.fft.rfft(scores)), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(np.convolve(scores, kernel), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(np.interp(grid, xp, scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.signal.detrend(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.signal.lfilter(b, a, scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.signal.resample(scores, 8), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.signal.decimate(scores, 2), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.signal.medfilt(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.signal.wiener(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.ndimage.gaussian_filter1d(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.ndimage.uniform_filter1d(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.ndimage.maximum_filter1d(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.ndimage.minimum_filter1d(scores, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.ndimage.percentile_filter(scores, 75, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.ndimage.rank_filter(scores, 1, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.ndimage.generic_filter1d(scores, fn, 3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.ndimage.grey_erosion(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.ndimage.grey_dilation(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.ndimage.grey_opening(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.ndimage.grey_closing(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.ndimage.morphological_gradient(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.ndimage.median_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.ndimage.generic_filter(scores, fn, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.ndimage.gaussian_filter(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.ndimage.uniform_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.ndimage.minimum_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.ndimage.maximum_filter(scores, size=3), size=3))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(psd, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.ndimage.minimum_filter(uids, size=3), weights=scipy.ndimage.minimum_filter(weights, size=3))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC076"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in (
                     "INC022", "INC023", "INC024", "INC025", "INC026", "INC027",
                     "INC028", "INC029", "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037", "INC038", "INC039",
                     "INC040", "INC041", "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055", "INC056", "INC057",
                     "INC058", "INC059", "INC060", "INC061", "INC062", "INC063",
                     "INC064", "INC065", "INC066", "INC067", "INC068", "INC069",
                     "INC070", "INC071", "INC072", "INC073", "INC074", "INC075",):
            self.assertNotIn(rule, rule_ids(report))

    def test_minimum_filter_nd_analysis_or_unproven_not_flagged_inc076(self):
        # N-d minimum filter only for logging/analysis
        # (including a dominant-entry argmax and a mean
        # entry), one value per miner from that miner's
        # own history, and a scalar entry extraction are
        # correct idioms. scores.minimum_filter,
        # foo.minimum_filter, np.minimum_filter,
        # scipy.signal.minimum_filter, and a bare
        # minimum_filter name (and maximum_filter1d/
        # median_filter/generic_filter/gaussian_filter/
        # maximum_filter/laplace forms) do not prove this API; a
        # missing input, a literal size that is the
        # identity (int(size) < 2) or not a number, an
        # origin outside the size's valid range or not
        # an integer, an unknown mode, a str cval, an
        # axes selecting no/other/duplicated axis, a
        # footprint/sigma/order keyword, an extra
        # positional argument (axes is keyword-only), or
        # an unknown or duplicated keyword is not a
        # provable call; minimum-filtering an unknown
        # series through a neutral variable or the UID
        # list itself is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger, fn):\n"
                "    logger.info('u %s', scipy.ndimage.minimum_filter(scores, size=3))\n"
                "    logger.info('dom %s', np.argmax(scipy.ndimage.minimum_filter(scores, size=3)))\n"
                "    logger.info('mean %s', np.mean(scipy.ndimage.minimum_filter(scores, size=3)))\n"
                "    weights = [np.mean(scipy.ndimage.minimum_filter(h, size=3)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.ndimage.minimum_filter(h, size=3)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.ndimage.minimum_filter(scores, size=3)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.minimum_filter(3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.minimum_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.minimum_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.minimum_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=minimum_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1))\n"
                                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(None, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=1.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size='3'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=True))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, footprint=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, footprint=[0, 1, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3, footprint=[0, 1, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, footprint=[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, footprint=[]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, footprint=[0, 0, 0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, footprint=[[1, 1, 1]]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, footprint='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=(3, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3, origin=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3, origin=-2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=2, origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3, origin=0.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3, origin='1'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3, mode='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3, mode=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3, mode='constant', cval='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3, axes=()))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3, axes=[]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3, axes=(1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3, axes=(0, 0)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3, axes='0'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, structure=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3, sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3, order=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, 3, None, None, 'reflect', 0.0, 0, (0,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, 3, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(uids, size=3))\n"
                "    vals = scipy.ndimage.minimum_filter(values, size=3)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC076", rule_ids(report))

    def test_minimum_filter_nd_reassigned_or_transformed_not_flagged_inc076(self):
        # Reassigning plain weights, a sorted/sliced/
        # cumulatively summed/argsorted/differenced
        # n-d minimum-filter vector, a Welch PSD/
        # spectrogram/Hilbert envelope/cross-spectrum/
        # detrended/filtered/resampled/decimated/
        # median-filtered/Wiener-filtered/Gaussian1d-
        # smoothed/uniform1d-filtered/maximum1d-filtered/
        # minimum1d-filtered/percentile-filtered/rank-
        # filtered/generic1d-filtered/grey-eroded/
        # grey-dilated/grey-opened/grey-closed/
        # morphological-gradient/n-d median-filtered/
        # n-d generic-filtered/n-d Gaussian-filtered/
        # n-d uniform-filtered/n-d maximum-filtered one
        # (only the outer rule fires), n-d minimum_filter
        # a bare successive diff (INC032 only), and the
        # pattern in a test file: none fire INC076.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a, fn):\n"
                "    logger.info('u %s', scipy.ndimage.minimum_filter(scores, size=3))\n"
                "    weights = scipy.ndimage.minimum_filter(scores, size=3)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.ndimage.minimum_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.ndimage.minimum_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.ndimage.minimum_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.ndimage.minimum_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.ndimage.minimum_filter(scores, size=3))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.ndimage.minimum_filter(scores, size=3))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.ndimage.minimum_filter(scores, size=3))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.ndimage.minimum_filter(scores, size=3), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.ndimage.minimum_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.ndimage.minimum_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.ndimage.minimum_filter(scores, size=3), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.ndimage.minimum_filter(scores, size=3), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.ndimage.minimum_filter(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.ndimage.minimum_filter(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.ndimage.minimum_filter(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.ndimage.minimum_filter(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.ndimage.minimum_filter(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.ndimage.minimum_filter(scores, size=3), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.ndimage.minimum_filter(scores, size=3), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.ndimage.minimum_filter(scores, size=3), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.ndimage.minimum_filter(scores, size=3), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.ndimage.minimum_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.ndimage.minimum_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.ndimage.minimum_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.ndimage.minimum_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.ndimage.minimum_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.ndimage.minimum_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.ndimage.minimum_filter(scores, size=3), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.ndimage.minimum_filter(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.ndimage.minimum_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.ndimage.minimum_filter(scores, size=3), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(np.diff(scores), size=3))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3))\n"
            ),
        })
        self.assertNotIn("INC076", rule_ids(report))
        for rule in (
                     "INC022", "INC024", "INC030", "INC032", "INC033", "INC049",
                     "INC050", "INC051", "INC052", "INC053", "INC054", "INC055",
                     "INC056", "INC057", "INC058", "INC059", "INC060", "INC061",
                     "INC062", "INC063", "INC064", "INC065", "INC066", "INC067",
                     "INC068", "INC069", "INC070", "INC071", "INC072", "INC073", "INC074", "INC075",):
            self.assertIn(rule, rule_ids(report))

    def test_gaussian_laplace_weights_flagged_inc077(self):
        # Gaussian-Laplace scores sent as weights:
        # exactly one medium INC077 at the first
        # gaussian_laplace line, across scipy.ndimage/
        # ndimage/keyword/full-signature (truncate/
        # radius/axes keyword-only)/sigma-sequence/
        # mode-sequence/truncate/radius/axes/variable/
        # abs/sqrt/power forms, a gaussian_laplace of a
        # digitize/argsort/cross-spectral/spectrogram/
        # Hilbert/FFT/convolution/interpolation/
        # detrend/filter/resample/decimate/medfilt/
        # wiener/gaussian1d/uniform1d/maximum1d/
        # minimum1d/percentile/rank/generic1d/grey-
        # erosion/grey-dilation/grey-opening/grey-
        # closing/morphological-gradient/n-d median/
        # n-d generic/n-d gaussian/n-d uniform/n-d
        # maximum/n-d minimum/gaussian-laplace result
        # (and of a Welch result through a neutral
        # variable), and a gaussian_laplace on the UID
        # side after it. Inner rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp, sg, md, cv, tr, rd, ax, fn):\n"
                "    vals = scipy.ndimage.gaussian_laplace(scores, sigma=1)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(weights, sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=ndimage.gaussian_laplace(weights, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(input=scores, sigma=1.5, output=None, mode='nearest', cval=0.0, truncate=2.0, radius=None, axes=(0,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, None, 'reflect', 0.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, (1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, [1.5]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, sigma=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, mode=('reflect',)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, truncate=0, radius=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, radius=(2,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, axes=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, axes=[0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, axes=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, sg))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, sigma=sg, mode=md, cval=cv, truncate=tr, radius=rd, axes=ax))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.ndimage.gaussian_laplace(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.ndimage.gaussian_laplace(scores, 1))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.ndimage.gaussian_laplace(np.digitize(scores, bins), 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(np.argsort(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.signal.csd(scores, baseline)[1], 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.signal.spectrogram(scores)[2], 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(np.abs(scipy.signal.hilbert(scores)), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(np.abs(np.fft.rfft(scores)), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(np.convolve(scores, kernel), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(np.interp(grid, xp, scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.signal.detrend(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.signal.lfilter(b, a, scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.signal.resample(scores, 8), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.signal.decimate(scores, 2), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.signal.medfilt(scores, 3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.signal.wiener(scores, 3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.ndimage.gaussian_filter1d(scores, 1), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.ndimage.uniform_filter1d(scores, 3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.ndimage.maximum_filter1d(scores, 3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.ndimage.minimum_filter1d(scores, 3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.ndimage.percentile_filter(scores, 75, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.ndimage.rank_filter(scores, 1, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.ndimage.generic_filter1d(scores, fn, 3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.ndimage.grey_erosion(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.ndimage.grey_dilation(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.ndimage.grey_opening(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.ndimage.grey_closing(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.ndimage.morphological_gradient(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.ndimage.median_filter(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.ndimage.generic_filter(scores, fn, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.ndimage.gaussian_filter(scores, 1), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.ndimage.uniform_filter(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.ndimage.maximum_filter(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.ndimage.minimum_filter(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.ndimage.gaussian_laplace(scores, 1), 1))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(psd, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.ndimage.gaussian_laplace(uids, 1), weights=scipy.ndimage.gaussian_laplace(weights, 1))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC077"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in (
                     "INC022", "INC023", "INC024", "INC025", "INC026", "INC027",
                     "INC028", "INC029", "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037", "INC038", "INC039",
                     "INC040", "INC041", "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055", "INC056", "INC057",
                     "INC058", "INC059", "INC060", "INC061", "INC062", "INC063",
                     "INC064", "INC065", "INC066", "INC067", "INC068", "INC069",
                     "INC070", "INC071", "INC072", "INC073", "INC074", "INC075",
                     "INC076",):
            self.assertNotIn(rule, rule_ids(report))

    def test_gaussian_laplace_analysis_or_unproven_not_flagged_inc077(self):
        # Gaussian Laplace only for logging/analysis
        # (including a dominant-entry argmax and a mean
        # entry), one value per miner from that miner's
        # own history, and a scalar entry extraction are
        # correct idioms. scores.gaussian_laplace,
        # foo.gaussian_laplace, np.gaussian_laplace,
        # scipy.signal.gaussian_laplace, and a bare
        # gaussian_laplace name (and median_filter/
        # generic_filter/gaussian_filter/maximum_filter/
        # minimum_filter/laplace forms) do not prove
        # this API; a missing input
        # or sigma, a literal sigma that is the identity
        # (sigma<=0, or effective radius 0) or not a
        # number, a non-positive/small truncate, a
        # radius selecting no neighbour, an unknown
        # mode, a str cval, an axes selecting no/other/
        # duplicated axis, an order/size/footprint/
        # origin/structure keyword, an extra positional
        # argument (truncate/radius/axes are
        # keyword-only), or an unknown or duplicated
        # keyword is not a provable call; Laplace-
        # filtering an unknown series through a neutral
        # variable or the UID list itself is not this
        # rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger, fn):\n"
                "    logger.info('u %s', scipy.ndimage.gaussian_laplace(scores, 1))\n"
                "    logger.info('dom %s', np.argmax(scipy.ndimage.gaussian_laplace(scores, 1)))\n"
                "    logger.info('mean %s', np.mean(scipy.ndimage.gaussian_laplace(scores, 1)))\n"
                "    weights = [np.mean(scipy.ndimage.gaussian_laplace(h, 1)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.ndimage.gaussian_laplace(h, 1)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.ndimage.gaussian_laplace(scores, 1)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.gaussian_laplace(1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.gaussian_laplace(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gaussian_laplace(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.gaussian_laplace(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=gaussian_laplace(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(None, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, sigma=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, -1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 0.1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, '1'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, True))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, (1, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, truncate=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, truncate=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, truncate=0.4))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, truncate='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, truncate=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, radius=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, radius=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, radius=1.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, mode='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, mode=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, mode=('reflect', 'reflect')))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, mode='constant', cval='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, axes=()))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, axes=[]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, axes=(1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, axes=(0, 0)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, axes='0'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, order=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, footprint=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, structure=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, None, 'reflect', 0.0, 2.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1, sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(uids, 1))\n"
                "    vals = scipy.ndimage.gaussian_laplace(values, 1)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC077", rule_ids(report))

    def test_gaussian_laplace_reassigned_or_transformed_not_flagged_inc077(self):
        # Reassigning plain weights, a sorted/sliced/
        # cumulatively summed/argsorted/differenced
        # Gaussian-Laplace vector, a Welch PSD/
        # spectrogram/Hilbert envelope/cross-spectrum/
        # detrended/filtered/resampled/decimated/
        # median-filtered/Wiener-filtered/Gaussian1d-
        # smoothed/uniform1d-filtered/maximum1d-filtered/
        # minimum1d-filtered/percentile-filtered/rank-
        # filtered/generic1d-filtered/grey-eroded/
        # grey-dilated/grey-opened/grey-closed/
        # morphological-gradient/n-d median-filtered/
        # n-d generic-filtered/n-d Gaussian-filtered/
        # n-d uniform-filtered/n-d maximum-filtered/n-d minimum-filtered one
        # (only the outer rule fires), gaussian_laplace
        # a bare successive diff (INC032 only), and the
        # pattern in a test file: none fire INC077.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a, fn):\n"
                "    logger.info('u %s', scipy.ndimage.gaussian_laplace(scores, 1))\n"
                "    weights = scipy.ndimage.gaussian_laplace(scores, 1)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.ndimage.gaussian_laplace(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.ndimage.gaussian_laplace(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.ndimage.gaussian_laplace(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.ndimage.gaussian_laplace(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.ndimage.gaussian_laplace(scores, 1))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.ndimage.gaussian_laplace(scores, 1))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.ndimage.gaussian_laplace(scores, 1))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.ndimage.gaussian_laplace(scores, 1), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.ndimage.gaussian_laplace(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.ndimage.gaussian_laplace(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.ndimage.gaussian_laplace(scores, 1), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.ndimage.gaussian_laplace(scores, 1), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.ndimage.gaussian_laplace(scores, 1), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.ndimage.gaussian_laplace(scores, 1), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.ndimage.gaussian_laplace(scores, 1), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.ndimage.gaussian_laplace(scores, 1), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.ndimage.gaussian_laplace(scores, 1), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.ndimage.gaussian_laplace(scores, 1), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.ndimage.gaussian_laplace(scores, 1), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.ndimage.gaussian_laplace(scores, 1), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.ndimage.gaussian_laplace(scores, 1), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.ndimage.gaussian_laplace(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.ndimage.gaussian_laplace(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.ndimage.gaussian_laplace(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.ndimage.gaussian_laplace(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.ndimage.gaussian_laplace(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.ndimage.gaussian_laplace(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.ndimage.gaussian_laplace(scores, 1), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.ndimage.gaussian_laplace(scores, 1), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.ndimage.gaussian_laplace(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.ndimage.gaussian_laplace(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.ndimage.gaussian_laplace(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(np.diff(scores), 1))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, 1))\n"
            ),
        })
        self.assertNotIn("INC077", rule_ids(report))
        for rule in (
                     "INC022", "INC024", "INC030", "INC032", "INC033", "INC049",
                     "INC050", "INC051", "INC052", "INC053", "INC054", "INC055",
                     "INC056", "INC057", "INC058", "INC059", "INC060", "INC061",
                     "INC062", "INC063", "INC064", "INC065", "INC066", "INC067",
                     "INC068", "INC069", "INC070", "INC071", "INC072", "INC073", "INC074", "INC075", "INC076",):
            self.assertIn(rule, rule_ids(report))

    def test_gaussian_gradient_magnitude_weights_flagged_inc078(self):
        # Gaussian gradient-magnitude scores sent as weights:
        # exactly one medium INC078 at the first
        # gaussian_gradient_magnitude line, across scipy.ndimage/
        # ndimage/keyword/full-signature (truncate/
        # radius/axes keyword-only)/sigma-sequence/
        # mode-sequence/truncate/radius/axes/variable/
        # abs/sqrt/power forms, a gaussian_gradient_magnitude of a
        # digitize/argsort/cross-spectral/spectrogram/
        # Hilbert/FFT/convolution/interpolation/
        # detrend/filter/resample/decimate/medfilt/
        # wiener/gaussian1d/uniform1d/maximum1d/
        # minimum1d/percentile/rank/generic1d/grey-
        # erosion/grey-dilation/grey-opening/grey-
        # closing/morphological-gradient/n-d median/
        # n-d generic/n-d gaussian/n-d uniform/n-d
        # maximum/n-d minimum/gaussian-laplace/
        # gaussian-gradient-magnitude result
        # (and of a Welch result through a neutral
        # variable), and a gaussian_gradient_magnitude on the UID
        # side after it. Inner rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp, sg, md, cv, tr, rd, ax, fn):\n"
                "    vals = scipy.ndimage.gaussian_gradient_magnitude(scores, sigma=1)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(weights, sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=ndimage.gaussian_gradient_magnitude(weights, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(input=scores, sigma=1.5, output=None, mode='nearest', cval=0.0, truncate=2.0, radius=None, axes=(0,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, None, 'reflect', 0.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, (1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, [1.5]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, sigma=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, mode=('reflect',)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, truncate=0, radius=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, radius=(2,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, axes=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, axes=[0]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, axes=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, sg))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, sigma=sg, mode=md, cval=cv, truncate=tr, radius=rd, axes=ax))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.ndimage.gaussian_gradient_magnitude(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.ndimage.gaussian_gradient_magnitude(scores, 1))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.ndimage.gaussian_gradient_magnitude(np.digitize(scores, bins), 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(np.argsort(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.signal.csd(scores, baseline)[1], 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.signal.spectrogram(scores)[2], 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(np.abs(scipy.signal.hilbert(scores)), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(np.abs(np.fft.rfft(scores)), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(np.convolve(scores, kernel), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(np.interp(grid, xp, scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.signal.detrend(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.signal.lfilter(b, a, scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.signal.resample(scores, 8), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.signal.decimate(scores, 2), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.signal.medfilt(scores, 3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.signal.wiener(scores, 3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.ndimage.gaussian_filter1d(scores, 1), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.ndimage.uniform_filter1d(scores, 3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.ndimage.maximum_filter1d(scores, 3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.ndimage.minimum_filter1d(scores, 3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.ndimage.percentile_filter(scores, 75, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.ndimage.rank_filter(scores, 1, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.ndimage.generic_filter1d(scores, fn, 3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.ndimage.grey_erosion(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.ndimage.grey_dilation(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.ndimage.grey_opening(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.ndimage.grey_closing(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.ndimage.morphological_gradient(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.ndimage.median_filter(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.ndimage.generic_filter(scores, fn, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.ndimage.gaussian_filter(scores, 1), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.ndimage.uniform_filter(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.ndimage.maximum_filter(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.ndimage.minimum_filter(scores, size=3), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.ndimage.gaussian_laplace(scores, 1), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.ndimage.gaussian_gradient_magnitude(scores, 1), 1))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(psd, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.ndimage.gaussian_gradient_magnitude(uids, 1), weights=scipy.ndimage.gaussian_gradient_magnitude(weights, 1))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC078"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in (
                     "INC022", "INC023", "INC024", "INC025", "INC026", "INC027",
                     "INC028", "INC029", "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037", "INC038", "INC039",
                     "INC040", "INC041", "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055", "INC056", "INC057",
                     "INC058", "INC059", "INC060", "INC061", "INC062", "INC063",
                     "INC064", "INC065", "INC066", "INC067", "INC068", "INC069",
                     "INC070", "INC071", "INC072", "INC073", "INC074", "INC075",
                     "INC076", "INC077",):
            self.assertNotIn(rule, rule_ids(report))

    def test_gaussian_gradient_magnitude_analysis_or_unproven_not_flagged_inc078(self):
        # Gaussian gradient magnitude only for logging/analysis
        # (including a dominant-entry argmax and a mean
        # entry), one value per miner from that miner's
        # own history, and a scalar entry extraction are
        # correct idioms. scores.gaussian_gradient_magnitude,
        # foo.gaussian_gradient_magnitude, np.gaussian_gradient_magnitude,
        # scipy.signal.gaussian_gradient_magnitude, and a bare
        # gaussian_gradient_magnitude name (and median_filter/
        # generic_filter/gaussian_filter/maximum_filter/
        # minimum_filter/gaussian_laplace/spline_filter
        # forms) do not prove this API; a missing input
        # or sigma, a literal sigma that is the identity
        # (sigma<=0, or effective radius 0) or not a
        # number, a non-positive/small truncate, a
        # radius selecting no neighbour, an unknown
        # mode, a str cval, an axes selecting no/other/
        # duplicated axis, an order/size/footprint/
        # origin/structure keyword, an extra positional
        # argument (truncate/radius/axes are
        # keyword-only), or an unknown or duplicated
        # keyword is not a provable call; Gradient-magnitude
        # filtering an unknown series through a neutral
        # variable or the UID list itself is not this
        # rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger, fn):\n"
                "    logger.info('u %s', scipy.ndimage.gaussian_gradient_magnitude(scores, 1))\n"
                "    logger.info('dom %s', np.argmax(scipy.ndimage.gaussian_gradient_magnitude(scores, 1)))\n"
                "    logger.info('mean %s', np.mean(scipy.ndimage.gaussian_gradient_magnitude(scores, 1)))\n"
                "    weights = [np.mean(scipy.ndimage.gaussian_gradient_magnitude(h, 1)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.ndimage.gaussian_gradient_magnitude(h, 1)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.ndimage.gaussian_gradient_magnitude(scores, 1)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.gaussian_gradient_magnitude(1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.gaussian_gradient_magnitude(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.gaussian_gradient_magnitude(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.gaussian_gradient_magnitude(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=gaussian_gradient_magnitude(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(None, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, sigma=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, -1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 0.1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, '1'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, True))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, (1, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, truncate=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, truncate=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, truncate=0.4))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, truncate='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, truncate=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, radius=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, radius=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, radius=1.5))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, mode='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, mode=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, mode=('reflect', 'reflect')))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, mode='constant', cval='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, axes=()))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, axes=[]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, axes=(1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, axes=(0, 0)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, axes='0'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, order=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, footprint=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, structure=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, None, 'reflect', 0.0, 2.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1, sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(uids, 1))\n"
                "    vals = scipy.ndimage.gaussian_gradient_magnitude(values, 1)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC078", rule_ids(report))

    def test_gaussian_gradient_magnitude_reassigned_or_transformed_not_flagged_inc078(self):
        # Reassigning plain weights, a sorted/sliced/
        # cumulatively summed/argsorted/differenced
        # Gaussian gradient-magnitude vector, a Welch PSD/
        # spectrogram/Hilbert envelope/cross-spectrum/
        # detrended/filtered/resampled/decimated/
        # median-filtered/Wiener-filtered/Gaussian1d-
        # smoothed/uniform1d-filtered/maximum1d-filtered/
        # minimum1d-filtered/percentile-filtered/rank-
        # filtered/generic1d-filtered/grey-eroded/
        # grey-dilated/grey-opened/grey-closed/
        # morphological-gradient/n-d median-filtered/
        # n-d generic-filtered/n-d Gaussian-filtered/
        # n-d uniform-filtered/n-d maximum-filtered/n-d minimum-filtered/
        # gaussian-laplace one (only the outer rule
        # fires), gaussian_gradient_magnitude
        # a bare successive diff (INC032 only), and the
        # pattern in a test file: none fire INC078.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a, fn):\n"
                "    logger.info('u %s', scipy.ndimage.gaussian_gradient_magnitude(scores, 1))\n"
                "    weights = scipy.ndimage.gaussian_gradient_magnitude(scores, 1)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.ndimage.gaussian_gradient_magnitude(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.ndimage.gaussian_gradient_magnitude(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.ndimage.gaussian_gradient_magnitude(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.ndimage.gaussian_gradient_magnitude(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.ndimage.gaussian_gradient_magnitude(scores, 1))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.ndimage.gaussian_gradient_magnitude(scores, 1))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.ndimage.gaussian_gradient_magnitude(scores, 1))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.ndimage.gaussian_gradient_magnitude(scores, 1), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.ndimage.gaussian_gradient_magnitude(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.ndimage.gaussian_gradient_magnitude(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.ndimage.gaussian_gradient_magnitude(scores, 1), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.ndimage.gaussian_gradient_magnitude(scores, 1), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.ndimage.gaussian_gradient_magnitude(scores, 1), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.ndimage.gaussian_gradient_magnitude(scores, 1), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.ndimage.gaussian_gradient_magnitude(scores, 1), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.ndimage.gaussian_gradient_magnitude(scores, 1), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.ndimage.gaussian_gradient_magnitude(scores, 1), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.ndimage.gaussian_gradient_magnitude(scores, 1), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.ndimage.gaussian_gradient_magnitude(scores, 1), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.ndimage.gaussian_gradient_magnitude(scores, 1), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.ndimage.gaussian_gradient_magnitude(scores, 1), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.ndimage.gaussian_gradient_magnitude(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.ndimage.gaussian_gradient_magnitude(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.ndimage.gaussian_gradient_magnitude(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.ndimage.gaussian_gradient_magnitude(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.ndimage.gaussian_gradient_magnitude(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.ndimage.gaussian_gradient_magnitude(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.ndimage.gaussian_gradient_magnitude(scores, 1), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.ndimage.gaussian_gradient_magnitude(scores, 1), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.ndimage.gaussian_gradient_magnitude(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.ndimage.gaussian_gradient_magnitude(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.ndimage.gaussian_gradient_magnitude(scores, 1), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.ndimage.gaussian_gradient_magnitude(scores, 1), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(np.diff(scores), 1))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, 1))\n"
            ),
        })
        self.assertNotIn("INC078", rule_ids(report))
        for rule in (
                     "INC022", "INC024", "INC030", "INC032", "INC033", "INC049",
                     "INC050", "INC051", "INC052", "INC053", "INC054", "INC055",
                     "INC056", "INC057", "INC058", "INC059", "INC060", "INC061",
                     "INC062", "INC063", "INC064", "INC065", "INC066", "INC067",
                     "INC068", "INC069", "INC070", "INC071", "INC072", "INC073", "INC074", "INC075", "INC076", "INC077",):
            self.assertIn(rule, rule_ids(report))


    def test_laplace_weights_flagged_inc079(self):
        # Plain Laplace scores sent as weights: exactly
        # one medium INC079 at the first laplace line,
        # across scipy.ndimage/ndimage/keyword/full-
        # signature/mode-sequence/variable/abs/sqrt/
        # power forms, a laplace of a digitize/argsort/
        # cross-spectral/spectrogram/Hilbert/FFT/
        # convolution/interpolation/detrend/filter/
        # resample/decimate/medfilt/wiener/gaussian1d/
        # uniform1d/maximum1d/minimum1d/percentile/rank/
        # generic1d/grey-erosion/grey-dilation/grey-
        # opening/grey-closing/morphological-gradient/
        # n-d median/n-d generic/n-d gaussian/n-d
        # uniform/n-d maximum/n-d minimum/gaussian-
        # laplace/gaussian-gradient-magnitude/laplace
        # result (and of a Welch result through a
        # neutral variable), and a laplace on the UID
        # side after it. Inner rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp, out, md, cv, fn):\n"
                "    vals = scipy.ndimage.laplace(scores)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(weights))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=ndimage.laplace(weights))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(input=scores, output=None, mode='nearest', cval=0.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores, None, 'constant', 1.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores, mode=('reflect',)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores, mode='grid-wrap'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores, output=out))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores, output=out, mode=md, cval=cv))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.ndimage.laplace(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.ndimage.laplace(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.ndimage.laplace(np.digitize(scores, bins))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(np.digitize(scores, bins)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(np.argsort(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.signal.csd(scores, baseline)[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.signal.spectrogram(scores)[2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(np.abs(scipy.signal.hilbert(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(np.abs(np.fft.rfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(np.convolve(scores, kernel)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(np.interp(grid, xp, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.signal.detrend(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.signal.lfilter(b, a, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.signal.resample(scores, 8)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.signal.decimate(scores, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.signal.medfilt(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.signal.wiener(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.ndimage.gaussian_filter1d(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.ndimage.uniform_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.ndimage.maximum_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.ndimage.minimum_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.ndimage.percentile_filter(scores, 75, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.ndimage.rank_filter(scores, 1, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.ndimage.generic_filter1d(scores, fn, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.ndimage.grey_erosion(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.ndimage.grey_dilation(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.ndimage.grey_opening(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.ndimage.grey_closing(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.ndimage.morphological_gradient(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.ndimage.median_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.ndimage.generic_filter(scores, fn, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.ndimage.gaussian_filter(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.ndimage.uniform_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.ndimage.maximum_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.ndimage.minimum_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.ndimage.gaussian_laplace(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.ndimage.gaussian_gradient_magnitude(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.ndimage.laplace(scores)))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(psd))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.ndimage.laplace(uids), weights=scipy.ndimage.laplace(weights))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC079"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in (
                     "INC022", "INC023", "INC024", "INC025", "INC026", "INC027",
                     "INC028", "INC029", "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037", "INC038", "INC039",
                     "INC040", "INC041", "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055", "INC056", "INC057",
                     "INC058", "INC059", "INC060", "INC061", "INC062", "INC063",
                     "INC064", "INC065", "INC066", "INC067", "INC068", "INC069",
                     "INC070", "INC071", "INC072", "INC073", "INC074", "INC075",
                     "INC076", "INC077", "INC078",):
            self.assertNotIn(rule, rule_ids(report))

    def test_laplace_analysis_or_unproven_not_flagged_inc079(self):
        # Plain Laplace only for logging/analysis
        # (including a dominant-entry argmax and a mean
        # entry), one value per miner from that miner's
        # own history, and a scalar entry extraction are
        # correct idioms. scores.laplace, foo.laplace,
        # np.laplace, scipy.signal.laplace, and a bare
        # laplace name (and spline_filter/median_filter/
        # generic_filter/gaussian_filter/maximum_filter/
        # minimum_filter/gaussian_laplace/
        # gaussian_gradient_magnitude forms) do not prove
        # this API; a missing/None input, a sigma/
        # truncate/radius/axes/order/size/footprint/
        # origin/structure keyword (not in the real
        # signature), an unknown mode, a str/tuple/None
        # cval, an extra positional argument, or an
        # unknown or duplicated keyword is not a provable
        # call; Laplace-filtering an unknown series
        # through a neutral variable or the UID list
        # itself is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger, fn):\n"
                "    logger.info('u %s', scipy.ndimage.laplace(scores))\n"
                "    logger.info('dom %s', np.argmax(scipy.ndimage.laplace(scores)))\n"
                "    logger.info('mean %s', np.mean(scipy.ndimage.laplace(scores)))\n"
                "    weights = [np.mean(scipy.ndimage.laplace(h)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.ndimage.laplace(h)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.ndimage.laplace(scores)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.laplace())\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.laplace(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.laplace(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.laplace(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=laplace(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace())\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores, sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores, truncate=2.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores, radius=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores, axes=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores, axes=(0,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores, order=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores, footprint=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores, origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores, structure=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores, mode='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores, mode=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores, mode=('reflect', 'reflect')))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores, mode=()))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores, mode='constant', cval='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores, mode='constant', cval=(1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores, mode='constant', cval=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores, None, 'reflect', 0.0, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores, None, 'reflect', mode='wrap'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(uids))\n"
                "    vals = scipy.ndimage.laplace(values)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC079", rule_ids(report))

    def test_laplace_reassigned_or_transformed_not_flagged_inc079(self):
        # Reassigning plain weights, a sorted/sliced/
        # cumulatively summed/argsorted/differenced
        # plain Laplace vector, a Welch PSD/
        # spectrogram/Hilbert envelope/cross-spectrum/
        # detrended/filtered/resampled/decimated/
        # median-filtered/Wiener-filtered/Gaussian1d-
        # smoothed/uniform1d-filtered/maximum1d-filtered/
        # minimum1d-filtered/percentile-filtered/rank-
        # filtered/generic1d-filtered/grey-eroded/
        # grey-dilated/grey-opened/grey-closed/
        # morphological-gradient/n-d median-filtered/
        # n-d generic-filtered/n-d Gaussian-filtered/
        # n-d uniform-filtered/n-d maximum-filtered/n-d
        # minimum-filtered/gaussian-laplace/gaussian-
        # gradient-magnitude one (only the outer rule
        # fires), laplace of a bare successive diff
        # (INC032 only), and the pattern in a test file:
        # none fire INC079.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a, fn):\n"
                "    logger.info('u %s', scipy.ndimage.laplace(scores))\n"
                "    weights = scipy.ndimage.laplace(scores)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.ndimage.laplace(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.ndimage.laplace(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.ndimage.laplace(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.ndimage.laplace(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.ndimage.laplace(scores))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.ndimage.laplace(scores))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.ndimage.laplace(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.ndimage.laplace(scores), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.ndimage.laplace(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.ndimage.laplace(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.ndimage.laplace(scores), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.ndimage.laplace(scores), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.ndimage.laplace(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.ndimage.laplace(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.ndimage.laplace(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.ndimage.laplace(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.ndimage.laplace(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.ndimage.laplace(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.ndimage.laplace(scores), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.ndimage.laplace(scores), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.ndimage.laplace(scores), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.ndimage.laplace(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.ndimage.laplace(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.ndimage.laplace(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.ndimage.laplace(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.ndimage.laplace(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.ndimage.laplace(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.ndimage.laplace(scores), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.ndimage.laplace(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.ndimage.laplace(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.ndimage.laplace(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.ndimage.laplace(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.ndimage.laplace(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.ndimage.laplace(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(np.diff(scores)))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.ndimage.laplace(scores))\n"
            ),
        })
        self.assertNotIn("INC079", rule_ids(report))
        for rule in (
                     "INC022", "INC024", "INC030", "INC032", "INC033", "INC049",
                     "INC050", "INC051", "INC052", "INC053", "INC054", "INC055",
                     "INC056", "INC057", "INC058", "INC059", "INC060", "INC061",
                     "INC062", "INC063", "INC064", "INC065", "INC066", "INC067",
                     "INC068", "INC069", "INC070", "INC071", "INC072", "INC073",
                     "INC074", "INC075", "INC076", "INC077", "INC078",):
            self.assertIn(rule, rule_ids(report))


    def test_sobel_weights_flagged_inc080(self):
        # Sobel scores sent as weights: exactly
        # one medium INC080 at the first sobel line,
        # across scipy.ndimage/ndimage/keyword/full-
        # signature/mode-sequence/variable/abs/sqrt/
        # power forms, a sobel of a digitize/argsort/
        # cross-spectral/spectrogram/Hilbert/FFT/
        # convolution/interpolation/detrend/filter/
        # resample/decimate/medfilt/wiener/gaussian1d/
        # uniform1d/maximum1d/minimum1d/percentile/rank/
        # generic1d/grey-erosion/grey-dilation/grey-
        # opening/grey-closing/morphological-gradient/
        # n-d median/n-d generic/n-d gaussian/n-d
        # uniform/n-d maximum/n-d minimum/gaussian-
        # laplace/gaussian-gradient-magnitude/plain-
        # laplace/sobel
        # result (and of a Welch result through a
        # neutral variable), and a sobel on the UID
        # side after it. Inner rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp, out, md, cv, fn, ax):\n"
                "    vals = scipy.ndimage.sobel(scores)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(weights))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=ndimage.sobel(weights))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(input=scores, axis=-1, output=None, mode='nearest', cval=0.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, 0, None, 'constant', 1.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, mode=('reflect',)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, mode='grid-wrap'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, output=out))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, axis=ax, output=out, mode=md, cval=cv))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.ndimage.sobel(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.ndimage.sobel(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.ndimage.sobel(np.digitize(scores, bins))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(np.digitize(scores, bins)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(np.argsort(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.signal.csd(scores, baseline)[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.signal.spectrogram(scores)[2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(np.abs(scipy.signal.hilbert(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(np.abs(np.fft.rfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(np.convolve(scores, kernel)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(np.interp(grid, xp, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.signal.detrend(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.signal.lfilter(b, a, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.signal.resample(scores, 8)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.signal.decimate(scores, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.signal.medfilt(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.signal.wiener(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.ndimage.gaussian_filter1d(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.ndimage.uniform_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.ndimage.maximum_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.ndimage.minimum_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.ndimage.percentile_filter(scores, 75, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.ndimage.rank_filter(scores, 1, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.ndimage.generic_filter1d(scores, fn, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.ndimage.grey_erosion(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.ndimage.grey_dilation(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.ndimage.grey_opening(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.ndimage.grey_closing(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.ndimage.morphological_gradient(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.ndimage.median_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.ndimage.generic_filter(scores, fn, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.ndimage.gaussian_filter(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.ndimage.uniform_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.ndimage.maximum_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.ndimage.minimum_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.ndimage.gaussian_laplace(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.ndimage.gaussian_gradient_magnitude(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.ndimage.laplace(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.ndimage.sobel(scores)))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(psd))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.ndimage.sobel(uids), weights=scipy.ndimage.sobel(weights))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC080"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in (
                     "INC022", "INC023", "INC024", "INC025", "INC026", "INC027",
                     "INC028", "INC029", "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037", "INC038", "INC039",
                     "INC040", "INC041", "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055", "INC056", "INC057",
                     "INC058", "INC059", "INC060", "INC061", "INC062", "INC063",
                     "INC064", "INC065", "INC066", "INC067", "INC068", "INC069",
                     "INC070", "INC071", "INC072", "INC073", "INC074", "INC075",
                     "INC076", "INC077", "INC078", "INC079",):
            self.assertNotIn(rule, rule_ids(report))

    def test_sobel_analysis_or_unproven_not_flagged_inc080(self):
        # Sobel only for logging/analysis
        # (including a dominant-entry argmax and a mean
        # entry), one value per miner from that miner's
        # own history, and a scalar entry extraction are
        # correct idioms. scores.sobel, foo.sobel,
        # np.sobel, scipy.signal.sobel, and a bare
        # sobel name (and laplace/spline_filter/median_filter/
        # generic_filter/gaussian_filter/maximum_filter/
        # minimum_filter/gaussian_laplace/
        # gaussian_gradient_magnitude forms) do not prove
        # this API; a missing/None input, a sigma/
        # truncate/radius/axes/order/size/footprint/
        # origin/structure keyword (not in the real
        # signature), a literal axis other than
        # 0/-1, an unknown mode, a str/tuple/None
        # cval, an extra positional argument, or an
        # unknown or duplicated keyword is not a provable
        # call; Sobel-filtering an unknown series
        # through a neutral variable or the UID list
        # itself is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger, fn):\n"
                "    logger.info('u %s', scipy.ndimage.sobel(scores))\n"
                "    logger.info('dom %s', np.argmax(scipy.ndimage.sobel(scores)))\n"
                "    logger.info('mean %s', np.mean(scipy.ndimage.sobel(scores)))\n"
                "    weights = [np.mean(scipy.ndimage.sobel(h)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.ndimage.sobel(h)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.ndimage.sobel(scores)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.sobel())\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.sobel(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sobel(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.sobel(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sobel(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel())\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, axis=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, axis=-2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, axis=True))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, axis=False))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, axis=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, axis='0'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, axis=0.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, axis=(0,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, truncate=2.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, radius=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, axes=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, axes=(0,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, order=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, footprint=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, structure=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, mode='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, mode=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, mode=('reflect', 'reflect')))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, mode=()))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, mode='constant', cval='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, mode='constant', cval=(1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, mode='constant', cval=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, 0, None, 'reflect', 0.0, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, 0, None, 'reflect', mode='wrap'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores, 0, axis=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(uids))\n"
                "    vals = scipy.ndimage.sobel(values)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC080", rule_ids(report))

    def test_sobel_reassigned_or_transformed_not_flagged_inc080(self):
        # Reassigning plain weights, a sorted/sliced/
        # cumulatively summed/argsorted/differenced
        # Sobel vector, a Welch PSD/
        # spectrogram/Hilbert envelope/cross-spectrum/
        # detrended/filtered/resampled/decimated/
        # median-filtered/Wiener-filtered/Gaussian1d-
        # smoothed/uniform1d-filtered/maximum1d-filtered/
        # minimum1d-filtered/percentile-filtered/rank-
        # filtered/generic1d-filtered/grey-eroded/
        # grey-dilated/grey-opened/grey-closed/
        # morphological-gradient/n-d median-filtered/
        # n-d generic-filtered/n-d Gaussian-filtered/
        # n-d uniform-filtered/n-d maximum-filtered/n-d
        # minimum-filtered/gaussian-sobel/gaussian-
        # gradient-magnitude/plain-Laplace one (only
        # the outer rule fires), sobel of a bare
        # successive diff
        # (INC032 only), and the pattern in a test file:
        # none fire INC080.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a, fn):\n"
                "    logger.info('u %s', scipy.ndimage.sobel(scores))\n"
                "    weights = scipy.ndimage.sobel(scores)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.ndimage.sobel(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.ndimage.sobel(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.ndimage.sobel(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.ndimage.sobel(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.ndimage.sobel(scores))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.ndimage.sobel(scores))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.ndimage.sobel(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.ndimage.sobel(scores), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.ndimage.sobel(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.ndimage.sobel(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.ndimage.sobel(scores), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.ndimage.sobel(scores), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.ndimage.sobel(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.ndimage.sobel(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.ndimage.sobel(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.ndimage.sobel(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.ndimage.sobel(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.ndimage.sobel(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.ndimage.sobel(scores), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.ndimage.sobel(scores), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.ndimage.sobel(scores), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.ndimage.sobel(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.ndimage.sobel(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.ndimage.sobel(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.ndimage.sobel(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.ndimage.sobel(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.ndimage.sobel(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.ndimage.sobel(scores), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.ndimage.sobel(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.ndimage.sobel(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.ndimage.sobel(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.ndimage.sobel(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.ndimage.sobel(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.ndimage.sobel(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.ndimage.sobel(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(np.diff(scores)))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.ndimage.sobel(scores))\n"
            ),
        })
        self.assertNotIn("INC080", rule_ids(report))
        for rule in (
                     "INC022", "INC024", "INC030", "INC032", "INC033", "INC049",
                     "INC050", "INC051", "INC052", "INC053", "INC054", "INC055",
                     "INC056", "INC057", "INC058", "INC059", "INC060", "INC061",
                     "INC062", "INC063", "INC064", "INC065", "INC066", "INC067",
                     "INC068", "INC069", "INC070", "INC071", "INC072", "INC073",
                     "INC074", "INC075", "INC076", "INC077", "INC078", "INC079",):
            self.assertIn(rule, rule_ids(report))

    def test_prewitt_weights_flagged_inc081(self):
        # Prewitt scores sent as weights: exactly
        # one medium INC081 at the first prewitt line,
        # across scipy.ndimage/ndimage/keyword/full-
        # signature/mode-sequence/variable/abs/sqrt/
        # power forms, a prewitt of a digitize/argsort/
        # cross-spectral/spectrogram/Hilbert/FFT/
        # convolution/interpolation/detrend/filter/
        # resample/decimate/medfilt/wiener/gaussian1d/
        # uniform1d/maximum1d/minimum1d/percentile/rank/
        # generic1d/grey-erosion/grey-dilation/grey-
        # opening/grey-closing/morphological-gradient/
        # n-d median/n-d generic/n-d gaussian/n-d
        # uniform/n-d maximum/n-d minimum/gaussian-
        # laplace/gaussian-gradient-magnitude/plain-
        # laplace/sobel/prewitt
        # result (and of a Welch result through a
        # neutral variable), and a prewitt on the UID
        # side after it. Inner rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp, out, md, cv, fn, ax):\n"
                "    vals = scipy.ndimage.prewitt(scores)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(weights))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=ndimage.prewitt(weights))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(input=scores, axis=-1, output=None, mode='nearest', cval=0.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, 0, None, 'constant', 1.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, mode=('reflect',)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, mode='grid-wrap'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, output=out))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, axis=ax, output=out, mode=md, cval=cv))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.ndimage.prewitt(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.ndimage.prewitt(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.ndimage.prewitt(np.digitize(scores, bins))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(np.digitize(scores, bins)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(np.argsort(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.signal.csd(scores, baseline)[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.signal.spectrogram(scores)[2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(np.abs(scipy.signal.hilbert(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(np.abs(np.fft.rfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(np.convolve(scores, kernel)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(np.interp(grid, xp, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.signal.detrend(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.signal.lfilter(b, a, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.signal.resample(scores, 8)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.signal.decimate(scores, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.signal.medfilt(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.signal.wiener(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.ndimage.gaussian_filter1d(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.ndimage.uniform_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.ndimage.maximum_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.ndimage.minimum_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.ndimage.percentile_filter(scores, 75, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.ndimage.rank_filter(scores, 1, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.ndimage.generic_filter1d(scores, fn, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.ndimage.grey_erosion(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.ndimage.grey_dilation(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.ndimage.grey_opening(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.ndimage.grey_closing(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.ndimage.morphological_gradient(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.ndimage.median_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.ndimage.generic_filter(scores, fn, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.ndimage.gaussian_filter(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.ndimage.uniform_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.ndimage.maximum_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.ndimage.minimum_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.ndimage.gaussian_laplace(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.ndimage.gaussian_gradient_magnitude(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.ndimage.laplace(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.ndimage.sobel(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.ndimage.prewitt(scores)))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(psd))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.ndimage.prewitt(uids), weights=scipy.ndimage.prewitt(weights))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC081"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in (
                     "INC022", "INC023", "INC024", "INC025", "INC026", "INC027",
                     "INC028", "INC029", "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037", "INC038", "INC039",
                     "INC040", "INC041", "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055", "INC056", "INC057",
                     "INC058", "INC059", "INC060", "INC061", "INC062", "INC063",
                     "INC064", "INC065", "INC066", "INC067", "INC068", "INC069",
                     "INC070", "INC071", "INC072", "INC073", "INC074", "INC075",
                     "INC076", "INC077", "INC078", "INC079", "INC080",):
            self.assertNotIn(rule, rule_ids(report))

    def test_prewitt_analysis_or_unproven_not_flagged_inc081(self):
        # Prewitt only for logging/analysis
        # (including a dominant-entry argmax and a mean
        # entry), one value per miner from that miner's
        # own history, and a scalar entry extraction are
        # correct idioms. scores.prewitt, foo.prewitt,
        # np.prewitt, scipy.signal.prewitt, and a bare
        # prewitt name (and laplace/sobel/median_filter/
        # generic_filter/gaussian_filter/maximum_filter/
        # minimum_filter/gaussian_laplace/
        # gaussian_gradient_magnitude forms) do not prove
        # this API; a missing/None input, a sigma/
        # truncate/radius/axes/order/size/footprint/
        # origin/structure keyword (not in the real
        # signature), a literal axis other than
        # 0/-1, an unknown mode, a str/tuple/None
        # cval, an extra positional argument, or an
        # unknown or duplicated keyword is not a provable
        # call; Prewitt-filtering an unknown series
        # through a neutral variable or the UID list
        # itself is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger, fn):\n"
                "    logger.info('u %s', scipy.ndimage.prewitt(scores))\n"
                "    logger.info('dom %s', np.argmax(scipy.ndimage.prewitt(scores)))\n"
                "    logger.info('mean %s', np.mean(scipy.ndimage.prewitt(scores)))\n"
                "    weights = [np.mean(scipy.ndimage.prewitt(h)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.ndimage.prewitt(h)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.ndimage.prewitt(scores)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.prewitt())\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.prewitt(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.prewitt(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.prewitt(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=prewitt(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt())\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, axis=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, axis=-2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, axis=True))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, axis=False))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, axis=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, axis='0'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, axis=0.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, axis=(0,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, truncate=2.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, radius=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, axes=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, axes=(0,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, order=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, footprint=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, structure=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, mode='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, mode=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, mode=('reflect', 'reflect')))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, mode=()))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, mode='constant', cval='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, mode='constant', cval=(1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, mode='constant', cval=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, 0, None, 'reflect', 0.0, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, 0, None, 'reflect', mode='wrap'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores, 0, axis=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(uids))\n"
                "    vals = scipy.ndimage.prewitt(values)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC081", rule_ids(report))

    def test_prewitt_reassigned_or_transformed_not_flagged_inc081(self):
        # Reassigning plain weights, a sorted/sliced/
        # cumulatively summed/argsorted/differenced
        # Prewitt vector, a Welch PSD/
        # spectrogram/Hilbert envelope/cross-spectrum/
        # detrended/filtered/resampled/decimated/
        # median-filtered/Wiener-filtered/Gaussian1d-
        # smoothed/uniform1d-filtered/maximum1d-filtered/
        # minimum1d-filtered/percentile-filtered/rank-
        # filtered/generic1d-filtered/grey-eroded/
        # grey-dilated/grey-opened/grey-closed/
        # morphological-gradient/n-d median-filtered/
        # n-d generic-filtered/n-d Gaussian-filtered/
        # n-d uniform-filtered/n-d maximum-filtered/n-d
        # minimum-filtered/gaussian-laplace/gaussian-
        # gradient-magnitude/plain-Laplace/Sobel one (only
        # the outer rule fires), prewitt of a bare
        # successive diff
        # (INC032 only), and the pattern in a test file:
        # none fire INC081.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a, fn):\n"
                "    logger.info('u %s', scipy.ndimage.prewitt(scores))\n"
                "    weights = scipy.ndimage.prewitt(scores)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.ndimage.prewitt(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.ndimage.prewitt(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.ndimage.prewitt(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.ndimage.prewitt(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.ndimage.prewitt(scores))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.ndimage.prewitt(scores))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.ndimage.prewitt(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.ndimage.prewitt(scores), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.ndimage.prewitt(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.ndimage.prewitt(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.ndimage.prewitt(scores), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.ndimage.prewitt(scores), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.ndimage.prewitt(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.ndimage.prewitt(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.ndimage.prewitt(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.ndimage.prewitt(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.ndimage.prewitt(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.ndimage.prewitt(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.ndimage.prewitt(scores), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.ndimage.prewitt(scores), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.ndimage.prewitt(scores), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.ndimage.prewitt(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.ndimage.prewitt(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.ndimage.prewitt(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.ndimage.prewitt(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.ndimage.prewitt(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.ndimage.prewitt(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.ndimage.prewitt(scores), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.ndimage.prewitt(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.ndimage.prewitt(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.ndimage.prewitt(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.ndimage.prewitt(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.ndimage.prewitt(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.ndimage.prewitt(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.ndimage.prewitt(scores)))\n"
                                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.ndimage.prewitt(scores)))\n"
"    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(np.diff(scores)))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.ndimage.prewitt(scores))\n"
            ),
        })
        self.assertNotIn("INC081", rule_ids(report))
        for rule in (
                     "INC022", "INC024", "INC030", "INC032", "INC033", "INC049",
                     "INC050", "INC051", "INC052", "INC053", "INC054", "INC055",
                     "INC056", "INC057", "INC058", "INC059", "INC060", "INC061",
                     "INC062", "INC063", "INC064", "INC065", "INC066", "INC067",
                     "INC068", "INC069", "INC070", "INC071", "INC072", "INC073",
                     "INC074", "INC075", "INC076", "INC077", "INC078", "INC079", "INC080",):
            self.assertIn(rule, rule_ids(report))


    def test_spline_filter_weights_flagged_inc082(self):
        # Spline-filter scores sent as weights: exactly
        # one medium INC082 at the first spline_filter line,
        # across scipy.ndimage/ndimage/keyword/full-
        # signature/order/variable/abs/sqrt/
        # power forms, a spline_filter of a digitize/argsort/
        # cross-spectral/spectrogram/Hilbert/FFT/
        # convolution/interpolation/detrend/filter/
        # resample/decimate/medfilt/wiener/gaussian1d/
        # uniform1d/maximum1d/minimum1d/percentile/rank/
        # generic1d/grey-erosion/grey-dilation/grey-
        # opening/grey-closing/morphological-gradient/
        # n-d median/n-d generic/n-d gaussian/n-d
        # uniform/n-d maximum/n-d minimum/gaussian-
        # laplace/gaussian-gradient-magnitude/plain-
        # laplace/sobel/prewitt/spline_filter
        # result (and of a Welch result through a
        # neutral variable), and a spline_filter on the UID
        # side after it. Inner rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp, out, md, fn, od):\n"
                "    vals = scipy.ndimage.spline_filter(scores)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(weights))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=ndimage.spline_filter(weights))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(input=scores, order=3, output=None, mode='mirror'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, 3, None, 'constant'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, mode='grid-mirror'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, mode='grid-wrap'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, output=out))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, order=od, output=out, mode=md))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.ndimage.spline_filter(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.ndimage.spline_filter(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.ndimage.spline_filter(np.digitize(scores, bins))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(np.digitize(scores, bins)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(np.argsort(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.signal.csd(scores, baseline)[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.signal.spectrogram(scores)[2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(np.abs(scipy.signal.hilbert(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(np.abs(np.fft.rfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(np.convolve(scores, kernel)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(np.interp(grid, xp, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.signal.detrend(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.signal.lfilter(b, a, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.signal.resample(scores, 8)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.signal.decimate(scores, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.signal.medfilt(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.signal.wiener(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.ndimage.gaussian_filter1d(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.ndimage.uniform_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.ndimage.maximum_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.ndimage.minimum_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.ndimage.percentile_filter(scores, 75, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.ndimage.rank_filter(scores, 1, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.ndimage.generic_filter1d(scores, fn, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.ndimage.grey_erosion(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.ndimage.grey_dilation(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.ndimage.grey_opening(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.ndimage.grey_closing(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.ndimage.morphological_gradient(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.ndimage.median_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.ndimage.generic_filter(scores, fn, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.ndimage.gaussian_filter(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.ndimage.uniform_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.ndimage.maximum_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.ndimage.minimum_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.ndimage.gaussian_laplace(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.ndimage.gaussian_gradient_magnitude(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.ndimage.laplace(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.ndimage.sobel(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.ndimage.prewitt(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.ndimage.spline_filter(scores)))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(psd))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.ndimage.spline_filter(uids), weights=scipy.ndimage.spline_filter(weights))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC082"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in (
                     "INC022", "INC023", "INC024", "INC025", "INC026", "INC027",
                     "INC028", "INC029", "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037", "INC038", "INC039",
                     "INC040", "INC041", "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055", "INC056", "INC057",
                     "INC058", "INC059", "INC060", "INC061", "INC062", "INC063",
                     "INC064", "INC065", "INC066", "INC067", "INC068", "INC069",
                     "INC070", "INC071", "INC072", "INC073", "INC074", "INC075",
                     "INC076", "INC077", "INC078", "INC079", "INC080", "INC081",):
            self.assertNotIn(rule, rule_ids(report))

    def test_spline_filter_analysis_or_unproven_not_flagged_inc082(self):
        # Spline-filter only for logging/analysis
        # (including a dominant-entry argmax and a mean
        # entry), one value per miner from that miner's
        # own history, and a scalar entry extraction are
        # correct idioms. scores.spline_filter, foo.spline_filter,
        # np.spline_filter, scipy.signal.spline_filter, and a bare
        # spline_filter name (and laplace/sobel/median_filter/
        # generic_filter/gaussian_filter/maximum_filter/
        # minimum_filter/gaussian_laplace/
        # gaussian_gradient_magnitude forms) do not prove
        # this API; a missing/None input, a sigma/
        # truncate/radius/axes/axis/cval/size/footprint/
        # origin/structure keyword (not in the real
        # signature), a literal order outside 2..5,
        # an unknown or sequence mode, an extra
        # positional argument, or an
        # unknown or duplicated keyword is not a provable
        # call; Spline-filtering an unknown series
        # through a neutral variable or the UID list
        # itself is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger, fn):\n"
                "    logger.info('u %s', scipy.ndimage.spline_filter(scores))\n"
                "    logger.info('dom %s', np.argmax(scipy.ndimage.spline_filter(scores)))\n"
                "    logger.info('mean %s', np.mean(scipy.ndimage.spline_filter(scores)))\n"
                "    weights = [np.mean(scipy.ndimage.spline_filter(h)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.ndimage.spline_filter(h)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.ndimage.spline_filter(scores)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.spline_filter())\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.spline_filter(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.spline_filter(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spline_filter(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=spline_filter(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter())\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, order=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, order=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, order=6))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, order=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, order=True))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, order=False))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, order=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, order='3'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, order=3.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, order=(3,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, truncate=2.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, radius=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, axes=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, axes=(0,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, axis=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, cval=0.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, footprint=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, structure=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, mode='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, mode=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, mode=('reflect', 'reflect')))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, mode=()))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, mode=('mirror',)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, mode='constant', cval='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, mode='constant', cval=(1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, mode='constant', cval=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, 3, None, 'mirror', 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, 3, None, 'mirror', mode='wrap'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores, 3, order=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(uids))\n"
                "    vals = scipy.ndimage.spline_filter(values)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC082", rule_ids(report))

    def test_spline_filter_reassigned_or_transformed_not_flagged_inc082(self):
        # Reassigning plain weights, a sorted/sliced/
        # cumulatively summed/argsorted/differenced
        # Spline-filter vector, a Welch PSD/
        # spectrogram/Hilbert envelope/cross-spectrum/
        # detrended/filtered/resampled/decimated/
        # median-filtered/Wiener-filtered/Gaussian1d-
        # smoothed/uniform1d-filtered/maximum1d-filtered/
        # minimum1d-filtered/percentile-filtered/rank-
        # filtered/generic1d-filtered/grey-eroded/
        # grey-dilated/grey-opened/grey-closed/
        # morphological-gradient/n-d median-filtered/
        # n-d generic-filtered/n-d Gaussian-filtered/
        # n-d uniform-filtered/n-d maximum-filtered/n-d
        # minimum-filtered/gaussian-laplace/gaussian-
        # gradient-magnitude/plain-Laplace/Sobel/Prewitt one (only
        # the outer rule fires), spline_filter of a bare
        # successive diff
        # (INC032 only), and the pattern in a test file:
        # none fire INC082.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a, fn):\n"
                "    logger.info('u %s', scipy.ndimage.spline_filter(scores))\n"
                "    weights = scipy.ndimage.spline_filter(scores)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.ndimage.spline_filter(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.ndimage.spline_filter(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.ndimage.spline_filter(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.ndimage.spline_filter(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.ndimage.spline_filter(scores))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.ndimage.spline_filter(scores))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.ndimage.spline_filter(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.ndimage.spline_filter(scores), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.ndimage.spline_filter(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.ndimage.spline_filter(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.ndimage.spline_filter(scores), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.ndimage.spline_filter(scores), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.ndimage.spline_filter(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.ndimage.spline_filter(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.ndimage.spline_filter(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.ndimage.spline_filter(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.ndimage.spline_filter(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.ndimage.spline_filter(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.ndimage.spline_filter(scores), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.ndimage.spline_filter(scores), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.ndimage.spline_filter(scores), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.ndimage.spline_filter(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.ndimage.spline_filter(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.ndimage.spline_filter(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.ndimage.spline_filter(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.ndimage.spline_filter(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.ndimage.spline_filter(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.ndimage.spline_filter(scores), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.ndimage.spline_filter(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.ndimage.spline_filter(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.ndimage.spline_filter(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.ndimage.spline_filter(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.ndimage.spline_filter(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.ndimage.spline_filter(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.ndimage.spline_filter(scores)))\n"
                                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.ndimage.spline_filter(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.ndimage.spline_filter(scores)))\n"
"    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(np.diff(scores)))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.ndimage.spline_filter(scores))\n"
            ),
        })
        self.assertNotIn("INC082", rule_ids(report))
        for rule in (
                     "INC022", "INC024", "INC030", "INC032", "INC033", "INC049",
                     "INC050", "INC051", "INC052", "INC053", "INC054", "INC055",
                     "INC056", "INC057", "INC058", "INC059", "INC060", "INC061",
                     "INC062", "INC063", "INC064", "INC065", "INC066", "INC067",
                     "INC068", "INC069", "INC070", "INC071", "INC072", "INC073",
                     "INC074", "INC075", "INC076", "INC077", "INC078", "INC079", "INC080", "INC081",):
            self.assertIn(rule, rule_ids(report))

    def test_spline_filter1d_weights_flagged_inc083(self):
        # 1-D spline-filter scores sent as weights: exactly
        # one medium INC083 at the first spline_filter1d line,
        # across scipy.ndimage/ndimage/keyword/full-
        # signature/order/variable/abs/sqrt/
        # power forms, a spline_filter1d of a digitize/argsort/
        # cross-spectral/spectrogram/Hilbert/FFT/
        # convolution/interpolation/detrend/filter/
        # resample/decimate/medfilt/wiener/gaussian1d/
        # uniform1d/maximum1d/minimum1d/percentile/rank/
        # generic1d/grey-erosion/grey-dilation/grey-
        # opening/grey-closing/morphological-gradient/
        # n-d median/n-d generic/n-d gaussian/n-d
        # uniform/n-d maximum/n-d minimum/gaussian-
        # laplace/gaussian-gradient-magnitude/plain-
        # laplace/sobel/prewitt/spline_filter1d/spline_filter
        # result (and of a Welch result through a
        # neutral variable), and a spline_filter1d on the UID
        # side after it. Inner rules must not also fire.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, baseline, bins, kernel, b, a, grid, xp, out, md, fn, od, ax):\n"
                "    vals = scipy.ndimage.spline_filter1d(scores)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(weights))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=ndimage.spline_filter1d(weights))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(input=scores, order=3, axis=0, output=None, mode='mirror'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, 3, -1, None, 'constant'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, mode='grid-mirror'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, mode='grid-wrap'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, output=out))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, order=od, axis=ax, output=out, mode=md))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.ndimage.spline_filter1d(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.sqrt(np.abs(scipy.ndimage.spline_filter1d(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores) ** 2)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=normalize(scipy.ndimage.spline_filter1d(np.digitize(scores, bins))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(np.digitize(scores, bins)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(np.argsort(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.signal.csd(scores, baseline)[1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.signal.spectrogram(scores)[2]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(np.abs(scipy.signal.hilbert(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(np.abs(np.fft.rfft(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(np.convolve(scores, kernel)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(np.interp(grid, xp, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.signal.detrend(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.signal.lfilter(b, a, scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.signal.resample(scores, 8)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.signal.decimate(scores, 2)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.signal.medfilt(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.signal.wiener(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.ndimage.gaussian_filter1d(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.ndimage.uniform_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.ndimage.maximum_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.ndimage.minimum_filter1d(scores, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.ndimage.percentile_filter(scores, 75, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.ndimage.rank_filter(scores, 1, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.ndimage.generic_filter1d(scores, fn, 3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.ndimage.grey_erosion(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.ndimage.grey_dilation(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.ndimage.grey_opening(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.ndimage.grey_closing(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.ndimage.morphological_gradient(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.ndimage.median_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.ndimage.generic_filter(scores, fn, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.ndimage.gaussian_filter(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.ndimage.uniform_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.ndimage.maximum_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.ndimage.minimum_filter(scores, size=3)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.ndimage.gaussian_laplace(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.ndimage.gaussian_gradient_magnitude(scores, 1)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.ndimage.laplace(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.ndimage.sobel(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.ndimage.prewitt(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.ndimage.spline_filter1d(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scipy.ndimage.spline_filter(scores)))\n"
                "    psd = scipy.signal.welch(scores)[1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(psd))\n"
                "    subtensor.set_weights(netuid=netuid, uids=scipy.ndimage.spline_filter1d(uids), weights=scipy.ndimage.spline_filter1d(weights))\n"
            ),
        })
        hits = [f for f in report.findings if f.rule_id == "INC083"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "medium")
        self.assertEqual(hits[0].line, 2)
        for rule in (
                     "INC022", "INC023", "INC024", "INC025", "INC026", "INC027",
                     "INC028", "INC029", "INC030", "INC031", "INC032", "INC033",
                     "INC034", "INC035", "INC036", "INC037", "INC038", "INC039",
                     "INC040", "INC041", "INC042", "INC043", "INC044", "INC045",
                     "INC046", "INC047", "INC048", "INC049", "INC050", "INC051",
                     "INC052", "INC053", "INC054", "INC055", "INC056", "INC057",
                     "INC058", "INC059", "INC060", "INC061", "INC062", "INC063",
                     "INC064", "INC065", "INC066", "INC067", "INC068", "INC069",
                     "INC070", "INC071", "INC072", "INC073", "INC074", "INC075",
                     "INC076", "INC077", "INC078", "INC079", "INC080", "INC081", "INC082",):
            self.assertNotIn(rule, rule_ids(report))

    def test_spline_filter1d_analysis_or_unproven_not_flagged_inc083(self):
        # 1-D spline-filter only for logging/analysis
        # (including a dominant-entry argmax and a mean
        # entry), one value per miner from that miner's
        # own history, and a scalar entry extraction are
        # correct idioms. scores.spline_filter1d, foo.spline_filter1d,
        # np.spline_filter1d, scipy.signal.spline_filter1d, and a bare
        # spline_filter1d name (and laplace/sobel/median_filter/
        # generic_filter/gaussian_filter/maximum_filter/
        # minimum_filter/gaussian_laplace/
        # gaussian_gradient_magnitude forms) do not prove
        # this API; a missing/None input, a sigma/
        # truncate/radius/axes/cval/size/footprint/
        # origin/structure keyword (not in the real
        # signature), a literal order outside 2..5
        # (0/1 is the identity), a literal axis other
        # than 0/-1,
        # an unknown or sequence mode, an extra
        # positional argument, or an
        # unknown or duplicated keyword is not a provable
        # call; 1-D 1-D spline-filtering an unknown series
        # through a neutral variable or the UID list
        # itself is not this rule.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, weights, values, histories, logger, fn):\n"
                "    logger.info('u %s', scipy.ndimage.spline_filter1d(scores))\n"
                "    logger.info('dom %s', np.argmax(scipy.ndimage.spline_filter1d(scores)))\n"
                "    logger.info('mean %s', np.mean(scipy.ndimage.spline_filter1d(scores)))\n"
                "    weights = [np.mean(scipy.ndimage.spline_filter1d(h)) for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = [scipy.ndimage.spline_filter1d(h)[-1] for h in histories]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    weights = scipy.ndimage.spline_filter1d(scores)[-1]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scores.spline_filter1d())\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=foo.spline_filter1d(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.spline_filter1d(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spline_filter1d(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=spline_filter1d(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scores, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scores, fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scores, 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scores, sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scores, sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d())\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, order=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, order=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, order=6))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, order=-1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, order=True))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, order=False))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, order=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, order='3'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, order=3.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, order=(3,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, sigma=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, truncate=2.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, radius=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, axes=0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, axes=(0,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, axis=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, axis=-2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, axis='0'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, axis=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, axis=True))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scores))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, cval=0.0))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, footprint=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, origin=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, structure=[1, 1, 1]))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, mode='bogus'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, mode=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, mode=('reflect', 'reflect')))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, mode=()))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, mode=('mirror',)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, mode='constant', cval='x'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, mode='constant', cval=(1,)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, mode='constant', cval=None))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, 3, 0, None, 'mirror', 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, foo=1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, 3, 0, None, 'mirror', mode='wrap'))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores, 3, order=2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(uids))\n"
                "    vals = scipy.ndimage.spline_filter1d(values)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=vals)\n"
            ),
        })
        self.assertNotIn("INC083", rule_ids(report))

    def test_spline_filter1d_reassigned_or_transformed_not_flagged_inc083(self):
        # Reassigning plain weights, a sorted/sliced/
        # cumulatively summed/argsorted/differenced
        # 1-D spline-filter vector, a Welch PSD/
        # spectrogram/Hilbert envelope/cross-spectrum/
        # detrended/filtered/resampled/decimated/
        # median-filtered/Wiener-filtered/Gaussian1d-
        # smoothed/uniform1d-filtered/maximum1d-filtered/
        # minimum1d-filtered/percentile-filtered/rank-
        # filtered/generic1d-filtered/grey-eroded/
        # grey-dilated/grey-opened/grey-closed/
        # morphological-gradient/n-d median-filtered/
        # n-d generic-filtered/n-d Gaussian-filtered/
        # n-d uniform-filtered/n-d maximum-filtered/n-d
        # minimum-filtered/gaussian-laplace/gaussian-
        # gradient-magnitude/plain-Laplace/Sobel/Prewitt/n-d spline-filter one (only
        # the outer rule fires), spline_filter1d of a bare
        # successive diff
        # (INC032 only), and the pattern in a test file:
        # none fire INC083.
        report = self.check_snippet({
            "neurons/miner.py": "pass\n",
            "neurons/validator.py": (
                "def epoch(subtensor, netuid, uids, scores, baseline, logger, b, a, fn):\n"
                "    logger.info('u %s', scipy.ndimage.spline_filter1d(scores))\n"
                "    weights = scipy.ndimage.spline_filter1d(scores)\n"
                "    weights = [s / sum(scores) for s in scores]\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=weights)\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=sorted(scipy.ndimage.spline_filter1d(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(scores)[::2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.cumsum(scipy.ndimage.spline_filter1d(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.argsort(scipy.ndimage.spline_filter1d(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.diff(scipy.ndimage.spline_filter1d(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.welch(scipy.ndimage.spline_filter1d(scores))[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.spectrogram(scipy.ndimage.spline_filter1d(scores))[2])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=np.abs(scipy.signal.hilbert(scipy.ndimage.spline_filter1d(scores))))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.csd(scipy.ndimage.spline_filter1d(scores), baseline)[1])\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.detrend(scipy.ndimage.spline_filter1d(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.lfilter(b, a, scipy.ndimage.spline_filter1d(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.resample(scipy.ndimage.spline_filter1d(scores), 8))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.decimate(scipy.ndimage.spline_filter1d(scores), 2))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.medfilt(scipy.ndimage.spline_filter1d(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.signal.wiener(scipy.ndimage.spline_filter1d(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter1d(scipy.ndimage.spline_filter1d(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter1d(scipy.ndimage.spline_filter1d(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter1d(scipy.ndimage.spline_filter1d(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter1d(scipy.ndimage.spline_filter1d(scores), 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.percentile_filter(scipy.ndimage.spline_filter1d(scores), 75, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.rank_filter(scipy.ndimage.spline_filter1d(scores), 1, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter1d(scipy.ndimage.spline_filter1d(scores), fn, 3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_erosion(scipy.ndimage.spline_filter1d(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_dilation(scipy.ndimage.spline_filter1d(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_opening(scipy.ndimage.spline_filter1d(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.grey_closing(scipy.ndimage.spline_filter1d(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.morphological_gradient(scipy.ndimage.spline_filter1d(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.median_filter(scipy.ndimage.spline_filter1d(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.generic_filter(scipy.ndimage.spline_filter1d(scores), fn, size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_filter(scipy.ndimage.spline_filter1d(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.uniform_filter(scipy.ndimage.spline_filter1d(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.maximum_filter(scipy.ndimage.spline_filter1d(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.minimum_filter(scipy.ndimage.spline_filter1d(scores), size=3))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_laplace(scipy.ndimage.spline_filter1d(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.gaussian_gradient_magnitude(scipy.ndimage.spline_filter1d(scores), 1))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.laplace(scipy.ndimage.spline_filter1d(scores)))\n"
                                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.sobel(scipy.ndimage.spline_filter1d(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.prewitt(scipy.ndimage.spline_filter1d(scores)))\n"
                "    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter(scipy.ndimage.spline_filter1d(scores)))\n"
"    subtensor.set_weights(netuid=netuid, uids=uids, weights=scipy.ndimage.spline_filter1d(np.diff(scores)))\n"
            ),
            "tests/test_validator.py": (
                "def test_epoch(subtensor, uids, scores):\n"
                "    subtensor.set_weights(uids=uids, weights=scipy.ndimage.spline_filter1d(scores))\n"
            ),
        })
        self.assertNotIn("INC083", rule_ids(report))
        for rule in (
                     "INC022", "INC024", "INC030", "INC032", "INC033", "INC049",
                     "INC050", "INC051", "INC052", "INC053", "INC054", "INC055",
                     "INC056", "INC057", "INC058", "INC059", "INC060", "INC061",
                     "INC062", "INC063", "INC064", "INC065", "INC066", "INC067",
                     "INC068", "INC069", "INC070", "INC071", "INC072", "INC073",
                     "INC074", "INC075", "INC076", "INC077", "INC078", "INC079", "INC080", "INC081", "INC082",):
            self.assertIn(rule, rule_ids(report))


class Scoring(unittest.TestCase):
    def finding(self, rule, severity):
        return Finding("security", rule, severity, "a.py", 1, "m", "s")

    def test_penalties_and_floor(self):
        self.assertEqual(category_score([self.finding("X", "critical")]), 60)
        self.assertEqual(category_score([self.finding(f"X{i}", "critical") for i in range(5)]), 0)

    def test_repeat_discount(self):
        four = [self.finding("SEC003", "high")] * 4
        self.assertEqual(category_score(four), 100 - (20 * 3 + 10))

    def test_critical_fails_despite_high_score(self):
        report = build_report("t", "0", {
            "structure": [], "incentive": [], "config": [],
            "security": [self.finding("SEC001", "critical")],
        })
        self.assertGreaterEqual(report.score, 70)
        self.assertEqual(report.verdict, "FAIL")

    def test_grades(self):
        self.assertEqual([grade_for(s) for s in (95, 85, 75, 55, 10)],
                         ["A", "B", "C", "D", "E"])


class Cli(unittest.TestCase):
    def test_exit_codes(self):
        self.assertEqual(main(["check", GOOD]), 0)
        self.assertEqual(main(["check", BAD]), 1)
        self.assertEqual(main(["check", "/nonexistent-path-xyz"]), 2)

    def test_category_filter(self):
        report = run_check(BAD, categories=["security"])
        self.assertEqual([c.name for c in report.categories], ["security"])
        self.assertIn("structure", report.skipped_categories)


if __name__ == "__main__":
    unittest.main()
