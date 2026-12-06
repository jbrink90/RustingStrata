import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from live_probe import run, validate_base_url


class FakeResponse:
    status = 200
    def __init__(self, value):
        self.raw = json.dumps(value).encode()
    def read(self, size=-1):
        return self.raw[:size]


class FakeOpener:
    def __init__(self, message):
        self.message = message
        self.calls = []
    def open(self, request, timeout):
        self.calls.append((request, timeout))
        return FakeResponse({"choices":[{"message":self.message}],
            "usage":{"prompt_tokens":10,"completion_tokens":4,"total_tokens":14},
            "repair_attempts":1})


def proposal_file(path):
    path.write_text(json.dumps({"proposals":[{
        "template_id":"file_read_missing_path",
        "parameters":{"path_case":"one_notes"},
        "hypothesis":"recover explicit path",
    }]}), encoding="utf-8")


class LiveProbeTests(unittest.TestCase):
    def test_loopback_policy_requires_isolated_nonproduction_port(self):
        self.assertEqual(validate_base_url("http://localhost:18081/v1"), "http://localhost:18081/v1")
        for url in ("http://example.com:18081/v1", "http://127.0.0.1:8080/v1",
                    "http://user:secret@127.0.0.1:18081/v1", "http://127.0.0.1:18081/v2"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                validate_base_url(url)

    def test_policy_approved_probe_saves_redacted_result_and_never_dispatches_tools(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            proposals, output = root / "proposals.json", root / "result.json"
            proposal_file(proposals)
            opener = FakeOpener({"tool_calls":[{"id":"call-1","type":"function","function":{
                "name":"file_read","arguments":"{\"path\":\"fixture://files/note-001.txt\"}"}}]})
            args = SimpleNamespace(allow_live_inference=True, base_url="http://127.0.0.1:18081/v1",
                max_cases=5, model="local-test", proposals=proposals, out=output, timeout_seconds=3)
            old_key = os.environ.get("STRATA_API_KEY")
            os.environ["STRATA_API_KEY"] = "secret-test-key"
            try:
                self.assertEqual(run(args, opener), 0)
            finally:
                if old_key is None:
                    os.environ.pop("STRATA_API_KEY", None)
                else:
                    os.environ["STRATA_API_KEY"] = old_key
            self.assertEqual(len(opener.calls), 1)
            request, timeout = opener.calls[0]
            self.assertEqual(timeout, 3)
            body = json.loads(request.data)
            names = {tool["function"]["name"] for tool in body["tools"]}
            self.assertEqual(names, {"file_read"})
            saved = output.read_text(encoding="utf-8")
            self.assertNotIn("secret-test-key", saved)
            self.assertNotIn("fixture://files/note-001.txt", saved)
            report = json.loads(saved)
            self.assertEqual(report["results"][0]["repair_attempts"], 1)
            self.assertEqual(report["results"][0]["repair_attempts_source"], "response_field")
            self.assertEqual(report["tool_execution"], "none")

    def test_requires_explicit_opt_in_before_network(self):
        with tempfile.TemporaryDirectory() as directory:
            proposals = Path(directory) / "proposals.json"
            proposal_file(proposals)
            opener = FakeOpener({})
            args = SimpleNamespace(allow_live_inference=False, base_url="http://127.0.0.1:18081/v1",
                max_cases=5, model="local-test", proposals=proposals, out=Path(directory) / "result.json",
                timeout_seconds=3)
            with self.assertRaisesRegex(ValueError, "allow-live-inference"):
                run(args, opener)
            self.assertEqual(opener.calls, [])

    def test_rejects_unregistered_or_unsupported_live_template_before_network(self):
        with tempfile.TemporaryDirectory() as directory:
            proposals = Path(directory) / "proposals.json"
            proposals.write_text(json.dumps({"proposals":[{
                "template_id":"duplicate_fields", "parameters":{"value_case":"same_values"},
                "hypothesis":"reject duplicate keys"}]}), encoding="utf-8")
            args = SimpleNamespace(allow_live_inference=True, base_url="http://127.0.0.1:18081/v1",
                max_cases=5, model="local-test", proposals=proposals, out=Path(directory) / "result.json",
                timeout_seconds=3)
            opener = FakeOpener({})
            old_key = os.environ.get("STRATA_API_KEY")
            os.environ["STRATA_API_KEY"] = "secret-test-key"
            try:
                with self.assertRaisesRegex(ValueError, "not supported"):
                    run(args, opener)
            finally:
                if old_key is None:
                    os.environ.pop("STRATA_API_KEY", None)
                else:
                    os.environ["STRATA_API_KEY"] = old_key
            self.assertEqual(opener.calls, [])

    def test_fault_plan_is_registered_and_must_match_case_count(self):
        fixture = {"template_id":"search_count_wrong_type"}
        args = SimpleNamespace(fault_plan="wrong_type")
        from live_probe import _fault_plan
        self.assertEqual(_fault_plan(args, [fixture]), ["wrong_type"])
        args.fault_plan = "missing_required"
        with self.assertRaises(ValueError):
            _fault_plan(args, [fixture])
        args.fault_plan = "wrong_type,none"
        with self.assertRaises(ValueError):
            _fault_plan(args, [fixture])


if __name__ == "__main__":
    unittest.main()
