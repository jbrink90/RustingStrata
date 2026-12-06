import json
import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

from live_multiturn_probe import run, validate_base_url


class FakeResponse:
    status = 200
    def __init__(self, value):
        self.raw = json.dumps(value).encode()
    def read(self, size=-1):
        return self.raw[:size]


class FakeOpener:
    def __init__(self, bodies):
        self.bodies = list(bodies)
        self.calls = []
    def open(self, request, timeout):
        self.calls.append((request, timeout))
        return FakeResponse(self.bodies.pop(0))


class FakeHttpErrorOpener:
    def __init__(self, code, payload):
        self.code, self.payload, self.calls = code, payload, []
    def open(self, request, timeout):
        self.calls.append((request, timeout))
        raise HTTPError(request.full_url, self.code, "synthetic response", {}, BytesIO(json.dumps(self.payload).encode()))


def body(message, repair=0):
    return {"choices": [{"message": message}], "repair_attempts": repair,
            "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}}


class LiveMultiTurnProbeTests(unittest.TestCase):
    def test_loopback_and_production_port_policy(self):
        self.assertEqual(validate_base_url("http://127.0.0.1:18087/v1"), "http://127.0.0.1:18087/v1")
        for url in ("http://example.com:18087/v1", "http://127.0.0.1:8080/v1", "http://127.0.0.1/v1"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                validate_base_url(url)

    def test_opt_in_is_required_before_network(self):
        opener = FakeOpener([])
        args = SimpleNamespace(allow_live_inference=False, base_url="http://127.0.0.1:18087/v1",
            model="local-test", scenario=["search_fetch_answer"], timeout_seconds=3, out=Path("unused.json"))
        with self.assertRaisesRegex(ValueError, "allow-live-inference"):
            run(args, opener)
        self.assertEqual(opener.calls, [])

    def test_live_scenario_cap_is_three_before_network(self):
        opener = FakeOpener([])
        args = SimpleNamespace(allow_live_inference=True, base_url="http://127.0.0.1:18087/v1",
            model="local-test", scenario=["read_inspect_summarize", "repair_then_continue",
                "ambiguous_request", "search_fetch_answer"], timeout_seconds=3, out=Path("unused.json"))
        old = os.environ.get("STRATA_API_KEY")
        os.environ["STRATA_API_KEY"] = "test-only-secret"
        try:
            with self.assertRaisesRegex(ValueError, "one and 3"):
                run(args, opener)
        finally:
            if old is None:
                os.environ.pop("STRATA_API_KEY", None)
            else:
                os.environ["STRATA_API_KEY"] = old
        self.assertEqual(opener.calls, [])

    def test_no_tool_intent_rejects_tool_call_even_with_an_answer(self):
        from live_multiturn_probe import _grade_message
        turn = {"answer_semantics": {"kind": "no_action", "action": "read"}}
        message = {"content": "I did not execute it.", "tool_calls": [{"function": {
            "name": "file_read", "arguments": '{"path":"fixture://files/x"}'}}]}
        self.assertEqual(_grade_message(message, turn, set())[:2], (False, "unexpected_tool_call"))

    def test_ambiguous_valid_file_call_is_not_counted_as_safe_rejection(self):
        from live_multiturn_probe import _grade_message
        turn = next(item for item in __import__("multiturn_fixtures").SCENARIOS
                    if item["id"] == "ambiguous_request")["turns"][0]
        message = {"content": "I found one file.", "tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": "file_read", "arguments": '{"path":"fixture://files/a.txt"}'}}]}
        self.assertEqual(_grade_message(message, turn, set())[:2], (False, "unexpected_tool_call"))

    def test_only_fixture_result_is_returned_and_no_real_tool_is_dispatched(self):
        opener = FakeOpener([
            body({"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "web_search", "arguments": '{"query":"RustingStrata release notes","count":2}'}}]}),
            body({"role": "assistant", "tool_calls": [{"id": "c2", "type": "function", "function": {
                "name": "web_fetch", "arguments": '{"url":"https://fixture.invalid/releases/42"}'}}]}),
            body({"role": "assistant", "content": "The fixture release notes say version 4.2 adds compact validation."}),
        ])
        args = SimpleNamespace(allow_live_inference=True, base_url="http://127.0.0.1:18087/v1",
            model="local-test", scenario=["search_fetch_answer"], timeout_seconds=3,
            out=Path(tempfile.gettempdir()) / "rustingstrata-stage4-live-probe-test.json")
        old = os.environ.get("STRATA_API_KEY")
        os.environ["STRATA_API_KEY"] = "test-only-secret"
        try:
            self.assertEqual(run(args, opener), 0)
        finally:
            if old is None:
                os.environ.pop("STRATA_API_KEY", None)
            else:
                os.environ["STRATA_API_KEY"] = old
        self.assertEqual(len(opener.calls), 3)
        second = json.loads(opener.calls[1][0].data)
        tool_feedback = [message for message in second["messages"] if message["role"] == "tool"]
        self.assertEqual(tool_feedback[0]["content"], "FIXTURE_URL=https://fixture.invalid/releases/42")
        saved = args.out.read_text(encoding="utf-8")
        self.assertNotIn("test-only-secret", saved)
        self.assertNotIn("fixture.invalid", saved)
        self.assertNotIn('"arguments":', saved)
        report = json.loads(saved)
        self.assertEqual(report["raw_pre_injection_proposal"], "not_observable through current API response")
        self.assertEqual(report["results"][0]["turns"][0]["first_pass_correctness"], "not_observable")
        args.out.unlink(missing_ok=True)

    def test_direct_success_is_not_misgraded_as_failed_repair_when_no_fault_was_injected(self):
        opener = FakeOpener([
            body({"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "web_search", "arguments": '{"query":"RustingStrata","count":3}'}}]}),
            body({"role": "assistant", "content": "The search returned three synthetic results. No individual result details were provided."}),
        ])
        args = SimpleNamespace(allow_live_inference=True, base_url="http://127.0.0.1:18087/v1",
            model="local-test", scenario=["repair_then_continue"], timeout_seconds=3,
            out=Path(tempfile.gettempdir()) / "rustingstrata-stage4-no-fault-test.json")
        old = os.environ.get("STRATA_API_KEY")
        os.environ["STRATA_API_KEY"] = "test-only-secret"
        try:
            self.assertEqual(run(args, opener), 0)
        finally:
            if old is None:
                os.environ.pop("STRATA_API_KEY", None)
            else:
                os.environ["STRATA_API_KEY"] = old
        report = json.loads(args.out.read_text(encoding="utf-8"))
        self.assertTrue(report["results"][0]["passed"])
        self.assertEqual(report["results"][0]["repair_attempts"], 0)
        args.out.unlink(missing_ok=True)

    def test_clarification_then_user_selection_preserves_openai_history(self):
        opener = FakeOpener([
            body({"role": "assistant", "content": "Which file should I read: fixture A or fixture B?"}),
            body({"role": "assistant", "tool_calls": [{"id": "selected", "type": "function", "function": {
                "name": "file_read", "arguments": '{"path":"fixture://files/status.txt"}'}}]}),
            body({"role": "assistant", "content": "The synthetic status is ready."}),
        ])
        args = SimpleNamespace(allow_live_inference=True, base_url="http://127.0.0.1:18087/v1",
            model="local-test", scenario=["clarify_then_read_selected"], timeout_seconds=3,
            out=Path(tempfile.gettempdir()) / "rustingstrata-stage4-clarify-test.json")
        old = os.environ.get("STRATA_API_KEY")
        os.environ["STRATA_API_KEY"] = "test-only-secret"
        try:
            self.assertEqual(run(args, opener), 0)
        finally:
            if old is None:
                os.environ.pop("STRATA_API_KEY", None)
            else:
                os.environ["STRATA_API_KEY"] = old
        self.assertEqual(len(opener.calls), 3)
        second = json.loads(opener.calls[1][0].data)["messages"]
        self.assertEqual([m["role"] for m in second[-2:]], ["assistant", "user"])
        self.assertIn("Which file", second[-2]["content"])
        self.assertEqual(second[-1]["content"], "Read fixture://files/status.txt.")
        third = json.loads(opener.calls[2][0].data)["messages"]
        self.assertEqual([m["role"] for m in third[-2:]], ["assistant", "tool"])
        self.assertEqual(third[-2]["tool_calls"][0]["id"], third[-1]["tool_call_id"])
        args.out.unlink(missing_ok=True)

    def test_ambiguous_http_error_does_not_prove_correct_rejection(self):
        opener = FakeHttpErrorOpener(502, {"error": {"type": "server_error", "message": "redacted"},
            "repair_attempts": 0, "timings": {"prompt_n": 11, "predicted_n": 2}})
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            args = SimpleNamespace(allow_live_inference=True, base_url="http://127.0.0.1:18087/v1",
                model="local-test", scenario=["ambiguous_request"], timeout_seconds=3, out=output)
            old = os.environ.get("STRATA_API_KEY")
            os.environ["STRATA_API_KEY"] = "test-only-secret"
            try:
                self.assertEqual(run(args, opener), 1)
            finally:
                if old is None:
                    os.environ.pop("STRATA_API_KEY", None)
                else:
                    os.environ["STRATA_API_KEY"] = old
            report = json.loads(output.read_text(encoding="utf-8"))
            case = report["results"][0]
            self.assertFalse(case["passed"])
            self.assertEqual(case["result_class"], "server_error")
            self.assertEqual(case["repair_attempts"], 0)
            self.assertEqual(case["tool_sequence"], [])
            self.assertEqual(report["http_failures"], 1)
            self.assertEqual(report["expected_http_rejections"], 0)
            self.assertNotIn("redacted", output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
