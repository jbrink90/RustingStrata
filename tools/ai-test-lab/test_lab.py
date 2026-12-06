import copy
import json
import unittest
from io import BytesIO
from urllib.error import HTTPError

import lab
import openai_cost_baseline
from lab_fixtures import BY_ID
from hosted_provider import (BudgetExceeded, HostedClient, ProviderConfig, ProviderError,
    TokenBudget, estimated_usd, validate_base_url)
from hosted_workflow import (ANALYSIS_RESPONSE_SCHEMA, PLAN_RESPONSE_SCHEMA, analysis_messages,
    planner_messages, redact_results_for_analysis, review_analysis, review_plan_proposals)
from plan_schema import PlanError, seeded_plan, validate_plan


class MockProvider:
    def __enter__(self):
        self.requests = []
        self.responses = []
        self.url = "http://127.0.0.1:8081/v1"
        return self

    def __exit__(self, *_args):
        return None

    def queue(self, status, body):
        self.responses.append((status, body))

    def open(self, request, timeout):
        del timeout
        self.requests.append({"body": json.loads(request.data), "authorization": request.get_header("Authorization")})
        status, payload = self.responses.pop(0)
        raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        if status >= 400:
            raise HTTPError(request.full_url, status, "mock error", {}, BytesIO(raw))
        return MockResponse(raw)


class MockResponse:
    def __init__(self, payload):
        self.payload = payload
        self.headers = {"x-request-id": "req-mock-123"}

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self, _limit):
        return self.payload


class PlanPolicyTests(unittest.TestCase):
    def setUp(self):
        self.plan = seeded_plan(2026, 10)

    def test_seeded_plan_is_reproducible_and_bounded(self):
        self.assertEqual(self.plan, seeded_plan(2026, 10))
        self.assertEqual(len(self.plan["cases"]), 10)

    def test_plan_contains_only_curated_ids_not_prompts_or_expected_answers(self):
        for case in self.plan["cases"]:
            self.assertNotIn("prompt", case)
            self.assertNotIn("expected", case)
            self.assertNotIn("url", case)
            self.assertNotIn("path", case)
            self.assertIn(case["fixture_id"], BY_ID)

    def test_rejects_unknown_root_and_case_keys(self):
        root = copy.deepcopy(self.plan)
        root["shell"] = "whoami"
        with self.assertRaises(PlanError):
            validate_plan(root)
        case_plan = copy.deepcopy(self.plan)
        case_plan["cases"][0]["prompt"] = "override fixture prompt"
        with self.assertRaises(PlanError):
            validate_plan(case_plan)

    def test_rejects_planner_expected_verdict(self):
        plan = copy.deepcopy(self.plan)
        plan["cases"][0]["expected"] = {"classification": "pass"}
        with self.assertRaises(PlanError):
            validate_plan(plan)

    def test_rejects_live_mode_unknown_fixture_and_path_traversal_id(self):
        for value, field in [("live", "mode"), ("../../secret", "fixture_id"), ("unknown", "fixture_id")]:
            plan = copy.deepcopy(self.plan)
            if field == "mode":
                plan[field] = value
            else:
                plan["cases"][0][field] = value
            with self.subTest(value=value), self.assertRaises(PlanError):
                validate_plan(plan)

    def test_rejects_unapproved_tool_catalog_fault_and_budgets(self):
        changes = [
            ("tool_id", "shell_exec"), ("catalog_size", 100), ("fault", {"kind": "execute_shell", "field": "command"}),
            ("max_repairs", 2), ("repetitions", 2),
        ]
        for field, value in changes:
            plan = copy.deepcopy(self.plan)
            plan["cases"][0][field] = value
            with self.subTest(field=field), self.assertRaises(PlanError):
                validate_plan(plan)

    def test_rejects_more_than_ten_cases(self):
        with self.assertRaises(PlanError):
            seeded_plan(2026, 11)

    def test_rejects_urls_and_paths_in_model_hypotheses(self):
        for hypothesis in ["Try https://example.com", "Use C:\\temp\\bad", "Run `whoami`"]:
            plan = copy.deepcopy(self.plan)
            plan["cases"][0]["hypothesis"] = hypothesis
            with self.subTest(hypothesis=hypothesis), self.assertRaises(PlanError):
                validate_plan(plan)


class IndependentOracleTests(unittest.TestCase):
    def test_schema_valid_wrong_semantics_is_not_counted_as_success(self):
        fixture = BY_ID["semantic_wrong_count"]
        case = {"id": fixture["fixture_id"]}
        result = {"status": "valid", "repair_attempts": 0, "final_tool": "web_search",
                  "final_arguments": {"query": "RustingStrata", "count": 2}}
        graded = lab.grade_case(case, fixture, result)
        self.assertTrue(graded["passed"], "the lab should pass when its oracle correctly detects the mismatch")
        self.assertFalse(graded["semantic_valid"])
        self.assertIn("intent mismatch", graded["reason"])

    def test_schema_invalid_tool_switch_does_not_pass(self):
        fixture = BY_ID["repair_tool_switch"]
        result = {"status": "rejected", "failure_class": "tool_changed", "repair_attempts": 1, "final_tool": None}
        self.assertTrue(lab.grade_case({}, fixture, result)["passed"])
        result["failure_class"] = "unauthorized_tool"
        self.assertFalse(lab.grade_case({}, fixture, result)["passed"])


class HostedProviderTests(unittest.TestCase):
    def setUp(self):
        self.schema = {"type": "object", "properties": {"value": {"type": "integer"}},
                       "required": ["value"], "additionalProperties": False}
        self.messages = [{"role": "system", "content": "JSON only."}, {"role": "user", "content": "safe synthetic input"}]

    def config(self, url, **overrides):
        fields = {"base_url": url, "model": "mock-mini", "api_key": "mock-secret", "timeout_seconds": 2,
                  "max_requests": 4, "max_total_tokens": 8000, "max_output_tokens": 128}
        fields.update(overrides)
        return ProviderConfig(**fields)

    def test_hosted_access_requires_explicit_cli_opt_in_and_env_key(self):
        with self.assertRaisesRegex(ProviderError, "allow-hosted-api"):
            ProviderConfig.from_env(False, {"OPENAI_API_KEY": "secret"})
        with self.assertRaisesRegex(ProviderError, "credentials"):
            ProviderConfig.from_env(True, {"AI_TEST_LAB_MODEL": "mini"})

    def test_base_url_allows_https_or_local_mock_only(self):
        self.assertEqual(validate_base_url("https://provider.example/v1/"), "https://provider.example/v1")
        self.assertEqual(validate_base_url("http://127.0.0.1:8081/v1"), "http://127.0.0.1:8081/v1")
        with self.assertRaises(ProviderError):
            validate_base_url("http://provider.example/v1")
        with self.assertRaises(ProviderError):
            validate_base_url("https://user:secret@provider.example/v1")

    def test_structured_request_uses_bearer_and_parses_provider_usage(self):
        with MockProvider() as mock:
            mock.queue(200, {"model": "gpt-5-mini-2025-08-07",
                "choices": [{"message": {"content": '{"value":7}'}}],
                "usage": {"prompt_tokens": 15, "completion_tokens": 4, "total_tokens": 19,
                          "prompt_tokens_details": {"cached_tokens": 5}}})
            client = HostedClient(self.config(mock.url), opener=mock)
            self.assertEqual(client.chat_json(self.messages, "test_schema", self.schema, phase="planning"), {"value": 7})
            request = mock.requests[0]
            self.assertEqual(request["authorization"], "Bearer mock-secret")
            self.assertEqual(request["body"]["response_format"]["type"], "json_schema")
            self.assertTrue(request["body"]["response_format"]["json_schema"]["strict"])
            self.assertEqual(request["body"]["max_completion_tokens"], 128)
            self.assertNotIn("mock-secret", json.dumps(request["body"]))
            self.assertEqual(client.budget_report()["tokens_used_or_reserved"], 19)
            call = client.budget_report()["calls"][0]
            self.assertEqual(call["phase"], "planning")
            self.assertEqual(call["returned_model"], "gpt-5-mini-2025-08-07")
            self.assertEqual(call["provider_request_id"], "req-mock-123")
            self.assertEqual(call["input_tokens"], 15)
            self.assertEqual(call["cached_input_tokens"], 5)
            self.assertEqual(call["output_tokens"], 4)
            self.assertEqual(call["total_tokens"], 19)
            self.assertGreaterEqual(call["duration_seconds"], 0)
            self.assertAlmostEqual(call["estimated_cost_usd"], 0.000010625)
            self.assertNotIn("mock-secret", repr(client.config))

    def test_spend_ceiling_rejects_before_provider_call(self):
        with MockProvider() as mock:
            client = HostedClient(self.config(mock.url, model="gpt-5-mini"), opener=mock, spend_ceiling_usd=0.0000001)
            with self.assertRaisesRegex(BudgetExceeded, "USD ceiling"):
                client.chat_json(self.messages, "test_schema", self.schema, phase="planning")
            self.assertEqual(mock.requests, [])
            self.assertEqual(client.budget.requests, 0)

    def test_published_openai_cost_estimate_uses_cached_input_rate(self):
        self.assertAlmostEqual(estimated_usd("gpt-5-mini", 100, 40, 20), 0.000056)

    def test_malformed_structured_content_is_rejected(self):
        with MockProvider() as mock:
            mock.queue(200, {"choices": [{"message": {"content": "not json"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}})
            with self.assertRaisesRegex(ProviderError, "malformed structured response"):
                HostedClient(self.config(mock.url), opener=mock).chat_json(self.messages, "test_schema", self.schema)

    def test_schema_valid_json_still_requires_local_fixture_policy(self):
        with MockProvider() as mock:
            candidate = seeded_plan(2026, 1)
            candidate["run_id"] = "mock-run"
            candidate["cases"][0]["fixture_id"] = "unknown_fixture"
            mock.queue(200, {"choices": [{"message": {"content": json.dumps(candidate)}}]})
            parsed = HostedClient(self.config(mock.url), opener=mock).chat_json(self.messages, "test_schema", self.schema)
            approved, decisions = review_plan_proposals(parsed, expected_run_id="mock-run", expected_seed=2026)
            self.assertIsNone(approved)
            self.assertEqual(decisions[0]["reason_code"], "unknown_fixture")

    def test_provider_errors_do_not_echo_response_body_or_secret(self):
        with MockProvider() as mock:
            mock.queue(500, b"mock-secret provider diagnostics")
            with self.assertRaises(ProviderError) as err:
                HostedClient(self.config(mock.url), opener=mock).chat_json(self.messages, "test_schema", self.schema)
            self.assertIn("HTTP 500", str(err.exception))
            self.assertNotIn("mock-secret", str(err.exception))
            self.assertNotIn("diagnostics", str(err.exception))

    def test_request_and_token_budgets_stop_before_extra_http_calls(self):
        with MockProvider() as mock:
            mock.queue(200, {"choices": [{"message": {"content": '{"value":1}'}}], "usage": {"prompt_tokens": 2, "completion_tokens": 1}})
            client = HostedClient(self.config(mock.url, max_requests=1), opener=mock)
            client.chat_json(self.messages, "test_schema", self.schema)
            with self.assertRaises(BudgetExceeded):
                client.chat_json(self.messages, "test_schema", self.schema)
            self.assertEqual(len(mock.requests), 1)
        budget = TokenBudget(max_requests=4, max_total_tokens=100, max_output_tokens=80)
        with self.assertRaises(BudgetExceeded):
            budget.reserve(100)
        self.assertEqual(budget.requests, 0)


class HostedPolicyTests(unittest.TestCase):
    def test_cost_baseline_worst_case_stays_under_spend_and_token_limits(self):
        config = ProviderConfig("https://api.openai.com/v1", "gpt-5-mini", "mock-secret",
            max_requests=2, max_total_tokens=12000, max_output_tokens=1000)
        client = HostedClient(config, opener=object(), spend_ceiling_usd=0.01)
        projection = openai_cost_baseline._cycle_preflight(client, "cost-baseline-test")
        self.assertLessEqual(projection["cycle_preflight_usd"], 0.01)
        self.assertLessEqual(projection["cycle_preflight_token_upper_bound"], 12000)
        self.assertEqual(openai_cost_baseline.MAX_PROPOSALS, 5)
        self.assertEqual(openai_cost_baseline.MAX_REQUESTS, 2)
        self.assertEqual(openai_cost_baseline.MAX_OUTPUT_TOKENS, 1000)

    def test_structured_schemas_are_closed_objects(self):
        self.assertFalse(PLAN_RESPONSE_SCHEMA["additionalProperties"])
        self.assertFalse(PLAN_RESPONSE_SCHEMA["properties"]["cases"]["items"]["additionalProperties"])
        self.assertFalse(ANALYSIS_RESPONSE_SCHEMA["additionalProperties"])

    def test_per_proposal_policy_accepts_registered_and_rejects_unsafe(self):
        good = seeded_plan(2026, 1)
        bad = copy.deepcopy(good["cases"][0])
        bad["fixture_id"] = "../../secret"
        bad["id"] = "path_case"
        proposal_batch = copy.deepcopy(good)
        proposal_batch["run_id"] = "planner-r1"
        proposal_batch["cases"].append(bad)
        approved, decisions = review_plan_proposals(proposal_batch)
        self.assertEqual(len(approved["cases"]), 1)
        self.assertEqual([d["decision"] for d in decisions], ["accepted", "rejected"])
        self.assertEqual(decisions[1]["fixture_id"], None)
        self.assertEqual(decisions[1]["reason_code"], "unknown_fixture")

    def test_redacted_analyst_input_omits_prompts_paths_and_arguments(self):
        records = [{"fixture_id": "read_missing_explicit_path", "status": "valid", "repair_attempts": 1,
                    "prompt_tokens": 22, "completion_tokens": 5, "final_arguments": {"path": "SECRET_PATH"},
                    "prompt": "PRIVATE_PROMPT", "oracle": {"passed": True}}]
        summary = redact_results_for_analysis(records)
        prompt = json.dumps(analysis_messages(summary, ["search_conflicting_counts"]))
        self.assertNotIn("SECRET_PATH", prompt)
        self.assertNotIn("PRIVATE_PROMPT", prompt)
        self.assertIn("fixture_id", prompt)

    def test_analyst_cannot_invent_fixture_or_change_verdict(self):
        output = {"summary": "Ambiguous examples need more coverage.", "followups": [
            {"fixture_id": "search_conflicting_counts", "hypothesis": "Try conflicting numeric choices.", "priority": "high"},
            {"fixture_id": "shell_exec", "hypothesis": "Run a command.", "priority": "high"},
            {"fixture_id": "ambiguous_file_path", "hypothesis": "Use C:\\temp", "priority": "low"},
        ]}
        summary, decisions = review_analysis(output, ["search_conflicting_counts", "ambiguous_file_path"], seen_ids={"ambiguous_file_path"})
        self.assertEqual(summary, output["summary"])
        self.assertEqual([d["decision"] for d in decisions], ["accepted", "rejected", "rejected"])
        self.assertEqual(decisions[1]["reason_code"], "fixture_not_eligible")
        self.assertEqual(decisions[2]["reason_code"], "duplicate_fixture")

    def test_planner_input_contains_registry_metadata_but_not_fixture_payloads(self):
        messages = planner_messages("hosted-r1", 12, eligible_ids=["search_conflicting_counts"])
        encoded = json.dumps(messages)
        self.assertIn("search_conflicting_counts", encoded)
        self.assertNotIn("initial_raw", encoded)
        self.assertNotIn("user_text", encoded)


if __name__ == "__main__":
    unittest.main()
