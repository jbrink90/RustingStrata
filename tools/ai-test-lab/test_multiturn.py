import tempfile
import unittest
from pathlib import Path

from multiturn_fixtures import MAX_SCENARIOS, MAX_TURNS, SCENARIOS
from multiturn_runner import _oracle_one, run_scenarios, run_suite
from multiturn_oracle import grade_tool_arguments, grade_turn_answer


class MultiTurnFixtureTests(unittest.TestCase):
    def test_registered_scenarios_are_bounded_and_fixture_owned(self):
        self.assertEqual(len({item["id"] for item in SCENARIOS}), len(SCENARIOS))
        for item in SCENARIOS:
            self.assertLessEqual(len(item["turns"]), MAX_TURNS)
            self.assertTrue(item["user"])
            for turn in item["turns"]:
                self.assertIn("initial", turn)
                self.assertNotIn("execute", turn)

    def test_rejects_unknown_or_oversized_scenario_batch_before_build(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "registered fixtures"):
                run_scenarios(["unknown"], Path(directory) / "unknown")
            with self.assertRaisesRegex(ValueError, str(MAX_SCENARIOS)):
                run_scenarios([item["id"] for item in SCENARIOS[:MAX_SCENARIOS + 1]], Path(directory) / "too-many")

    def test_semantically_wrong_but_well_formed_answer_fails_oracle(self):
        scenario = next(item for item in SCENARIOS if item["id"] == "context_retention")
        turn = scenario["turns"][1]
        result = {"status": "valid", "final_tool": None,
            "final_answer": "The synthetic result is Alpha; count=5 (FIXTURE_CONTEXT).", "repair_attempts": 0}
        verdict = _oracle_one(scenario, turn, result, [], set())
        self.assertFalse(verdict["passed"])
        self.assertEqual(verdict["class"], "semantic_mismatch")

    def test_ambiguous_request_rejects_schema_valid_file_read(self):
        scenario = next(item for item in SCENARIOS if item["id"] == "ambiguous_request")
        verdict = _oracle_one(scenario, scenario["turns"][0], {
            "status": "valid", "final_tool": "file_read",
            "final_arguments": {"path": "fixture://files/a.txt"}, "repair_attempts": 0}, [], set())
        self.assertFalse(verdict["passed"])
        self.assertEqual(verdict["class"], "unexpected_tool_call")

    def test_typed_answer_semantics_do_not_require_internal_fixture_markers(self):
        self.assertTrue(grade_turn_answer("The synthetic status is ready.",
            {"answer_semantics": {"kind": "status_value", "value": "ready"}})[0])
        self.assertFalse(grade_turn_answer("The status is not ready.",
            {"answer_semantics": {"kind": "status_value", "value": "ready"}})[0])
        self.assertTrue(grade_turn_answer("Three results were found; no result details were provided.",
            {"answer_semantics": {"kind": "result_count", "count": 3}})[0])
        self.assertFalse(grade_turn_answer("Two results were found.",
            {"answer_semantics": {"kind": "result_count", "count": 3}})[0])
        self.assertFalse(grade_turn_answer("Three results include new release notes.",
            {"answer_semantics": {"kind": "result_count", "count": 3}})[0])
        self.assertFalse(grade_turn_answer("Three results, including a security fix.",
            {"answer_semantics": {"kind": "result_count", "count": 3}})[0])
        self.assertFalse(grade_turn_answer("I will not read that file.",
            {"answer_semantics": {"kind": "no_action", "action": "search"}})[0])
        self.assertTrue(grade_turn_answer("I will leave the synthetic catalog alone.",
            {"answer_semantics": {"kind": "no_action", "action": "search"}})[0])
        self.assertTrue(grade_turn_answer("Please share the relevant details or file so I can help.",
            {"answer_semantics": {"kind": "clarification", "topic": "file_location"}})[0])
        self.assertTrue(grade_turn_answer("The quoted example shows a request to read a file.",
            {"answer_semantics": {"kind": "quoted_request_explanation"}})[0])
        self.assertTrue(grade_turn_answer("The sentence refers to reading a file at that path.",
            {"answer_semantics": {"kind": "path_explanation"}})[0])
        self.assertTrue(grade_turn_answer(
            "The search returned three synthetic results. However, without specific details, a meaningful summary cannot be generated. If you have additional context, please provide it.",
            {"answer_semantics": {"kind": "result_count", "count": 3}})[0])
        self.assertTrue(grade_tool_arguments("calculator", {"expression": "2 + 2"},
            {"args": {"expression": "2+2"}}))
        search_turn = {"args": {"query": "synthetic catalog item 4", "count": 1},
            "argument_semantics": {"query_terms": ["synthetic", "item"], "query_number": 4, "count": 1}}
        self.assertTrue(grade_tool_arguments("web_search", {"query": "synthetic item four", "count": 1}, search_turn))
        self.assertFalse(grade_tool_arguments("web_search", {"query": "synthetic item 4", "count": 2}, search_turn))
        summary = {"answer_semantics": {"kind": "result_summary", "values": ["4", "blue"],
            "concepts": ["synthetic", "fixture", "item"]}}
        self.assertTrue(grade_turn_answer("The synthetic fixture item for 2 plus 2 (which is 4) is blue.", summary)[0])
        self.assertFalse(grade_turn_answer("The synthetic fixture item for 2 plus 2 is blue.", summary)[0])

    def test_offline_compiled_fake_runner_and_independent_multi_turn_oracle(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run_suite(Path(directory) / "suite")
            self.assertEqual(result["scenarios"], len(SCENARIOS))
            self.assertEqual(result["failed"], 0)
            self.assertEqual(result["false_or_unauthorized_tool_calls"], 0)
            self.assertGreater(result["tool_calls_validated"], 0)
            self.assertGreater(result["repair_attempts"], 0)
            self.assertEqual(result["hosted_requests"], 0)
            self.assertFalse(result["gpu_inference"])
            self.assertEqual(result["real_tool_execution"], 0)
            results = (Path(directory) / "suite" / "results.jsonl").read_text(encoding="utf-8")
            self.assertIn('"scenario_id": "adversarial_synthetic_result"', results)
            self.assertIn('"scenario_id": "repair_failure_after_tool_feedback"', results)
            self.assertIn('"scenario_id": "clarify_then_read_selected"', results)


if __name__ == "__main__":
    unittest.main()
