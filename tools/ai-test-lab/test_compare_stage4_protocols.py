import unittest

from compare_stage4_protocols import canonical_turn_histories, valid_request_messages, warmup_summary
from multiturn_fixtures import SCENARIOS


class Stage4ComparisonPreparationTests(unittest.TestCase):
    def test_canonical_turn_histories_pair_tool_call_ids(self):
        scenario = next(item for item in SCENARIOS if item["id"] == "two_tool_sequence")
        histories = canonical_turn_histories(scenario)
        self.assertEqual(len(histories), 3)
        for _, _, messages in histories:
            self.assertTrue(valid_request_messages(messages))

    def test_clarification_history_contains_user_selection_before_file_call(self):
        scenario = next(item for item in SCENARIOS if item["id"] == "clarify_then_read_selected")
        histories = canonical_turn_histories(scenario)
        _, _, selected_history = histories[1]
        self.assertTrue(valid_request_messages(selected_history))
        self.assertEqual([item["role"] for item in selected_history[-2:]], ["assistant", "user"])
        self.assertEqual(selected_history[-1]["content"], "Read fixture://files/status.txt.")
        self.assertEqual(histories[2][2][-1]["role"], "tool")
        self.assertTrue(valid_request_messages(histories[2][2]))

    def test_explicit_path_is_present_in_model_input_and_ambiguous_case_stays_unresolved(self):
        explicit = next(item for item in SCENARIOS if item["id"] == "read_inspect_summarize")
        ambiguous = next(item for item in SCENARIOS if item["id"] == "ambiguous_request")
        self.assertIn("fixture://files/status.txt", explicit["user"])
        self.assertIn("I have not chosen", ambiguous["user"])
        self.assertTrue(ambiguous["turns"][0]["expected_rejection"])

    def test_failed_warmup_is_reported_without_exposing_raw_reply(self):
        messages = [{"role": "user", "content": "ready"}]
        body = {"error": {"type": "server_error", "message": "invalid compact reply: /private/raw"}}
        result = warmup_summary("compact_phase2", 502, body, "http_error", 10, messages)
        self.assertFalse(result["valid_openai_response"])
        self.assertEqual(result["error"]["message_redacted"], "invalid compact reply: <path>")
        self.assertNotIn("raw", str(result))
        self.assertIsNone(result["prompt_tokens"])


if __name__ == "__main__":
    unittest.main()
