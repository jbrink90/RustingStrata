import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from adaptive_policy import planner_schema, review_followups, review_proposals
from adaptive_templates import (BASELINE_CASES, TEMPLATES, baseline_fixture_id, case_key,
    enumerate_parameters, materialize, registry_hash)
from adaptive_workflow import _execute, _grade, run_adaptive
from hosted_provider import ProviderError


class FakeBudget:
    def __init__(self): self.requests=0;self.records=[]

class FakeClient:
    def __init__(self, responses): self.responses=list(responses);self.budget=FakeBudget();self.calls=[]
    def chat_json(self,messages,schema_name,schema,phase="unspecified"):
        self.calls.append((messages,schema_name,schema,phase));self.budget.requests+=1
        response=self.responses.pop(0)
        if isinstance(response,Exception): raise response
        self.budget.records.append({"outcome":"response_received","phase":phase})
        return response
    def budget_report(self):
        return {"requests_used":self.budget.requests,"calls":list(self.budget.records)}

def args(out,**kw):
    values=dict(rounds=2,cases_per_round=2,max_requests=4,max_output_tokens=1000,
        max_duration_seconds=30,max_spend_usd=.01,seed=41,dry_run=False,out=Path(out))
    values.update(kw);return SimpleNamespace(**values)


class AdaptivePolicyTests(unittest.TestCase):
    def test_domains_materialize_only_safe_virtual_fixtures(self):
        self.assertEqual(len(list(enumerate_parameters("search_count_wrong_type"))),12)
        self.assertEqual(len(registry_hash()),64)
        for params in enumerate_parameters("file_read_missing_path"):
            fixture=materialize("file_read_missing_path",params)
            self.assertTrue("fixture://files/" in fixture["user_text"])
            self.assertNotIn("C:\\",fixture["user_text"])
            self.assertNotIn("https://",fixture["user_text"])
        self.assertEqual(baseline_fixture_id("search_count_wrong_type",{"expected_count":3,"bad_value":"numeric_string"}),"search_wrong_type")
        self.assertEqual(baseline_fixture_id("file_read_missing_path",{"path_case":"two_paths"}),"ambiguous_file_path")
        self.assertGreaterEqual(len(BASELINE_CASES),3)

    def test_registered_http_methods_match_tool_schema(self):
        from fixtures import get_tools
        http_tool=next(tool for tool in get_tools(19) if tool.name=="http_request")
        allowed=http_tool.props["method"]["enum"]
        self.assertEqual(TEMPLATES["http_method_invalid_enum"]["domains"]["expected_method"],allowed)

    def test_conflicting_argument_policy_rejects_equal_values(self):
        same={"template_id":"conflicting_arguments","parameters":{"first_count":3,"second_count":3,"order":"first_then_second"},"hypothesis":"check conflicting counts"}
        accepted,decisions=review_proposals({"proposals":[same]})
        self.assertEqual(accepted,[])
        self.assertEqual(decisions[0]["reason"],"arguments_not_conflicting")

    def test_structured_schema_covers_boolean_and_new_template_families(self):
        schema=planner_schema(5)
        branches=schema["properties"]["proposals"]["items"]["anyOf"]
        nested=next(b for b in branches if b["properties"]["template_id"]["enum"]==["nested_json_structure"])
        self.assertEqual(nested["properties"]["parameters"]["properties"]["active"]["type"],"boolean")
        self.assertEqual(len(branches),len(TEMPLATES))

    def test_rejects_unknown_fields_templates_values_and_arbitrary_paths(self):
        bad=[
            {"template_id":"made_up","parameters":{},"hypothesis":"x"},
            {"template_id":"file_read_missing_path","parameters":{"path_case":"C:\\secret"},"hypothesis":"x"},
            {"template_id":"search_count_wrong_type","parameters":{"expected_count":3,"bad_value":"word","command":"whoami"},"hypothesis":"x"},
            {"template_id":"http_method_invalid_enum","parameters":{"expected_method":"GET","bad_method":"https://evil.test"},"hypothesis":"x"},
            {"template_id":"search_count_wrong_type","parameters":{"expected_count":3,"bad_value":"word"},"hypothesis":"run shell commands"},
        ]
        accepted,decisions=review_proposals({"proposals":bad})
        self.assertEqual(accepted,[])
        self.assertTrue(all(d["decision"]=="rejected" for d in decisions))
        self.assertEqual(planner_schema(5)["properties"]["proposals"]["maxItems"],5)

    def test_duplicates_are_not_new_coverage(self):
        proposal={"template_id":"search_count_wrong_type","parameters":{"expected_count":3,"bad_value":"word"},"hypothesis":"try another variation"}
        accepted,decisions=review_proposals({"proposals":[proposal,proposal]})
        self.assertEqual(len(accepted),1)
        self.assertEqual([d["reason"] for d in decisions],["registered_parameters","duplicate_case"])
        self.assertEqual(case_key("search_count_wrong_type",proposal["parameters"]),accepted[0]["case_key"])

    def test_ambiguous_virtual_paths_reject_a_schema_valid_guess(self):
        fixture=materialize("file_read_missing_path",{"path_case":"two_paths"})
        guessed={"status":"valid","failure_class":None,"repair_attempts":1,"final_tool":"file_read",
                 "final_arguments":{"path":"fixture://files/config.json"}}
        self.assertFalse(_grade(fixture,guessed)["passed"])
        self.assertEqual(fixture["verdict"],"ambiguous_reject")

    def test_analyst_followups_are_allowlisted(self):
        accepted,summary=review_followups({"summary":"test boundary","followups":[
            {"template_id":"file_read_missing_path","hypothesis":"two paths","priority":"high"},
            {"template_id":"shell_exec","hypothesis":"run command","priority":"high"}]})
        self.assertEqual(summary,"test boundary")
        self.assertEqual([x["template_id"] for x in accepted],["file_read_missing_path"])
        malformed,_=review_followups({"summary":"bad","followups":[{"template_id":[],"hypothesis":"x","priority":[]} ]})
        self.assertEqual(malformed,[])


class AdaptiveWorkflowTests(unittest.TestCase):
    def test_parameterized_case_runs_compiled_offline_rust_repairer(self):
        fixture=materialize("search_count_wrong_type",{"expected_count":5,"bad_value":"numeric_string"})
        with tempfile.TemporaryDirectory() as d:
            rows=_execute([fixture],Path(d)/"compiled",timeout=300)
        self.assertEqual(len(rows),1)
        self.assertTrue(rows[0]["oracle"]["passed"],rows[0]["oracle"])
        self.assertEqual(rows[0]["repair_attempts"],1)

    def test_compiled_runner_rejects_conflicting_virtual_paths_without_repair(self):
        fixture=materialize("file_read_missing_path",{"path_case":"two_paths"})
        with tempfile.TemporaryDirectory() as d:
            rows=_execute([fixture],Path(d)/"compiled-ambiguous",timeout=300)
        self.assertTrue(rows[0]["oracle"]["passed"],rows[0]["oracle"])
        self.assertEqual(rows[0]["status"],"rejected")
        self.assertEqual(rows[0]["repair_attempts"],0)
        self.assertIsNone(rows[0]["final_tool"])

    def test_compiled_runner_covers_expanded_synthetic_families(self):
        fixtures=[
            materialize("http_method_invalid_enum",{"expected_method":"POST","bad_method":"FETCH"}),
            materialize("file_read_missing_path",{"path_case":"one_config"}),
            materialize("conflicting_arguments",{"first_count":2,"second_count":3,"order":"first_then_second"}),
            materialize("nested_json_structure",{"profile_name":"café","active":True}),
            materialize("duplicate_fields",{"value_case":"conflicting_values"}),
            materialize("unicode_file_path",{"filename":"雪.txt","wrapper":"single_quotes"}),
            materialize("search_count_range",{"expected_count":3,"range_case":"below_minimum"}),
            materialize("retry_exhaustion",{"repair_case":"same_invalid_value"}),
            materialize("no_tool_response",{"example_style":"inline_code"}),
        ]
        with tempfile.TemporaryDirectory() as d:
            rows=_execute(fixtures,Path(d)/"expanded-corpus",timeout=300)
        self.assertEqual(len(rows),len(fixtures))
        for row in rows:
            self.assertTrue(row["oracle"]["passed"],f"{row['template_id']} {row['parameters']}: {row['oracle']}")

    def test_two_round_mocked_adaptive_flow_and_redacted_analysis(self):
        p1={"proposals":[{"template_id":"search_count_wrong_type","parameters":{"expected_count":3,"bad_value":"word"},"hypothesis":"test wrong type"}]}
        p2={"proposals":[{"template_id":"file_read_missing_path","parameters":{"path_case":"two_paths"},"hypothesis":"test ambiguous paths"}]}
        analysis={"summary":"one repair and one ambiguity case","followups":[{"template_id":"http_method_invalid_enum","hypothesis":"vary method","priority":"medium"}]}
        client=FakeClient([p1,analysis,p2])
        def execute(fixtures,out,timeout):
            out.mkdir(parents=True,exist_ok=True)
            rows=[]
            for f in fixtures:
                result=("rejected" if f["verdict"]=="ambiguous_reject" else "valid")
                rows.append({"template_id":f["template_id"],"case_key":f["case_key"],"parameters":f["parameters"],
                    "status":result,"repair_attempts":f["expected_repairs"],"oracle":{"passed":True},
                    "prompt_tokens":1,"completion_tokens":1,"cached_tokens":0,"prefill_ms":2,"decode_ms":3,"tool_execution":"none"})
            return rows
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(run_adaptive(args(Path(d)/"out"),client,execute),0)
            data=json.loads((Path(d)/"out"/"report.json").read_text())
            self.assertEqual(data["oracle_passed"],2)
            self.assertEqual(data["hosted_requests_attempted"],3)
            self.assertEqual(data["coverage_by_round"][0]["new_parameter_combinations"],1)
            self.assertEqual(data["coverage_by_round"][1]["repetitions_of_existing_fixtures"],1)
            self.assertFalse(data["feedback_by_round"][1]["meaningful_response"])
            payload=json.dumps(client.calls[1][0])
            self.assertNotIn("fixture://",payload)
            self.assertNotIn("user_text",payload)
            later_plan=json.dumps(client.calls[2][0])
            self.assertIn("http_method_invalid_enum",later_plan)

    def test_request_limit_stops_before_second_hosted_call(self):
        client=FakeClient([{"proposals":[{"template_id":"search_count_wrong_type","parameters":{"expected_count":1,"bad_value":"word"},"hypothesis":"x"}]}])
        with tempfile.TemporaryDirectory() as d:
            run_adaptive(args(Path(d)/"out",max_requests=1),client,lambda fixtures,out,timeout:[])
            self.assertEqual(len(client.calls),1)

    def test_provider_error_is_not_retried_and_partial_report_is_written(self):
        client=FakeClient([ProviderError("mock provider failure")])
        with tempfile.TemporaryDirectory() as d:
            code=run_adaptive(args(Path(d)/"out"),client,lambda *_:self.fail("must not execute"))
            self.assertEqual(code,2)
            self.assertEqual(len(client.calls),1)
            report=json.loads((Path(d)/"out"/"report.json").read_text())
            self.assertIn("mock provider failure",report["error"])

    def test_two_zero_progress_rounds_stop_and_preserve_rejections(self):
        client=FakeClient([{"proposals":[{"template_id":"unknown","parameters":{},"hypothesis":"x"}]},
                           {"proposals":[{"template_id":"unknown","parameters":{},"hypothesis":"x"}]}])
        with tempfile.TemporaryDirectory() as d:
            run_adaptive(args(Path(d)/"out"),client,lambda *_:self.fail("rejected proposal must not execute"))
            self.assertEqual(len(client.calls),2)
            report=json.loads((Path(d)/"out"/"report.json").read_text())
            self.assertEqual(sum(x["decision"]=="rejected" for x in report["proposals_decisions"]),2)

    def test_hard_round_output_and_spend_caps(self):
        with tempfile.TemporaryDirectory() as d:
            for changes in ({"rounds":6},{"max_output_tokens":1001},{"max_spend_usd":.01001}):
                with self.subTest(changes=changes),self.assertRaises(ValueError):
                    run_adaptive(args(Path(d)/"invalid",**changes),None)

    def test_dry_run_does_not_require_or_call_provider(self):
        with tempfile.TemporaryDirectory() as d:
            result=run_adaptive(args(Path(d)/"out",dry_run=True),None)
            self.assertEqual(result,0)
            report=json.loads((Path(d)/"out"/"report.json").read_text())
            self.assertEqual(report["external_api_calls"],0)


if __name__=="__main__": unittest.main()
