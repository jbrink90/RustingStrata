"""Regression checks for the RustingStrata server-side compact opt-in benchmark arm."""
import unittest
import json
from unittest.mock import patch
from benchmark import make_request, parse_output, repair_attempt_count, run_round_trip, summarize
from fixtures import get_tools

class StrataCompactTest(unittest.TestCase):
    def test_request_same_catalog_native(self):
        tools=get_tools(5)
        native=make_request('native',tools,'Search for test', 'local-agent',0,128)
        strata=make_request('strata-compact',tools,'Search for test','local-agent',0,128)
        self.assertEqual(strata['tools'],native['tools'])
        self.assertEqual(strata['messages'],native['messages'])
        self.assertEqual(strata['x_strata_tool_protocol'],'compact-v1')
        repair=make_request('strata-compact-repair',tools,'Search for test','local-agent',0,128)
        self.assertEqual(repair['x_strata_tool_protocol'],'compact-v1')
        self.assertEqual(repair['x_strata_tool_repair'],{'enabled':True,'max_retries':1})
        self.assertNotIn('x_strata_tool_protocol',native)
        self.assertFalse(strata['stream'])
    def test_standard_tool_call_parsing(self):
        result={'choices':[{'message':{'content':None,'tool_calls':[{'id':'call_1','type':'function','function':{'name':'web_search','arguments':'{"query":"hello"}'}}]}}]}
        output=parse_output('strata-compact', result)
        self.assertEqual(output['kind'],'tool')
        self.assertEqual(output['tool'],'web_search')
        self.assertEqual(output['input'], {'query':'hello'})
        repair_output=parse_output('strata-compact-repair', result)
        self.assertEqual(repair_output['kind'],'tool')
    def test_pair_comparison(self):
        rows=[{'case':'web','catalog_size':5,'repetition':1,'variant':n,'passed':True,'prompt_tokens':t,
               'elapsed_ms':100, 'protocol_valid':True,'selection_correct':True,'arguments_valid':True}
              for n,t in [('native',1000),('strata-compact',330),('strata-compact-repair',400)]]
        summary=summarize(rows,{'catalog_sizes':[5],'variants':['native','strata-compact','strata-compact-repair']})
        self.assertEqual(summary['paired_calls'],2)
        self.assertEqual(summary['paired_savings_by_arm']['strata-compact'],67)
        self.assertEqual(summary['paired_savings_by_arm']['strata-compact-repair'],60)
    def test_repair_attempt_count_is_observed_per_test(self):
        self.assertEqual(repair_attempt_count('native', {}), 0)
        self.assertEqual(repair_attempt_count('strata-compact-repair', {'repair_attempts': 0}), 0)
        self.assertEqual(repair_attempt_count('strata-compact-repair', {'repair_attempts': 1}), 1)
        self.assertIsNone(repair_attempt_count('strata-compact-repair', {}))
    def test_compact_round_trip_keeps_tool_calls_enabled(self):
        tools=get_tools(5)
        parsed={'kind':'tool','tool':'web_search','input':{'query':'cats'},'tool_call_id':'call_abc',
                'raw':{'role':'assistant','content':None,'tool_calls':[{'id':'call_abc','type':'function','function':{'name':'web_search','arguments':'{"query":"cats"}'}}]}}
        for variant in ('strata-compact','strata-compact-repair'):
            request=make_request(variant,tools,'Search for cats','local-agent',0,128)
            payload={'choices':[{'message':{'content':'{"action":"answer","content":"This was simulated."}'}}],
                     'usage':{'prompt_tokens':20,'completion_tokens':8,'total_tokens':28}}
            with patch('benchmark.call_server',return_value=(payload,25,None)) as call:
                result=run_round_trip(variant,parsed,request,'http://127.0.0.1:1/v1/chat/completions',None,10,128)
            followup=call.call_args.args[1]
            self.assertEqual(followup['tool_choice'],'auto')
            self.assertEqual(followup['x_strata_tool_protocol'],'compact-v1')
            self.assertEqual(followup['messages'][-1]['role'],'tool')
            self.assertTrue(result['responded'])
            self.assertTrue(result['acknowledges_simulation'])
if __name__=='__main__': unittest.main()
