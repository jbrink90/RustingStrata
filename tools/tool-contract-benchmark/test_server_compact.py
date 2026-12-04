"""Regression checks for the RustingStrata server-side compact opt-in benchmark arm."""
import unittest
import json
from benchmark import make_request, parse_output, summarize
from fixtures import get_tools

class StrataCompactTest(unittest.TestCase):
    def test_request_same_catalog_native(self):
        tools=get_tools(5)
        native=make_request('native',tools,'Search for test', 'local-agent',0,128)
        strata=make_request('strata-compact',tools,'Search for test','local-agent',0,128)
        self.assertEqual(strata['tools'],native['tools'])
        self.assertEqual(strata['messages'],native['messages'])
        self.assertEqual(strata['x_strata_tool_protocol'],'compact-v1')
        self.assertNotIn('x_strata_tool_protocol',native)
        self.assertFalse(strata['stream'])
    def test_standard_tool_call_parsing(self):
        result={'choices':[{'message':{'content':None,'tool_calls':[{'id':'call_1','type':'function','function':{'name':'web_search','arguments':'{"query":"hello"}'}}]}}]}
        output=parse_output('strata-compact', result)
        self.assertEqual(output['kind'],'tool')
        self.assertEqual(output['tool'],'web_search')
        self.assertEqual(output['input'], {'query':'hello'})
    def test_pair_comparison(self):
        rows=[{'case':'web','catalog_size':5,'repetition':1,'variant':n,'passed':True,'prompt_tokens':t,
               'elapsed_ms':100, 'protocol_valid':True,'selection_correct':True,'arguments_valid':True}
              for n,t in [('native',1000),('strata-compact',330)]]
        summary=summarize(rows,{'catalog_sizes':[5],'variants':['native','strata-compact']})
        self.assertEqual(summary['paired_calls'],1)
        self.assertEqual(summary['paired_savings_by_arm']['strata-compact'],67)
if __name__=='__main__': unittest.main()
