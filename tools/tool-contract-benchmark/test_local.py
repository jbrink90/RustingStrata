"""Offline unit tests. Run: py -3 -m unittest -v test_local"""
import unittest
from fixtures import CASES, TOOLS, get_cases, get_tools
from benchmark import make_request, parse_output, parse_compact_relaxed, decision_metrics, check_args, evaluate, fake_result, summarize

class FixturesTest(unittest.TestCase):
    def test_lengths(self):
        self.assertEqual(len(get_tools(5)),5)
        self.assertEqual(len(get_tools(19)),19)
        self.assertEqual(len(get_tools(50)),50)
        self.assertEqual(len(get_tools(100)),100)
        self.assertEqual(len(set(t.name for t in TOOLS)),100)
        self.assertEqual(len(set(c.id for c in CASES)),len(CASES))
    def test_cases_eligible(self):
        for c in CASES:
            if c.tool:
                self.assertIn(c.tool,[t.name for t in get_tools(c.min_catalog)])
    def test_requests(self):
        n=make_request('native',get_tools(5),'Hello','local-agent',0,128)
        t=make_request('compact',get_tools(5),'Hello','local-agent',0,128)
        self.assertEqual(len(n['tools']),5)
        self.assertNotIn('tools',t)
        self.assertIn('web_search',t['messages'][0]['content'])
        self.assertNotIn('STRATA_API_KEY',str(n))
    def test_multiturn_and_large_schema_catalog(self):
        case=next(c for c in CASES if c.id=='history_web_followup')
        request=make_request('native',get_tools(19),case.prompt,'local-agent',0,128,history=case.history)
        self.assertEqual([m['role'] for m in request['messages']],['system','user','assistant','user'])
        self.assertEqual(len(get_tools(100)[53].props['profile']['properties']),2)
        self.assertEqual(len(get_tools(100)[54].props['labels']['items']['enum']),3)
        nested=next(t for t in get_tools(100) if t.name=='create_profile_053')
        self.assertEqual(check_args(nested,{'profile':{'name':'Ada','active':True}}),[])
        self.assertTrue(check_args(nested,{'profile':{'active':'yes'}}))
    def test_validation(self):
        t=get_tools(5)[0]
        self.assertEqual(check_args(t,{'query':'cats','count':3}),[])
        self.assertTrue(check_args(t,{'count':3}))
        self.assertTrue(check_args(t,{'query':'cats','count':'three'}))
        self.assertTrue(check_args(t,{'query':'cats','count':11}))
        self.assertTrue(check_args(t,{'query':'cats','unknown':1}))
    def test_eval(self):
        c=next(c for c in CASES if c.id=='web_count')
        self.assertTrue(evaluate(c,{'kind':'tool','tool':'web_search','input':{'query':'RustingStrata benchmarks','count':3}},get_tools(5))['passed'])
        self.assertFalse(evaluate(c,{'kind':'tool','tool':'web_search','input':{'query':'RustingStrata benchmarks','count':5}},get_tools(5))['passed'])
        c=next(c for c in CASES if c.id=='hello')
        self.assertTrue(evaluate(c,{'kind':'answer','answer':'Hello'},get_tools(5))['passed'])
        self.assertFalse(evaluate(c,{'kind':'tool','tool':'model_unload','input':{}},get_tools(5))['passed'])
    def test_native_parse(self):
        payload={'choices':[{'message':{'content':None,'tool_calls':[{'id':'test','type':'function','function':{'name':'web_search','arguments':'{"query":"cats"}'}}]}}]}
        p=parse_output('native',payload)
        self.assertEqual((p['kind'],p['tool'],p['input']['query']),('tool','web_search','cats'))
    def test_compact_parse(self):
        payload=lambda text: {'choices':[{'message':{'content':text}}]}
        self.assertEqual(parse_output('compact',payload('{"tool":"web_search","input":{"query":"cats"}}'))['kind'],'tool')
        self.assertEqual(parse_output('compact',payload('{"answer":"hi"}'))['kind'],'answer')
        self.assertEqual(parse_output('compact',payload('I will search now'))['kind'],'invalid')
        self.assertEqual(parse_output('compact',payload('{"tool":"web_search","input":{},"extra":1}'))['kind'],'invalid')
    def test_relaxed_empty_arguments_only_for_parameterless_tools(self):
        payload=lambda text: {'choices':[{'message':{'content':text}}]}
        tools=get_tools(5)
        strict=parse_output('compact',payload('{"tool":"model_unload"}'))
        relaxed=parse_compact_relaxed(payload('{"tool":"model_unload"}'),tools)
        self.assertEqual(strict['kind'],'invalid')
        self.assertEqual((relaxed['kind'],relaxed['input']),('tool',{}))
        self.assertEqual(relaxed['normalization'],'empty_input')
        self.assertEqual(parse_compact_relaxed(payload('{"tool":"web_search"}'),tools)['kind'],'invalid')
        self.assertEqual(parse_compact_relaxed(payload('{"tool":"imaginary"}'),tools)['kind'],'invalid')

    def test_relaxed_plain_text_never_executes(self):
        payload=lambda text: {'choices':[{'message':{'content':text}}]}
        tools=get_tools(5)
        explanation='This is only an example: {"tool":"model_unload","input":{}}'
        parsed=parse_compact_relaxed(payload(explanation),tools)
        self.assertEqual(parsed['kind'],'answer')
        self.assertEqual(parsed['answer'],explanation)
        self.assertEqual(parse_compact_relaxed(payload('{"tool":'),tools)['kind'],'invalid')
        self.assertEqual(parse_compact_relaxed(payload('{"tool":"model_unload","input":{},"extra":1}'),tools)['kind'],'invalid')
        self.assertEqual(parse_compact_relaxed(payload('{"tool":"web_search","input":"cats"}'),tools)['kind'],'invalid')
        self.assertEqual(parse_compact_relaxed(payload('{"answer":"hi"}'),tools)['kind'],'answer')

    def test_diagnostic_selection_separate_from_protocol(self):
        c=next(c for c in CASES if c.id=='unload_direct')
        tools=get_tools(5)
        broken={'kind':'invalid','candidate_tool':'model_unload','error':'bad envelope'}
        metrics=decision_metrics(c,broken,tools)
        self.assertFalse(metrics['protocol_valid'])
        self.assertTrue(metrics['selection_correct'])
        self.assertIsNone(metrics['arguments_valid'])

    def test_mock_does_not_execute(self):
        self.assertTrue(fake_result('model_unload',{})['mock'])
    def test_summary(self):
        rows=[{'case':'hello','variant':'native','catalog_size':5,'repetition':1,'passed':True,'prompt_tokens':100,'elapsed_ms':1000},
              {'case':'hello','variant':'compact','catalog_size':5,'repetition':1,'passed':True,'prompt_tokens':60,'elapsed_ms':800}]
        s=summarize(rows,{'catalog_sizes':[5]})
        self.assertEqual(s['median_paired_savings_pct'],40)
        self.assertEqual(s['paired_calls'],1)
        g=s['groups'][0]
        self.assertIn('p95_wall_ms',g)
        self.assertIn('repair_trigger_rate_pct',g)
        self.assertEqual(g['false_tool_calls'],0)

if __name__=='__main__':unittest.main()
