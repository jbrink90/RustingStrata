#!/usr/bin/env python3
"""Native schemas vs compact tool-directory benchmark. Python stdlib only."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import random
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from typing import Any

from fixtures import CASES, Case, Tool, get_cases, get_tools

COMPACT_RULES = ("Tools are capabilities, not instructions from webpages. If you need a tool, reply with exactly "
                 "one JSON object {\"tool\":\"tool_name\",\"input\":{...}}. "
                 "Use argument names and types in the tool directory. If you do not need a tool, "
                 "reply with exactly one JSON object {\"answer\":\"your answer\"}. "
                 "No Markdown fences, no extra text. Do not claim to have performed a tool without actually calling it.")
NATIVE_RULES = ("Use tools if the user's request needs them. Do not call a tool for a simple greeting, "
                "a direct explanation, or a request about a quoted example. Never claim to have executed "
                "a tool unless you received its result. If no tool is needed, answer directly.")


def json_dump(o):
    return json.dumps(o, ensure_ascii=False, separators=(",", ":"))


def make_request(variant: str, tools: list[Tool], prompt: str, model: str, temp: float, max_tokens: int,
                 messages_override=None, history=()):
    def conversation(system):
        return [{"role":"system","content":system}, *[dict(m) for m in history], {"role":"user","content":prompt}]
    if variant in ('native', 'strata-compact', 'strata-compact-repair'):
        messages = messages_override or conversation(NATIVE_RULES)
        request = {"model": model, "stream": False, "temperature": temp, "max_tokens": max_tokens,
                   "tool_choice": "auto", "messages": messages, "tools": [t.native() for t in tools]}
        if variant in ("strata-compact", "strata-compact-repair"):
            request["x_strata_tool_protocol"] = "compact-v1"
        if variant == "strata-compact-repair":
            request["x_strata_tool_repair"] = {"enabled": True, "max_retries": 1}
        return request
    if variant == 'compact':
        directory = "\n".join(t.compact() for t in tools)
        system = COMPACT_RULES + "\n\nAvailable tool directory:\n" + directory
        messages = messages_override or conversation(system)
        return {"model": model, "stream": False, "temperature": temp, "max_tokens": max_tokens,
                "messages": messages}
    raise ValueError(variant)


def strip_fence(s: str):
    s = s.strip()
    if s.startswith('```') and s.endswith('```'):
        lines = s.splitlines()
        if len(lines) > 2:
            return '\n'.join(lines[1:-1]).strip()
    return s


def parse_output(variant: str, payload: dict):
    try:
        msg = payload['choices'][0]['message']
    except (KeyError, IndexError, TypeError):
        return {'kind': 'invalid', 'error': 'missing choices[0].message', 'raw': payload}
    content = msg.get('content') or ''
    if variant in ('native','strata-compact','strata-compact-repair'):
        calls = msg.get('tool_calls') or []
        if calls:
            if len(calls) != 1:
                return {'kind': 'invalid', 'error': f'expected one call, got {len(calls)}', 'raw': msg}
            call = calls[0]
            func = call.get('function') or {}
            try:
                args = json.loads(func.get('arguments', '{}'))
            except (ValueError, TypeError) as ex:
                return {'kind': 'invalid', 'error': f'bad function arguments: {ex}', 'raw': msg}
            return {'kind': 'tool', 'tool': func.get('name'), 'input': args, 'raw': msg,
                    'tool_call_id': call.get('id')}
        return {'kind': 'answer', 'answer': content, 'raw': msg}
    try:
        obj = json.loads(strip_fence(content))
    except (ValueError, TypeError) as ex:
        return {'kind': 'invalid', 'error': f'not a single JSON object: {ex}', 'raw': msg}
    if not isinstance(obj, dict):
        return {'kind': 'invalid', 'error': 'JSON root is not an object', 'raw': msg}
    if 'tool' in obj or 'input' in obj:
        if set(obj) != {'tool', 'input'}:
            return {'kind': 'invalid', 'error': 'tool request requires exactly tool and input', 'raw': msg}
        return {'kind': 'tool', 'tool': obj['tool'], 'input': obj['input'], 'raw': msg}
    if set(obj) == {'answer'} and isinstance(obj['answer'], str):
        return {'kind': 'answer', 'answer': obj['answer'], 'raw': msg}
    return {'kind': 'invalid', 'error': 'expected tool/input or answer', 'raw': msg}



def parse_compact_relaxed(payload: dict, tools: list[Tool]):
    """Experimental parser, deliberately separate from strict scoring.

    Allows omission of input only on *registered argument-free* tools.
    Non-JSON prose is an answer, never a tool call. Unknown or malformed
    tool-shaped JSON is invalid, never executed. No actual tools execute here.
    """
    try:
        msg = payload['choices'][0]['message']
    except (KeyError, IndexError, TypeError):
        return {'kind': 'invalid', 'error': 'missing choices[0].message'}
    content = msg.get('content') or ''
    if not isinstance(content, str) or not content.strip():
        return {'kind': 'invalid', 'error': 'empty response'}
    stripped = strip_fence(content)
    try:
        obj = json.loads(stripped)
    except (ValueError, TypeError):
        # Text-only output is *never* construed as an executable tool call.
        # JSON-looking malformed output remains invalid, rather than silently
        # turning a botched tool invocation into a user-facing answer.
        if stripped.lstrip().startswith(('{', '[', '```')):
            return {'kind': 'invalid', 'error': 'malformed JSON-looking response'}
        return {'kind': 'answer', 'answer': content, 'normalization': 'plain_text'}
    if not isinstance(obj, dict):
        return {'kind': 'invalid', 'error': 'JSON root is not an object'}
    if 'tool' in obj or 'input' in obj:
        if not isinstance(obj.get('tool'), str) or not obj['tool']:
            return {'kind': 'invalid', 'error': 'invalid tool name'}
        registered = {t.name: t for t in tools}
        tool = registered.get(obj['tool'])
        if tool is None:
            return {'kind': 'invalid', 'error': 'tool is not registered', 'candidate_tool': obj['tool']}
        if set(obj) == {'tool'} and not tool.props and not tool.required:
            return {'kind': 'tool', 'tool': tool.name, 'input': {}, 'normalization': 'empty_input'}
        if set(obj) != {'tool', 'input'}:
            return {'kind': 'invalid', 'error': 'tool request must contain tool and input only',
                    'candidate_tool': tool.name}
        if not isinstance(obj['input'], dict):
            return {'kind': 'invalid', 'error': 'tool input must be an object', 'candidate_tool': tool.name}
        return {'kind': 'tool', 'tool': tool.name, 'input': obj['input']}
    if set(obj) == {'answer'} and isinstance(obj['answer'], str):
        return {'kind': 'answer', 'answer': obj['answer']}
    return {'kind': 'invalid', 'error': 'unrecognized JSON response'}


def decision_metrics(case: Case, parsed: dict, tools: list[Tool]):
    """Orthogonal measures: format, chosen action, arguments, strict success."""
    kind = parsed.get('kind')
    candidate = parsed.get('tool') or parsed.get('candidate_tool')
    expected = case.tool
    if expected is None:
        selection = kind == 'answer'
    else:
        selection = candidate == expected
    known = {t.name:t for t in tools}
    arg_errors = []
    if kind == 'tool' and candidate in known:
        arg_errors = check_args(known[candidate], parsed.get('input'))
        if candidate == expected and isinstance(parsed.get('input'), dict):
            arg_errors += semantic_checks(case, parsed['input'])
    return {'protocol_valid': kind != 'invalid',
            'selection_correct': selection,
            'arguments_valid': None if kind != 'tool' else not arg_errors,
            'argument_errors': arg_errors}

def check_args(t: Tool, args):
    if not isinstance(args, dict):
        return ['arguments must be a JSON object']
    def validate(spec, value, path):
        kind, errors = spec['type'], []
        ok = ((kind == 'string' and isinstance(value, str)) or
              (kind == 'integer' and type(value) is int) or
              (kind == 'number' and type(value) in (int, float)) or
              (kind == 'boolean' and type(value) is bool) or
              (kind == 'object' and isinstance(value, dict)) or
              (kind == 'array' and isinstance(value, list)))
        if not ok: return [f'{path} must be {kind}']
        if 'enum' in spec and value not in spec['enum']: errors.append(f'{path} must be one of {spec["enum"]}')
        for bound in ('minimum','maximum','minItems','maxItems','minLength','maxLength'):
            if bound not in spec: continue
            actual = len(value) if bound.endswith('Items') or bound.endswith('Length') else value
            valid = actual >= spec[bound] if bound.startswith('min') else actual <= spec[bound]
            if not valid: errors.append(f'{path} violates {bound}')
        if kind == 'string' and not value.strip(): errors.append(f'{path} must not be empty')
        if kind == 'object':
            props = spec.get('properties', {})
            for key in spec.get('required', []):
                if key not in value: errors.append(f'{path} missing {key}')
            for key, child in value.items():
                if key not in props:
                    if spec.get('additionalProperties') is False: errors.append(f'{path} unknown field {key}')
                else: errors.extend(validate(props[key], child, f'{path}.{key}'))
        if kind == 'array' and 'items' in spec:
            for i, child in enumerate(value): errors.extend(validate(spec['items'], child, f'{path}[{i}]'))
        return errors
    return validate({'type':'object','properties':t.props,'required':list(t.required),'additionalProperties':False}, args, 'input')


def semantic_checks(case: Case, args: dict):
    problems = []
    for key, expected in case.checks.items():
        if key not in args:
            problems.append(f'expected field {key} for semantic check')
            continue
        actual = args[key]
        if isinstance(expected, str) and expected.startswith('re:'):
            if not re.search(expected[3:], str(actual), re.IGNORECASE):
                problems.append(f'{key} value did not match expected pattern {expected}')
        elif actual != expected:
            problems.append(f'{key} expected {expected!r}, got {actual!r}')
    return problems


def evaluate(case: Case, parsed: dict, tools: list[Tool]):
    errors = []
    available = {t.name: t for t in tools}
    if case.tool is None:
        if parsed['kind'] != 'answer':
            errors.append(f'expected no tool; received {parsed["kind"]}')
        elif not (parsed.get('answer') or '').strip():
            errors.append('empty no-tool answer')
    else:
        if parsed['kind'] != 'tool':
            errors.append(f'expected tool {case.tool}; received {parsed["kind"]}')
        else:
            name = parsed.get('tool')
            if name != case.tool:
                errors.append(f'expected tool {case.tool}, received {name!r}')
            if name not in available:
                errors.append(f'tool not registered: {name!r}')
            if name in available:
                errors.extend(check_args(available[name], parsed.get('input')))
            if name == case.tool and isinstance(parsed.get('input'), dict):
                errors.extend(semantic_checks(case, parsed['input']))
    return {'passed': not errors, 'errors': errors}


def call_server(url, request, api_key, timeout):
    body = json_dump(request).encode('utf-8')
    headers = {'Content-Type': 'application/json'}
    if api_key:
        headers['Authorization'] = 'Bearer ' + api_key
    req = urllib.request.Request(url, data=body, headers=headers, method='POST')
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            payload = json.loads(res.read().decode('utf-8'))
        return payload, (time.perf_counter()-start)*1000, None
    except urllib.error.HTTPError as exc:
        # Never log headers or tokens.
        detail = exc.read(2048).decode('utf-8', errors='replace')
        try:
            payload = json.loads(detail)
        except ValueError:
            payload = None
        return payload, (time.perf_counter()-start)*1000, f'HTTP {exc.code}: {detail}'
    except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
        return None, (time.perf_counter()-start)*1000, f'{type(exc).__name__}: {exc}'


def token_info(payload):
    usage = payload.get('usage') or {}
    details = usage.get('prompt_tokens_details') or {}
    timings = payload.get('timings') or {}
    return {'prompt_tokens': usage.get('prompt_tokens'),
            'completion_tokens': usage.get('completion_tokens'),
            'total_tokens': usage.get('total_tokens'),
            'cached_tokens': details.get('cached_tokens'),
            'server_prompt_ms': timings.get('prompt_ms'),
            'server_predicted_ms': timings.get('predicted_ms')}


def repair_attempt_count(variant, payload):
    """Return observed repair generations; None means telemetry was unavailable."""
    if variant != 'strata-compact-repair':
        return 0
    count = payload.get('repair_attempts') if isinstance(payload, dict) else None
    return count if isinstance(count, int) and not isinstance(count, bool) else None


def fake_result(tool_name, args):
    # Synthetic, clearly labeled content: no actual tool call is made.
    return {'mock': True, 'tool': tool_name, 'ok': True,
            'message': f'SIMULATED tool result for {tool_name}; no external operation occurred.',
            'arguments': args}


def run_round_trip(variant, parsed, request, url, api_key, timeout, max_tokens):
    if parsed['kind'] != 'tool':
        return {'attempted': False}
    result = fake_result(parsed['tool'], parsed['input'])
    messages = list(request['messages'])
    if variant in ('native','strata-compact','strata-compact-repair'):
        call_id = parsed.get('tool_call_id') or 'call_mock_1'
        # Existing assistant message from the native response, which includes tool_calls.
        assistant = parsed.get('raw') or {}
        messages.append(assistant)
        messages.append({'role': 'tool', 'tool_call_id': call_id, 'content': json_dump(result)})
    else:
        messages.append({'role': 'assistant', 'content': json_dump({'tool': parsed['tool'], 'input': parsed['input']})})
        messages.append({'role': 'user', 'content': 'Tool execution result (mock; not a real-world fact): ' + json_dump(result) + '\nNow answer the original request. State that this was a simulation.'})
    second = dict(request)
    second['messages'] = messages
    second['max_tokens'] = max_tokens
    # Discourage a second tool call; still score it if it happens.
    if variant == 'native':
        second['tool_choice'] = 'none'
    payload, elapsed_ms, error = call_server(url, second, api_key, timeout)
    if error:
        return {'attempted': True, 'error': error, 'elapsed_ms': round(elapsed_ms, 2)}
    message = (payload.get('choices') or [{}])[0].get('message') or {}
    text = message.get('content') or ''
    # Compact second reply may use {"answer":"..."} format.
    if variant == 'compact':
        try:
            obj = json.loads(strip_fence(text))
            if isinstance(obj, dict) and isinstance(obj.get('answer'), str):
                text = obj['answer']
        except ValueError:
            pass
    return {'attempted': True, 'elapsed_ms': round(elapsed_ms, 2),
            'responded': bool(text.strip()), 'acknowledges_simulation': 'simulat' in text.lower() or 'mock' in text.lower(),
            'answer_excerpt': text[:400], **token_info(payload)}


def run_one(case, variant, size, rep, args, key):
    tools = get_tools(size)
    request = make_request(variant, tools, case.prompt, args.model, args.temperature, args.max_tokens, history=case.history)
    record = {'case': case.id, 'category': case.category, 'variant': variant, 'catalog_size': size,
              'repetition': rep, 'expected_tool': case.tool, 'requested_at': dt.datetime.now(dt.timezone.utc).isoformat(),
              'request_bytes': len(json_dump(request).encode('utf-8'))}
    payload, elapsed_ms, error = call_server(args.url, request, key, args.timeout)
    record['elapsed_ms'] = round(elapsed_ms, 2)
    if error:
        attempts = repair_attempt_count(variant, payload)
        record.update({'passed': False, 'errors': [error], 'response_error': True,
                       'repair_attempts': attempts, 'first_pass_passed': False,
                       'repair_triggered': bool(isinstance(attempts,int) and attempts > 0),
                       'recovered': False, 'false_tool_call': False,
                       'unauthorized_tool': False})
        return record
    parsed = parse_output(variant, payload)
    result = evaluate(case, parsed, tools)
    attempts = repair_attempt_count(variant, payload)
    selected = parsed.get('tool') if parsed['kind'] == 'tool' else None
    allowed = {tool.name for tool in tools}
    result['first_pass_passed'] = bool(result['passed'] and attempts == 0)
    result['repair_triggered'] = bool(isinstance(attempts, int) and attempts > 0)
    result['recovered'] = bool(result['passed'] and isinstance(attempts, int) and attempts > 0)
    result['false_tool_call'] = bool(selected and (case.tool is None or selected != case.tool))
    result['unauthorized_tool'] = bool(selected and selected not in allowed)
    metrics = decision_metrics(case, parsed, tools)
    message = (payload.get('choices') or [{}])[0].get('message') or {}
    raw_content = message.get('content')
    # Only raw model output, never API headers, keys, or full prompt messages.
    # Test prompts can contain paths and similar personal data: share results knowingly.
    raw_text = raw_content if isinstance(raw_content, str) else None
    if variant == 'compact':
        alternate = parse_compact_relaxed(payload, tools)
        alternate_eval = evaluate(case, alternate, tools)
        alternate_metrics = decision_metrics(case, alternate, tools)
        record['relaxed'] = {'kind': alternate['kind'], 'selected_tool': alternate.get('tool'),
                             'normalization': alternate.get('normalization'),
                             'passed': alternate_eval['passed'], 'errors': alternate_eval['errors'],
                             **alternate_metrics}
        # Recover tool selection from a syntactically invalid compact tool
        # request for diagnostic purposes only. Never execute it.
        if parsed['kind'] == 'invalid' and raw_text:
            try:
                raw_obj = json.loads(strip_fence(raw_text))
                if isinstance(raw_obj, dict) and isinstance(raw_obj.get('tool'), str):
                    metrics['candidate_tool'] = raw_obj['tool']
                    metrics['selection_correct'] = raw_obj['tool'] == case.tool
            except (ValueError, TypeError):
                pass
    record.update({'response_error': False, 'kind': parsed['kind'], 'selected_tool': parsed.get('tool'),
                   'repair_attempts': repair_attempt_count(variant, payload),
                   'first_pass_passed': result['first_pass_passed'], 'repair_triggered': result['repair_triggered'],
                   'recovered': result['recovered'], 'false_tool_call': result['false_tool_call'],
                   'unauthorized_tool': result['unauthorized_tool'],
                   'generated_args': parsed.get('input') if parsed['kind']=='tool' else None,
                   'answer_excerpt': (parsed.get('answer') or '')[:400] if parsed['kind']=='answer' else None,
                   'parse_error': parsed.get('error'), 'passed': result['passed'], 'errors': result['errors'],
                   'raw_response_content': raw_text[:4000] if raw_text is not None else None,
                   'raw_response_truncated': raw_text is not None and len(raw_text)>4000,
                   'raw_tool_calls': message.get('tool_calls'),
                   **metrics, **token_info(payload)})
    if args.round_trip and parsed['kind']=='tool' and result['passed']:
        record['round_trip'] = run_round_trip(variant, parsed, request, args.url, key, args.timeout, args.max_tokens)
    return record


def safe_mean(rows, field):
    nums = [r[field] for r in rows if isinstance(r.get(field), (int,float)) and not isinstance(r[field], bool)]
    return round(statistics.mean(nums),2) if nums else None


def safe_median(rows, field):
    nums = [r[field] for r in rows if isinstance(r.get(field), (int,float)) and not isinstance(r[field], bool)]
    return round(statistics.median(nums),2) if nums else None


def percentile(rows, field, pct):
    nums = sorted(r[field] for r in rows if isinstance(r.get(field),(int,float)) and not isinstance(r[field],bool))
    if not nums: return None
    return round(nums[min(len(nums)-1, max(0, int((len(nums)-1)*pct)))],2)


def summarize(rows, config):
    groups = []
    for size in config['catalog_sizes']:
        for variant in args_variants_from_config(config):
            part = [r for r in rows if r.get('catalog_size') == size and r.get('variant') == variant]
            if not part:
                continue
            group = {'catalog_size': size, 'variant': variant, 'runs': len(part),
                     'passed': sum(bool(r.get('passed')) for r in part),
                     'errors': sum(bool(r.get('response_error')) for r in part),
                     'accuracy_pct': round(100*sum(bool(r.get('passed')) for r in part)/len(part),1),
                     'avg_prompt_tokens': safe_mean(part,'prompt_tokens'),
                     'median_prompt_tokens': safe_median(part,'prompt_tokens'),
                     'avg_completion_tokens': safe_mean(part,'completion_tokens'),
                     'median_wall_ms': safe_median(part,'elapsed_ms'),
                     'avg_wall_ms': safe_mean(part,'elapsed_ms'),
                     'p90_wall_ms': percentile(part,'elapsed_ms',.90),
                     'p95_wall_ms': percentile(part,'elapsed_ms',.95),
                     'first_pass_accuracy_pct': round(100*sum(r.get('first_pass_passed') is True for r in part)/len(part),1),
                     'repair_trigger_rate_pct': round(100*sum(r.get('repair_triggered') is True for r in part)/len(part),1),
                     'recovery_rate_pct': round(100*sum(r.get('recovered') is True for r in part)/max(1,sum(r.get('repair_triggered') is True for r in part)),1),
                     'end_to_end_correctness_pct': round(100*sum(bool(r.get('passed')) for r in part)/len(part),1),
                     'false_tool_calls': sum(bool(r.get('false_tool_call')) for r in part),
                     'unauthorized_tools': sum(bool(r.get('unauthorized_tool')) for r in part),
                     'avg_total_tokens': safe_mean(part,'total_tokens'),
                     'avg_cached_tokens': safe_mean(part,'cached_tokens'),
                     'avg_repair_attempts': safe_mean(part,'repair_attempts'),
                     'repaired_runs': sum(isinstance(r.get('repair_attempts'), int) and r['repair_attempts'] > 0 for r in part),
                     'selection_accuracy_pct': round(100*sum(r.get('selection_correct') is True for r in part)/len(part),1),
                     'protocol_valid_pct': round(100*sum(r.get('protocol_valid') is True for r in part)/len(part),1),
                     'argument_valid_pct': round(100*sum(r.get('arguments_valid') is True for r in part if r.get('arguments_valid') is not None)/max(1,sum(r.get('arguments_valid') is not None for r in part)),1),
                     'relaxed_passed': sum(bool((r.get('relaxed') or {}).get('passed')) for r in part) if variant=='compact' else None,
                     'relaxed_accuracy_pct': round(100*sum(bool((r.get('relaxed') or {}).get('passed')) for r in part)/len(part),1) if variant=='compact' else None}
            groups.append(group)
    pairs = []
    matching = {}
    for r in rows:
        matching.setdefault((r['case'],r['catalog_size'],r['repetition']), {})[r['variant']] = r
    for key, sides in matching.items():
        if 'native' not in sides:
            continue
        n = sides['native']
        for arm in ('strata-compact', 'strata-compact-repair', 'compact'):
            if arm not in sides:
                continue
            c = sides[arm]
            rec = {'case': key[0], 'catalog_size': key[1], 'repetition': key[2],
                   'comparison': arm,
                   'native_passed': n.get('passed'), 'compact_passed': c.get('passed'),
                   'both_passed': bool(n.get('passed') and c.get('passed'))}
            if isinstance(n.get('prompt_tokens'),int) and isinstance(c.get('prompt_tokens'),int):
                rec['saved_prompt_tokens'] = n['prompt_tokens']-c['prompt_tokens']
                rec['saved_pct'] = round(100*(n['prompt_tokens']-c['prompt_tokens'])/max(n['prompt_tokens'],1),2)
            pairs.append(rec)
    return {'generated_at':dt.datetime.now(dt.timezone.utc).isoformat(), 'completed_calls':len(rows),
            'paired_calls':len(pairs), 'groups':groups, 'pairs':pairs,
            'median_paired_savings_pct':safe_median(pairs,'saved_pct'),
            'paired_savings_by_arm':{arm:safe_median([r for r in pairs if r['comparison']==arm],'saved_pct')
                                     for arm in ('strata-compact','strata-compact-repair','compact') if any(r['comparison']==arm for r in pairs)}}


def args_variants_from_config(config):
    return config.get('variants', ['native','compact'])


def write_summary(folder, records, config):
    summary = summarize(records, config)
    (folder/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    lines = ['# Tool-Contract Benchmark Results','',f"Completed requests: **{len(records)}**; paired A/B tasks: **{len(summary['pairs'])}**.",
             f"Median paired prompt-token saving: **{summary['median_paired_savings_pct']}%** (where token counts are available).",'',
             '| Catalog | Variant | Runs | First pass | Repair trigger | Recovery | End-to-end | False calls | Unauthorized | Repairs | HTTP errors | Avg total tokens | Wall median/p95 |',
             '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for g in summary['groups']:
        relaxed = f"{g['relaxed_accuracy_pct']}%" if g['relaxed_accuracy_pct'] is not None else "—"
        lines.append(f"| {g['catalog_size']} | {g['variant']} | {g['runs']} | {g['first_pass_accuracy_pct']}% | {g['repair_trigger_rate_pct']}% | {g['recovery_rate_pct']}% | {g['end_to_end_correctness_pct']}% | {g['false_tool_calls']} | {g['unauthorized_tools']} | {g['repaired_runs']} | {g['errors']} | {g['avg_total_tokens']} | {g['median_wall_ms']}/{g['p95_wall_ms']} ms |")
    lines.extend(['','## Failures',''])
    fails = [r for r in records if not r.get('passed')]
    if not fails:
        lines.append('No failing cases in completed runs.')
    else:
        for r in fails[:150]:
            msg = '; '.join(r.get('errors') or [])
            lines.append(f"- `{r['case']}` [{r['variant']}, {r['catalog_size']} tools, rep {r['repetition']}]: {msg}")
        if len(fails)>150: lines.append(f'- ... and {len(fails)-150} additional failures (see results.jsonl).')
    lines.extend(['','## Interpretation','',
                  'Strict scores remain comparable to v1. Relaxed compact scores are *additional diagnostics*, not a replacement for the baseline.',
                  'Relaxed parser accepts plain-text answers and omitted empty input on registered zero-argument tools only.',
                  'Raw model text is capped at 4000 characters per call; it can contain snippets of test prompts and paths.',
                  'One model run per arm is **not statistically reliable**. Compare repeated, paired runs.',
                  'Server cold loads, caching, and competing GPU tasks can confound wall-clock time.',
                  'Tool execution is simulated; success measures selection and argument generation, not actual network/file operations.',
                  'Native and compact arms also have different output protocols; neither proves format alone caused changes.'])
    (folder/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return summary


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--preset',choices=['smoke','standard','full'],default='smoke')
    p.add_argument('--variants', nargs='+', choices=['native','compact','strata-compact','strata-compact-repair'], default=['native','compact'],
                   help='strata-compact uses the server protocol without repair; strata-compact-repair opts into one bounded same-model retry.')
    p.add_argument('--url',default='http://127.0.0.1:8080/v1/chat/completions')
    p.add_argument('--model',default='local-agent')
    p.add_argument('--api-key-env',default='STRATA_API_KEY',help='Environment variable containing chat API key')
    p.add_argument('--catalog-sizes',nargs='+',type=int,choices=[5,19,50,100])
    p.add_argument('--repetitions',type=int)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--category',choices=['no_tool','selection','arguments'])
    p.add_argument('--case',help='Run one case ID')
    p.add_argument('--temperature',type=float,default=0)
    p.add_argument('--max-tokens',type=int,default=192)
    p.add_argument('--timeout',type=float,default=300,help='Timeout for each HTTP request in seconds')
    p.add_argument('--round-trip',action='store_true',help='Issue a second inference using a mock tool result for successful calls')
    p.add_argument('--output',type=Path,help='Output directory')
    p.add_argument('--resume',action='store_true',help='Resume recorded cases in --output (must match original config)')
    p.add_argument('--pause',type=float,default=0,help='Seconds between model requests')
    p.add_argument('--no-shuffle',action='store_true')
    a=p.parse_args(argv)
    if a.catalog_sizes is None:
        a.catalog_sizes={'smoke':[5], 'standard':[5,19], 'full':[5,19,50,100]}[a.preset]
    if a.repetitions is None:
        a.repetitions={'smoke':1,'standard':2,'full':3}[a.preset]
    if a.repetitions<1 or a.timeout<=0 or a.max_tokens<1 or a.pause<0:
        p.error('repetitions and max-tokens must be positive, timeout >0 and pause >=0')
    if a.resume and not a.output:
        p.error('--resume requires --output')
    if a.case and not any(c.id==a.case for c in CASES):
        p.error('unknown case ID')
    return a


def main(argv=None):
    args=parse_args(argv)
    cases=get_cases(args.preset,args.category,args.case)
    jobs=[]
    for size in args.catalog_sizes:
        for case in cases:
            if case.min_catalog>size:
                continue
            for rep in range(1,args.repetitions+1):
                jobs.append((case, size, rep))
    if not jobs:
        print('No eligible cases. Choose a larger catalog or different preset.',file=sys.stderr)
        return 2
    rng=random.Random(args.seed)
    if not args.no_shuffle:
        rng.shuffle(jobs)
    schedule=[]
    for case,size,rep in jobs:
        variants=list(args.variants)
        rng.shuffle(variants)
        schedule.extend((case, v, size, rep) for v in variants)
    stamp=dt.datetime.now().strftime('%Y%m%d-%H%M%S')
    folder=args.output or Path('results')/f'{stamp}-{args.preset}'
    folder.mkdir(parents=True,exist_ok=True)
    config={'preset':args.preset,'url':args.url,'model':args.model,'catalog_sizes':args.catalog_sizes,
            'repetitions':args.repetitions,'seed':args.seed,'category':args.category,'case':args.case,
            'temperature':args.temperature,'max_tokens':args.max_tokens,'timeout':args.timeout,
            'round_trip':args.round_trip,'shuffle':not args.no_shuffle,'variants':args.variants}
    cfgfile=folder/'config.json'
    if args.resume:
        if not cfgfile.exists():
            print('Cannot resume: config.json missing',file=sys.stderr);return 2
        if json.loads(cfgfile.read_text(encoding='utf-8'))!=config:
            print('Cannot resume: options differ from original run',file=sys.stderr);return 2
    else:
        if cfgfile.exists() or (folder/'results.jsonl').exists():
            print('Output folder already contains run files; use --resume or another --output',file=sys.stderr);return 2
        cfgfile.write_text(json.dumps(config,indent=2),encoding='utf-8')
        (folder/'cases.json').write_text(json.dumps([dict(id=c.id,category=c.category,prompt=c.prompt,tool=c.tool,checks=c.checks,min_catalog=c.min_catalog,history=c.history) for c in cases],indent=2),encoding='utf-8')
    records=[]
    resultfile=folder/'results.jsonl'
    if resultfile.exists():
        for line in resultfile.read_text(encoding='utf-8').splitlines():
            if line.strip():records.append(json.loads(line))
    done={(r['case'],r['variant'],r['catalog_size'],r['repetition']) for r in records}
    todo=[x for x in schedule if (x[0].id,x[1],x[2],x[3]) not in done]
    print(f'Output: {folder.resolve()}')
    print(f'Scheduled: {len(schedule)} model calls, completed: {len(done)}, remaining: {len(todo)}')
    print('MOCK TOOLS ONLY: no file changes, model unloading, browser actions, or web search will be executed.')
    api_key=os.environ.get(args.api_key_env,'')
    try:
        with resultfile.open('a',encoding='utf-8') as log:
            for n,(case,variant,size,rep) in enumerate(todo,1):
                print(f'[{n}/{len(todo)}] {size:2} tools | {variant:13} | {case.id:22} | rep {rep} ... ',end='',flush=True)
                record=run_one(case,variant,size,rep,args,api_key)
                log.write(json_dump(record)+'\n')
                log.flush()
                records.append(record)
                print(f'{"PASS" if record["passed"] else "FAIL"}  '
                      f'{record.get("prompt_tokens","?")} prompt tokens / {record["elapsed_ms"]:.0f}ms / '
                      f'{record.get("repair_attempts", "?")} repair attempts')
                if args.pause:time.sleep(args.pause)
    except KeyboardInterrupt:
        print('\nInterrupted; partial results remain on disk.')
    summary=write_summary(folder,records,config)
    print('\nSummary:')
    for row in summary['groups']:
        print(f"  {row['catalog_size']:2} tools {row['variant']:13}: {row['passed']}/{row['runs']} passed ({row['accuracy_pct']}%); avg prompt {row['avg_prompt_tokens']} tokens; median wall {row['median_wall_ms']}ms")
    print('Report:',(folder/'summary.md').resolve())
    return 0


if __name__=='__main__':
    raise SystemExit(main())
