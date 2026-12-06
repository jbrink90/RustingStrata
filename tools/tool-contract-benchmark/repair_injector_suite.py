#!/usr/bin/env python3
"""Run 30 isolated LLM repair probes against a feature-enabled RustingStrata server.

The server injects one first-attempt fault per request. Tool calls are scored only; this harness never executes them.
"""
import argparse
import datetime as dt
import json
from pathlib import Path
import statistics
import sys

from benchmark import call_server, evaluate, make_request, parse_output, repair_attempt_count, token_info
from fixtures import Case, get_tools


def build_cases():
    cases = []
    for i in range(1, 11):
        key = f"item-{i:03}"
        cases.append(("wrong_type", Case(f"wrong_type_{i:02}", "arguments",
            f"Use web_search to search for {key}; set count {i} results.", "web_search",
            {"query": f"re:{key}", "count": i})))
    for i in range(1, 11):
        key = f"item-{i:03}"
        url = f"https://example.com/{key}"
        cases.append(("enum", Case(f"enum_{i:02}", "arguments",
            f"Use http_request with method GET for this URL: {url} [end URL].", "http_request",
            {"url": url, "method": "GET"})))
    for i in range(1, 11):
        path = f"C:\\validation\\read-case-{i:03}.txt"
        cases.append(("missing_required", Case(f"missing_required_{i:02}", "arguments",
            f"Use file_read to read {path} and return its text.", "file_read", {"path": path})))
    return cases


def run(args):
    tools = get_tools(19)
    rows = []
    for index, (fault, case) in enumerate(build_cases(), 1):
        request = make_request("strata-compact-repair", tools, case.prompt, args.model, 0, args.max_tokens)
        payload, elapsed, error = call_server(args.url, request, None, args.timeout)
        attempts = repair_attempt_count("strata-compact-repair", payload or {})
        row = {"case": case.id, "fault": fault, "expected_tool": case.tool,
               "requested_at": dt.datetime.now(dt.timezone.utc).isoformat(),
               "elapsed_ms": round(elapsed, 2), "repair_attempts": attempts,
               "repair_triggered": bool(attempts and attempts > 0), "http_error": bool(error),
               "error": error}
        if error:
            row.update({"passed": False, "recovered": False, "errors": [error], **token_info(payload or {})})
        else:
            parsed = parse_output("strata-compact-repair", payload)
            evaluation = evaluate(case, parsed, tools)
            row.update({"selected_tool": parsed.get("tool"), "passed": evaluation["passed"],
                        "recovered": bool(evaluation["passed"] and attempts and attempts > 0),
                        "first_pass_passed": bool(evaluation["passed"] and attempts == 0),
                        "false_tool_call": bool(parsed.get("tool") and parsed.get("tool") != case.tool),
                        "unauthorized_tool": bool(parsed.get("tool") and parsed.get("tool") not in {t.name for t in tools}),
                        "generated_args": parsed.get("input"), "errors": evaluation["errors"],
                        **token_info(payload)})
        rows.append(row)
        print(f"[{index:02}/30] {case.id}: passed={row['passed']} repairs={attempts} recovered={row.get('recovered', False)}")

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "results.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"suite": "phase2-live-repair-injector-v1", "cases": len(rows),
        "faults": {fault: {"cases": sum(r["fault"] == fault for r in rows),
                           "repairs_triggered": sum(r["fault"] == fault and r["repair_triggered"] for r in rows),
                           "recovered": sum(r["fault"] == fault and r.get("recovered", False) for r in rows),
                           "passed": sum(r["fault"] == fault and r["passed"] for r in rows)}
                   for fault in ("wrong_type", "enum", "missing_required")},
        "http_errors": sum(r["http_error"] for r in rows),
        "false_tool_calls": sum(r.get("false_tool_call", False) for r in rows),
        "unauthorized_tool_calls": sum(r.get("unauthorized_tool", False) for r in rows),
        "total_prompt_tokens": sum(r.get("prompt_tokens") or 0 for r in rows),
        "total_completion_tokens": sum(r.get("completion_tokens") or 0 for r in rows),
        "total_tokens": sum(r.get("total_tokens") or 0 for r in rows),
        "median_wall_ms": round(statistics.median(r["elapsed_ms"] for r in rows), 2) if rows else None,
        "tool_execution": "mocked; none performed"}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = ["# Phase 2 Live Repair Injector Suite", "", "Tool execution was mocked; no search, HTTP request, or file read was performed.", "",
        "| Fault type | Cases | Repairs triggered | Recovered | Passed |", "| --- | ---: | ---: | ---: | ---: |"]
    for fault, metrics in summary["faults"].items():
        lines.append(f"| `{fault}` | {metrics['cases']} | {metrics['repairs_triggered']} | {metrics['recovered']} | {metrics['passed']} |")
    lines.extend(["", f"HTTP errors: {summary['http_errors']}; false tool calls: {summary['false_tool_calls']}; unauthorized calls: {summary['unauthorized_tool_calls']}.",
        f"Tokens: {summary['total_prompt_tokens']} prompt + {summary['total_completion_tokens']} completion = {summary['total_tokens']} total.",
        f"Median wall time: {summary['median_wall_ms']} ms.", "", "Machine-readable per-case records are in `results.jsonl`; aggregate metrics are in `summary.json`. First-pass model outputs and correction outputs are reported by the server through redacted diagnostics."])
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"RESULTS_DIR={args.output.resolve()}")
    successful = all(r["repair_attempts"] == 1 and r.get("recovered", False) for r in rows)
    return 0 if len(rows) == 30 and summary["http_errors"] == 0 and successful else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:18087/v1/chat/completions")
    p.add_argument("--model", default="local-agent")
    p.add_argument("--timeout", type=float, default=120)
    p.add_argument("--max-tokens", type=int, default=192)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.timeout <= 0 or args.max_tokens < 1:
        p.error("timeout and max-tokens must be positive")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
