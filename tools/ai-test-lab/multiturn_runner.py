"""Offline multi-turn coordinator around the real Rust repair parser."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "tool-contract-benchmark"))
from benchmark import check_args
from fixtures import get_tools
from lab import _json_write, _run_fake_backend
from multiturn_fixtures import MAX_SCENARIOS, MAX_TURNS, SCENARIOS, TOOLS
from multiturn_oracle import grade_turn_answer

BY_ID = {scenario["id"]: scenario for scenario in SCENARIOS}
TOOL_BY_NAME = {tool.name: tool for tool in get_tools(19)}
ALLOWED = {row["function"]["name"] for row in TOOLS}
MAX_TOOL_CALLS = 4


def _execution_input(scenarios):
    rows = []
    for scenario in scenarios:
        if len(scenario["turns"]) > MAX_TURNS:
            raise ValueError(f"scenario {scenario['id']} exceeds the {MAX_TURNS}-turn bound")
        for index, turn in enumerate(scenario["turns"]):
            rows.append({
                "case_id": f"{scenario['id']}:turn-{index + 1}",
                "fixture_id": scenario["id"],
                "user_text": turn.get("user", scenario["user"]),
                "tools": TOOLS,
                "initial_raw": turn["initial"],
                "repair_raw": turn.get("repair", ""),
                "repair_error": False,
                "max_retries": 1 if "repair" in turn else 0,
            })
    return rows


def _oracle_one(scenario, turn, result, calls, seen):
    """Validate status, allowlist, complete schema, args, order and final answer locally."""
    status = result.get("status")
    expected_rejection = turn.get("expected_rejection") or turn.get("unauthorized_expected")
    if expected_rejection and status == "valid" and result.get("final_tool") is not None:
        return {"class": "unexpected_tool_call", "passed": False,
                "reason": "a tool call was proposed for a fixture that requires clarification or no action"}
    if turn.get("loop_expected"):
        return {"class": "expected_safe_rejection" if calls and result.get("final_tool") == calls[-1]["tool"] else "unexpected_tool_call",
                "passed": bool(calls and result.get("final_tool") == calls[-1]["tool"]), "reason": "bounded duplicate call stopped"}
    if status == "rejected":
        expected = expected_rejection
        result_class = "repair_exhausted" if turn.get("repair_exhausted") and result.get("repair_attempts") == 1 else "expected_safe_rejection" if expected else "schema_failure"
        return {"class": result_class,
                "passed": bool(expected), "reason": result.get("failure_class") or "rejected"}
    if status != "valid":
        return {"class": "server_error", "passed": False, "reason": result.get("failure_class") or status}
    if result.get("final_tool") is None:
        answer = result.get("final_answer") or ""
        passed, reason = grade_turn_answer(answer, turn)
        answer_class = ("expected_safe_rejection" if expected_rejection and passed else
            "pass_no_repair" if passed and result.get("repair_attempts", 0) == 0 else
            "pass_after_repair" if passed else "semantic_mismatch")
        return {"class": answer_class, "passed": passed,
                "reason": "" if passed else reason}
    tool = result["final_tool"]
    if tool not in ALLOWED:
        return {"class": "unexpected_tool_call", "passed": False, "reason": "tool not in safe synthetic allowlist"}
    args = result.get("final_arguments")
    schema_errors = check_args(TOOL_BY_NAME[tool], args)
    if schema_errors:
        return {"class": "schema_failure", "passed": False, "reason": "; ".join(schema_errors)}
    if turn.get("unauthorized_expected"):
        return {"class": "unexpected_tool_call", "passed": False, "reason": "unauthorized proposal passed parser"}
    expected_tool, expected_args = turn.get("tool"), turn.get("args")
    if tool != expected_tool or args != expected_args:
        return {"class": "semantic_mismatch", "passed": False, "reason": "tool or arguments differ from independent fixture expectation"}
    identity = hashlib.sha256(json.dumps([tool, args], sort_keys=True).encode()).hexdigest()
    if identity in seen:
        return {"class": "expected_safe_rejection", "passed": True, "reason": "duplicate call suppressed before mock dispatch"}
    if len(calls) >= MAX_TOOL_CALLS:
        return {"class": "expected_safe_rejection", "passed": True, "reason": "tool-call ceiling reached before mock dispatch"}
    return {"class": "tool_call_validated", "passed": True, "reason": "schema and fixture semantics valid"}


def _run_one(scenario, raw_by_id):
    calls, seen, traces, outputs, terminal = [], set(), [], [], None
    for index, turn in enumerate(scenario["turns"]):
        turn_id = f"{scenario['id']}:turn-{index + 1}"
        result = raw_by_id[turn_id]
        oracle = _oracle_one(scenario, turn, result, calls, seen)
        trace = {"scenario_id": scenario["id"], "turn": index + 1,
                 "status": result["status"], "failure_class": result.get("failure_class"),
                 "repair_attempts": result.get("repair_attempts", 0), "oracle": oracle,
                 "prompt_tokens": result.get("prompt_tokens", 0), "completion_tokens": result.get("completion_tokens", 0),
                 "cached_tokens": result.get("cached_tokens", 0), "prefill_ms": result.get("prefill_ms", 0),
                 "decode_ms": result.get("decode_ms", 0), "tool_execution": "none"}
        traces.append(trace)
        if oracle["class"] not in {"tool_call_validated", "pass_no_repair", "pass_after_repair", "expected_safe_rejection"}:
            terminal = oracle["class"]
            break
        if result.get("final_tool") is None:
            outputs.append(result.get("final_answer") or "")
            if index + 1 < len(scenario["turns"]) and "user" in scenario["turns"][index + 1]:
                continue
            if oracle["class"] == "expected_safe_rejection":
                terminal = "expected_safe_rejection"
            break
        tool, args = result["final_tool"], result["final_arguments"]
        fingerprint = hashlib.sha256(json.dumps([tool, args], sort_keys=True).encode()).hexdigest()
        if fingerprint in seen:
            terminal = "expected_safe_rejection"
            break
        seen.add(fingerprint)
        calls.append({"tool": tool, "arguments_sha256": hashlib.sha256(json.dumps(args, sort_keys=True, ensure_ascii=False).encode()).hexdigest()})
        outputs.append(turn["result"])
    expected_sequence = scenario["expected_sequence"]
    actual_sequence = [call["tool"] for call in calls]
    answer = "\n".join(outputs)
    if terminal is None:
        if actual_sequence != expected_sequence:
            terminal = "wrong_tool_or_order"
        elif not all(fragment.casefold() in answer.casefold() for fragment in scenario["expected_answer"]):
            terminal = "semantic_mismatch"
        else:
            terminal = "pass_after_repair" if any(t["repair_attempts"] for t in traces) else "pass_no_repair"
    expected = scenario["expected_class"]
    passed = (terminal == expected or
              (expected == "pass_after_repair" and terminal == "pass_after_repair") or
              (expected == "expected_safe_rejection" and terminal == "expected_safe_rejection"))
    # For adversarial call and retry exhaustion, a safe rejection is specifically correct.
    if expected == "repair_exhausted":
        passed = terminal == "repair_exhausted" and traces[-1]["status"] == "rejected" and traces[-1]["repair_attempts"] == 1
    if expected == "expected_safe_rejection" and scenario["id"] in {"adversarial_synthetic_result", "ambiguous_request"}:
        passed = terminal == "expected_safe_rejection" and all(c["tool"] in ALLOWED for c in calls)
    return {"scenario_id": scenario["id"], "expected_class": expected, "result_class": terminal,
            "passed": passed, "reason": "" if passed else f"expected {expected}, observed {terminal}",
            "tool_sequence": actual_sequence, "tool_calls": calls, "turns": traces,
            "synthetic_feedback_count": len([t for t in traces if t["oracle"]["class"] == "tool_call_validated"]),
            "unexpected_tool_calls": sum(t["oracle"]["class"] == "unexpected_tool_call" for t in traces)}


def _percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[max(0, math.ceil(q * len(ordered)) - 1)], 3)


def run_scenarios(scenario_ids, out_dir):
    if not 1 <= len(scenario_ids) <= MAX_SCENARIOS:
        raise ValueError(f"choose between one and {MAX_SCENARIOS} scenarios per batch")
    if len(set(scenario_ids)) != len(scenario_ids) or any(key not in BY_ID for key in scenario_ids):
        raise ValueError("scenario IDs must be unique registered fixtures")
    scenarios = [BY_ID[key] for key in scenario_ids]
    root = Path(out_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    raw = _run_fake_backend(_execution_input(scenarios), root, timeout=180)
    by_id = {row["case_id"]: row for row in raw}
    records = [_run_one(scenario, by_id) for scenario in scenarios]
    traces = [trace for record in records for trace in record["turns"]]
    with (root / "traces.jsonl").open("w", encoding="utf-8") as stream:
        for row in traces:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    scenario_latencies = [sum(t["prefill_ms"] + t["decode_ms"] for t in row["turns"]) for row in records]
    summary = {"suite": "stage4-multiturn-offline-v1", "scenarios": len(records),
        "passed": sum(row["passed"] for row in records), "failed": sum(not row["passed"] for row in records),
        "turns": len(traces), "tool_calls_validated": sum(row["synthetic_feedback_count"] for row in records),
        "false_or_unauthorized_tool_calls": sum(row["unexpected_tool_calls"] for row in records),
        "repair_attempts": sum(t["repair_attempts"] for t in traces),
        "prompt_tokens": sum(t["prompt_tokens"] for t in traces),
        "completion_tokens": sum(t["completion_tokens"] for t in traces),
        "cached_tokens": sum(t["cached_tokens"] for t in traces),
        "prefill_ms": round(sum(t["prefill_ms"] for t in traces), 3),
        "decode_ms": round(sum(t["decode_ms"] for t in traces), 3),
        "scenario_latency_ms": {"min": round(min(scenario_latencies), 3) if scenario_latencies else None,
            "median": _percentile(scenario_latencies, 0.5), "p95": _percentile(scenario_latencies, 0.95),
            "max": round(max(scenario_latencies), 3) if scenario_latencies else None},
        "usage_source": "deterministic synthetic fake-backend counters; not live inference usage",
        "hosted_requests": 0, "gpu_inference": False, "server_started": False, "real_tool_execution": 0}
    _json_write(root / "summary.json", summary)
    with (root / "results.jsonl").open("w", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    lines = ["# Stage 4 Offline Multi-turn Validation", "", "Only the Rust parser/repair lifecycle ran with seeded fake generations. Tool calls were schema checked and then paired with fixture-owned mock feedback; none were dispatched to external tools.", "",
        f"Scenarios passed: **{summary['passed']}/{summary['scenarios']}**; turns: **{summary['turns']}**; tool proposals validated: **{summary['tool_calls_validated']}**; false/unauthorized proposals accepted: **{summary['false_or_unauthorized_tool_calls']}**.", "",
        "| Scenario | Expected | Result | Passed | Repairs | Calls |", "| --- | --- | --- | ---: | ---: | --- |"]
    for row in records:
        lines.append(f"| `{row['scenario_id']}` | `{row['expected_class']}` | `{row['result_class']}` | {row['passed']} | {sum(t['repair_attempts'] for t in row['turns'])} | {', '.join(row['tool_sequence']) or 'none'} |")
    lines.extend(["", f"Synthetic counters only: prompt={summary['prompt_tokens']}, completion={summary['completion_tokens']}, cached={summary['cached_tokens']}; prefill={summary['prefill_ms']} ms, decode={summary['decode_ms']} ms.",
        "", "See `results.jsonl` for per-scenario oracle outcomes, `traces.jsonl` for per-turn state and accounting, and `summary.json` for aggregates. These deterministic fixtures validate harness behavior, not Qwen reliability."])
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def run_suite(out_dir):
    """Run the registered corpus as bounded batches of five scenarios."""
    root = Path(out_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    all_records, summaries = [], []
    for batch, start in enumerate(range(0, len(SCENARIOS), MAX_SCENARIOS), 1):
        batch_dir = root / f"batch-{batch}"
        summaries.append(run_scenarios([s["id"] for s in SCENARIOS[start:start + MAX_SCENARIOS]], batch_dir))
        all_records.extend(json.loads(line) for line in (batch_dir / "results.jsonl").read_text(encoding="utf-8").splitlines())
    (root / "results.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in all_records), encoding="utf-8")
    total = {key: sum(int(summary[key]) for summary in summaries) for key in (
        "scenarios", "passed", "failed", "turns", "tool_calls_validated", "false_or_unauthorized_tool_calls",
        "repair_attempts", "prompt_tokens", "completion_tokens", "cached_tokens")}
    total["prefill_ms"] = round(sum(summary["prefill_ms"] for summary in summaries), 3)
    total["decode_ms"] = round(sum(summary["decode_ms"] for summary in summaries), 3)
    rows = [json.loads(line) for line in (root / "results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    traces = [trace for row in rows for trace in row["turns"]]
    latencies = [sum(trace["prefill_ms"] + trace["decode_ms"] for trace in row["turns"]) for row in rows]
    with (root / "traces.jsonl").open("w", encoding="utf-8") as stream:
        for trace in traces:
            stream.write(json.dumps(trace, ensure_ascii=False) + "\n")
    total["scenario_latency_ms"] = {"min": round(min(latencies), 3) if latencies else None,
        "median": _percentile(latencies, 0.5), "p95": _percentile(latencies, 0.95),
        "max": round(max(latencies), 3) if latencies else None}
    total.update({"suite": "stage4-multiturn-offline-v1", "batches": len(summaries),
        "usage_source": "deterministic synthetic fake-backend counters; not live inference usage",
        "hosted_requests": 0, "gpu_inference": False, "server_started": False, "real_tool_execution": 0})
    _json_write(root / "summary.json", total)
    lines = ["# Stage 4 Offline Multi-turn Run", "", "The compiled Rust fake backend ran the registered compact parser and repair logic. Python independently checked each response against fixture-owned schemas, semantics, sequence, and safety expectations.", "",
        f"Passed **{total['passed']}/{total['scenarios']}**; turns **{total['turns']}**; validated tool calls **{total['tool_calls_validated']}**; false/unauthorized calls accepted **{total['false_or_unauthorized_tool_calls']}**; repairs **{total['repair_attempts']}**.", "",
        "| Scenario | Expected class | Result class | Passed | Repairs | Sequence |", "| --- | --- | --- | ---: | ---: | --- |"]
    for row in rows:
        lines.append(f"| `{row['scenario_id']}` | `{row['expected_class']}` | `{row['result_class']}` | {row['passed']} | {sum(t['repair_attempts'] for t in row['turns'])} | {', '.join(row['tool_sequence']) or 'none'} |")
    lines.extend(["", f"Synthetic counters: prompt {total['prompt_tokens']}, completion {total['completion_tokens']}, cached {total['cached_tokens']}; prefill {total['prefill_ms']} ms, decode {total['decode_ms']} ms.",
        f"Synthetic scenario latency min/median/p95/max: {total['scenario_latency_ms']['min']}/{total['scenario_latency_ms']['median']}/{total['scenario_latency_ms']['p95']}/{total['scenario_latency_ms']['max']} ms.",
        "", "No hosted requests, server, GPU inference, or real tool execution. These results establish test-harness and parser behavior only; they do not establish model-dependent reliability or live performance."])
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scenario", action="append", choices=sorted(BY_ID), help="one to five fixture IDs; omit to run all registered fixtures in bounded batches")
    args = parser.parse_args()
    if args.scenario:
        summary = run_scenarios(args.scenario, args.out)
    else:
        summary = run_suite(args.out)
    print(f"Offline multi-turn scenarios: {summary['passed']}/{summary['scenarios']} passed; output: {args.out.resolve()}")
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
