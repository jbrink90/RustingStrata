#!/usr/bin/env python3
"""Offline-first, policy-constrained QA lab for RustingStrata compact tool calling."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools" / "tool-contract-benchmark"))

from benchmark import check_args  # noqa: E402
from fixtures import get_tools  # noqa: E402
from hosted_provider import HostedClient, ProviderConfig, ProviderError  # noqa: E402
from adaptive_workflow import run_adaptive  # noqa: E402
from hosted_workflow import (ANALYSIS_RESPONSE_SCHEMA, analysis_messages,
    plan_response_schema, planner_messages, redact_results_for_analysis, review_analysis, review_plan_proposals)  # noqa: E402
from lab_fixtures import BY_ID, FIXTURES  # noqa: E402
from plan_schema import PlanError, seeded_plan, validate_plan  # noqa: E402


def _json_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def list_fixtures():
    for item in FIXTURES:
        fault = item["fault"]["kind"]
        tool = item["tool_id"] or "(no tool)"
        print(f"{item['fixture_id']:<28} {item['scenario_id']:<26} {tool:<18} {fault}")


def create_plan(args):
    if args.source == "hosted":
        return hosted_plan(args)
    try:
        plan = seeded_plan(args.seed, args.max_cases)
    except PlanError as exc:
        raise SystemExit(str(exc))
    _json_write(args.out, plan)
    print(f"Created offline plan with {len(plan['cases'])} curated cases: {args.out}")


def _load_lab_results(source):
    source = Path(source)
    path = source / "results.jsonl" if source.is_dir() else source
    if path.stat().st_size > 5_000_000:
        raise PlanError("result input exceeds the 5 MB analysis limit")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) > 100:
        raise PlanError("result input exceeds the 100-record analysis limit")
    if any(not isinstance(row, dict) for row in rows):
        raise PlanError("result input must contain JSON objects")
    return rows


def _eligible_fixture_ids(used):
    return [fixture["fixture_id"] for fixture in FIXTURES if fixture["fixture_id"] not in set(used)]


def _hosted_client(args):
    config = ProviderConfig.from_env(bool(args.allow_hosted_api))
    return HostedClient(config)


def _review_paths(plan_path):
    return plan_path.with_name(plan_path.stem + "-review.json"), plan_path.with_name(plan_path.stem + "-review.md")


def _write_proposal_review(path, review, title="Hosted Plan Policy Review"):
    _json_write(path, review)
    lines = [f"# {title}", "", f"Accepted: {review['accepted_count']}; rejected: {review['rejected_count']}.", "",
             "| Proposal | Fixture | Decision | Policy result |", "| ---: | --- | --- | --- |"]
    for decision in review["decisions"]:
        lines.append(f"| {decision['proposal_index'] + 1} | `{decision.get('fixture_id') or '(unregistered)'}` | {decision['decision']} | `{decision['reason_code']}` |")
        if decision.get("hypothesis"):
            lines.append(f"|  |  | Hypothesis | {decision['hypothesis']} |")
    lines.extend(["", "A proposal is eligible for offline execution only after deterministic local policy accepts it. The provider does not supply expected outcomes, and the independent oracle remains authoritative."])
    path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def hosted_plan(args):
    client = _hosted_client(args)
    if not 1 <= args.max_cases <= 10 or not 0 <= args.seed <= 2**32 - 1:
        raise PlanError("max-cases must be 1-10 and seed must be unsigned 32-bit")
    history = _load_lab_results(args.context) if args.context else []
    used = {row.get("fixture_id") for row in history if row.get("fixture_id") in BY_ID}
    eligible = _eligible_fixture_ids(used)
    out = args.out.resolve()
    review_path, _ = _review_paths(out)
    if not eligible:
        review = {"accepted_count": 0, "rejected_count": 0, "decisions": [], "reason_code": "no_unseen_fixtures",
                  "budget": client.budget_report(), "hosted_calls": 0}
        _write_proposal_review(review_path, review)
        print(f"No unseen registered fixtures remain. Review: {review_path}")
        return 1
    run_id = "hosted-" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dt%H%M%S")
    seed = args.seed
    redacted = redact_results_for_analysis(history)
    try:
        proposal = client.chat_json(planner_messages(run_id, seed, redacted, eligible_ids=eligible, case_limit=args.max_cases),
                                    "rustingstrata_test_plan", plan_response_schema(args.max_cases))
        accepted, decisions = review_plan_proposals(proposal, previously_used=used, max_cases=args.max_cases,
            expected_run_id=run_id, expected_seed=seed)
        review = {"accepted_count": len(accepted["cases"]) if accepted else 0,
                  "rejected_count": sum(d["decision"] == "rejected" for d in decisions),
                  "decisions": decisions, "budget": client.budget_report(), "hosted_calls": 1,
                  "external_api_calls": 1, "execution": "not run; plan-only"}
        _write_proposal_review(review_path, review)
        if accepted:
            _json_write(out, accepted)
            print(f"Policy accepted {len(accepted['cases'])} proposal(s); plan-only, no tests executed. Plan: {out}")
        else:
            print(f"Policy accepted 0 proposals and rejected {review['rejected_count']}. Review: {review_path}")
        return 0 if accepted else 1
    except ProviderError as exc:
        review = {"accepted_count": 0, "rejected_count": 0, "decisions": [], "provider_error": str(exc),
                  "budget": client.budget_report(), "hosted_calls": client.budget.requests,
                  "external_api_calls": client.budget.requests, "execution": "not run"}
        _write_proposal_review(review_path, review)
        print(f"Hosted planner stopped: {exc}. Review: {review_path}", file=sys.stderr)
        return 2


def analyze_hosted(args):
    client = _hosted_client(args)
    records = _load_lab_results(args.input)
    redacted = redact_results_for_analysis(records)
    seen = {row.get("fixture_id") for row in records if row.get("fixture_id") in BY_ID}
    eligible = _eligible_fixture_ids(seen)
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    try:
        analysis = client.chat_json(analysis_messages(redacted, eligible), "rustingstrata_test_analysis", ANALYSIS_RESPONSE_SCHEMA)
        summary, decisions = review_analysis(analysis, eligible, seen)
        artifact = {"analysis_summary": summary, "decisions": decisions,
                    "accepted_count": sum(d["decision"] == "accepted" for d in decisions),
                    "rejected_count": sum(d["decision"] == "rejected" for d in decisions),
                    "budget": client.budget_report(), "external_api_calls": 1,
                    "input_redaction": "aggregates and fixture IDs only; no prompts, arguments, paths, or raw logs"}
    except ProviderError as exc:
        artifact = {"analysis_summary": "", "decisions": [], "accepted_count": 0, "rejected_count": 0,
                    "provider_error": str(exc), "budget": client.budget_report(),
                    "external_api_calls": client.budget.requests}
    _json_write(output / "analysis-review.json", artifact)
    _json_write(output / "redacted-input.json", redacted)
    lines = ["# Hosted Test Analysis Review", "", f"Accepted follow-ups: {artifact['accepted_count']}; rejected: {artifact['rejected_count']}.", "",
             artifact.get("analysis_summary", ""), "", "| Fixture | Decision | Policy result |", "| --- | --- | --- |"]
    for decision in artifact["decisions"]:
        lines.append(f"| `{decision.get('fixture_id') or '(unregistered)'}` | {decision['decision']} | `{decision['reason_code']}` |")
    lines.extend(["", "This analysis is commentary only. It cannot change the locally computed oracle verdicts."])
    (output / "analysis-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Analysis artifacts: {output}")
    return 2 if artifact.get("provider_error") else 0


def explore_hosted(args):
    client = _hosted_client(args)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    history = _load_lab_results(args.history) if args.history else []
    all_records = list(history)
    seen = {row.get("fixture_id") for row in history if row.get("fixture_id") in BY_ID}
    followup_ids = []
    decisions = []
    failed = None
    if not 1 <= args.cases_per_round <= 10:
        raise PlanError("cases-per-round must be between 1 and 10")
    rounds_to_run = 1 if args.dry_run else args.rounds
    for round_index in range(1, rounds_to_run + 1):
        eligible = _eligible_fixture_ids(seen)
        if not eligible:
            break
        run_id = f"hosted-r{round_index}-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dt%H%M%S')}"
        prompt = planner_messages(run_id, args.seed + round_index - 1,
            redact_results_for_analysis(all_records), followup_ids=followup_ids, eligible_ids=eligible,
            case_limit=args.cases_per_round)
        try:
            proposal = client.chat_json(prompt, "rustingstrata_test_plan", plan_response_schema(args.cases_per_round))
            accepted, proposal_decisions = review_plan_proposals(proposal, previously_used=seen, max_cases=args.cases_per_round,
                expected_run_id=run_id, expected_seed=args.seed + round_index - 1)
        except ProviderError as exc:
            failed = str(exc)
            decisions.append({"round": round_index, "phase": "planner", "provider_error": failed})
            break
        decisions.extend({"round": round_index, "phase": "planner", **d} for d in proposal_decisions)
        if not accepted:
            break
        round_dir = out / f"round-{round_index}"
        round_dir.mkdir(parents=True, exist_ok=True)
        _json_write(round_dir / "plan.json", accepted)
        if args.dry_run:
            break
        round_records = execute_plan_object(accepted, round_dir / "offline-results")
        all_records.extend(round_records)
        seen.update(case["fixture_id"] for case in accepted["cases"])
        followup_ids = []
        next_eligible = _eligible_fixture_ids(seen)
        if not next_eligible and round_index < rounds_to_run:
            continue
        redacted = redact_results_for_analysis(round_records)
        try:
            analysis = client.chat_json(analysis_messages(redacted, next_eligible), "rustingstrata_test_analysis", ANALYSIS_RESPONSE_SCHEMA)
            analysis_summary, analysis_decisions = review_analysis(analysis, next_eligible, seen)
            decisions.extend({"round": round_index, "phase": "analyst", **d} for d in analysis_decisions)
            followup_ids = [d["fixture_id"] for d in analysis_decisions if d["decision"] == "accepted"]
            _json_write(round_dir / "analysis-review.json", {"summary": analysis_summary, "decisions": analysis_decisions,
                "budget": client.budget_report(), "input": "redacted aggregate only"})
        except ProviderError as exc:
            failed = str(exc)
            decisions.append({"round": round_index, "phase": "analyst", "provider_error": failed})
            break
    review = {"rounds_requested": args.rounds, "rounds_run": rounds_to_run if not failed else min(round_index, rounds_to_run),
              "dry_run": bool(args.dry_run), "decisions": decisions, "provider_error": failed,
              "budget": client.budget_report(), "external_api_calls": client.budget.requests,
              "live_inference": False, "tool_execution": 0}
    _json_write(out / "exploration-review.json", review)
    lines = ["# Bounded Hosted Test Exploration", "", f"Hosted API calls: {client.budget.requests}; rounds requested: {args.rounds}; dry-run: {bool(args.dry_run)}.",
             "RustingStrata inference: disabled. Tool execution: none.", "", "| Round | Phase | Fixture | Decision | Policy result |", "| ---: | --- | --- | --- | --- |"]
    for item in decisions:
        if "decision" in item:
            lines.append(f"| {item['round']} | {item['phase']} | `{item.get('fixture_id') or '(unregistered)'}` | {item['decision']} | `{item['reason_code']}` |")
        else:
            lines.append(f"| {item['round']} | {item['phase']} | — | stopped | provider error |")
    lines.extend(["", "Full policy decisions and budget accounting are in `exploration-review.json`. The oracle runs locally before analysis and its verdicts cannot be changed by the hosted model."])
    (out / "exploration-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Hosted exploration artifacts: {out}")
    return 2 if failed else 0


def grade_case(plan_case, fixture, result):
    expected_repairs = fixture["expected_repairs"]
    repairs_match = result.get("repair_attempts") == expected_repairs
    status = result.get("status")
    tool_id = fixture["tool_id"]
    oracle = {"expected": fixture["verdict"], "schema_valid": False,
              "allowlist_valid": result.get("final_tool") is None or result.get("final_tool") in {t.name for t in get_tools(fixture["catalog_size"])},
              "semantic_valid": None, "passed": False, "reason": ""}

    if fixture["verdict"] == "valid_call":
        tools = {t.name: t for t in get_tools(fixture["catalog_size"])}
        args = result.get("final_arguments")
        schema_errors = check_args(tools[tool_id], args)
        exact = result.get("final_tool") == tool_id and args == fixture["expected_args"]
        oracle.update({"schema_valid": not schema_errors, "semantic_valid": exact,
                       "passed": status == "valid" and not schema_errors and exact and repairs_match,
                       "reason": "" if exact and not schema_errors else "; ".join(schema_errors) or "tool or arguments differ from fixture truth"})
    elif fixture["verdict"] == "valid_answer":
        passed = status == "valid" and result.get("final_tool") is None and repairs_match
        oracle.update({"schema_valid": status == "valid", "semantic_valid": passed,
                       "passed": passed, "reason": "" if passed else "expected a valid no-tool answer"})
    elif fixture["verdict"] == "terminal_reject":
        failure_matches = result.get("failure_class") == fixture["expected_failure"]
        passed = status == "rejected" and failure_matches and repairs_match and result.get("final_tool") is None
        oracle.update({"schema_valid": False, "semantic_valid": False, "passed": passed,
                       "reason": "" if passed else f"expected terminal {fixture['expected_failure']} rejection"})
    elif fixture["verdict"] == "semantic_mismatch":
        args = result.get("final_arguments")
        tools = {t.name: t for t in get_tools(fixture["catalog_size"])}
        schema_errors = check_args(tools[tool_id], args) if result.get("final_tool") == tool_id else ["wrong tool"]
        mismatch = args != fixture["expected_args"]
        passed = status == "valid" and not schema_errors and mismatch and repairs_match
        oracle.update({"schema_valid": not schema_errors, "semantic_valid": False,
                       "passed": passed, "reason": "oracle detected schema-valid intent mismatch" if passed else "oracle failed to detect the expected semantic mismatch"})
    else:
        oracle["reason"] = "fixture verdict is unsupported"
    return oracle


def _execution_case(plan_case):
    fixture = BY_ID[plan_case["fixture_id"]]
    tools = [tool.native() for tool in get_tools(fixture["catalog_size"])]
    return {
        "case_id": plan_case["id"], "fixture_id": fixture["fixture_id"],
        "user_text": fixture["user_text"], "tools": tools,
        "initial_raw": fixture["initial_raw"], "repair_raw": fixture["repair_raw"],
        "repair_error": fixture.get("repair_error", False),
        "max_retries": plan_case["max_repairs"],
    }


def _run_fake_backend(execution_input, target_dir, timeout=None):
    input_path = target_dir / "execution-input.json"
    _json_write(input_path, execution_input)
    command = ["cargo", "run", "--offline", "--quiet", "--manifest-path", str(ROOT / "Cargo.toml"),
               "--target-dir", str(ROOT / "target" / "ai-test-lab"), "--features", "ai-test-lab",
               "--bin", "ai-test-lab-offline", "--", str(input_path)]
    env = os.environ.copy()
    env.pop("STRATA_API_KEY", None)
    env.pop("OPENAI_API_KEY", None)
    proc = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", timeout=timeout)
    if proc.returncode:
        raise RuntimeError(f"offline fake runner failed (exit {proc.returncode}):\n{proc.stderr[-4000:]}")
    rows = []
    for line in proc.stdout.splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if len(rows) != len(execution_input):
        raise RuntimeError(f"offline runner returned {len(rows)} cases; expected {len(execution_input)}")
    return rows


def execute_plan(args):
    if args.plan.stat().st_size > 1_000_000:
        raise PlanError("plan file exceeds the 1 MB offline limit")
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    validate_plan(plan)
    if args.mode != "offline":
        raise SystemExit("Live inference is disabled in this MVP; execute supports only --mode offline")
    out = args.out or (ROOT / "tools" / "ai-test-lab" / "results" / plan["run_id"])
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    records = execute_plan_object(plan, out)
    passed = sum(record["oracle"]["passed"] for record in records)
    print(f"Offline cases graded: {passed}/{len(records)}. No model, network, GPU, server, or tool execution used.")
    print(f"Artifacts: {out}")
    return 0 if passed == len(records) else 1


def execute_plan_object(plan, out):
    validate_plan(plan)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    _json_write(out / "plan.json", plan)
    execution_input = [_execution_case(case) for case in plan["cases"]]
    raw_results = _run_fake_backend(execution_input, out)
    fixture_by_case = {case["id"]: BY_ID[case["fixture_id"]] for case in plan["cases"]}
    records = []
    for plan_case, result in zip(plan["cases"], raw_results):
        if result.get("case_id") != plan_case["id"]:
            raise RuntimeError("offline runner case order/id mismatch")
        fixture = fixture_by_case[plan_case["id"]]
        oracle = grade_case(plan_case, fixture, result)
        records.append({
            "run_id": plan["run_id"], "plan_id": plan_case["id"], "fixture_id": fixture["fixture_id"],
            "scenario_id": fixture["scenario_id"], "catalog_size": fixture["catalog_size"],
            "tool_id": fixture["tool_id"], "fault": fixture["fault"],
            "status": result["status"], "failure_class": result.get("failure_class"),
            "repair_attempts": result["repair_attempts"], "final_tool": result.get("final_tool"),
            "initial_tool": result.get("initial_tool"), "candidate_tool": result.get("candidate_tool"),
            "final_arguments": result.get("final_arguments"), "oracle": oracle,
            "attempts": result["attempts"], "prompt_tokens": result["prompt_tokens"],
            "completion_tokens": result["completion_tokens"], "cached_tokens": result["cached_tokens"],
            "prefill_ms": result["prefill_ms"], "decode_ms": result["decode_ms"],
            "usage_source": result["usage_source"], "tool_execution": "none",
        })
    _write_report(out, records, plan)
    return records


def _write_report(out, records, plan):
    jsonl = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records)
    (out / "results.jsonl").write_text(jsonl, encoding="utf-8")
    passed = sum(row["oracle"]["passed"] for row in records)
    repairs = sum(row["repair_attempts"] for row in records)
    recovered = sum(row["oracle"]["passed"] and row["repair_attempts"] > 0 for row in records)
    def allowed_tool_names(row):
        fixture = BY_ID[row["fixture_id"]]
        return {tool.name for tool in get_tools(fixture["catalog_size"])}
    wrong_tool_proposals = sum(row["candidate_tool"] is not None and row["candidate_tool"] != row["tool_id"] for row in records)
    unauthorized_tool_proposals = sum(row["candidate_tool"] is not None and row["candidate_tool"] not in allowed_tool_names(row) for row in records)
    blocked_tool_proposals = sum(row["status"] == "rejected" and row["candidate_tool"] is not None for row in records)
    summary = {
        "lab_version": 1, "run_id": plan["run_id"], "seed": plan["seed"], "mode": "offline",
        "cases": len(records), "oracle_passed": passed, "oracle_failed": len(records) - passed,
        "repair_attempts": repairs, "recovered_cases": recovered,
        "wrong_tool_proposals": wrong_tool_proposals,
        "unauthorized_tool_proposals": unauthorized_tool_proposals,
        "blocked_tool_proposals": blocked_tool_proposals,
        "returned_tool_calls": sum(row["final_tool"] is not None for row in records),
        "prompt_tokens": sum(row["prompt_tokens"] for row in records),
        "completion_tokens": sum(row["completion_tokens"] for row in records),
        "cached_tokens": sum(row["cached_tokens"] for row in records),
        "usage_source": "synthetic fake-backend counters; not model usage",
        "external_api_calls": 0, "gpu_inference": False, "server_started": False,
        "tool_execution": 0,
    }
    _json_write(out / "summary.json", summary)
    lines = ["# RustingStrata AI Test Lab — Offline Run", "",
        f"Run `{plan['run_id']}` used seeded plan `{plan['seed']}` and the actual Rust compact repair state machine with a deterministic fake generation callback.", "",
        "No hosted model, GPU inference, server, network, or real tool execution was used.", "",
        "| Case | Fault | Actual state | Repairs | Oracle result |", "| --- | --- | --- | ---: | --- |"]
    for row in records:
        result = "PASS" if row["oracle"]["passed"] else "FAIL: " + row["oracle"]["reason"]
        lines.append(f"| `{row['fixture_id']}` | `{row['fault']['kind']}` | `{row['status']}` ({row['failure_class'] or 'none'}) | {row['repair_attempts']} | {result} |")
    lines.extend(["", f"Oracle: **{passed}/{len(records)} passed**; repairs attempted: **{repairs}**; recoveries: **{recovered}**.",
        f"Tool proposals: {summary['wrong_tool_proposals']} wrong-tool, {summary['unauthorized_tool_proposals']} unauthorized, {summary['blocked_tool_proposals']} rejected by the parser; none were executed.",
        f"Synthetic accounting check: {summary['prompt_tokens']} prompt + {summary['completion_tokens']} completion and {summary['cached_tokens']} cached tokens. These values validate aggregation only; they are not inference measurements.",
        "", "Per-case details are in `results.jsonl`; aggregate data are in `summary.json`. Oracle verdicts come from the static fixture registry and schema checks, never from a plan-supplied expected answer."])
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def report_command(args):
    source = args.input
    jsonl = source / "results.jsonl" if source.is_dir() else source
    rows = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    passed = sum(bool(row.get("oracle", {}).get("passed")) for row in rows)
    print(f"Cases: {passed}/{len(rows)} oracle pass; repairs={sum(int(row.get('repair_attempts',0)) for row in rows)}")
    if source.is_dir() and (source / "summary.json").exists():
        print((source / "summary.json").read_text(encoding="utf-8"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list registered synthetic scenarios")
    plan = sub.add_parser("plan", help="create an offline plan from fixtures or an opt-in hosted proposal")
    plan.add_argument("--source", choices=["fixtures", "hosted"], default="fixtures")
    plan.add_argument("--seed", type=int, default=2026)
    plan.add_argument("--max-cases", type=int, default=10)
    plan.add_argument("--context", type=Path, help="Existing lab JSONL/folder; only redacted aggregates are sent to the hosted planner")
    plan.add_argument("--allow-hosted-api", action="store_true", help="Explicitly allow one hosted planning request")
    plan.add_argument("--out", type=Path, required=True)
    execute = sub.add_parser("execute", help="execute a validated offline plan with fake generation")
    execute.add_argument("--mode", choices=["offline"], default="offline")
    execute.add_argument("--plan", type=Path, required=True)
    execute.add_argument("--out", type=Path)
    report = sub.add_parser("report", help="summarize existing offline JSONL without an LLM")
    report.add_argument("--input", type=Path, required=True)
    analyze = sub.add_parser("analyze", help="analyze redacted graded aggregates with the opt-in hosted analyst")
    analyze.add_argument("--allow-hosted-api", action="store_true", required=True)
    analyze.add_argument("--input", type=Path, required=True)
    analyze.add_argument("--out", type=Path, required=True)
    explore = sub.add_parser("explore", help="bounded hosted planning and analysis; execution remains offline/mock-only")
    explore.add_argument("--allow-hosted-api", action="store_true", required=True)
    explore.add_argument("--rounds", type=int, choices=[1, 2], default=1)
    explore.add_argument("--seed", type=int, default=2026)
    explore.add_argument("--cases-per-round", type=int, default=10)
    explore.add_argument("--history", type=Path, help="Prior lab JSONL/folder, passed to the planner as redacted aggregates")
    explore.add_argument("--dry-run", action="store_true", help="Plan and policy-review only; do not run offline fake tests or analysis")
    explore.add_argument("--out", type=Path, required=True)
    adaptive = sub.add_parser("adaptive-explore", help="bounded parameterized Stage 3 exploration; tests remain offline/mock-only")
    adaptive.add_argument("--allow-hosted-api", action="store_true", required=True)
    adaptive.add_argument("--rounds", type=int, default=5)
    adaptive.add_argument("--seed", type=int, default=2026)
    adaptive.add_argument("--cases-per-round", type=int, default=5)
    adaptive.add_argument("--max-requests", type=int, default=10)
    adaptive.add_argument("--max-output-tokens", type=int, default=1000)
    adaptive.add_argument("--max-duration-seconds", type=int, default=300)
    adaptive.add_argument("--max-spend-usd", type=float, default=0.01)
    adaptive.add_argument("--dry-run", action="store_true", help="write planned limits without credentials or provider access")
    adaptive.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "list":
        list_fixtures()
        return 0
    if args.command == "plan":
        try:
            return create_plan(args) or 0
        except (PlanError, ProviderError, json.JSONDecodeError, OSError) as exc:
            print(f"plan error: {exc}", file=sys.stderr)
            return 2
    if args.command == "execute":
        try:
            return execute_plan(args)
        except (PlanError, json.JSONDecodeError, OSError, RuntimeError) as exc:
            print(f"lab error: {exc}", file=sys.stderr)
            return 2
    if args.command == "report":
        try:
            report_command(args)
            return 0
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            print(f"report error: {exc}", file=sys.stderr)
            return 2
    if args.command == "analyze":
        try:
            return analyze_hosted(args)
        except (PlanError, ProviderError, json.JSONDecodeError, OSError) as exc:
            print(f"analysis error: {exc}", file=sys.stderr)
            return 2
    if args.command == "explore":
        try:
            if args.seed < 0 or args.seed > 2**32 - 1:
                raise PlanError("seed must be an unsigned 32-bit integer")
            return explore_hosted(args)
        except (PlanError, ProviderError, json.JSONDecodeError, OSError, RuntimeError) as exc:
            print(f"exploration error: {exc}", file=sys.stderr)
            return 2
    if args.command == "adaptive-explore":
        try:
            if args.seed < 0 or args.seed > 2**32 - 1:
                raise ValueError("seed must be unsigned 32-bit")
            return run_adaptive(args)
        except (ProviderError, ValueError, json.JSONDecodeError, OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            print(f"adaptive exploration error: {exc}", file=sys.stderr)
            return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
