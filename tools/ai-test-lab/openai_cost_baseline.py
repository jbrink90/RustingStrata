"""One-shot, cost-capped OpenAI Stage 2 planner + offline-run + analyst cycle."""
import argparse
from dataclasses import replace
import datetime as dt
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools" / "tool-contract-benchmark"))
sys.path.insert(0, str(HERE))

import lab  # noqa: E402
from hosted_provider import (OPENAI_TEXT_PRICING, BudgetExceeded, HostedClient,
    ProviderConfig, ProviderError)  # noqa: E402
from hosted_workflow import (analysis_messages, plan_response_schema, planner_messages,
    redact_results_for_analysis, review_analysis, review_plan_proposals)  # noqa: E402
from lab_fixtures import FIXTURES  # noqa: E402

SPEND_LIMIT_USD = 0.01
MAX_PROPOSALS = 5
MAX_REQUESTS = 2
MAX_OUTPUT_TOKENS = 1000
MAX_TOTAL_TOKENS = 12000
PRICING_URL = "https://developers.openai.com/api/docs/pricing"


def _cycle_preflight(client, run_id):
    plan_messages = planner_messages(run_id, 2026, eligible_ids=[f["fixture_id"] for f in FIXTURES],
                                     case_limit=MAX_PROPOSALS)
    plan_schema = plan_response_schema(MAX_PROPOSALS)
    # Worst-case bounded local analysis projection: five distinct synthetic fixtures,
    # maximum locally clamped counters, and every eligible ID.
    worst_fixtures = sorted(FIXTURES, key=lambda f: len(f["fixture_id"]) + len(f["scenario_id"])
                            + len(f["fault"]["kind"]) + len(f["fault"].get("field") or ""), reverse=True)[:MAX_PROPOSALS]
    worst_records = [{"fixture_id": f["fixture_id"], "status": "generation_error",
        "failure_class": "unexpected_field", "repair_attempts": 2,
        "prompt_tokens": 100_000, "completion_tokens": 100_000,
        "oracle": {"passed": False}} for f in worst_fixtures]
    worst_summary = redact_results_for_analysis(worst_records)
    analysis_prompt = analysis_messages(worst_summary, [f["fixture_id"] for f in FIXTURES])
    plan_cost = client.estimate_request_usd(plan_messages, "rustingstrata_test_plan", plan_schema)
    analysis_cost = client.estimate_request_usd(analysis_prompt, "rustingstrata_test_analysis",
                                               lab.ANALYSIS_RESPONSE_SCHEMA)
    upper_cost = plan_cost + analysis_cost
    upper_tokens = (client.estimate_request_input_bytes(plan_messages, "rustingstrata_test_plan", plan_schema)
                    + client.estimate_request_input_bytes(analysis_prompt, "rustingstrata_test_analysis",
                                                          lab.ANALYSIS_RESPONSE_SCHEMA)
                    + 2 * MAX_OUTPUT_TOKENS)
    if upper_tokens > client.config.max_total_tokens:
        raise BudgetExceeded("worst-case two-request token projection exceeds the configured token cap; no request sent")
    if upper_cost > SPEND_LIMIT_USD:
        raise BudgetExceeded("worst-case two-request USD projection exceeds $0.01; no request sent")
    return {"planning_preflight_usd": plan_cost, "analysis_preflight_usd": analysis_cost,
            "cycle_preflight_usd": upper_cost, "cycle_preflight_token_upper_bound": upper_tokens}


def _request_summary(client, phase):
    return next((row for row in client.budget.records if row.get("phase") == phase), None)


def _empty_report(status, error):
    return {"status": status, "configured_model": None, "returned_model": None, "endpoint": None,
        "requests_attempted": 0, "requests_completed": 0, "http_responses_received": 0,
        "accepted_proposals": 0,
        "rejected_proposals": 0, "proposal_decisions": [], "offline_oracle_results": None,
        "planning": {}, "analysis": {}, "total_estimated_cost_usd": None,
        "spend_limit_usd": SPEND_LIMIT_USD, "pricing_url": PRICING_URL,
        "provider_errors": [error] if error else [], "live_inference": False,
        "gpu_inference": False, "real_tool_execution": 0}


def _write_reports(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path = HERE / "OPENAI_COST_BASELINE.md"
    planning = result["planning"]
    analysis = result["analysis"]

    def fmt(value, digits=8):
        return "unavailable" if value is None else f"{value:.{digits}f}"

    def val(value):
        return "unavailable" if value is None else str(value)

    oracle = result.get("offline_oracle_results")
    if isinstance(oracle, dict):
        oracle_text = (f"not run ({oracle.get('cases', 0)} cases)" if oracle.get("status") == "not_run"
                       else f"{oracle.get('passed', 0)}/{oracle.get('cases', 0)} passed, {oracle.get('failed', 0)} failed")
    else:
        oracle_text = "not run" if oracle is None else str(oracle)
    proposal_review = result.get("proposal_generation")
    if proposal_review is None:
        proposal_review = "completed" if result.get("proposal_decisions") else "not run"

    lines = ["# OpenAI API Cost Baseline", "", f"Status: **{result['status']}**", "",
        f"- Model configured: `{result.get('configured_model') or 'unavailable'}`",
        f"- Model returned by provider: `{result.get('returned_model') or 'unavailable'}`",
        f"- API endpoint: `{result.get('endpoint') or 'unavailable'}`",
        f"- Hosted requests attempted / successfully parsed: {result['requests_attempted']}/{result['requests_completed']}",
        f"- HTTP responses received: {result.get('http_responses_received', 'unavailable')}",
        f"- Spend ceiling: ${SPEND_LIMIT_USD:.2f}; preflight upper-bound estimate: ${fmt(result.get('preflight', {}).get('cycle_preflight_usd'))}",
        f"- Proposals accepted/rejected: {result['accepted_proposals']}/{result['rejected_proposals']}",
        f"- Offline oracle results: {oracle_text}",
        f"- Proposal review: {proposal_review}", "",
        "## Proposal decisions", "",
        "| Fixture | Policy decision | Reason |", "| --- | --- | --- |"]
    for decision in result.get("proposal_decisions", []):
        lines.append(f"| `{decision.get('fixture_id') or '(unregistered)'}` | {decision['decision']} | `{decision['reason_code']}` |")
    lines.extend([
        "", "## Planning request", "",
        f"- Model returned: `{planning.get('returned_model') or 'unavailable'}`",
        f"- Input / cached input / output / total tokens: {val(planning.get('input_tokens'))} / {val(planning.get('cached_input_tokens'))} / {val(planning.get('output_tokens'))} / {val(planning.get('total_tokens'))}",
        f"- Provider request ID: `{planning.get('provider_request_id') or 'unavailable'}`",
        f"- HTTP outcome: `{planning.get('outcome') or 'unavailable'}`",
        f"- Duration: {val(planning.get('duration_seconds'))} seconds",
        f"- Estimated USD cost: ${fmt(planning.get('estimated_cost_usd'))}", "",
        "## Analysis request", "",
        f"- Model returned: `{analysis.get('returned_model') or 'unavailable'}`",
        f"- Input / cached input / output / total tokens: {val(analysis.get('input_tokens'))} / {val(analysis.get('cached_input_tokens'))} / {val(analysis.get('output_tokens'))} / {val(analysis.get('total_tokens'))}",
        f"- Provider request ID: `{analysis.get('provider_request_id') or 'unavailable'}`",
        f"- Duration: {val(analysis.get('duration_seconds'))} seconds",
        f"- Estimated USD cost: ${fmt(analysis.get('estimated_cost_usd'))}", "",
        f"## Total estimated cost: ${fmt(result.get('total_estimated_cost_usd'))}", "",
        "Costs are estimates calculated from provider-reported token usage and published per-token rates. They are not billing records. Cached input is priced separately when the provider reports it.", "",
        f"Billing uncertainty: {result.get('billing_uncertainty', 'OpenAI did not return a billed USD amount; token-based values above are estimates only.')}", "",
        f"Pricing source: [OpenAI API pricing]({PRICING_URL}).", "",
        "No credential values are included in this report."])
    if result.get("provider_errors"):
        lines.extend(["", "## Request issues", ""])
        lines.extend(f"- {error}" for error in result["provider_errors"])
    diagnosis = result.get("diagnosis")
    if diagnosis:
        lines.extend(["", "## Likely cause (not confirmed)", "", diagnosis["assessment"], "",
            f"Evidence: {diagnosis['evidence']}", "",
            f"Source: [OpenAI token counting guidance]({diagnosis['source_url']})."])
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_baseline():
    config = ProviderConfig.from_env(True)
    if config.base_url != "https://api.openai.com/v1":
        raise ProviderError("cost baseline requires the official https://api.openai.com/v1 endpoint")
    if config.model not in OPENAI_TEXT_PRICING:
        raise ProviderError("configured model has no exact supported OpenAI pricing entry; no request sent")
    config = replace(config, max_requests=MAX_REQUESTS, max_output_tokens=MAX_OUTPUT_TOKENS,
                     max_total_tokens=min(config.max_total_tokens, MAX_TOTAL_TOKENS))
    client = HostedClient(config, spend_ceiling_usd=SPEND_LIMIT_USD)
    run_id = "cost-baseline-" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d%H%M%S")
    output = HERE / "results" / "openai-cost-baseline-run"
    output.mkdir(parents=True, exist_ok=True)

    result = {"status": "preflight", "configured_model": config.model, "returned_model": None,
        "endpoint": config.base_url + "/chat/completions", "requests_attempted": 0, "requests_completed": 0,
        "http_responses_received": 0,
        "accepted_proposals": 0, "rejected_proposals": 0, "proposal_decisions": [],
        "offline_oracle_results": None, "planning": {}, "analysis": {},
        "total_estimated_cost_usd": None, "spend_limit_usd": SPEND_LIMIT_USD,
        "pricing_url": PRICING_URL, "provider_errors": [], "live_inference": False,
        "gpu_inference": False, "real_tool_execution": 0}
    accepted_plan = None
    offline_records = []
    try:
        result["preflight"] = _cycle_preflight(client, run_id)
    except ProviderError as exc:
        result["status"] = "blocked_preflight"
        result["provider_errors"].append(str(exc))
        _write_reports(HERE / "openai-cost-baseline.json", result)
        return 2

    planner_prompt = planner_messages(run_id, 2026, eligible_ids=[f["fixture_id"] for f in FIXTURES],
                                      case_limit=MAX_PROPOSALS)
    try:
        proposal = client.chat_json(planner_prompt, "rustingstrata_test_plan",
                                    plan_response_schema(MAX_PROPOSALS), phase="planning")
        result["requests_completed"] += 1
        accepted_plan, decisions = review_plan_proposals(proposal, max_cases=MAX_PROPOSALS,
            expected_run_id=run_id, expected_seed=2026)
        result["proposal_decisions"] = decisions
        result["accepted_proposals"] = len(accepted_plan["cases"]) if accepted_plan else 0
        result["rejected_proposals"] = sum(d["decision"] == "rejected" for d in decisions)
    except ProviderError as exc:
        result["provider_errors"].append("planning: " + str(exc))

    result["requests_attempted"] = client.budget.requests
    result["http_responses_received"] = sum(row.get("outcome") == "response_received"
        or str(row.get("outcome", "")).startswith("http_") for row in client.budget.records)
    planning_call = _request_summary(client, "planning")
    if planning_call:
        result["planning"] = planning_call
        result["returned_model"] = planning_call.get("returned_model")
    returned_model = planning_call.get("returned_model") if planning_call else None
    configured_rates = OPENAI_TEXT_PRICING[config.model]
    analysis_allowed = bool(returned_model in OPENAI_TEXT_PRICING
                            and OPENAI_TEXT_PRICING[returned_model] == configured_rates
                            and planning_call.get("outcome") == "response_received")
    if not analysis_allowed:
        result["provider_errors"].append("analysis skipped because planning did not return a priced, verifiable OpenAI model response")

    if accepted_plan:
        lab._json_write(output / "plan.json", accepted_plan)
        try:
            offline_records = lab.execute_plan_object(accepted_plan, output / "offline-results")
            result["offline_oracle_results"] = {
                "status": "completed",
                "cases": len(offline_records),
                "passed": sum(bool(row["oracle"]["passed"]) for row in offline_records),
                "failed": sum(not bool(row["oracle"]["passed"]) for row in offline_records),
            }
        except (RuntimeError, OSError, ValueError) as exc:
            result["provider_errors"].append("offline fake-backend: " + type(exc).__name__)
            offline_records = []
    else:
        result["offline_oracle_results"] = {"status": "not_run", "cases": 0, "passed": 0, "failed": 0}

    # Exactly one analyst call after a priced planner response; failures are never retried.
    if analysis_allowed:
        summary = redact_results_for_analysis(offline_records)
        seen = {row.get("fixture_id") for row in offline_records}
        eligible = [f["fixture_id"] for f in FIXTURES if f["fixture_id"] not in seen]
        try:
            analysis = client.chat_json(analysis_messages(summary, eligible), "rustingstrata_test_analysis",
                                        lab.ANALYSIS_RESPONSE_SCHEMA, phase="analysis")
            result["requests_completed"] += 1
            _, analysis_decisions = review_analysis(analysis, eligible, seen)
            result["analysis_decisions"] = analysis_decisions
        except ProviderError as exc:
            result["provider_errors"].append("analysis: " + str(exc))

    result["requests_attempted"] = client.budget.requests
    result["http_responses_received"] = sum(row.get("outcome") == "response_received"
        or str(row.get("outcome", "")).startswith("http_") for row in client.budget.records)
    analysis_call = _request_summary(client, "analysis")
    if analysis_call:
        result["analysis"] = analysis_call
        if not result["returned_model"]:
            result["returned_model"] = analysis_call.get("returned_model")
    calls = [row for row in client.budget.records if row.get("outcome") == "response_received"]
    costs = [row.get("estimated_cost_usd") for row in calls]
    result["total_estimated_cost_usd"] = sum(costs) if calls and all(type(cost) in (int, float) for cost in costs) else None
    result["budget"] = client.budget_report()
    result["status"] = "completed" if result["requests_completed"] == 2 else "incomplete_no_retry"
    _write_reports(HERE / "openai-cost-baseline.json", result)
    print(f"OpenAI cost baseline: {result['status']}")
    print(f"Requests attempted/completed: {result['requests_attempted']}/{result['requests_completed']}")
    print(f"Report: {HERE / 'OPENAI_COST_BASELINE.md'}")
    print(f"Machine-readable results: {HERE / 'openai-cost-baseline.json'}")
    return 0 if result["requests_completed"] == 2 else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-hosted-api", action="store_true", required=True,
                        help="explicitly authorize the bounded two-request OpenAI baseline")
    args = parser.parse_args(argv)
    try:
        return run_baseline()
    except ProviderError as exc:
        result = _empty_report("blocked_preflight", str(exc))
        _write_reports(HERE / "openai-cost-baseline.json", result)
        print(f"Baseline stopped before request: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
