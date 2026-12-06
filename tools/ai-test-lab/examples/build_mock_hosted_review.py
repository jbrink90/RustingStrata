"""Generate the documented policy-review example without using a hosted provider."""
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hosted_workflow import review_plan_proposals  # noqa: E402
from lab import _write_proposal_review  # noqa: E402
from plan_schema import seeded_plan  # noqa: E402


def main():
    plan = seeded_plan(2026, 10)
    plan["run_id"] = "mock-review"
    cases = {case["fixture_id"]: case for case in plan["cases"]}
    accepted = copy.deepcopy(cases["search_conflicting_counts"])
    accepted["hypothesis"] = "Conflicting requested counts should remain an ambiguity test."

    unknown = copy.deepcopy(accepted)
    unknown.update({"id": "unknown_fixture", "fixture_id": "shell_exec"})

    unauthorized = copy.deepcopy(cases["http_conflicting_methods"])
    unauthorized.update({"id": "unsupported_tool", "tool_id": "shell_exec"})

    over_budget = copy.deepcopy(cases["search_two_candidate_counts"])
    over_budget.update({"id": "too_many_repairs", "max_repairs": 2})

    proposals = {"schema_version": 1, "run_id": "mock-review", "mode": "offline", "seed": 2026,
                 "cases": [accepted, unknown, unauthorized, over_budget]}
    approved, decisions = review_plan_proposals(proposals, expected_run_id="mock-review", expected_seed=2026)
    report = {"example_kind": "deterministic mock planner response; no hosted request made",
              "accepted_count": len(approved["cases"]) if approved else 0,
              "rejected_count": sum(item["decision"] == "rejected" for item in decisions),
              "decisions": decisions, "hosted_calls": 0, "offline_execution": False}
    out = Path(__file__).resolve().parent / "hosted-proposal-review.json"
    _write_proposal_review(out, report, "Mock Hosted Proposal Policy Review")
    # Add an explicit note that this deterministic illustration is not a hosted model result.
    markdown = out.with_suffix(".md")
    current = markdown.read_text(encoding="utf-8")
    markdown.write_text("This is a deterministic mock-provider illustration; no hosted request was made.\n\n" + current,
                        encoding="utf-8")
    print(f"Wrote mock policy review: {out}")


if __name__ == "__main__":
    main()
