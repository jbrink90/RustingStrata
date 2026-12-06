"""Strict plan types and deterministic allowlist policy for the offline lab MVP."""
import random
import re

from lab_fixtures import BY_ID, FIXTURES

SCHEMA_VERSION = 1
MAX_CASES = 10
CATALOG_SIZES = {5, 19, 50, 100}
_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_UNSAFE_HYPOTHESIS = re.compile(r"[\\/:`$<>]|https?\s*:", re.IGNORECASE)
_PLAN_KEYS = {"schema_version", "run_id", "mode", "seed", "cases"}
_CASE_KEYS = {"id", "fixture_id", "scenario_id", "hypothesis", "catalog_size", "tool_id", "fault", "max_repairs", "repetitions"}
_FAULT_KEYS = {"kind", "field"}


class PlanError(ValueError):
    pass


def validate_hypothesis(text, where="hypothesis"):
    if not isinstance(text, str) or not 1 <= len(text) <= 300:
        raise PlanError(f"{where} must be 1-300 characters")
    if _UNSAFE_HYPOTHESIS.search(text) or "\n" in text or "\r" in text:
        raise PlanError(f"{where} contains path/URL/command-like text")
    return text


def _exact_keys(obj, expected, where):
    if not isinstance(obj, dict):
        raise PlanError(f"{where} must be an object")
    unknown = set(obj) - expected
    missing = expected - set(obj)
    if unknown:
        raise PlanError(f"{where} has unknown key(s): {', '.join(sorted(unknown))}")
    if missing:
        raise PlanError(f"{where} is missing key(s): {', '.join(sorted(missing))}")


def validate_plan_header(plan):
    _exact_keys(plan, _PLAN_KEYS, "plan")
    if type(plan["schema_version"]) is not int or plan["schema_version"] != SCHEMA_VERSION:
        raise PlanError("unsupported schema_version")
    if plan["mode"] != "offline":
        raise PlanError("only mode='offline' is implemented; live execution is disabled")
    if not isinstance(plan["run_id"], str) or not _ID.fullmatch(plan["run_id"]):
        raise PlanError("run_id must be a short lowercase identifier")
    if not isinstance(plan["seed"], int) or isinstance(plan["seed"], bool) or not 0 <= plan["seed"] <= 2**32 - 1:
        raise PlanError("seed must be an unsigned 32-bit integer")
    cases = plan["cases"]
    if not isinstance(cases, list) or not 1 <= len(cases) <= MAX_CASES:
        raise PlanError(f"cases must contain between 1 and {MAX_CASES} entries")
    return plan


def validate_plan(plan):
    validate_plan_header(plan)
    cases = plan["cases"]
    ids, fixtures = set(), set()
    for i, case in enumerate(cases):
        where = f"cases[{i}]"
        _exact_keys(case, _CASE_KEYS, where)
        if not isinstance(case["id"], str) or not _ID.fullmatch(case["id"]):
            raise PlanError(f"{where}.id must be a short lowercase identifier")
        if case["id"] in ids:
            raise PlanError(f"duplicate case id: {case['id']}")
        ids.add(case["id"])
        fixture_id = case["fixture_id"]
        fixture = BY_ID.get(fixture_id) if isinstance(fixture_id, str) else None
        if fixture is None:
            raise PlanError(f"{where} references an unknown fixture")
        if fixture_id in fixtures:
            raise PlanError(f"duplicate fixture id: {fixture_id}")
        fixtures.add(fixture_id)
        if case["scenario_id"] != fixture["scenario_id"]:
            raise PlanError(f"{where}.scenario_id does not match the fixture registry")
        if type(case["catalog_size"]) is not int or case["catalog_size"] not in CATALOG_SIZES:
            raise PlanError(f"{where}.catalog_size is unsupported")
        if case["catalog_size"] != fixture["catalog_size"]:
            raise PlanError(f"{where}.catalog_size does not match the fixture")
        if case["tool_id"] != fixture["tool_id"]:
            raise PlanError(f"{where}.tool_id does not match the fixture allowlist")
        _exact_keys(case["fault"], _FAULT_KEYS, f"{where}.fault")
        if case["fault"] != fixture["fault"]:
            raise PlanError(f"{where}.fault is not the registered transformation for this fixture")
        validate_hypothesis(case["hypothesis"], f"{where}.hypothesis")
        if not isinstance(case["max_repairs"], int) or isinstance(case["max_repairs"], bool) or not 0 <= case["max_repairs"] <= 1:
            raise PlanError(f"{where}.max_repairs must be between 0 and 1")
        if type(case["repetitions"]) is not int or case["repetitions"] != 1:
            raise PlanError(f"{where}.repetitions must equal 1; repeats are not an adaptive budget")
    return plan


def seeded_plan(seed=2026, max_cases=10):
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed <= 2**32 - 1:
        raise PlanError("seed must be an unsigned 32-bit integer")
    if not isinstance(max_cases, int) or isinstance(max_cases, bool) or not 1 <= max_cases <= MAX_CASES:
        raise PlanError(f"max_cases must be between 1 and {MAX_CASES}")
    selected = random.Random(seed).sample(FIXTURES, k=max_cases)
    plan = {
        "schema_version": SCHEMA_VERSION,
        "run_id": f"seed-{seed}",
        "mode": "offline",
        "seed": seed,
        "cases": [{
            "id": fixture["fixture_id"],
            "fixture_id": fixture["fixture_id"],
            "scenario_id": fixture["scenario_id"],
            "hypothesis": fixture["hypothesis"],
            "catalog_size": fixture["catalog_size"],
            "tool_id": fixture["tool_id"],
            "fault": dict(fixture["fault"]),
            "max_repairs": 1,
            "repetitions": 1,
        } for fixture in selected],
    }
    return validate_plan(plan)
