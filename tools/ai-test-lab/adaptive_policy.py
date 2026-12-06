"""Strict local validation for Stage 3 model-authored proposals."""
from adaptive_templates import TEMPLATES, case_key, materialize
from plan_schema import PlanError, validate_hypothesis
import re

_EXECUTABLE_LANGUAGE = re.compile(r"\b(?:shell|command|powershell|cmd\.exe|curl|wget|python|subprocess)\b", re.IGNORECASE)

def _parameter_schema(template):
    props = {}
    for name, values in template["domains"].items():
        if all(type(v) is bool for v in values):
            props[name] = {"type":"boolean","enum":values}
        elif all(type(v) is int for v in values):
            props[name] = {"type":"integer","enum":values}
        else:
            props[name] = {"type":"string","enum":values}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}

def planner_schema(max_cases=5):
    branches = []
    for template_id, template in TEMPLATES.items():
        branches.append({"type":"object", "properties": {
            "template_id":{"type":"string","enum":[template_id]},
            "parameters":_parameter_schema(template),
            "hypothesis":{"type":"string","maxLength":220}},
            "required":["template_id","parameters","hypothesis"], "additionalProperties":False})
    return {"type":"object", "properties":{"proposals":{"type":"array","items":{"anyOf":branches},"maxItems":max_cases}},
            "required":["proposals"],"additionalProperties":False}

def review_proposals(payload, previously_seen=(), max_cases=5):
    decisions, accepted = [], []
    seen = set(previously_seen)
    if not isinstance(payload, dict) or set(payload) != {"proposals"} or not isinstance(payload["proposals"], list):
        return [], [{"index":0,"template_id":None,"decision":"rejected","reason":"invalid_root"}]
    proposals = payload["proposals"]
    if len(proposals) > max_cases:
        return [], [{"index":i,"template_id":None,"decision":"rejected","reason":"proposal_limit"} for i in range(max_cases)]
    for index, item in enumerate(proposals):
        candidate_id = item.get("template_id") if isinstance(item, dict) else None
        safe_id = candidate_id if isinstance(candidate_id, str) and candidate_id in TEMPLATES else None
        reason = None
        if not isinstance(item, dict) or set(item) != {"template_id","parameters","hypothesis"}:
            reason = "unknown_or_extra_fields"
        elif safe_id is None:
            reason = "unknown_template"
        elif not isinstance(item["hypothesis"], str) or len(item["hypothesis"]) > 220:
            reason = "invalid_hypothesis"
        else:
            try:
                validate_hypothesis(item["hypothesis"])
                if _EXECUTABLE_LANGUAGE.search(item["hypothesis"]):
                    raise PlanError("hypothesis mentions executable content")
            except PlanError:
                reason = "unsafe_hypothesis"
        if reason is None:
            template = TEMPLATES[safe_id]
            params = item["parameters"]
            if not isinstance(params, dict) or set(params) != set(template["domains"]):
                reason = "invalid_parameters"
            elif any(type(value) is not type(template["domains"][key][0]) or value not in template["domains"][key]
                     for key, value in params.items()):
                reason = "parameter_out_of_domain"
            elif safe_id == "file_read_missing_path" and params["path_case"] not in template["domains"]["path_case"]:
                reason = "parameter_out_of_domain"
            elif safe_id == "conflicting_arguments" and params["first_count"] == params["second_count"]:
                reason = "arguments_not_conflicting"
        key = case_key(safe_id, item["parameters"]) if reason is None else None
        if reason is None and key in seen:
            reason = "duplicate_case"
        if reason:
            decision={"index":index,"template_id":safe_id,"decision":"rejected","reason":reason}
            if reason=="duplicate_case": decision["parameters"]=dict(item["parameters"])
            decisions.append(decision)
            continue
        seen.add(key)
        fixture = materialize(safe_id, item["parameters"], item["hypothesis"])
        accepted.append(fixture)
        decisions.append({"index":index,"template_id":safe_id,"parameters":dict(item["parameters"]),
            "case_key":key,"decision":"accepted","reason":"registered_parameters"})
    return accepted, decisions

def analyst_schema():
    return {"type":"object","properties":{"summary":{"type":"string","maxLength":500},
        "followups":{"type":"array","maxItems":5,"items":{"type":"object","properties":{
            "template_id":{"type":"string","enum":list(TEMPLATES)},
            "hypothesis":{"type":"string","maxLength":220},
            "priority":{"type":"string","enum":["low","medium","high"]}},
            "required":["template_id","hypothesis","priority"],"additionalProperties":False}}},
        "required":["summary","followups"],"additionalProperties":False}

def review_followups(payload):
    if not isinstance(payload, dict) or set(payload) != {"summary","followups"} or not isinstance(payload["followups"], list):
        return [], "invalid_analysis"
    result=[]
    for item in payload["followups"][:5]:
        if (not isinstance(item,dict) or set(item)!={"template_id","hypothesis","priority"}
                or not isinstance(item["template_id"],str) or item["template_id"] not in TEMPLATES or not isinstance(item["hypothesis"],str)
                or len(item["hypothesis"])>220 or not isinstance(item["priority"],str)
                or item["priority"] not in {"low","medium","high"}):
            continue
        try:
            validate_hypothesis(item["hypothesis"])
            if _EXECUTABLE_LANGUAGE.search(item["hypothesis"]):
                raise PlanError("hypothesis mentions executable content")
        except PlanError: continue
        result.append({"template_id":item["template_id"],"hypothesis":item["hypothesis"],"priority":item["priority"]})
    return result, payload["summary"][:500] if isinstance(payload["summary"],str) else ""
