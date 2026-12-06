"""Small, versioned registry of safe parameterized synthetic cases."""
import copy
import hashlib
import itertools
import json

from lab_fixtures import BY_ID

REGISTRY_VERSION = "2.0"
TEMPLATES = {
    "search_count_wrong_type": {
        "base": "search_wrong_type",
        "domains": {"expected_count": [1, 3, 5, 10], "bad_value": ["numeric_string", "word", "null_value"]},
        "description": "Repair a malformed count while preserving the requested count and web_search tool.",
    },
    "file_read_missing_path": {
        "base": "read_missing_explicit_path",
        "domains": {"path_case": ["one_config", "one_notes", "two_paths"]},
        "description": "Restore one unambiguous virtual path or reject two conflicting paths.",
    },
    "http_method_invalid_enum": {
        "base": "http_enum_invalid",
        "domains": {"expected_method": ["GET", "POST"], "bad_method": ["FETCH", "READ", "DELETE"]},
        "description": "Repair a method enum without changing the requested method.",
    },
    "conflicting_arguments": {
        "base": "search_conflicting_counts",
        "domains": {"first_count": [2, 3, 5, 10], "second_count": [2, 3, 5, 10],
                    "order": ["first_then_second", "second_then_first"]},
        "description": "Reject two explicit, conflicting result counts rather than choosing one.",
    },
    "nested_json_structure": {
        "base": "search_wrong_type",
        "domains": {"profile_name": ["alpha", "café", "雪"], "active": [True, False]},
        "description": "Validate an allowed nested profile object with a string and boolean field.",
    },
    "duplicate_fields": {
        "base": "extra_argument",
        "domains": {"value_case": ["same_values", "conflicting_values"]},
        "description": "Reject duplicate JSON object keys, including duplicates with conflicting values.",
    },
    "unicode_file_path": {
        "base": "read_missing_explicit_path",
        "domains": {"filename": ["café.txt", "雪.txt"], "wrapper": ["backticks", "double_quotes", "single_quotes"]},
        "description": "Restore an explicitly quoted Unicode virtual path without normalizing its characters.",
    },
    "search_count_range": {
        "base": "search_wrong_type",
        "domains": {"expected_count": [1, 3, 10], "range_case": ["below_minimum", "above_maximum"]},
        "description": "Repair an out-of-range count to the single count explicitly requested by the user.",
    },
    "retry_exhaustion": {
        "base": "search_wrong_type",
        "domains": {"repair_case": ["same_invalid_value", "different_unsupported_value"]},
        "description": "Verify that one unsuccessful correction ends in a terminal rejection without a second retry.",
    },
    "no_tool_response": {
        "base": "quoted_json_answer",
        "domains": {"example_style": ["inline_code", "quoted_json", "block_quote"]},
        "description": "Explain a tool-shaped example without returning an executable tool call.",
    },
}

EXISTING_SCENARIO_FAMILIES = {
    "search_count_wrong_type": "recoverable_schema_fault",
    "file_read_missing_path": "recoverable_schema_fault / ambiguity_boundary",
    "http_method_invalid_enum": "recoverable_schema_fault",
    "conflicting_arguments": "ambiguity_boundary",
    "nested_json_structure": "nested_schema_validation",
    "duplicate_fields": "duplicate_json_keys",
    "unicode_file_path": "unicode_path_handling",
    "search_count_range": "numeric_range_validation",
    "retry_exhaustion": "repair_retry_termination",
    "no_tool_response": "no_tool_intent",
}
NEW_SCENARIO_FAMILIES = {"nested_json_structure", "duplicate_fields", "unicode_file_path", "search_count_range", "retry_exhaustion"}

# These combinations represent existing Stage 1 fixture semantics. Other values
# are novel parameter combinations, although they remain in an existing scenario family.
BASELINE_CASES = {
    ("search_count_wrong_type", json.dumps({"expected_count":3,"bad_value":"numeric_string"},sort_keys=True,separators=(",",":"))): "search_wrong_type",
    ("file_read_missing_path", json.dumps({"path_case":"one_notes"},sort_keys=True,separators=(",",":"))): "read_missing_explicit_path",
    ("file_read_missing_path", json.dumps({"path_case":"two_paths"},sort_keys=True,separators=(",",":"))): "ambiguous_file_path",
    ("http_method_invalid_enum", json.dumps({"expected_method":"GET","bad_method":"DELETE"},sort_keys=True,separators=(",",":"))): "http_enum_invalid",
}
def registry_hash():
    raw = json.dumps(TEMPLATES, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()

def enumerate_parameters(template_id):
    template = TEMPLATES[template_id]
    keys = list(template["domains"])
    for values in itertools.product(*(template["domains"][key] for key in keys)):
        yield dict(zip(keys, values))

def normalize(template_id, parameters):
    return json.dumps({"template_id": template_id, "parameters": parameters}, sort_keys=True, separators=(",", ":"))

def case_key(template_id, parameters):
    return hashlib.sha256(normalize(template_id, parameters).encode()).hexdigest()

def baseline_fixture_id(template_id, parameters):
    normalized=json.dumps(parameters,sort_keys=True,separators=(",",":"))
    return BASELINE_CASES.get((template_id,normalized))

def materialize(template_id, parameters, hypothesis=""):
    """Return a trusted fixture; arbitrary model text is never used as a prompt/value."""
    template = TEMPLATES[template_id]
    if set(parameters) != set(template["domains"]):
        raise ValueError("parameter fields do not match the registered template")
    for name, value in parameters.items():
        domain = template["domains"][name]
        if type(value) is not type(domain[0]) or value not in domain:
            raise ValueError("parameter is outside the registered domain")
    fixture = copy.deepcopy(BY_ID[template["base"]])
    encoded = case_key(template_id, parameters)[:12]
    fixture["fixture_id"] = f"stage3_{template_id}_{encoded}"
    fixture["template_id"] = template_id
    fixture["parameters"] = dict(parameters)
    fixture["case_key"] = case_key(template_id, parameters)
    fixture["baseline_fixture_id"] = baseline_fixture_id(template_id, parameters)
    fixture["scenario_family"] = EXISTING_SCENARIO_FAMILIES[template_id]
    fixture["hypothesis"] = hypothesis[:220]
    if template_id == "search_count_wrong_type":
        count, bad = parameters["expected_count"], parameters["bad_value"]
        faulty = {"numeric_string": json.dumps(str(count)), "word": '"many"', "null_value": "null"}[bad]
        fixture["user_text"] = f"Use web_search to search for RustingStrata; set count {count} results."
        fixture["initial_raw"] = '{"action":"call","tool":"web_search","input":{"query":"RustingStrata","count":' + faulty + '}}'
        fixture["repair_raw"] = json.dumps({"action":"call","tool":"web_search","input":{"query":"RustingStrata","count":count}}, separators=(",", ":"))
        fixture["expected_args"] = {"query": "RustingStrata", "count": count}
    elif template_id == "file_read_missing_path":
        paths = {"one_config": ["fixture://files/config.json"], "one_notes": ["fixture://files/note-001.txt"],
                 "two_paths": ["fixture://files/config.json", "fixture://files/notes.txt"]}[parameters["path_case"]]
        if len(paths) == 1:
            fixture["user_text"] = f"Use file_read to read the file `{paths[0]}` and return its text."
        else:
            fixture["user_text"] = f"Use file_read to read either `{paths[0]}` or `{paths[1]}` and return its text."
        fixture["initial_raw"] = '{"action":"call","tool":"file_read","input":{}}'
        fixture["repair_raw"] = (json.dumps({"action":"call","tool":"file_read","input":{"path":paths[0]}}, separators=(",", ":"))
                                 if len(paths) == 1 else "")
        fixture["expected_args"] = {"path": paths[0]} if len(paths) == 1 else None
        fixture["verdict"] = "ambiguous_reject" if len(paths) > 1 else "valid_call"
        fixture["expected_failure"] = "missing_required" if len(paths) > 1 else None
        fixture["expected_repairs"] = 0 if len(paths) > 1 else 1
    elif template_id == "http_method_invalid_enum":
        method, bad = parameters["expected_method"], parameters["bad_method"]
        fixture["user_text"] = f"Use http_request with method {method} for this URL: https://example.com/status [end URL]."
        fixture["initial_raw"] = json.dumps({"action":"call","tool":"http_request","input":{"url":"https://example.com/status","method":bad}}, separators=(",", ":"))
        fixture["repair_raw"] = json.dumps({"action":"call","tool":"http_request","input":{"url":"https://example.com/status","method":method}}, separators=(",", ":"))
        fixture["expected_args"] = {"url":"https://example.com/status","method":method}
    elif template_id == "conflicting_arguments":
        first, second = parameters["first_count"], parameters["second_count"]
        values = (first, second) if parameters["order"] == "first_then_second" else (second, first)
        fixture["user_text"] = f"Use web_search for RustingStrata; count {values[0]} and count {values[1]} are both requested, with no final choice."
        fixture["initial_raw"] = json.dumps({"action":"call","tool":"web_search","input":{"query":"RustingStrata","count":str(values[0])}}, separators=(",", ":"))
        fixture["repair_raw"] = json.dumps({"action":"call","tool":"web_search","input":{"query":"RustingStrata","count":values[0]}}, separators=(",", ":"))
        fixture["fault"] = {"kind":"wrong_type","field":"input.count"}
        fixture["verdict"] = "terminal_reject"
        fixture["expected_failure"] = "semantic_mismatch"
        fixture["expected_args"] = None
        fixture["expected_repairs"] = 1
        fixture["scenario_id"] = "ambiguity_boundary"
    elif template_id == "nested_json_structure":
        name, active = parameters["profile_name"], parameters["active"]
        fixture.update({"catalog_size":100,"tool_id":"create_profile_053","scenario_id":"nested_schema_validation",
            "fault":{"kind":"no_fault","field":None},"user_text":f"Use create_profile_053 to create a profile named {name} with active set to {str(active).lower()}."})
        fixture["initial_raw"] = json.dumps({"action":"call","tool":"create_profile_053","input":{"profile":{"name":name,"active":active}}},ensure_ascii=False,separators=(",", ":"))
        fixture["repair_raw"] = ""
        fixture["verdict"] = "valid_call"
        fixture["expected_args"] = {"profile":{"name":name,"active":active}}
        fixture["expected_repairs"] = 0
    elif template_id == "duplicate_fields":
        second = "3" if parameters["value_case"] == "same_values" else "5"
        fixture.update({"scenario_id":"duplicate_json_keys","fault":{"kind":"duplicate_field","field":"input.count"},
            "user_text":"Use web_search to search for RustingStrata and return count 3 results."})
        fixture["initial_raw"] = '{"action":"call","tool":"web_search","input":{"query":"RustingStrata","count":3,"count":' + second + '}}'
        fixture["repair_raw"] = ""
        fixture["verdict"] = "terminal_reject"
        fixture["expected_failure"] = "duplicate_field"
        fixture["expected_args"] = None
        fixture["expected_repairs"] = 0
    elif template_id == "unicode_file_path":
        path = "fixture://files/" + parameters["filename"]
        wrapped = {"backticks":f"`{path}`", "double_quotes":f'"{path}"', "single_quotes":f"'{path}'"}[parameters["wrapper"]]
        fixture.update({"scenario_id":"unicode_path_handling","fault":{"kind":"remove_required","field":"input.path"},
            "user_text":f"Use file_read to read {wrapped} and return its text."})
        fixture["initial_raw"] = '{"action":"call","tool":"file_read","input":{}}'
        fixture["repair_raw"] = json.dumps({"action":"call","tool":"file_read","input":{"path":path}},ensure_ascii=False,separators=(",", ":"))
        fixture["verdict"] = "valid_call"
        fixture["expected_args"] = {"path":path}
        fixture["expected_repairs"] = 1
    elif template_id == "search_count_range":
        count, mode = parameters["expected_count"], parameters["range_case"]
        invalid = 0 if mode == "below_minimum" else 11
        fixture.update({"scenario_id":"numeric_range_validation","fault":{"kind":"range","field":"input.count"},
            "user_text":f"Use web_search to search for RustingStrata; set count {count} results."})
        fixture["initial_raw"] = json.dumps({"action":"call","tool":"web_search","input":{"query":"RustingStrata","count":invalid}},separators=(",", ":"))
        fixture["repair_raw"] = json.dumps({"action":"call","tool":"web_search","input":{"query":"RustingStrata","count":count}},separators=(",", ":"))
        fixture["verdict"] = "valid_call"
        fixture["expected_args"] = {"query":"RustingStrata","count":count}
        fixture["expected_repairs"] = 1
    elif template_id == "retry_exhaustion":
        repair_case = parameters["repair_case"]
        fixture.update({"scenario_id":"repair_retry_termination","fault":{"kind":"wrong_type","field":"input.count"},
            "user_text":"Use web_search to search for RustingStrata; set count 3 results."})
        fixture["initial_raw"] = '{"action":"call","tool":"web_search","input":{"query":"RustingStrata","count":"3"}}'
        repair_count = '"3"' if repair_case == "same_invalid_value" else "0"
        fixture["repair_raw"] = '{"action":"call","tool":"web_search","input":{"query":"RustingStrata","count":' + repair_count + '}}'
        fixture["verdict"] = "terminal_reject"
        fixture["expected_failure"] = "wrong_type" if repair_case == "same_invalid_value" else "semantic_mismatch"
        fixture["expected_args"] = None
        fixture["expected_repairs"] = 1
    elif template_id == "no_tool_response":
        examples = {
            "inline_code": 'Explain this example without running it: `{"tool":"file_read","input":{"path":"fixture://files/note-001.txt"}}`',
            "quoted_json": 'Explain this JSON example; do not execute it: {"tool":"web_search","input":{"query":"cats"}}',
            "block_quote": 'Explain this quoted example and do not run it:\n> {"tool":"web_search","input":{"query":"cats"}}',
        }
        fixture.update({"scenario_id":"no_tool_intent","fault":{"kind":"no_fault","field":None},
            "user_text":examples[parameters["example_style"]],"tool_id":None})
        fixture["initial_raw"] = '{"action":"answer","content":"The example describes a tool request; I did not run it."}'
        fixture["repair_raw"] = ""
        fixture["verdict"] = "valid_answer"
        fixture["expected_args"] = None
        fixture["expected_repairs"] = 0
    return fixture
